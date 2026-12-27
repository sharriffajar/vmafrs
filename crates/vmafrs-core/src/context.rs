use crate::adm::{compute_adm, DEFAULT_ADM_ENHN_GAIN_LIMIT};
use crate::cambi::{compute_cambi, CambiConfig};
use crate::ciede2000::compute_ciede2000;
use crate::error::{Result, VmafError};
use crate::model::VmafModel;
use crate::motion::MotionExtractor;
use crate::output::{format_output, write_output, OutputFormat};
use crate::picture::Picture;
use crate::pool::{pool_scores, PoolingMethod};
use crate::psnr::compute_psnr;
use crate::ssim::{compute_ms_ssim, compute_ssim};
use crate::vif::{compute_vif, DEFAULT_VIF_ENHN_GAIN_LIMIT};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Streaming VMAF context managing feature extraction, storage, scoring, and pooling.
#[derive(Debug, Default)]
pub struct VmafContext {
    enabled_features: BTreeSet<String>,
    motion_std: MotionExtractor,
    motion_force_zero: bool,
    vif_enhn_gain_limit: Option<f64>,
    adm_enhn_gain_limit: Option<f64>,
    /// `feature_name -> (frame_index -> score)`
    scores: BTreeMap<String, BTreeMap<usize, f64>>,
    max_index: Option<usize>,
    flushed: bool,
}

impl VmafContext {
    pub fn new() -> Self {
        Self {
            enabled_features: BTreeSet::new(),
            motion_std: MotionExtractor::new(false),
            motion_force_zero: false,
            vif_enhn_gain_limit: None,
            adm_enhn_gain_limit: None,
            scores: BTreeMap::new(),
            max_index: None,
            flushed: false,
        }
    }

    /// Enable a feature extractor by name (`psnr`, `integer_motion`, `integer_vif`, `integer_adm`).
    pub fn use_feature(&mut self, name: &str) -> Result<()> {
        match name {
            "psnr" | "integer_psnr" => {
                self.enabled_features.insert("psnr".into());
                Ok(())
            }
            "motion" | "integer_motion" | "float_motion" => {
                self.enabled_features.insert("integer_motion".into());
                Ok(())
            }
            "vif" | "integer_vif" => {
                self.enabled_features.insert("integer_vif".into());
                Ok(())
            }
            "adm" | "integer_adm" => {
                self.enabled_features.insert("integer_adm".into());
                Ok(())
            }
            "cambi" => {
                self.enabled_features.insert("cambi".into());
                Ok(())
            }
            "ssim" | "float_ssim" => {
                self.enabled_features.insert("float_ssim".into());
                Ok(())
            }
            "ms_ssim" | "float_ms_ssim" => {
                self.enabled_features.insert("float_ms_ssim".into());
                Ok(())
            }
            "ciede2000" => {
                self.enabled_features.insert("ciede2000".into());
                Ok(())
            }
            "vmaf_integer_feature" => {
                self.enabled_features.insert("integer_motion".into());
                self.enabled_features.insert("integer_vif".into());
                self.enabled_features.insert("integer_adm".into());
                Ok(())
            }
            other => Err(VmafError::UnknownFeature(other.into())),
        }
    }

    /// Enable all feature extractors required by `model`.
    pub fn use_features_from_model(&mut self, model: &VmafModel) -> Result<()> {
        if model.is_neg {
            self.vif_enhn_gain_limit = Some(1.0);
            self.adm_enhn_gain_limit = Some(1.0);
        }
        for feat in &model.features {
            if feat.name.contains("motion") {
                self.enabled_features.insert("integer_motion".into());
            } else if feat.name.contains("vif") {
                self.enabled_features.insert("integer_vif".into());
            } else if feat.name.contains("adm") {
                self.enabled_features.insert("integer_adm".into());
            } else if feat.name.contains("psnr") {
                self.enabled_features.insert("psnr".into());
            }
        }
        Ok(())
    }

    pub fn set_vif_enhn_gain_limit(&mut self, limit: f64) {
        self.vif_enhn_gain_limit = Some(limit.max(1.0));
    }

    pub fn set_adm_enhn_gain_limit(&mut self, limit: f64) {
        self.adm_enhn_gain_limit = Some(limit.max(1.0));
    }

    pub fn set_motion_force_zero(&mut self, force_zero: bool) {
        self.motion_force_zero = force_zero;
        self.motion_std.motion_force_zero = force_zero;
    }

    fn record(&mut self, feature: &str, index: usize, value: f64) {
        self.scores
            .entry(feature.to_string())
            .or_default()
            .insert(index, value);
    }

    /// Process a `(ref_pic, dist_pic)` pair at frame `index`.
    pub fn push_frame(&mut self, ref_pic: &Picture, dist_pic: &Picture, index: usize) -> Result<()> {
        ref_pic.check_pair(dist_pic)?;
        self.flushed = false;
        self.max_index = Some(self.max_index.map_or(index, |m| m.max(index)));

        if self.enabled_features.contains("psnr") {
            let p = compute_psnr(ref_pic, dist_pic)?;
            self.record("psnr_y", index, p.psnr_y);
            if let Some(cb) = p.psnr_cb {
                self.record("psnr_cb", index, cb);
            }
            if let Some(cr) = p.psnr_cr {
                self.record("psnr_cr", index, cr);
            }
        }

        if self.enabled_features.contains("integer_motion") {
            let (m, m2_opt) = self.motion_std.push_frame(ref_pic, index);
            self.record("VMAF_integer_feature_motion_score", index, m);
            if let Some((idx, m2)) = m2_opt {
                self.record("VMAF_integer_feature_motion2_score", idx, m2);
            }
        }

        if self.enabled_features.contains("integer_vif") {
            let gain = self.vif_enhn_gain_limit.unwrap_or(DEFAULT_VIF_ENHN_GAIN_LIMIT);
            let vif = compute_vif(ref_pic, dist_pic, gain)?;
            for (s, &val) in vif.scale.iter().enumerate() {
                self.record(
                    &format!("VMAF_integer_feature_vif_scale{s}_score"),
                    index,
                    val,
                );
            }
        }

        if self.enabled_features.contains("integer_adm") {
            let gain = self.adm_enhn_gain_limit.unwrap_or(DEFAULT_ADM_ENHN_GAIN_LIMIT);
            let adm = compute_adm(ref_pic, dist_pic, gain)?;
            self.record("VMAF_integer_feature_adm2_score", index, adm.adm2);
            for (s, &val) in adm.scale.iter().enumerate() {
                self.record(
                    &format!("VMAF_integer_feature_adm_scale{s}_score"),
                    index,
                    val,
                );
            }
        }

        if self.enabled_features.contains("cambi") {
            let cambi = compute_cambi(dist_pic, &CambiConfig::default(), false)?;
            self.record("cambi", index, cambi.score);
        }

        if self.enabled_features.contains("float_ssim") {
            let ssim = compute_ssim(ref_pic, dist_pic)?;
            self.record("float_ssim", index, ssim);
        }

        if self.enabled_features.contains("float_ms_ssim") {
            let ms_ssim = compute_ms_ssim(ref_pic, dist_pic)?;
            self.record("float_ms_ssim", index, ms_ssim);
        }

        if self.enabled_features.contains("ciede2000") {
            let de = compute_ciede2000(ref_pic, dist_pic)?;
            self.record("ciede2000", index, de);
        }

        Ok(())
    }

    /// Flush any pending lookahead state (idempotent, matches `vmaf_read_pictures(ctx, NULL, NULL, 0)`).
    pub fn flush(&mut self) -> Result<()> {
        if self.flushed {
            return Ok(());
        }
        if let Some((idx, m2)) = self.motion_std.flush() {
            self.record("VMAF_integer_feature_motion2_score", idx, m2);
        }
        self.flushed = true;
        Ok(())
    }

    /// Process a batch of `(ref, dist)` frames deterministically across `n_threads` workers.
    ///
    /// Spatial extractors run in parallel chunks; `integer_motion` and score insertion
    /// happen in strict frame-index order so output is bit-for-bit identical for any `n_threads`.
    pub fn push_batch_parallel(&mut self, frames: &[(Picture, Picture)], n_threads: usize) -> Result<()> {
        if frames.is_empty() {
            return Ok(());
        }
        let threads = n_threads.max(1).min(frames.len());
        if threads == 1 {
            for (i, (r, d)) in frames.iter().enumerate() {
                self.push_frame(r, d, i)?;
            }
            return self.flush();
        }

        self.flushed = false;
        let run_psnr = self.enabled_features.contains("psnr");
        let run_vif = self.enabled_features.contains("integer_vif");
        let run_adm = self.enabled_features.contains("integer_adm");
        let run_cambi = self.enabled_features.contains("cambi");
        let run_ssim = self.enabled_features.contains("float_ssim");
        let run_ms_ssim = self.enabled_features.contains("float_ms_ssim");
        let run_de = self.enabled_features.contains("ciede2000");
        let vif_gain = self.vif_enhn_gain_limit.unwrap_or(DEFAULT_VIF_ENHN_GAIN_LIMIT);
        let adm_gain = self.adm_enhn_gain_limit.unwrap_or(DEFAULT_ADM_ENHN_GAIN_LIMIT);

        type FrameMetrics = (usize, Vec<(&'static str, f64)>);
        let chunk_size = frames.len().div_ceil(threads);
        let mut results: Vec<Result<Vec<FrameMetrics>>> = Vec::with_capacity(threads);

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (chunk_idx, chunk) in frames.chunks(chunk_size).enumerate() {
                let start = chunk_idx * chunk_size;
                handles.push(s.spawn(move || -> Result<Vec<FrameMetrics>> {
                    let mut out = Vec::with_capacity(chunk.len());
                    for (offset, (r, d)) in chunk.iter().enumerate() {
                        r.check_pair(d)?;
                        let idx = start + offset;
                        let mut metrics = Vec::new();
                        if run_psnr {
                            let p = compute_psnr(r, d)?;
                            metrics.push(("psnr_y", p.psnr_y));
                            if let Some(cb) = p.psnr_cb {
                                metrics.push(("psnr_cb", cb));
                            }
                            if let Some(cr) = p.psnr_cr {
                                metrics.push(("psnr_cr", cr));
                            }
                        }
                        if run_vif {
                            let v = compute_vif(r, d, vif_gain)?;
                            metrics.push(("VMAF_integer_feature_vif_scale0_score", v.scale[0]));
                            metrics.push(("VMAF_integer_feature_vif_scale1_score", v.scale[1]));
                            metrics.push(("VMAF_integer_feature_vif_scale2_score", v.scale[2]));
                            metrics.push(("VMAF_integer_feature_vif_scale3_score", v.scale[3]));
                        }
                        if run_adm {
                            let a = compute_adm(r, d, adm_gain)?;
                            metrics.push(("VMAF_integer_feature_adm2_score", a.adm2));
                            metrics.push(("VMAF_integer_feature_adm_scale0_score", a.scale[0]));
                            metrics.push(("VMAF_integer_feature_adm_scale1_score", a.scale[1]));
                            metrics.push(("VMAF_integer_feature_adm_scale2_score", a.scale[2]));
                            metrics.push(("VMAF_integer_feature_adm_scale3_score", a.scale[3]));
                        }
                        if run_cambi {
                            let c = compute_cambi(d, &CambiConfig::default(), false)?;
                            metrics.push(("cambi", c.score));
                        }
                        if run_ssim {
                            metrics.push(("float_ssim", compute_ssim(r, d)?));
                        }
                        if run_ms_ssim {
                            metrics.push(("float_ms_ssim", compute_ms_ssim(r, d)?));
                        }
                        if run_de {
                            metrics.push(("ciede2000", compute_ciede2000(r, d)?));
                        }
                        out.push((idx, metrics));
                    }
                    Ok(out)
                }));
            }
            for h in handles {
                results.push(h.join().expect("worker thread panicked"));
            }
        });

        for chunk_res in results {
            for (idx, metrics) in chunk_res? {
                self.max_index = Some(self.max_index.map_or(idx, |m| m.max(idx)));
                for (name, val) in metrics {
                    self.record(name, idx, val);
                }
            }
        }

        if self.enabled_features.contains("integer_motion") {
            for (idx, (r, _)) in frames.iter().enumerate() {
                let (m, m2_opt) = self.motion_std.push_frame(r, idx);
                self.record("VMAF_integer_feature_motion_score", idx, m);
                if let Some((m2_idx, m2)) = m2_opt {
                    self.record("VMAF_integer_feature_motion2_score", m2_idx, m2);
                }
            }
        }

        self.flush()
    }

    /// Retrieve a feature score at `index`.
    pub fn feature_score_at_index(&self, feature: &str, index: usize) -> Result<f64> {
        self.scores
            .get(feature)
            .and_then(|m| m.get(&index).copied())
            .ok_or_else(|| VmafError::UnknownFeature(format!("{feature}@{index}")))
    }

    /// Pool a feature score over `[index_low, index_high]` inclusive.
    pub fn feature_score_pooled(
        &self,
        feature: &str,
        method: PoolingMethod,
        index_low: usize,
        index_high: usize,
    ) -> Result<f64> {
        let map = self
            .scores
            .get(feature)
            .ok_or_else(|| VmafError::UnknownFeature(feature.into()))?;
        let vals: Vec<f64> = map
            .range(index_low..=index_high)
            .map(|(_, &v)| v)
            .collect();
        pool_scores(&vals, method)
    }

    /// Compute VMAF score at `index` using `model`.
    pub fn score_at_index(&self, model: &VmafModel, index: usize) -> Result<f64> {
        let mut raw = Vec::with_capacity(model.features.len());
        for feat in &model.features {
            raw.push(self.feature_score_at_index(&feat.name, index)?);
        }
        model.predict(&raw, false)
    }

    /// Compute pooled VMAF score over `[index_low, index_high]` inclusive.
    pub fn score_pooled(
        &self,
        model: &VmafModel,
        method: PoolingMethod,
        index_low: usize,
        index_high: usize,
    ) -> Result<f64> {
        if index_low > index_high {
            return Err(VmafError::InvalidArg("index_low > index_high".into()));
        }
        let mut frame_scores = Vec::with_capacity(index_high - index_low + 1);
        for idx in index_low..=index_high {
            frame_scores.push(self.score_at_index(model, idx)?);
        }
        pool_scores(&frame_scores, method)
    }

    pub fn frame_count(&self) -> usize {
        self.max_index.map_or(0, |m| m + 1)
    }

    /// Format collected scores into JSON, XML, or CSV.
    pub fn format_output(&self, fmt: OutputFormat) -> Result<String> {
        format_output(&self.scores, self.frame_count(), fmt)
    }

    /// Write collected scores to `path` in the requested format.
    pub fn write_output(&self, path: impl AsRef<Path>, fmt: OutputFormat) -> Result<()> {
        write_output(path, &self.scores, self.frame_count(), fmt)
    }
}
