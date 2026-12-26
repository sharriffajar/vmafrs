use crate::error::{Result, VmafError};
use crate::svm::SvmModel;
use serde::Deserialize;
use std::fs;
use std::path::Path;

/// Maximum model JSON file size (32 MiB, matching design spec safety bounds).
pub const MAX_MODEL_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormType {
    None,
    LinearRescale,
}

#[derive(Debug, Clone, Default)]
pub struct ScoreTransform {
    pub p0: Option<f64>,
    pub p1: Option<f64>,
    pub p2: Option<f64>,
    pub out_gte_in: bool,
    pub out_lte_in: bool,
}

impl ScoreTransform {
    pub fn apply(&self, y_in: f64) -> f64 {
        let mut y_out = if self.p0.is_some() || self.p1.is_some() || self.p2.is_some() {
            let mut acc = 0.0;
            if let Some(p0) = self.p0 {
                acc += p0;
            }
            if let Some(p1) = self.p1 {
                acc += p1 * y_in;
            }
            if let Some(p2) = self.p2 {
                acc += p2 * y_in * y_in;
            }
            acc
        } else {
            y_in
        };

        if self.out_lte_in && y_out > y_in {
            y_out = y_in;
        }
        if self.out_gte_in && y_out < y_in {
            y_out = y_in;
        }
        y_out
    }
}

/// Feature descriptor inside a loaded VMAF model.
#[derive(Debug, Clone)]
pub struct ModelFeature {
    pub name: String,
    pub slope: f64,
    pub intercept: f64,
}

/// Loaded VMAF model supporting official Netflix JSON format (`v0.6.1`, `v0.6.1neg`, `4k_v0.6.1`).
#[derive(Debug, Clone)]
pub struct VmafModel {
    pub version: String,
    pub norm_type: NormType,
    pub slope: f64,
    pub intercept: f64,
    pub features: Vec<ModelFeature>,
    pub score_clip: Option<(f64, f64)>,
    pub score_transform: ScoreTransform,
    pub svm: SvmModel,
    pub is_neg: bool,
}

#[derive(Deserialize)]
struct RawModelFile {
    model_dict: RawModelDict,
}

#[derive(Deserialize)]
struct RawModelDict {
    model: String,
    norm_type: String,
    feature_names: Vec<String>,
    slopes: Vec<f64>,
    intercepts: Vec<f64>,
    score_clip: Option<[f64; 2]>,
    score_transform: Option<RawScoreTransform>,
}

#[derive(Deserialize)]
struct RawScoreTransform {
    p0: Option<f64>,
    p1: Option<f64>,
    p2: Option<f64>,
    #[serde(default)]
    out_gte_in: Option<serde_json::Value>,
    #[serde(default)]
    out_lte_in: Option<serde_json::Value>,
}

fn json_truthy(val: &Option<serde_json::Value>) -> bool {
    match val {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

impl VmafModel {
    /// Load a VMAF model JSON file from disk.
    pub fn from_path(path: impl AsRef<Path>, version: impl Into<String>) -> Result<Self> {
        let meta = fs::metadata(path.as_ref()).map_err(|e| VmafError::Io(e.to_string()))?;
        if meta.len() as usize > MAX_MODEL_BYTES {
            return Err(VmafError::ModelTooLarge(meta.len() as usize));
        }
        let bytes = fs::read(path.as_ref()).map_err(|e| VmafError::Io(e.to_string()))?;
        let text =
            String::from_utf8(bytes).map_err(|e| VmafError::ModelParse(e.to_string()))?;
        Self::from_json_str(&text, version)
    }

    /// Parse a VMAF model from a JSON string.
    pub fn from_json_str(json: &str, version: impl Into<String>) -> Result<Self> {
        if json.len() > MAX_MODEL_BYTES {
            return Err(VmafError::ModelTooLarge(json.len()));
        }
        let raw: RawModelFile =
            serde_json::from_str(json).map_err(|e| VmafError::ModelParse(e.to_string()))?;
        let d = raw.model_dict;
        let version = version.into();

        let norm_type = match d.norm_type.as_str() {
            "none" => NormType::None,
            "linear_rescale" => NormType::LinearRescale,
            other => {
                return Err(VmafError::ModelParse(format!(
                    "unsupported norm_type: {other:?}"
                )));
            }
        };

        let expected = d.feature_names.len() + 1;
        if d.slopes.len() != expected || d.intercepts.len() != expected {
            return Err(VmafError::ModelParse(format!(
                "slopes/intercepts length mismatch: expected {expected}, got {} / {}",
                d.slopes.len(),
                d.intercepts.len()
            )));
        }

        let svm = SvmModel::parse_libsvm(&d.model)?;
        let features = d
            .feature_names
            .into_iter()
            .enumerate()
            .map(|(i, name)| ModelFeature {
                name,
                slope: d.slopes[i + 1],
                intercept: d.intercepts[i + 1],
            })
            .collect();

        let score_transform = if let Some(st) = d.score_transform {
            ScoreTransform {
                p0: st.p0,
                p1: st.p1,
                p2: st.p2,
                out_gte_in: json_truthy(&st.out_gte_in),
                out_lte_in: json_truthy(&st.out_lte_in),
            }
        } else {
            ScoreTransform::default()
        };

        let is_neg = version.to_ascii_lowercase().contains("neg");
        Ok(Self {
            version,
            norm_type,
            slope: d.slopes[0],
            intercept: d.intercepts[0],
            features,
            score_clip: d.score_clip.map(|c| (c[0], c[1])),
            score_transform,
            svm,
            is_neg,
        })
    }

    /// Predict a single-frame VMAF score given raw feature values in `self.features` order.
    ///
    /// Matches `libvmaf` v3.0.0 default flags (`VMAF_MODEL_FLAGS_DEFAULT = 0`):
    /// `score_transform` is only applied when explicitly enabled via `VMAF_MODEL_FLAG_ENABLE_TRANSFORM`.
    pub fn predict(&self, raw_features: &[f64], disable_clip: bool) -> Result<f64> {
        self.predict_with_flags(raw_features, disable_clip, false)
    }

    /// Predict a single-frame VMAF score with explicit `disable_clip` and `enable_transform` flags.
    pub fn predict_with_flags(
        &self,
        raw_features: &[f64],
        disable_clip: bool,
        enable_transform: bool,
    ) -> Result<f64> {
        if raw_features.len() != self.features.len() {
            return Err(VmafError::InvalidArg(format!(
                "expected {} features, got {}",
                self.features.len(),
                raw_features.len()
            )));
        }

        let mut norm_features = Vec::with_capacity(raw_features.len());
        for (&val, feat) in raw_features.iter().zip(self.features.iter()) {
            let v = match self.norm_type {
                NormType::None => val,
                NormType::LinearRescale => feat.slope * val + feat.intercept,
            };
            norm_features.push(v);
        }

        let mut pred = self.svm.predict(&norm_features);
        if self.norm_type == NormType::LinearRescale {
            pred = (pred - self.intercept) / self.slope;
        }
        if enable_transform {
            pred = self.score_transform.apply(pred);
        }
        if !disable_clip {
            if let Some((min_v, max_v)) = self.score_clip {
                pred = pred.clamp(min_v, max_v);
            }
        }
        Ok(pred)
    }
}
