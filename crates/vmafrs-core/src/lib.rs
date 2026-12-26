#![forbid(unsafe_code)]

//! Pure-Rust VMAF core library (`#![forbid(unsafe_code)]`).

pub mod adm;
pub mod cambi;
pub mod ciede2000;
pub mod context;
pub mod corpus;
pub mod error;
pub mod model;
pub mod motion;
pub mod output;
pub mod picture;
pub mod pool;
pub mod psnr;
pub mod scratch;
pub mod ssim;
pub mod svm;
pub mod vif;

pub use adm::{compute_adm, AdmScore, DEFAULT_ADM_ENHN_GAIN_LIMIT};
pub use cambi::{compute_cambi, CambiConfig, CambiScore};
pub use ciede2000::{compute_ciede2000, delta_e_2000};
pub use context::VmafContext;
pub use corpus::{generate_corpus_pair, FixtureKind};
pub use error::{Result, VmafError};
pub use model::{NormType, VmafModel, MAX_MODEL_BYTES};
pub use motion::{blur_luma_q8, normalized_sad_q8, MotionExtractor, MOTION_FILTER};
pub use output::{format_output, write_output, OutputFormat};
pub use picture::{reflect_index, Picture, PixelFormat, MAX_DIM, MIN_DIM};
pub use pool::{pool_scores, PoolingMethod};
pub use psnr::{compute_psnr, default_max_psnr, plane_psnr, PsNrScore};
pub use scratch::ScratchPool;
pub use ssim::{compute_ms_ssim, compute_ssim, MS_SSIM_WEIGHTS};
pub use svm::SvmModel;
pub use vif::{compute_vif, VifScore, DEFAULT_VIF_ENHN_GAIN_LIMIT};

/// Library version string reported by `vmaf_version()`.
pub const VMAF_VERSION: &str = "3.0.0-vmafrs-0.1.0";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_frames_have_max_psnr_and_unit_vif_adm() {
        let pairs = generate_corpus_pair(FixtureKind::Texture, PixelFormat::Yuv420p, 64, 64, 8, 3, 0);
        let mut ctx = VmafContext::new();
        ctx.use_feature("psnr").unwrap();
        ctx.use_feature("integer_motion").unwrap();
        ctx.use_feature("integer_vif").unwrap();
        ctx.use_feature("integer_adm").unwrap();

        for (i, (r, d)) in pairs.iter().enumerate() {
            ctx.push_frame(r, d, i).unwrap();
        }
        ctx.flush().unwrap();

        let psnr = ctx.feature_score_pooled("psnr_y", PoolingMethod::Mean, 0, 2).unwrap();
        assert!((psnr - 60.0).abs() < 1e-6);

        for s in 0..4 {
            let vif = ctx
                .feature_score_at_index(&format!("VMAF_integer_feature_vif_scale{s}_score"), 0)
                .unwrap();
            assert!((vif - 1.0).abs() < 1e-4, "vif scale{s} = {vif}");
        }

        let adm2 = ctx.feature_score_at_index("VMAF_integer_feature_adm2_score", 0).unwrap();
        assert!((adm2 - 1.0).abs() < 1e-4, "adm2 = {adm2}");

        let m0 = ctx.feature_score_at_index("VMAF_integer_feature_motion_score", 0).unwrap();
        assert_eq!(m0, 0.0);
        let m1 = ctx.feature_score_at_index("VMAF_integer_feature_motion_score", 1).unwrap();
        assert!(m1 > 0.0);
        let m2_last = ctx.feature_score_at_index("VMAF_integer_feature_motion2_score", 2).unwrap();
        let m_last = ctx.feature_score_at_index("VMAF_integer_feature_motion_score", 2).unwrap();
        assert!((m2_last - m_last).abs() < 1e-12);
    }

    #[test]
    fn distorted_frames_drop_psnr_vif_adm() {
        let pairs = generate_corpus_pair(FixtureKind::Texture, PixelFormat::Yuv420p, 64, 64, 8, 2, 10);
        let (r, d) = &pairs[0];
        let psnr = compute_psnr(r, d).unwrap();
        let vif = compute_vif(r, d, DEFAULT_VIF_ENHN_GAIN_LIMIT).unwrap();
        let adm = compute_adm(r, d, DEFAULT_ADM_ENHN_GAIN_LIMIT).unwrap();

        assert!(psnr.psnr_y < 40.0, "psnr_y={}", psnr.psnr_y);
        assert!(vif.scale[0] < 0.99, "vif0={}", vif.scale[0]);
        assert!(adm.adm2 < 0.99, "adm2={}", adm.adm2);
    }

    #[test]
    fn ten_bit_corpus_works_and_matches_8bit_directionally() {
        let p8 = generate_corpus_pair(FixtureKind::Gradient, PixelFormat::Yuv420p, 64, 64, 8, 2, 2);
        let p10 = generate_corpus_pair(FixtureKind::Gradient, PixelFormat::Yuv420p, 64, 64, 10, 2, 2);
        let psnr8 = compute_psnr(&p8[0].0, &p8[0].1).unwrap().psnr_y;
        let psnr10 = compute_psnr(&p10[0].0, &p10[0].1).unwrap().psnr_y;
        assert!((psnr8 - psnr10).abs() < 0.5, "psnr8={psnr8} psnr10={psnr10}");
    }

    #[test]
    fn validation_rejects_bad_dimensions_and_stride() {
        assert!(Picture::new(PixelFormat::Yuv420p, 8, 8, 8).is_err());
        assert!(Picture::new(PixelFormat::Yuv420p, 64, 64, 9).is_err());
        assert!(Picture::from_y_u8(PixelFormat::Yuv420p, 32, 32, &[0; 1024], 16).is_err());
    }

    #[test]
    fn pooling_methods_behave_correctly() {
        let s = [10.0, 20.0, 30.0];
        assert_eq!(pool_scores(&s, PoolingMethod::Min).unwrap(), 10.0);
        assert_eq!(pool_scores(&s, PoolingMethod::Max).unwrap(), 30.0);
        assert!((pool_scores(&s, PoolingMethod::Mean).unwrap() - 20.0).abs() < 1e-12);
        let hm = pool_scores(&s, PoolingMethod::HarmonicMean).unwrap();
        assert!(hm > 10.0 && hm < 20.0);
        assert!(pool_scores(&[], PoolingMethod::Mean).is_err());
    }

    #[test]
    fn phase2_cambi_heatmap_ssim_msssim_ciede2000_and_outputs() {
        let grad = generate_corpus_pair(FixtureKind::Gradient, PixelFormat::Yuv420p, 64, 64, 8, 2, 0);
        let tex_dist = generate_corpus_pair(FixtureKind::Texture, PixelFormat::Yuv420p, 64, 64, 8, 2, 12);

        // Identical frame checks
        let ssim_id = compute_ssim(&grad[0].0, &grad[0].1).unwrap();
        let ms_id = compute_ms_ssim(&grad[0].0, &grad[0].1).unwrap();
        let de_id = compute_ciede2000(&grad[0].0, &grad[0].1).unwrap();
        assert!((ssim_id - 1.0).abs() < 1e-6, "ssim_id={ssim_id}");
        assert!((ms_id - 1.0).abs() < 1e-6, "ms_id={ms_id}");
        assert!(de_id.abs() < 1e-6, "de_id={de_id}");

        // Distorted frame checks
        let ssim_d = compute_ssim(&tex_dist[0].0, &tex_dist[0].1).unwrap();
        let ms_d = compute_ms_ssim(&tex_dist[0].0, &tex_dist[0].1).unwrap();
        let de_d = compute_ciede2000(&tex_dist[0].0, &tex_dist[0].1).unwrap();
        assert!(ssim_d < 0.99, "ssim_d={ssim_d}");
        assert!(ms_d < 0.999, "ms_d={ms_d}");
        assert!(de_d > 1.0, "de_d={de_d}");

        // CAMBI heatmap on gradient banding frame
        let cambi = compute_cambi(&grad[0].0, &CambiConfig::default(), true).unwrap();
        assert_eq!(cambi.heatmap.len(), 64 * 64);
        assert!(cambi.score >= 0.0);

        // Context + JSON/CSV/XML formatting
        let mut ctx = VmafContext::new();
        ctx.use_feature("cambi").unwrap();
        ctx.use_feature("float_ssim").unwrap();
        ctx.use_feature("float_ms_ssim").unwrap();
        ctx.use_feature("ciede2000").unwrap();
        for (i, (r, d)) in tex_dist.iter().enumerate() {
            ctx.push_frame(r, d, i).unwrap();
        }
        ctx.flush().unwrap();

        let json = ctx.format_output(OutputFormat::Json).unwrap();
        assert!(json.contains("\"pooled_metrics\""));
        assert!(json.contains("\"float_ssim\""));
        let csv = ctx.format_output(OutputFormat::Csv).unwrap();
        assert!(csv.starts_with("n,"));
        let xml = ctx.format_output(OutputFormat::Xml).unwrap();
        assert!(xml.contains("<VMAF version="));
    }

    #[test]
    fn parallel_pipeline_matches_single_thread_and_scratch_pool_reuses() {
        let frames = generate_corpus_pair(FixtureKind::Motion, PixelFormat::Yuv420p, 64, 64, 8, 6, 4);

        let mut c1 = VmafContext::new();
        let mut c4 = VmafContext::new();
        for c in [&mut c1, &mut c4] {
            c.use_feature("psnr").unwrap();
            c.use_feature("vmaf_integer_feature").unwrap();
            c.use_feature("float_ssim").unwrap();
            c.use_feature("cambi").unwrap();
        }

        c1.push_batch_parallel(&frames, 1).unwrap();
        c4.push_batch_parallel(&frames, 4).unwrap();

        for feat in [
            "psnr_y",
            "VMAF_integer_feature_motion2_score",
            "VMAF_integer_feature_vif_scale0_score",
            "VMAF_integer_feature_adm2_score",
            "float_ssim",
            "cambi",
        ] {
            for idx in 0..frames.len() {
                let a = c1.feature_score_at_index(feat, idx).unwrap();
                let b = c4.feature_score_at_index(feat, idx).unwrap();
                assert_eq!(a.to_bits(), b.to_bits(), "mismatch on {feat}@{idx}: {a} vs {b}");
            }
        }

        let mut pool = ScratchPool::new();
        let b1 = pool.take_f64(128);
        pool.put_f64(b1);
        assert_eq!(pool.cached_f64_count(), 1);
        let b2 = pool.take_f64(64);
        assert_eq!(b2.len(), 64);
        assert_eq!(pool.cached_f64_count(), 0);
    }
}
