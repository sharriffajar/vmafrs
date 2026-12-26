use crate::error::{Result, VmafError};

/// Single sparse support vector in a LibSVM RBF model.
#[derive(Debug, Clone)]
pub struct SupportVector {
    pub coef: f64,
    /// `(1-based index, value)` pairs.
    pub nodes: Vec<(usize, f64)>,
}

/// Pure-Rust LibSVM `nu_svr` / `epsilon_svr` RBF kernel evaluator.
#[derive(Debug, Clone)]
pub struct SvmModel {
    pub svm_type: String,
    pub kernel_type: String,
    pub gamma: f64,
    pub rho: f64,
    pub support_vectors: Vec<SupportVector>,
}

impl SvmModel {
    /// Parse a LibSVM model text block (as embedded in VMAF JSON `model_dict.model`).
    pub fn parse_libsvm(text: &str) -> Result<Self> {
        let mut svm_type = String::new();
        let mut kernel_type = String::new();
        let mut gamma: Option<f64> = None;
        let mut rho: Option<f64> = None;
        let mut in_sv = false;
        let mut support_vectors = Vec::new();
        const MAX_SV: usize = 200_000;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if !in_sv {
                if line == "SV" {
                    in_sv = true;
                    continue;
                }
                let mut parts = line.split_whitespace();
                if let (Some(key), Some(val)) = (parts.next(), parts.next()) {
                    match key {
                        "svm_type" => svm_type = val.to_string(),
                        "kernel_type" => kernel_type = val.to_string(),
                        "gamma" => {
                            gamma = Some(val.parse::<f64>().map_err(|_| {
                                VmafError::ModelParse(format!("invalid gamma: {val}"))
                            })?);
                        }
                        "rho" => {
                            rho = Some(val.parse::<f64>().map_err(|_| {
                                VmafError::ModelParse(format!("invalid rho: {val}"))
                            })?);
                        }
                        _ => {}
                    }
                }
            } else {
                if support_vectors.len() >= MAX_SV {
                    return Err(VmafError::ModelParse(
                        "too many support vectors in model".into(),
                    ));
                }
                let mut parts = line.split_whitespace();
                let coef_str = parts
                    .next()
                    .ok_or_else(|| VmafError::ModelParse("empty SV line".into()))?;
                let coef = coef_str.parse::<f64>().map_err(|_| {
                    VmafError::ModelParse(format!("invalid SV coefficient: {coef_str}"))
                })?;
                let mut nodes = Vec::new();
                for tok in parts {
                    let (idx_s, val_s) = tok.split_once(':').ok_or_else(|| {
                        VmafError::ModelParse(format!("invalid SV node: {tok}"))
                    })?;
                    let idx = idx_s.parse::<usize>().map_err(|_| {
                        VmafError::ModelParse(format!("invalid SV index: {idx_s}"))
                    })?;
                    if idx == 0 {
                        return Err(VmafError::ModelParse("SV index must be >= 1".into()));
                    }
                    let val = val_s.parse::<f64>().map_err(|_| {
                        VmafError::ModelParse(format!("invalid SV value: {val_s}"))
                    })?;
                    nodes.push((idx, val));
                }
                support_vectors.push(SupportVector { coef, nodes });
            }
        }

        if kernel_type != "rbf" {
            return Err(VmafError::ModelParse(format!(
                "unsupported SVM kernel type: {kernel_type:?} (expected \"rbf\")"
            )));
        }
        let gamma = gamma.ok_or_else(|| VmafError::ModelParse("missing gamma".into()))?;
        let rho = rho.ok_or_else(|| VmafError::ModelParse("missing rho".into()))?;
        if support_vectors.is_empty() {
            return Err(VmafError::ModelParse("model has zero support vectors".into()));
        }

        Ok(Self {
            svm_type,
            kernel_type,
            gamma,
            rho,
            support_vectors,
        })
    }

    /// Evaluate the RBF-kernel SVR prediction for a dense 0-based feature vector.
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut sum = 0.0f64;
        for sv in &self.support_vectors {
            let mut sq_dist = 0.0f64;
            let mut fi = 0usize;
            for &(idx_1, sv_val) in &sv.nodes {
                let target_idx = idx_1 - 1;
                while fi < target_idx && fi < features.len() {
                    let x = features[fi];
                    sq_dist += x * x;
                    fi += 1;
                }
                let x = if target_idx < features.len() {
                    features[target_idx]
                } else {
                    0.0
                };
                let d = x - sv_val;
                sq_dist += d * d;
                fi = target_idx + 1;
            }
            while fi < features.len() {
                let x = features[fi];
                sq_dist += x * x;
                fi += 1;
            }
            let k = (-self.gamma * sq_dist).exp();
            sum += sv.coef * k;
        }
        sum - self.rho
    }
}
