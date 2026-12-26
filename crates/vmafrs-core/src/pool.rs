use crate::error::{Result, VmafError};

/// Pooling method matching `enum VmafPoolingMethod` in `libvmaf/libvmaf.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub enum PoolingMethod {
    Unknown = 0,
    Min = 1,
    Mean = 2,
    HarmonicMean = 3,
    Max = 4,
}

impl PoolingMethod {
    pub fn from_c_int(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::Min),
            2 => Some(Self::Mean),
            3 => Some(Self::HarmonicMean),
            4 => Some(Self::Max),
            _ => None,
        }
    }
}

/// Pool a slice of per-frame scores using the given pooling method.
pub fn pool_scores(scores: &[f64], method: PoolingMethod) -> Result<f64> {
    if scores.is_empty() {
        return Err(VmafError::NoData);
    }
    match method {
        PoolingMethod::Unknown => Err(VmafError::InvalidArg("unknown pooling method".into())),
        PoolingMethod::Min => Ok(scores.iter().copied().fold(f64::INFINITY, f64::min)),
        PoolingMethod::Max => Ok(scores.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        PoolingMethod::Mean => Ok(scores.iter().sum::<f64>() / (scores.len() as f64)),
        PoolingMethod::HarmonicMean => {
            // Matches libvmaf harmonic mean: n / sum(1 / (x + 1)) - 1
            let denom: f64 = scores.iter().map(|&x| 1.0 / (x + 1.0)).sum();
            if denom == 0.0 {
                return Err(VmafError::InvalidArg("harmonic mean division by zero".into()));
            }
            Ok((scores.len() as f64) / denom - 1.0)
        }
    }
}
