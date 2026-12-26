use crate::error::{Result, VmafError};
use crate::pool::{pool_scores, PoolingMethod};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Output format matching `enum VmafOutputFormat` in `libvmaf/libvmaf.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum OutputFormat {
    None = 0,
    Xml = 1,
    Json = 2,
    Csv = 3,
    Sub = 4,
}

impl OutputFormat {
    pub fn from_c_int(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Xml),
            2 => Some(Self::Json),
            3 => Some(Self::Csv),
            4 => Some(Self::Sub),
            _ => None,
        }
    }
}

/// Format collected per-frame feature scores into JSON, XML, or CSV.
pub fn format_output(
    scores: &BTreeMap<String, BTreeMap<usize, f64>>,
    frame_count: usize,
    fmt: OutputFormat,
) -> Result<String> {
    match fmt {
        OutputFormat::Json => {
            let mut frames = Vec::with_capacity(frame_count);
            for idx in 0..frame_count {
                let mut metrics = Map::new();
                for (name, map) in scores {
                    if let Some(&val) = map.get(&idx) {
                        if let Some(num) = serde_json::Number::from_f64(val) {
                            metrics.insert(name.clone(), Value::Number(num));
                        }
                    }
                }
                let mut frame = Map::new();
                frame.insert("frameNum".into(), Value::Number(idx.into()));
                frame.insert("metrics".into(), Value::Object(metrics));
                frames.push(Value::Object(frame));
            }

            let mut pooled = Map::new();
            for (name, map) in scores {
                let vals: Vec<f64> = map.values().copied().collect();
                if vals.is_empty() {
                    continue;
                }
                let mut stats = Map::new();
                for (label, method) in [
                    ("min", PoolingMethod::Min),
                    ("max", PoolingMethod::Max),
                    ("mean", PoolingMethod::Mean),
                    ("harmonic_mean", PoolingMethod::HarmonicMean),
                ] {
                    if let Ok(v) = pool_scores(&vals, method) {
                        if let Some(num) = serde_json::Number::from_f64(v) {
                            stats.insert(label.into(), Value::Number(num));
                        }
                    }
                }
                pooled.insert(name.clone(), Value::Object(stats));
            }

            let mut root = Map::new();
            root.insert("version".into(), Value::String(crate::VMAF_VERSION.into()));
            root.insert("frames".into(), Value::Array(frames));
            root.insert("pooled_metrics".into(), Value::Object(pooled));
            serde_json::to_string_pretty(&Value::Object(root))
                .map_err(|e| VmafError::Io(e.to_string()))
        }
        OutputFormat::Csv => {
            let names: Vec<&String> = scores.keys().collect();
            let mut out = String::new();
            out.push_str("n");
            for name in &names {
                out.push(',');
                out.push_str(name);
            }
            out.push('\n');
            for idx in 0..frame_count {
                out.push_str(&idx.to_string());
                for name in &names {
                    out.push(',');
                    if let Some(&val) = scores[*name].get(&idx) {
                        out.push_str(&format!("{val:.6}"));
                    }
                }
                out.push('\n');
            }
            Ok(out)
        }
        OutputFormat::Xml => {
            let mut out = String::new();
            out.push_str("<?xml version=\"1.0\" ?>\n");
            out.push_str(&format!("<VMAF version=\"{}\">\n  <frames>\n", crate::VMAF_VERSION));
            for idx in 0..frame_count {
                out.push_str(&format!("    <frame frameNum=\"{idx}\""));
                for (name, map) in scores {
                    if let Some(&val) = map.get(&idx) {
                        out.push_str(&format!(" {name}=\"{val:.6}\""));
                    }
                }
                out.push_str(" />\n");
            }
            out.push_str("  </frames>\n  <pooled_metrics>\n");
            for (name, map) in scores {
                let vals: Vec<f64> = map.values().copied().collect();
                if vals.is_empty() {
                    continue;
                }
                let mean = pool_scores(&vals, PoolingMethod::Mean).unwrap_or(0.0);
                let min = pool_scores(&vals, PoolingMethod::Min).unwrap_or(0.0);
                let max = pool_scores(&vals, PoolingMethod::Max).unwrap_or(0.0);
                let hm = pool_scores(&vals, PoolingMethod::HarmonicMean).unwrap_or(0.0);
                out.push_str(&format!(
                    "    <metric name=\"{name}\" min=\"{min:.6}\" max=\"{max:.6}\" mean=\"{mean:.6}\" harmonic_mean=\"{hm:.6}\" />\n"
                ));
            }
            out.push_str("  </pooled_metrics>\n</VMAF>\n");
            Ok(out)
        }
        OutputFormat::Sub | OutputFormat::None => {
            Err(VmafError::Unsupported(format!("output format {fmt:?}")))
        }
    }
}

/// Write formatted scores to `path`.
pub fn write_output(
    path: impl AsRef<Path>,
    scores: &BTreeMap<String, BTreeMap<usize, f64>>,
    frame_count: usize,
    fmt: OutputFormat,
) -> Result<()> {
    let text = format_output(scores, frame_count, fmt)?;
    fs::write(path, text).map_err(|e| VmafError::Io(e.to_string()))
}
