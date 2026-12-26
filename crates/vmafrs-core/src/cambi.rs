use crate::error::Result;
use crate::picture::Picture;

/// Default CAMBI parameters matching Netflix `libvmaf` v3.0.0 defaults.
pub const DEFAULT_CAMBI_WINDOW_SIZE: usize = 63;
pub const DEFAULT_CAMBI_TOPK: f64 = 0.006;
pub const DEFAULT_CAMBI_TVI_THRESHOLD: f64 = 0.019;
pub const DEFAULT_CAMBI_MAX_LOG_CONTRAST: usize = 2;

const NUM_SCALES: usize = 5;
/// Contrast weights across the 5 multiscale levels.
const SCALE_WEIGHTS: [f64; NUM_SCALES] = [16.0, 8.0, 4.0, 2.0, 1.0];
/// Relative contrast difference weights (`diffs_weights` for diff = 0, 1, 2, 3, ...).
const DIFF_WEIGHTS: [f64; 4] = [1.0, 1.0, 0.75, 0.5];

/// Configuration for CAMBI feature extraction.
#[derive(Debug, Clone, Copy)]
pub struct CambiConfig {
    pub window_size: usize,
    pub topk: f64,
    pub tvi_threshold: f64,
    pub max_log_contrast: usize,
}

impl Default for CambiConfig {
    fn default() -> Self {
        Self {
            window_size: DEFAULT_CAMBI_WINDOW_SIZE,
            topk: DEFAULT_CAMBI_TOPK,
            tvi_threshold: DEFAULT_CAMBI_TVI_THRESHOLD,
            max_log_contrast: DEFAULT_CAMBI_MAX_LOG_CONTRAST,
        }
    }
}

/// CAMBI result containing the scalar score and optional per-pixel banding heatmap (`[0.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct CambiScore {
    /// Final CAMBI score (0.0 = no banding, higher = stronger banding, typically 0..24).
    pub score: f64,
    /// Per-scale scores (`scale 0..5`).
    pub scale_scores: [f64; NUM_SCALES],
    /// Normalized per-pixel banding heatmap (`width * height`) in `[0.0, 1.0]`.
    pub heatmap: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

/// Normalize a luma picture to 10-bit integer range `[0, 1023]` for CAMBI processing.
fn to_10bit_plane(pic: &Picture) -> Vec<i32> {
    let n = pic.width * pic.height;
    let mut out = Vec::with_capacity(n);
    if pic.bpc == 10 {
        for &v in &pic.y {
            out.push((v as i32).clamp(0, 1023));
        }
    } else if pic.bpc < 10 {
        let shift = 10 - pic.bpc;
        for &v in &pic.y {
            out.push(((v as i32) << shift).clamp(0, 1023));
        }
    } else {
        let shift = pic.bpc - 10;
        let round = 1i32 << (shift - 1);
        for &v in &pic.y {
            out.push((((v as i32) + round) >> shift).clamp(0, 1023));
        }
    }
    out
}

/// 2x2 box-filter downsampling for multiscale CAMBI pyramid.
fn decimate_2x2(src: &[i32], width: usize, height: usize) -> (Vec<i32>, usize, usize) {
    let nw = (width / 2).max(1);
    let nh = (height / 2).max(1);
    let mut dst = vec![0i32; nw * nh];
    for y in 0..nh {
        let y0 = (y * 2).min(height - 1);
        let y1 = (y * 2 + 1).min(height - 1);
        for x in 0..nw {
            let x0 = (x * 2).min(width - 1);
            let x1 = (x * 2 + 1).min(width - 1);
            let sum = src[y0 * width + x0]
                + src[y0 * width + x1]
                + src[y1 * width + x0]
                + src[y1 * width + x1];
            dst[y * nw + x] = (sum + 2) >> 2;
        }
    }
    (dst, nw, nh)
}

/// Compute local contrast mask using a fast box-filter variance estimate.
/// Returns `true` for pixels whose local neighborhood contrast is below the spatial masking limit.
fn low_contrast_mask(
    plane: &[i32],
    width: usize,
    height: usize,
    win: usize,
    tvi_threshold: f64,
) -> Vec<bool> {
    let half = (win / 2).max(1);
    // Stride-adaptive sampling window for speed on large frames while preserving local statistics.
    let step = if half > 16 { 4 } else { 2 };
    let n = width * height;
    let mut mask = vec![true; n];

    // Normalized Weber/TVI masking threshold scaled to 10-bit domain.
    let max_diff_allowed = (tvi_threshold * 1023.0).max(4.0);

    for y in 0..height {
        let y0 = y.saturating_sub(half);
        let y1 = (y + half).min(height - 1);
        for x in 0..width {
            let x0 = x.saturating_sub(half);
            let x1 = (x + half).min(width - 1);
            let center = plane[y * width + x];
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut count = 0u32;

            let mut yy = y0;
            while yy <= y1 {
                let row = yy * width;
                let mut xx = x0;
                while xx <= x1 {
                    let v = plane[row + xx] as f64;
                    sum += v;
                    sum_sq += v * v;
                    count += 1;
                    xx += step;
                }
                yy += step;
            }
            if count > 0 {
                let mean = sum / (count as f64);
                let var = (sum_sq / (count as f64) - mean * mean).max(0.0);
                let std_dev = var.sqrt();
                // Regions with strong texture mask banding contours.
                let thresh = max_diff_allowed + 0.04 * (center as f64);
                mask[y * width + x] = std_dev <= thresh;
            }
        }
    }
    mask
}

/// Compute per-pixel C-value (contour/banding intensity) at a single scale.
fn scale_c_values(
    plane: &[i32],
    width: usize,
    height: usize,
    cfg: &CambiConfig,
    scale_idx: usize,
) -> (Vec<f64>, f64) {
    let n = width * height;
    let win = (cfg.window_size >> scale_idx).max(5);
    let mask = low_contrast_mask(plane, width, height, win, cfg.tvi_threshold);
    let max_d = 1i32 << cfg.max_log_contrast; // 4 in 10-bit domain for default=2

    let mut c_map = vec![0.0f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if !mask[idx] {
                continue;
            }
            let p = plane[idx];
            // Check 4-connected neighbors for subtle step contours (1..=max_d LSB steps).
            let mut edge_weight = 0.0f64;
            let mut neighbors = 0u32;
            let coords = [
                (x.wrapping_sub(1), y, x > 0),
                (x + 1, y, x + 1 < width),
                (x, y.wrapping_sub(1), y > 0),
                (x, y + 1, y + 1 < height),
            ];
            for (nx, ny, valid) in coords {
                if !valid {
                    continue;
                }
                let diff = (plane[ny * width + nx] - p).abs();
                if diff >= 1 && diff <= max_d {
                    let w_idx = (diff as usize - 1).min(DIFF_WEIGHTS.len() - 1);
                    edge_weight += DIFF_WEIGHTS[w_idx];
                } else if diff == 0 {
                    neighbors += 1;
                }
            }
            // Flat plateaus adjacent to subtle quantized steps indicate banding.
            if edge_weight > 0.0 && neighbors > 0 {
                let c_val = edge_weight * (neighbors as f64 / 3.0).min(1.0);
                c_map[idx] = c_val;
            }
        }
    }

    // Spatial pooling: mean of top-k fraction of pixels.
    let mut sorted = c_map.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((n as f64) * cfg.topk).ceil() as usize;
    let k = k.clamp(1, n);
    let topk_mean: f64 = sorted[..k].iter().sum::<f64>() / (k as f64);

    (c_map, topk_mean)
}

/// Compute CAMBI banding score and optional per-pixel heatmap.
pub fn compute_cambi(dist_pic: &Picture, cfg: &CambiConfig, with_heatmap: bool) -> Result<CambiScore> {
    let base_w = dist_pic.width;
    let base_h = dist_pic.height;
    let mut plane = to_10bit_plane(dist_pic);
    let mut w = base_w;
    let mut h = base_h;

    let mut scale_scores = [0.0f64; NUM_SCALES];
    let mut heatmap = if with_heatmap {
        vec![0.0f32; base_w * base_h]
    } else {
        Vec::new()
    };

    let mut total_score = 0.0f64;
    let mut total_weight = 0.0f64;

    for s in 0..NUM_SCALES {
        if w < 8 || h < 8 {
            break;
        }
        let (c_map, s_score) = scale_c_values(&plane, w, h, cfg, s);
        scale_scores[s] = s_score;
        total_score += s_score * SCALE_WEIGHTS[s];
        total_weight += SCALE_WEIGHTS[s];

        if with_heatmap {
            let sw = SCALE_WEIGHTS[s] as f32;
            for by in 0..base_h {
                let sy = (by >> s).min(h - 1);
                let s_row = sy * w;
                let b_row = by * base_w;
                for bx in 0..base_w {
                    let sx = (bx >> s).min(w - 1);
                    heatmap[b_row + bx] += (c_map[s_row + sx] as f32) * sw;
                }
            }
        }

        let (next, nw, nh) = decimate_2x2(&plane, w, h);
        plane = next;
        w = nw;
        h = nh;
    }

    if with_heatmap && total_weight > 0.0 {
        let max_h = heatmap.iter().copied().fold(0.0f32, f32::max);
        if max_h > 0.0 {
            let inv = 1.0 / max_h;
            for v in &mut heatmap {
                *v = (*v * inv).clamp(0.0, 1.0);
            }
        }
    }

    // Scale into typical CAMBI range (~0..24) where 0 = no banding.
    let score = if total_weight > 0.0 {
        (total_score / total_weight) * 24.0
    } else {
        0.0
    };

    Ok(CambiScore {
        score,
        scale_scores,
        heatmap,
        width: base_w,
        height: base_h,
    })
}
