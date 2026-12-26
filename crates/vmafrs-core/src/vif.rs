use crate::error::Result;
use crate::picture::{reflect_index, Picture};

/// Exact 1D Gaussian filter tables from `Netflix/vmaf` `integer_vif.h` (sum ≈ 65536).
pub const VIF_FILTER_TABLE: [&[u16]; 4] = [
    &[
        489, 935, 1640, 2640, 3896, 5274, 6547, 7455, 7784, 7455, 6547, 5274, 3896, 2640, 1640,
        935, 489,
    ],
    &[1244, 3663, 7925, 12590, 14692, 12590, 7925, 3663, 1244],
    &[3571, 16004, 26386, 16004, 3571],
    &[10904, 43728, 10904],
];

/// Default noise variance used by `libvmaf` VIF (`sigma_nsq = 2.0` on 0..255 scale).
pub const VIF_SIGMA_NSQ: f64 = 2.0;

/// Default enhancement gain limit (`100.0` for standard VMAF, `1.0` for NEG).
pub const DEFAULT_VIF_ENHN_GAIN_LIMIT: f64 = 100.0;

/// Result of 4-scale VIF feature extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VifScore {
    pub scale: [f64; 4],
    pub num: [f64; 4],
    pub den: [f64; 4],
}

/// Separable 1D Gaussian convolution with mirror reflection padding.
fn gaussian_blur_f64(src: &[f64], width: usize, height: usize, kernel: &[f64]) -> Vec<f64> {
    let radius = (kernel.len() / 2) as isize;
    let mut tmp = vec![0.0f64; width * height];
    let mut dst = vec![0.0f64; width * height];

    // Horizontal pass
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0f64;
            for (k, &w) in kernel.iter().enumerate() {
                let xx = reflect_index(x as isize + k as isize - radius, width);
                acc += src[row + xx] * w;
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0f64;
            for (k, &w) in kernel.iter().enumerate() {
                let yy = reflect_index(y as isize + k as isize - radius, height);
                acc += tmp[yy * width + x] * w;
            }
            dst[row + x] = acc;
        }
    }
    dst
}

/// Decimate a plane by 2x2 after blurring (matching `libvmaf` pyramid downsampling).
fn downsample_2x(src: &[f64], width: usize, height: usize) -> (Vec<f64>, usize, usize) {
    let nw = width / 2;
    let nh = height / 2;
    let mut dst = vec![0.0f64; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            dst[y * nw + x] = src[(y * 2) * width + (x * 2)];
        }
    }
    (dst, nw, nh)
}

fn normalized_kernel(table: &[u16]) -> Vec<f64> {
    let sum: f64 = table.iter().map(|&v| v as f64).sum();
    table.iter().map(|&v| (v as f64) / sum).collect()
}

/// Compute 4-scale VIF scores using `libvmaf` v3.0.0 filter tables and NEG gain limit.
pub fn compute_vif(
    ref_pic: &Picture,
    dist_pic: &Picture,
    vif_enhn_gain_limit: f64,
) -> Result<VifScore> {
    ref_pic.check_pair(dist_pic)?;
    let gain_limit = vif_enhn_gain_limit.max(1.0);
    let mut w = ref_pic.width;
    let mut h = ref_pic.height;

    let inv_scale = 1.0 / ((1u32 << (ref_pic.bpc - 8)) as f64);
    let mut ref_cur: Vec<f64> = ref_pic.y.iter().map(|&v| (v as f64) * inv_scale).collect();
    let mut dist_cur: Vec<f64> = dist_pic.y.iter().map(|&v| (v as f64) * inv_scale).collect();

    let mut num = [0.0f64; 4];
    let mut den = [0.0f64; 4];
    let mut scale = [1.0f64; 4];

    for s in 0..4 {
        let kernel = normalized_kernel(VIF_FILTER_TABLE[s]);
        if s > 0 {
            let ref_blur = gaussian_blur_f64(&ref_cur, w, h, &kernel);
            let dist_blur = gaussian_blur_f64(&dist_cur, w, h, &kernel);
            let (nr, nw, nh) = downsample_2x(&ref_blur, w, h);
            let (nd, _, _) = downsample_2x(&dist_blur, w, h);
            if nw < 2 || nh < 2 {
                break;
            }
            ref_cur = nr;
            dist_cur = nd;
            w = nw;
            h = nh;
        }

        let mu1 = gaussian_blur_f64(&ref_cur, w, h, &kernel);
        let mu2 = gaussian_blur_f64(&dist_cur, w, h, &kernel);

        let n = w * h;
        let mut ref_sq = Vec::with_capacity(n);
        let mut dist_sq = Vec::with_capacity(n);
        let mut ref_dist = Vec::with_capacity(n);
        for i in 0..n {
            let r = ref_cur[i];
            let d = dist_cur[i];
            ref_sq.push(r * r);
            dist_sq.push(d * d);
            ref_dist.push(r * d);
        }

        let s1_sq_raw = gaussian_blur_f64(&ref_sq, w, h, &kernel);
        let s2_sq_raw = gaussian_blur_f64(&dist_sq, w, h, &kernel);
        let s12_raw = gaussian_blur_f64(&ref_dist, w, h, &kernel);

        let mut acc_num = 0.0f64;
        let mut acc_den = 0.0f64;
        let eps = 1e-10f64;
        let ln2 = std::f64::consts::LN_2;

        for i in 0..n {
            let sigma1_sq = s1_sq_raw[i] - mu1[i] * mu1[i];
            let sigma2_sq = (s2_sq_raw[i] - mu2[i] * mu2[i]).max(0.0);
            let sigma12 = s12_raw[i] - mu1[i] * mu2[i];

            if sigma1_sq >= VIF_SIGMA_NSQ {
                acc_den += (1.0 + sigma1_sq / VIF_SIGMA_NSQ).ln() / ln2;
                if sigma12 > 0.0 && sigma2_sq > 0.0 {
                    let mut g = sigma12 / (sigma1_sq + eps);
                    let sv_sq = (sigma2_sq - g * sigma12).max(0.0);
                    if g > gain_limit {
                        g = gain_limit;
                    }
                    acc_num += (1.0 + g * g * sigma1_sq / (sv_sq + VIF_SIGMA_NSQ)).ln() / ln2;
                }
            } else {
                // Exact flat-region non-log branch from `integer_vif.c`.
                acc_num += 1.0 - sigma2_sq / (255.0 * 255.0);
                acc_den += 1.0;
            }
        }

        num[s] = acc_num;
        den[s] = acc_den;
        scale[s] = if acc_den == 0.0 { 1.0 } else { acc_num / acc_den };
    }

    Ok(VifScore { scale, num, den })
}
