use crate::error::Result;
use crate::picture::Picture;

/// Exact db2 wavelet filter coefficients from `Netflix/vmaf` `integer_adm.h` (scaled by 2^15).
pub const DWT2_DB2_LO: [f64; 4] = [
    15826.0 / 32768.0,
    27411.0 / 32768.0,
    7345.0 / 32768.0,
    -4240.0 / 32768.0,
];
pub const DWT2_DB2_HI: [f64; 4] = [
    -4240.0 / 32768.0,
    -7345.0 / 32768.0,
    27411.0 / 32768.0,
    -15826.0 / 32768.0,
];

/// Watson (1997) CSF parameters for luma (`Y`) from `integer_adm.h`.
const CSF_A: f64 = 0.495;
const CSF_K: f64 = 0.466;
const CSF_F0: f64 = 0.401;
const CSF_G: [f64; 4] = [1.501, 1.0, 0.534, 1.0];

/// Basis function amplitudes `A[scale][theta]` from `integer_adm.h`.
const BASIS_AMPLITUDES: [[f64; 4]; 6] = [
    [0.62171, 0.67234, 0.72709, 0.67234],
    [0.34537, 0.41317, 0.49428, 0.41317],
    [0.18004, 0.22727, 0.28688, 0.22727],
    [0.091401, 0.11792, 0.15214, 0.11792],
    [0.045943, 0.059758, 0.077727, 0.059758],
    [0.023013, 0.030018, 0.039156, 0.030018],
];

pub const DEFAULT_ADM_ENHN_GAIN_LIMIT: f64 = 100.0;
pub const DEFAULT_ADM_NORM_VIEW_DIST: f64 = 3.0;
pub const DEFAULT_ADM_REF_DISPLAY_HEIGHT: f64 = 1080.0;
const ADM_BORDER_FACTOR: f64 = 0.1;

/// Result of 4-scale ADM (DLM) feature extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmScore {
    pub adm2: f64,
    pub scale: [f64; 4],
    pub num: [f64; 4],
    pub den: [f64; 4],
}

struct DwtBands {
    a: Vec<f64>,
    v: Vec<f64>,
    h: Vec<f64>,
    d: Vec<f64>,
    w: usize,
    h_len: usize,
}

/// Exact asymmetric mirror padding matching `ind_x`/`ind_y` in `integer_adm.c`:
/// left edge reflects around index 0 (`-1 -> 1`), right edge uses `2 * len - idx - 1`.
#[inline]
fn adm_reflect(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    if idx < 0 {
        (-idx).min(n - 1) as usize
    } else if idx >= n {
        (2 * n - idx - 1).clamp(0, n - 1) as usize
    } else {
        idx as usize
    }
}

fn dwt2_db2(src: &[f64], width: usize, height: usize) -> DwtBands {
    let hw = width.div_ceil(2);
    let hh = height.div_ceil(2);

    // Horizontal pass with downsampling by 2
    let mut lo_h = vec![0.0f64; hw * height];
    let mut hi_h = vec![0.0f64; hw * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..hw {
            let base = (x * 2) as isize - 1;
            let mut s_lo = 0.0;
            let mut s_hi = 0.0;
            for k in 0..4 {
                let xx = adm_reflect(base + k as isize, width);
                let val = src[row + xx];
                s_lo += val * DWT2_DB2_LO[k];
                s_hi += val * DWT2_DB2_HI[k];
            }
            lo_h[y * hw + x] = s_lo;
            hi_h[y * hw + x] = s_hi;
        }
    }

    // Vertical pass with downsampling by 2
    let mut a = vec![0.0f64; hw * hh];
    let mut v = vec![0.0f64; hw * hh];
    let mut h = vec![0.0f64; hw * hh];
    let mut d = vec![0.0f64; hw * hh];
    for y in 0..hh {
        let base = (y * 2) as isize - 1;
        for x in 0..hw {
            let mut sa = 0.0;
            let mut sv = 0.0;
            let mut sh = 0.0;
            let mut sd = 0.0;
            for k in 0..4 {
                let yy = adm_reflect(base + k as isize, height);
                let l = lo_h[yy * hw + x];
                let hi = hi_h[yy * hw + x];
                sa += l * DWT2_DB2_LO[k];
                sv += l * DWT2_DB2_HI[k];
                sh += hi * DWT2_DB2_LO[k];
                sd += hi * DWT2_DB2_HI[k];
            }
            let idx = y * hw + x;
            a[idx] = sa;
            v[idx] = sv;
            h[idx] = sh;
            d[idx] = sd;
        }
    }

    DwtBands {
        a,
        v,
        h,
        d,
        w: hw,
        h_len: hh,
    }
}

/// Exact `dwt_quant_step` reciprocal from `Netflix/vmaf` `integer_adm.c`.
fn csf_rfactor(scale_idx: usize, theta: usize) -> f64 {
    let r = DEFAULT_ADM_NORM_VIEW_DIST * DEFAULT_ADM_REF_DISPLAY_HEIGHT * std::f64::consts::PI
        / 180.0;
    let temp = (2.0_f64.powi(scale_idx as i32 + 1) * CSF_F0 * CSF_G[theta] / r).log10();
    let q = 2.0 * CSF_A * 10.0_f64.powf(CSF_K * temp * temp) / BASIS_AMPLITUDES[scale_idx][theta];
    1.0 / q.max(1e-12)
}

/// Decouple distorted wavelet coefficient pair matching `adm_decouple` in `integer_adm.c`.
#[inline]
fn decouple_coeff(o: f64, t: f64, angle_flag: bool, enhn_gain_limit: f64) -> (f64, f64) {
    let k = if o == 0.0 {
        1.0
    } else {
        (t / o).clamp(0.0, 1.0)
    };
    let mut rst = k * o;
    if angle_flag {
        if rst > 0.0 {
            rst = (rst * enhn_gain_limit).min(t);
        } else if rst < 0.0 {
            rst = (rst * enhn_gain_limit).max(t);
        }
    }
    (rst, t - rst)
}

/// Compute 4-scale ADM (`adm2` and `scale0..3`) matching `Netflix/vmaf` v3.0.0 `adm_decouple`,
/// `adm_csf`, and `adm_cm` contrast masking.
pub fn compute_adm(
    ref_pic: &Picture,
    dist_pic: &Picture,
    adm_enhn_gain_limit: f64,
) -> Result<AdmScore> {
    ref_pic.check_pair(dist_pic)?;
    let gain_limit = adm_enhn_gain_limit.max(1.0);
    let inv_scale = 1.0 / ((1u32 << (ref_pic.bpc - 8)) as f64);
    let cos_1deg_sq = (1.0_f64.to_radians().cos()).powi(2);

    let mut w = ref_pic.width;
    let mut h = ref_pic.height;
    let mut ref_a: Vec<f64> = ref_pic.y.iter().map(|&v| (v as f64) * inv_scale).collect();
    let mut dist_a: Vec<f64> = dist_pic.y.iter().map(|&v| (v as f64) * inv_scale).collect();

    let mut num_scales = [0.0f64; 4];
    let mut den_scales = [0.0f64; 4];
    let mut scores = [1.0f64; 4];

    for s in 0..4 {
        if w < 4 || h < 4 {
            break;
        }
        let rb = dwt2_db2(&ref_a, w, h);
        let db = dwt2_db2(&dist_a, w, h);
        let bw = rb.w;
        let bh = rb.h_len;
        if bw < 3 || bh < 3 {
            break;
        }

        let n = bw * bh;
        let rfactor = [
            csf_rfactor(s, 1), // H
            csf_rfactor(s, 1), // V
            csf_rfactor(s, 2), // D
        ];

        let mut dec_r = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
        let mut csf_a = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];

        // Step 1: Decouple + CSF weighting on artifact bands.
        for idx in 0..n {
            let oh = rb.h[idx];
            let ov = rb.v[idx];
            let od = rb.d[idx];
            let th = db.h[idx];
            let tv = db.v[idx];
            let td = db.d[idx];

            let ot_dp = oh * th + ov * tv;
            let o_mag_sq = oh * oh + ov * ov;
            let t_mag_sq = th * th + tv * tv;
            let angle_flag = ot_dp >= 0.0 && ot_dp * ot_dp >= cos_1deg_sq * o_mag_sq * t_mag_sq;

            let (rh, ah) = decouple_coeff(oh, th, angle_flag, gain_limit);
            let (rv, av) = decouple_coeff(ov, tv, angle_flag, gain_limit);
            let (rd, ad) = decouple_coeff(od, td, angle_flag, gain_limit);

            dec_r[0][idx] = rh;
            dec_r[1][idx] = rv;
            dec_r[2][idx] = rd;

            csf_a[0][idx] = ah.abs() * rfactor[0];
            csf_a[1][idx] = av.abs() * rfactor[1];
            csf_a[2][idx] = ad.abs() * rfactor[2];
        }

        // Step 2: Contrast masking (`adm_cm`) within ROI borders matching `integer_adm.c`.
        let left = (bw as f64 * ADM_BORDER_FACTOR - 0.5).floor().max(0.0) as usize;
        let top = (bh as f64 * ADM_BORDER_FACTOR - 0.5).floor().max(0.0) as usize;
        let right = bw.saturating_sub(left);
        let bottom = bh.saturating_sub(top);

        let mut acc_num_3 = [0.0f64; 3];
        let mut acc_den_3 = [0.0f64; 3];

        for y in top..bottom {
            for x in left..right {
                let idx = y * bw + x;

                // 3x3 weighted artifact threshold matching `ADM_CM_THRESH_S` (`1/15` center, `1/30` neighbors).
                let mut thr = 0.0f64;
                for plane in &csf_a {
                    let mut sum = plane[idx] * (1.0 / 15.0);
                    for dy in -1isize..=1 {
                        let yy = (y as isize + dy).clamp(0, bh as isize - 1) as usize;
                        let row = yy * bw;
                        for dx in -1isize..=1 {
                            if dy == 0 && dx == 0 {
                                continue;
                            }
                            let xx = (x as isize + dx).clamp(0, bw as isize - 1) as usize;
                            sum += plane[row + xx] * (1.0 / 30.0);
                        }
                    }
                    thr += sum;
                }

                for theta in 0..3 {
                    let r_w = (dec_r[theta][idx].abs() * rfactor[theta] - thr).max(0.0);
                    acc_num_3[theta] += r_w * r_w * r_w;
                }

                let dh = rb.h[idx].abs() * rfactor[0];
                let dv = rb.v[idx].abs() * rfactor[1];
                let dd = rb.d[idx].abs() * rfactor[2];
                acc_den_3[0] += dh * dh * dh;
                acc_den_3[1] += dv * dv * dv;
                acc_den_3[2] += dd * dd * dd;
            }
        }

        let roi_area = ((bottom - top) * (right - left)) as f64;
        let powf_add = (roi_area / 32.0).cbrt();
        let n_scale = acc_num_3[0].cbrt() + acc_num_3[1].cbrt() + acc_num_3[2].cbrt() + 3.0 * powf_add;
        let d_scale = acc_den_3[0].cbrt() + acc_den_3[1].cbrt() + acc_den_3[2].cbrt() + 3.0 * powf_add;
        num_scales[s] = n_scale;
        den_scales[s] = d_scale;
        scores[s] = if d_scale <= 1e-12 {
            1.0
        } else {
            n_scale / d_scale
        };

        ref_a = rb.a;
        dist_a = db.a;
        w = bw;
        h = bh;
    }

    let num_sum: f64 = num_scales.iter().sum();
    let den_sum: f64 = den_scales.iter().sum();
    let adm2 = if den_sum <= 1e-12 {
        1.0
    } else {
        num_sum / den_sum
    };

    Ok(AdmScore {
        adm2,
        scale: scores,
        num: num_scales,
        den: den_scales,
    })
}
