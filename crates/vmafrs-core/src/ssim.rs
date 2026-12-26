use crate::error::Result;
use crate::picture::{reflect_index, Picture};

/// Wang et al. (2003) 5-scale MS-SSIM weights.
pub const MS_SSIM_WEIGHTS: [f64; 5] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// 11-tap normalized Gaussian window (`sigma = 1.5`) used by `float_ssim` / `float_ms_ssim`.
const SSIM_GAUSS_11: [f64; 11] = [
    0.001_028_380_084_479_11,
    0.007_598_758_135_239_185,
    0.036_000_772_128_430_83,
    0.109_360_689_509_700_82,
    0.213_005_537_711_315_63,
    0.266_011_724_861_668_8,
    0.213_005_537_711_315_63,
    0.109_360_689_509_700_82,
    0.036_000_772_128_430_83,
    0.007_598_758_135_239_185,
    0.001_028_380_084_479_11,
];

fn separable_blur(src: &[f64], width: usize, height: usize, kernel: &[f64]) -> Vec<f64> {
    let radius = (kernel.len() / 2) as isize;
    let mut tmp = vec![0.0f64; width * height];
    let mut dst = vec![0.0f64; width * height];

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

fn ssim_cs_map(
    x_plane: &[f64],
    y_plane: &[f64],
    width: usize,
    height: usize,
    peak: f64,
) -> (f64, f64) {
    let c1 = (0.01 * peak) * (0.01 * peak);
    let c2 = (0.03 * peak) * (0.03 * peak);

    let mu_x = separable_blur(x_plane, width, height, &SSIM_GAUSS_11);
    let mu_y = separable_blur(y_plane, width, height, &SSIM_GAUSS_11);

    let n = width * height;
    let mut xx = Vec::with_capacity(n);
    let mut yy = Vec::with_capacity(n);
    let mut xy = Vec::with_capacity(n);
    for i in 0..n {
        xx.push(x_plane[i] * x_plane[i]);
        yy.push(y_plane[i] * y_plane[i]);
        xy.push(x_plane[i] * y_plane[i]);
    }

    let sigma_xx = separable_blur(&xx, width, height, &SSIM_GAUSS_11);
    let sigma_yy = separable_blur(&yy, width, height, &SSIM_GAUSS_11);
    let sigma_xy = separable_blur(&xy, width, height, &SSIM_GAUSS_11);

    let mut sum_l = 0.0f64;
    let mut sum_cs = 0.0f64;
    let mut sum_ssim = 0.0f64;

    for i in 0..n {
        let mux = mu_x[i];
        let muy = mu_y[i];
        let mux2 = mux * mux;
        let muy2 = muy * muy;
        let muxy = mux * muy;

        let sxx = (sigma_xx[i] - mux2).max(0.0);
        let syy = (sigma_yy[i] - muy2).max(0.0);
        let sxy = sigma_xy[i] - muxy;

        let l = (2.0 * muxy + c1) / (mux2 + muy2 + c1);
        let cs = (2.0 * sxy + c2) / (sxx + syy + c2);
        sum_l += l;
        sum_cs += cs;
        sum_ssim += l * cs;
    }

    let inv_n = 1.0 / (n as f64);
    (sum_ssim * inv_n, (sum_l * inv_n).max(0.0) * (sum_cs * inv_n).max(0.0) / (sum_l * inv_n).max(1e-12))
}

fn downsample_2x(src: &[f64], width: usize, height: usize) -> (Vec<f64>, usize, usize) {
    let nw = width / 2;
    let nh = height / 2;
    let mut dst = vec![0.0f64; nw * nh];
    for y in 0..nh {
        let y0 = y * 2;
        let y1 = (y0 + 1).min(height - 1);
        for x in 0..nw {
            let x0 = x * 2;
            let x1 = (x0 + 1).min(width - 1);
            dst[y * nw + x] =
                0.25 * (src[y0 * width + x0] + src[y0 * width + x1] + src[y1 * width + x0] + src[y1 * width + x1]);
        }
    }
    (dst, nw, nh)
}

/// Compute single-scale SSIM (`float_ssim`) on the luma plane.
pub fn compute_ssim(ref_pic: &Picture, dist_pic: &Picture) -> Result<f64> {
    ref_pic.check_pair(dist_pic)?;
    let peak = ref_pic.peak_value() as f64;
    let r: Vec<f64> = ref_pic.y.iter().map(|&v| v as f64).collect();
    let d: Vec<f64> = dist_pic.y.iter().map(|&v| v as f64).collect();
    let (ssim, _) = ssim_cs_map(&r, &d, ref_pic.width, ref_pic.height, peak);
    Ok(ssim.clamp(0.0, 1.0))
}

/// Compute 5-scale MS-SSIM (`float_ms_ssim`) on the luma plane.
pub fn compute_ms_ssim(ref_pic: &Picture, dist_pic: &Picture) -> Result<f64> {
    ref_pic.check_pair(dist_pic)?;
    let peak = ref_pic.peak_value() as f64;
    let mut w = ref_pic.width;
    let mut h = ref_pic.height;
    let mut r: Vec<f64> = ref_pic.y.iter().map(|&v| v as f64).collect();
    let mut d: Vec<f64> = dist_pic.y.iter().map(|&v| v as f64).collect();

    let mut prod = 1.0f64;
    let mut weight_sum = 0.0f64;

    for (s, &weight) in MS_SSIM_WEIGHTS.iter().enumerate() {
        if w < 11 || h < 11 {
            break;
        }
        let (ssim, cs) = ssim_cs_map(&r, &d, w, h, peak);
        let factor = if s + 1 == MS_SSIM_WEIGHTS.len() {
            ssim.max(0.0)
        } else {
            cs.max(0.0)
        };
        prod *= factor.powf(weight);
        weight_sum += weight;

        if s + 1 < MS_SSIM_WEIGHTS.len() {
            let (nr, nw, nh) = downsample_2x(&r, w, h);
            let (nd, _, _) = downsample_2x(&d, w, h);
            r = nr;
            d = nd;
            w = nw;
            h = nh;
        }
    }

    if weight_sum == 0.0 {
        return compute_ssim(ref_pic, dist_pic);
    }
    Ok(prod.powf(1.0 / weight_sum).clamp(0.0, 1.0))
}
