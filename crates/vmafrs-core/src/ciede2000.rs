use crate::error::Result;
use crate::picture::{Picture, PixelFormat};

/// Convert BT.709 normalized `(y, u, v)` (`[0, 1]` Y, `[-0.5, 0.5]` U/V) to sRGB `(r, g, b)` in `[0, 1]`.
#[inline]
fn bt709_yuv_to_rgb(y: f64, u: f64, v: f64) -> (f64, f64, f64) {
    let r = (y + 1.5748 * v).clamp(0.0, 1.0);
    let g = (y - 0.187324 * u - 0.468124 * v).clamp(0.0, 1.0);
    let b = (y + 1.8556 * u).clamp(0.0, 1.0);
    (r, g, b)
}

#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert sRGB `[0, 1]` to CIE L*a*b* (D65 illuminant).
#[inline]
fn rgb_to_lab(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let rl = srgb_to_linear(r);
    let gl = srgb_to_linear(g);
    let bl = srgb_to_linear(b);

    let x = (0.412_456_4 * rl + 0.357_576_1 * gl + 0.180_437_5 * bl) / 0.95047;
    let y = (0.212_672_9 * rl + 0.715_152_2 * gl + 0.072_175_0 * bl) / 1.00000;
    let z = (0.019_333_9 * rl + 0.119_192_0 * gl + 0.950_304_1 * bl) / 1.08883;

    let f = |t: f64| {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);

    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let bb = 200.0 * (fy - fz);
    (l, a, bb)
}

/// Compute CIEDE2000 color difference between two CIE L*a*b* triples.
pub fn delta_e_2000(lab1: (f64, f64, f64), lab2: (f64, f64, f64)) -> f64 {
    let (l1, a1, b1) = lab1;
    let (l2, a2, b2) = lab2;

    let c1 = (a1 * a1 + b1 * b1).sqrt();
    let c2 = (a2 * a2 + b2 * b2).sqrt();
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let twentyfive7 = 25.0f64.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + twentyfive7)).sqrt());

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = (a1p * a1p + b1 * b1).sqrt();
    let c2p = (a2p * a2p + b2 * b2).sqrt();

    let h_deg = |ap: f64, b: f64| {
        if ap == 0.0 && b == 0.0 {
            0.0
        } else {
            let deg = b.atan2(ap).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }
    };
    let h1p = h_deg(a1p, b1);
    let h2p = h_deg(a2p, b2);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;

    let dhp = if c1p * c2p == 0.0 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        h2p - h1p - 360.0
    } else {
        h2p - h1p + 360.0
    };
    let d_hp = 2.0 * (c1p * c2p).sqrt() * (dhp * 0.5).to_radians().sin();

    let lp_bar = 0.5 * (l1 + l2);
    let cp_bar = 0.5 * (c1p + c2p);
    let hp_bar = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        0.5 * (h1p + h2p)
    } else if h1p + h2p < 360.0 {
        0.5 * (h1p + h2p + 360.0)
    } else {
        0.5 * (h1p + h2p - 360.0)
    };

    let t = 1.0
        - 0.17 * (hp_bar - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hp_bar).to_radians().cos()
        + 0.32 * (3.0 * hp_bar + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hp_bar - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-(((hp_bar - 275.0) / 25.0).powi(2))).exp();
    let cp_bar7 = cp_bar.powi(7);
    let rc = 2.0 * (cp_bar7 / (cp_bar7 + twentyfive7)).sqrt();
    let lp_50_sq = (lp_bar - 50.0).powi(2);
    let sl = 1.0 + (0.015 * lp_50_sq) / (20.0 + lp_50_sq).sqrt();
    let sc = 1.0 + 0.045 * cp_bar;
    let sh = 1.0 + 0.015 * cp_bar * t;
    let rt = -rc * (2.0 * d_theta).to_radians().sin();

    let l_term = dlp / sl;
    let c_term = dcp / sc;
    let h_term = d_hp / sh;
    (l_term * l_term + c_term * c_term + h_term * h_term + rt * c_term * h_term).max(0.0).sqrt()
}

fn sample_chroma(pic: &Picture, x: usize, y: usize, is_v: bool) -> f64 {
    if pic.pix_fmt == PixelFormat::Yuv400p || pic.chroma_width == 0 || pic.chroma_height == 0 {
        return 0.0;
    }
    let cx = match pic.pix_fmt {
        PixelFormat::Yuv420p | PixelFormat::Yuv422p => (x / 2).min(pic.chroma_width - 1),
        _ => x.min(pic.chroma_width - 1),
    };
    let cy = match pic.pix_fmt {
        PixelFormat::Yuv420p => (y / 2).min(pic.chroma_height - 1),
        _ => y.min(pic.chroma_height - 1),
    };
    let plane = if is_v { &pic.v } else { &pic.u };
    let peak = pic.peak_value() as f64;
    (plane[cy * pic.chroma_width + cx] as f64) / peak - 0.5
}

/// Compute average CIEDE2000 score across the frame (0.0 = identical).
pub fn compute_ciede2000(ref_pic: &Picture, dist_pic: &Picture) -> Result<f64> {
    ref_pic.check_pair(dist_pic)?;
    let peak = ref_pic.peak_value() as f64;
    let w = ref_pic.width;
    let h = ref_pic.height;
    let mut sum = 0.0f64;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let yr = (ref_pic.y[row + x] as f64) / peak;
            let ur = sample_chroma(ref_pic, x, y, false);
            let vr = sample_chroma(ref_pic, x, y, true);
            let lab_r = rgb_to_lab(
                bt709_yuv_to_rgb(yr, ur, vr).0,
                bt709_yuv_to_rgb(yr, ur, vr).1,
                bt709_yuv_to_rgb(yr, ur, vr).2,
            );

            let yd = (dist_pic.y[row + x] as f64) / peak;
            let ud = sample_chroma(dist_pic, x, y, false);
            let vd = sample_chroma(dist_pic, x, y, true);
            let lab_d = rgb_to_lab(
                bt709_yuv_to_rgb(yd, ud, vd).0,
                bt709_yuv_to_rgb(yd, ud, vd).1,
                bt709_yuv_to_rgb(yd, ud, vd).2,
            );

            sum += delta_e_2000(lab_r, lab_d);
        }
    }

    Ok(sum / ((w * h) as f64))
}
