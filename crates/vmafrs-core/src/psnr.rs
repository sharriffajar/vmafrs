use crate::error::Result;
use crate::picture::Picture;

/// PSNR result for luma (and optional chroma) planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsNrScore {
    pub psnr_y: f64,
    pub psnr_cb: Option<f64>,
    pub psnr_cr: Option<f64>,
}

/// Default `max_psnr` cap used by `libvmaf` for 8-bit (`60.0` dB) and 10-bit (`72.0` dB).
pub fn default_max_psnr(bpc: u32) -> f64 {
    match bpc {
        8 => 60.0,
        10 => 72.0,
        12 => 84.0,
        _ => 96.0,
    }
}

/// Compute `integer_psnr` style PSNR for a single plane slice.
pub fn plane_psnr(ref_plane: &[u16], dist_plane: &[u16], bpc: u32, max_psnr: f64) -> f64 {
    debug_assert_eq!(ref_plane.len(), dist_plane.len());
    if ref_plane.is_empty() {
        return max_psnr;
    }
    let mut sse: u128 = 0;
    for (&r, &d) in ref_plane.iter().zip(dist_plane.iter()) {
        let diff = r as i32 - d as i32;
        sse += (diff * diff) as u128;
    }
    if sse == 0 {
        return max_psnr;
    }
    let peak = ((1u32 << bpc) - 1) as f64;
    let mse = (sse as f64) / (ref_plane.len() as f64);
    let psnr = 10.0 * ((peak * peak) / mse).log10();
    psnr.min(max_psnr)
}

/// Compute PSNR scores for a picture pair.
pub fn compute_psnr(ref_pic: &Picture, dist_pic: &Picture) -> Result<PsNrScore> {
    ref_pic.check_pair(dist_pic)?;
    let cap = default_max_psnr(ref_pic.bpc);
    let psnr_y = plane_psnr(&ref_pic.y, &dist_pic.y, ref_pic.bpc, cap);
    let (psnr_cb, psnr_cr) = if !ref_pic.u.is_empty() && !ref_pic.v.is_empty() {
        (
            Some(plane_psnr(&ref_pic.u, &dist_pic.u, ref_pic.bpc, cap)),
            Some(plane_psnr(&ref_pic.v, &dist_pic.v, ref_pic.bpc, cap)),
        )
    } else {
        (None, None)
    };
    Ok(PsNrScore {
        psnr_y,
        psnr_cb,
        psnr_cr,
    })
}
