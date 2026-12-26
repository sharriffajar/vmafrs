#![forbid(unsafe_code)]

//! Experimental WASM bindings for the browser-side `vmafrs` Quality & Banding Studio.

use serde::Serialize;
use vmafrs_core::{
    compute_adm, compute_cambi, compute_ms_ssim, compute_psnr, compute_ssim, compute_vif,
    CambiConfig, Picture, PixelFormat, DEFAULT_ADM_ENHN_GAIN_LIMIT, DEFAULT_VIF_ENHN_GAIN_LIMIT,
};
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
pub struct FrameAnalysis {
    pub psnr_y: f64,
    pub ssim: f64,
    pub ms_ssim: f64,
    pub adm2: f64,
    pub vif_scale: [f64; 4],
    pub cambi: f64,
    pub width: usize,
    pub height: usize,
    /// Normalized `[0..=255]` banding heatmap intensities (length `width * height`).
    pub heatmap_u8: Vec<u8>,
}

/// Analyze two 8-bit luma buffers (`width * height` each) and return JSON metrics + heatmap.
#[wasm_bindgen]
pub fn analyze_luma_pair_json(
    ref_y: &[u8],
    dist_y: &[u8],
    width: usize,
    height: usize,
) -> Result<String, JsValue> {
    let ref_pic = Picture::from_y_u8(PixelFormat::Yuv400p, width, height, ref_y, width)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let dist_pic = Picture::from_y_u8(PixelFormat::Yuv400p, width, height, dist_y, width)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let psnr = compute_psnr(&ref_pic, &dist_pic).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let ssim = compute_ssim(&ref_pic, &dist_pic).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let ms_ssim =
        compute_ms_ssim(&ref_pic, &dist_pic).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let vif = compute_vif(&ref_pic, &dist_pic, DEFAULT_VIF_ENHN_GAIN_LIMIT)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let adm = compute_adm(&ref_pic, &dist_pic, DEFAULT_ADM_ENHN_GAIN_LIMIT)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let cambi = compute_cambi(&dist_pic, &CambiConfig::default(), true)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let heatmap_u8: Vec<u8> = cambi
        .heatmap
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();

    let out = FrameAnalysis {
        psnr_y: psnr.psnr_y,
        ssim,
        ms_ssim,
        adm2: adm.adm2,
        vif_scale: vif.scale,
        cambi: cambi.score,
        width,
        height,
        heatmap_u8,
    };

    serde_json::to_string(&out).map_err(|e| JsValue::from_str(&e.to_string()))
}
