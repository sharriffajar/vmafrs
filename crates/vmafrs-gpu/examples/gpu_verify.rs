use std::time::Instant;
use vmafrs_core::{compute_cambi, compute_psnr, generate_corpus_pair, CambiConfig, FixtureKind, PixelFormat};
use vmafrs_gpu::GpuContext;

fn main() {
    let gpu = GpuContext::new().expect("failed to initialize wgpu device");
    println!("adapter: {}", gpu.adapter_name());

    for &(label, w, h, bpc, dist) in &[
        ("1080p 8-bit", 1920, 1080, 8, 4),
        ("4K 8-bit", 3840, 2160, 8, 6),
        ("4K 10-bit", 3840, 2160, 10, 4),
    ] {
        let pairs = generate_corpus_pair(FixtureKind::Texture, PixelFormat::Yuv420p, w, h, bpc, 1, dist);
        let (r, d) = &pairs[0];

        let t0 = Instant::now();
        let cpu_psnr = compute_psnr(r, d).unwrap().psnr_y;
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Warmup
        let _ = gpu.compute_psnr_y(r, d).expect("gpu psnr warmup failed");

        let t1 = Instant::now();
        let gpu_psnr = gpu.compute_psnr_y(r, d).expect("gpu psnr failed");
        let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let delta = (cpu_psnr - gpu_psnr).abs();
        println!(
            "[{label}] PSNR CPU={cpu_psnr:.6} ({cpu_ms:.2}ms) | GPU={gpu_psnr:.6} ({gpu_ms:.2}ms) | delta={delta:.8}"
        );
        assert!(delta < 1e-4, "PSNR mismatch on {label}: {delta}");
    }

    // Verify CAMBI heatmap execution on real GPU
    let grad = generate_corpus_pair(FixtureKind::Gradient, PixelFormat::Yuv420p, 1280, 720, 8, 1, 0);
    let t_hm = Instant::now();
    let hm_gpu = gpu.compute_cambi_heatmap(&grad[0].0).expect("gpu cambi heatmap failed");
    let hm_ms = t_hm.elapsed().as_secs_f64() * 1000.0;
    let max_val = hm_gpu.iter().copied().fold(0.0f32, f32::max);
    let _cpu_cambi = compute_cambi(&grad[0].0, &CambiConfig::default(), false).unwrap();
    println!(
        "[720p CAMBI heatmap] len={} max={max_val:.4} time={hm_ms:.2}ms",
        hm_gpu.len()
    );
    assert_eq!(hm_gpu.len(), 1280 * 720);
    println!("REAL_GPU_VERIFY: PASS");
}
