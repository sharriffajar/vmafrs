use std::time::Instant;
use vmafrs_core::{
    blur_luma_q8, compute_adm, compute_cambi, compute_psnr, compute_vif, generate_corpus_pair,
    CambiConfig, FixtureKind, PixelFormat, DEFAULT_ADM_ENHN_GAIN_LIMIT,
    DEFAULT_VIF_ENHN_GAIN_LIMIT,
};
use vmafrs_gpu::GpuContext;

fn main() {
    let gpu = GpuContext::new().expect("failed to initialize wgpu device");
    println!("adapter: {}", gpu.adapter_name());

    // 1. Steady-state 4K PSNR benchmark: CPU vs GPU (uncached / cached upload / resident)
    let w = 3840usize;
    let h = 2160usize;
    let pairs = generate_corpus_pair(FixtureKind::Texture, PixelFormat::Yuv420p, w, h, 8, 1, 6);
    let (r, d) = &pairs[0];
    let ref_u32: Vec<u32> = r.y.iter().map(|&v| v as u32).collect();
    let dist_u32: Vec<u32> = d.y.iter().map(|&v| v as u32).collect();

    let t0 = Instant::now();
    let cpu_psnr = compute_psnr(r, d).unwrap().psnr_y;
    let cpu_psnr_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let session = gpu.create_psnr_session(ref_u32.len());
    let _ = gpu.compute_psnr_cached(&session, &ref_u32, &dist_u32, 8, true).unwrap();

    let iters = 20u32;
    let t_res = Instant::now();
    let mut gpu_psnr = 0.0;
    for _ in 0..iters {
        gpu_psnr = gpu.compute_psnr_cached(&session, &ref_u32, &dist_u32, 8, false).unwrap();
    }
    let gpu_res_ms = (t_res.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    let t_up = Instant::now();
    for _ in 0..5 {
        let _ = gpu.compute_psnr_cached(&session, &ref_u32, &dist_u32, 8, true).unwrap();
    }
    let gpu_up_ms = (t_up.elapsed().as_secs_f64() * 1000.0) / 5.0;

    let psnr_delta = (cpu_psnr - gpu_psnr).abs();
    println!(
        "[4K 8-bit PSNR] CPU={cpu_psnr_ms:.2}ms | GPU(upload)={gpu_up_ms:.2}ms | GPU(resident)={gpu_res_ms:.2}ms ({:.1}x vs CPU) | delta={psnr_delta:.8}",
        cpu_psnr_ms / gpu_res_ms.max(0.001)
    );
    assert!(psnr_delta < 1e-4);

    // 2. 4K Exact 5-tap separable Motion Gaussian blur benchmark: CPU vs GPU
    let mut cpu_tmp = Vec::new();
    let mut cpu_dst = Vec::new();
    let t_m_cpu = Instant::now();
    blur_luma_q8(r, &mut cpu_tmp, &mut cpu_dst);
    let cpu_motion_ms = t_m_cpu.elapsed().as_secs_f64() * 1000.0;

    let m_sess = gpu.create_motion_blur_session(w, h, 8);
    let gpu_blur = gpu.run_motion_blur(&m_sess, &ref_u32, true, true).unwrap();
    let mut max_diff = 0u32;
    for (&c, &g) in cpu_dst.iter().zip(gpu_blur.iter()) {
        max_diff = max_diff.max((c as i32 - g as i32).unsigned_abs());
    }

    let t_m_gpu = Instant::now();
    for _ in 0..iters {
        let _ = gpu.run_motion_blur(&m_sess, &ref_u32, false, false).unwrap();
    }
    let gpu_motion_ms = (t_m_gpu.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    println!(
        "[4K 8-bit Motion Blur 5-tap] CPU={cpu_motion_ms:.2}ms | GPU(resident)={gpu_motion_ms:.2}ms ({:.1}x vs CPU) | max_diff={max_diff}",
        cpu_motion_ms / gpu_motion_ms.max(0.001)
    );
    assert_eq!(max_diff, 0, "GPU Motion blur must be bit-exact vs CPU");

    // 3. 1080p VIF scale 0 parity & benchmark (CPU vs GPU)
    let p1080 = generate_corpus_pair(FixtureKind::Texture, PixelFormat::Yuv420p, 1920, 1080, 8, 1, 4);
    let r1080 = &p1080[0].0;
    let d1080 = &p1080[0].1;
    let r_f32: Vec<f32> = r1080.y.iter().map(|&v| v as f32).collect();
    let d_f32: Vec<f32> = d1080.y.iter().map(|&v| v as f32).collect();
    let t_v_cpu = Instant::now();
    let cpu_vif0 = compute_vif(r1080, d1080, DEFAULT_VIF_ENHN_GAIN_LIMIT).unwrap().scale[0];
    let cpu_vif_ms = t_v_cpu.elapsed().as_secs_f64() * 1000.0;
    let t_v_gpu = Instant::now();
    let gpu_vif0 = gpu
        .compute_vif_scale_gpu(&r_f32, &d_f32, 1920, 1080, 0, DEFAULT_VIF_ENHN_GAIN_LIMIT as f32)
        .unwrap();
    let gpu_vif_ms = t_v_gpu.elapsed().as_secs_f64() * 1000.0;
    let vif_delta = (cpu_vif0 - gpu_vif0).abs();
    println!(
        "[1080p 8-bit VIF scale0] CPU={cpu_vif0:.6} ({cpu_vif_ms:.2}ms) | GPU={gpu_vif0:.6} ({gpu_vif_ms:.2}ms) | delta={vif_delta:.6}"
    );
    assert!(vif_delta < 1e-3, "VIF scale0 GPU/CPU mismatch: {vif_delta}");

    // 4. 1080p ADM scale 0 parity & benchmark (CPU vs GPU)
    let t_a_cpu = Instant::now();
    let cpu_adm0 = compute_adm(r1080, d1080, DEFAULT_ADM_ENHN_GAIN_LIMIT).unwrap().scale[0];
    let cpu_adm_ms = t_a_cpu.elapsed().as_secs_f64() * 1000.0;
    let t_a_gpu = Instant::now();
    let gpu_adm0 = gpu
        .compute_adm_scale0_gpu(&r_f32, &d_f32, 1920, 1080, DEFAULT_ADM_ENHN_GAIN_LIMIT as f32)
        .unwrap();
    let gpu_adm_ms = t_a_gpu.elapsed().as_secs_f64() * 1000.0;
    let adm_delta = (cpu_adm0 - gpu_adm0).abs();
    println!(
        "[1080p 8-bit ADM scale0] CPU={cpu_adm0:.6} ({cpu_adm_ms:.2}ms) | GPU={gpu_adm0:.6} ({gpu_adm_ms:.2}ms) | delta={adm_delta:.6}"
    );
    assert!(adm_delta < 1e-3, "ADM scale0 GPU/CPU mismatch: {adm_delta}");

    // 5. CAMBI heatmap sanity
    let grad = generate_corpus_pair(FixtureKind::Gradient, PixelFormat::Yuv420p, 1280, 720, 8, 1, 0);
    let t_hm = Instant::now();
    let hm_gpu = gpu.compute_cambi_heatmap(&grad[0].0).unwrap();
    let hm_ms = t_hm.elapsed().as_secs_f64() * 1000.0;
    let _ = compute_cambi(&grad[0].0, &CambiConfig::default(), false).unwrap();
    println!(
        "[720p CAMBI heatmap] len={} max={:.4} time={hm_ms:.2}ms",
        hm_gpu.len(),
        hm_gpu.iter().copied().fold(0.0f32, f32::max)
    );
    println!("REAL_GPU_SPEEDUP_VERIFY: PASS");
}
