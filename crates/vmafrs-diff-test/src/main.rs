use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;
use vmafrs_core::{
    compute_cambi, generate_corpus_pair, CambiConfig, FixtureKind, OutputFormat, PixelFormat,
    PoolingMethod, VmafContext, VmafModel,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_paths: Vec<String> = Vec::new();
    let mut out_dir: Option<String> = None;
    let mut n_threads: usize = 1;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_paths.push(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                n_threads = args[i + 1].parse().unwrap_or(1).max(1);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let models: Vec<VmafModel> = model_paths
        .iter()
        .map(|p| VmafModel::from_path(p, p).expect("failed to load model"))
        .collect();

    println!(
        "vmafrs-diff-test: corpus (8-bit & 10-bit), threads={n_threads}, models={}",
        models.len()
    );

    let mut html_rows = String::new();
    let mut report_json: Option<String> = None;
    let mut sample_heatmap: Option<(usize, usize, Vec<f32>)> = None;

    for &bpc in &[8u32, 10u32] {
        for &(kind, dist) in &[
            (FixtureKind::Gradient, 0),
            (FixtureKind::Texture, 0),
            (FixtureKind::Texture, 4),
            (FixtureKind::Motion, 6),
        ] {
            let pairs = generate_corpus_pair(kind, PixelFormat::Yuv420p, 128, 72, bpc, 4, dist);
            let mut ctx = VmafContext::new();
            ctx.use_feature("psnr").unwrap();
            ctx.use_feature("vmaf_integer_feature").unwrap();
            ctx.use_feature("float_ssim").unwrap();
            ctx.use_feature("cambi").unwrap();

            let t0 = Instant::now();
            ctx.push_batch_parallel(&pairs, n_threads).unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let psnr = ctx.feature_score_pooled("psnr_y", PoolingMethod::Mean, 0, 3).unwrap();
            let adm2 = ctx.feature_score_pooled("VMAF_integer_feature_adm2_score", PoolingMethod::Mean, 0, 3).unwrap();
            let vif0 = ctx.feature_score_pooled("VMAF_integer_feature_vif_scale0_score", PoolingMethod::Mean, 0, 3).unwrap();
            let m2 = ctx.feature_score_pooled("VMAF_integer_feature_motion2_score", PoolingMethod::Mean, 0, 3).unwrap();
            let ssim = ctx.feature_score_pooled("float_ssim", PoolingMethod::Mean, 0, 3).unwrap();
            let cambi = ctx.feature_score_pooled("cambi", PoolingMethod::Mean, 0, 3).unwrap();

            print!(
                "  {bpc:>2}-bit {kind:?} (dist={dist}): PSNR={psnr:.3} SSIM={ssim:.4} ADM2={adm2:.4} VIF0={vif0:.4} M2={m2:.4} CAMBI={cambi:.3} [{elapsed_ms:.1}ms]"
            );
            let mut model_cells = String::new();
            for model in &models {
                let score = if model.is_neg {
                    let mut neg_ctx = VmafContext::new();
                    neg_ctx.use_features_from_model(model).unwrap();
                    neg_ctx.push_batch_parallel(&pairs, n_threads).unwrap();
                    neg_ctx.score_pooled(model, PoolingMethod::Mean, 0, 3).unwrap()
                } else {
                    ctx.score_pooled(model, PoolingMethod::Mean, 0, 3).unwrap()
                };
                let short = model.version.rsplit('/').next().unwrap_or(&model.version);
                print!(" {short}={score:.2}");
                model_cells.push_str(&format!("<td>{score:.2}</td>"));
            }
            println!();

            html_rows.push_str(&format!(
                "<tr><td>{bpc}-bit {kind:?} (dist={dist})</td><td>{psnr:.3}</td><td>{ssim:.4}</td><td>{adm2:.4}</td><td>{vif0:.4}</td><td>{m2:.4}</td><td>{cambi:.3}</td><td>{elapsed_ms:.1} ms</td>{model_cells}</tr>\n"
            ));

            if bpc == 8 && kind == FixtureKind::Gradient && out_dir.is_some() {
                let hm = compute_cambi(&pairs[0].0, &CambiConfig::default(), true).unwrap();
                sample_heatmap = Some((hm.width, hm.height, hm.heatmap));
                report_json = Some(ctx.format_output(OutputFormat::Json).unwrap());
            }
        }
    }

    if let Some(dir) = out_dir {
        let dir_path = Path::new(&dir);
        fs::create_dir_all(dir_path).expect("failed to create output dir");

        if let Some(json) = report_json {
            fs::write(dir_path.join("report.json"), json).expect("failed to write report.json");
        }

        let model_headers: String = models
            .iter()
            .map(|m| {
                let short = m.version.rsplit('/').next().unwrap_or(&m.version);
                format!("<th>{short}</th>")
            })
            .collect();

        let (hm_w, hm_h, hm_data) = sample_heatmap.unwrap_or((0, 0, Vec::new()));
        let hm_js = hm_data
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(",");

        let html = format!(
            "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>vmafrs Diff &amp; Quality Report</title>\
<style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;}}table{{border-collapse:collapse;width:100%;margin:16px 0;background:#1e293b;}}th,td{{padding:8px 12px;border:1px solid #334155;text-align:right;}}th:first-child,td:first-child{{text-align:left;}}canvas{{border:1px solid #475569;image-rendering:pixelated;}}</style></head>\
<body><h1>vmafrs Report</h1><p>Threads: {n_threads} | Generated by vmafrs-diff-test</p>\
<table><thead><tr><th>Case</th><th>PSNR</th><th>SSIM</th><th>ADM2</th><th>VIF0</th><th>Motion2</th><th>CAMBI</th><th>Time</th>{model_headers}</tr></thead><tbody>{html_rows}</tbody></table>\
<h2>CAMBI Banding Heatmap (8-bit Gradient)</h2><canvas id=\"hm\" width=\"{hm_w}\" height=\"{hm_h}\" style=\"width:512px;height:288px\"></canvas>\
<script>const w={hm_w},h={hm_h},d=[{hm_js}];if(w>0&&h>0){{const c=document.getElementById('hm'),ctx=c.getContext('2d'),img=ctx.createImageData(w,h);for(let i=0;i<d.length;i++){{const v=Math.min(1,Math.max(0,d[i]));img.data[i*4]=Math.round(v*255);img.data[i*4+1]=Math.round(Math.sin(v*Math.PI)*180);img.data[i*4+2]=Math.round((1-v)*120);img.data[i*4+3]=255;}}ctx.putImageData(img,0,0);}}</script></body></html>"
        );
        fs::write(dir_path.join("report.html"), html).expect("failed to write report.html");
        println!("Wrote {}/report.json and {}/report.html", dir, dir);
    }
}
