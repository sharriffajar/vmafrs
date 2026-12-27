use vmafrs_core::{
    compute_adm, compute_cambi, compute_ciede2000, compute_ms_ssim, compute_psnr, compute_ssim,
    compute_vif, CambiConfig, Picture, PixelFormat, PoolingMethod, VmafContext, VmafModel,
    DEFAULT_ADM_ENHN_GAIN_LIMIT, DEFAULT_VIF_ENHN_GAIN_LIMIT, MAX_MODEL_BYTES,
};

#[test]
fn hostile_model_json_inputs_return_errors_without_panicking() {
    let bad_inputs = [
        "",
        "{",
        "not json",
        "{}",
        r#"{"model_dict":{"model":"","norm_type":"linear_rescale","feature_names":["a"],"slopes":[1.0,1.0],"intercepts":[0.0,0.0]}}"#,
        r#"{"model_dict":{"model":"svm_type nu_svr\nkernel_type linear\ngamma 0.1\nrho 0.0\nSV\n1 1:1\n","norm_type":"linear_rescale","feature_names":["a"],"slopes":[1.0,1.0],"intercepts":[0.0,0.0]}}"#,
        r#"{"model_dict":{"model":"svm_type nu_svr\nkernel_type rbf\ngamma 0.1\nrho 0.0\nSV\n","norm_type":"linear_rescale","feature_names":["a"],"slopes":[1.0,1.0],"intercepts":[0.0,0.0]}}"#,
        r#"{"model_dict":{"model":"svm_type nu_svr\nkernel_type rbf\ngamma 0.1\nrho 0.0\nSV\n1 0:1.0\n","norm_type":"linear_rescale","feature_names":["a"],"slopes":[1.0,1.0],"intercepts":[0.0,0.0]}}"#,
        r#"{"model_dict":{"model":"svm_type nu_svr\nkernel_type rbf\ngamma 0.1\nrho 0.0\nSV\n1 1:1.0\n","norm_type":"linear_rescale","feature_names":["a"],"slopes":[1.0],"intercepts":[0.0,0.0]}}"#,
        r#"{"model_dict":{"model":"svm_type nu_svr\nkernel_type rbf\ngamma 0.1\nrho 0.0\nSV\n1 1:1.0\n","norm_type":"unknown","feature_names":["a"],"slopes":[1.0,1.0],"intercepts":[0.0,0.0]}}"#,
    ];

    for (i, input) in bad_inputs.iter().enumerate() {
        assert!(
            VmafModel::from_json_str(input, "bad").is_err(),
            "case {i} unexpectedly succeeded"
        );
    }

    let oversized = " ".repeat(MAX_MODEL_BYTES + 1);
    assert!(VmafModel::from_json_str(&oversized, "huge").is_err());
}

#[test]
fn odd_and_minimal_dimensions_run_all_metrics_without_panicking() {
    for &(w, h) in &[(16, 16), (17, 19), (31, 33)] {
        for &bpc in &[8u32, 10u32] {
            let mut r = Picture::new(PixelFormat::Yuv420p, w, h, bpc).unwrap();
            let mut d = Picture::new(PixelFormat::Yuv420p, w, h, bpc).unwrap();
            let scale = 1u16 << (bpc - 8);
            for y in 0..h {
                for x in 0..w {
                    let base = (((x * 13 + y * 7) % 256) as u16) * scale;
                    r.y[y * w + x] = base;
                    d.y[y * w + x] = base.saturating_add(3 * scale).min(r.peak_value() as u16);
                }
            }

            let psnr = compute_psnr(&r, &d).unwrap();
            let vif = compute_vif(&r, &d, DEFAULT_VIF_ENHN_GAIN_LIMIT).unwrap();
            let adm = compute_adm(&r, &d, DEFAULT_ADM_ENHN_GAIN_LIMIT).unwrap();
            let cambi = compute_cambi(&d, &CambiConfig::default(), true).unwrap();
            let ssim = compute_ssim(&r, &d).unwrap();
            let ms_ssim = compute_ms_ssim(&r, &d).unwrap();
            let de = compute_ciede2000(&r, &d).unwrap();

            assert!(psnr.psnr_y.is_finite());
            assert!(vif.scale.iter().all(|v| v.is_finite()));
            assert!(adm.adm2.is_finite());
            assert!(cambi.score.is_finite());
            assert_eq!(cambi.heatmap.len(), w * h);
            assert!((0.0..=1.0).contains(&ssim));
            assert!((0.0..=1.0).contains(&ms_ssim));
            assert!(de.is_finite() && de >= 0.0);

            let mut ctx = VmafContext::new();
            ctx.use_feature("psnr").unwrap();
            ctx.use_feature("vmaf_integer_feature").unwrap();
            ctx.push_frame(&r, &d, 0).unwrap();
            ctx.push_frame(&d, &r, 1).unwrap();
            ctx.flush().unwrap();
            ctx.flush().unwrap(); // idempotent double flush
            assert!(ctx
                .feature_score_pooled("VMAF_integer_feature_motion2_score", PoolingMethod::Mean, 0, 1)
                .unwrap()
                .is_finite());
        }
    }
}

#[test]
fn invalid_picture_bounds_strides_and_mismatches_are_rejected() {
    assert!(Picture::new(PixelFormat::Yuv420p, 0, 0, 8).is_err());
    assert!(Picture::new(PixelFormat::Yuv420p, 15, 16, 8).is_err());
    assert!(Picture::new(PixelFormat::Yuv420p, 16_385, 16, 8).is_err());
    assert!(Picture::new(PixelFormat::Unknown, 64, 64, 8).is_err());
    assert!(Picture::new(PixelFormat::Yuv420p, 64, 64, 11).is_err());
    assert!(Picture::from_y_u8(PixelFormat::Yuv420p, 32, 32, &[0; 1024], 31).is_err());
    assert!(Picture::from_y_u8(PixelFormat::Yuv420p, 32, 32, &[0; 100], 32).is_err());
    assert!(Picture::from_y_u16(PixelFormat::Yuv420p, 32, 32, 10, &[0; 100], 32).is_err());

    let p8 = Picture::new(PixelFormat::Yuv420p, 32, 32, 8).unwrap();
    let p10 = Picture::new(PixelFormat::Yuv420p, 32, 32, 10).unwrap();
    let p444 = Picture::new(PixelFormat::Yuv444p, 32, 32, 8).unwrap();
    let p64 = Picture::new(PixelFormat::Yuv420p, 64, 64, 8).unwrap();

    assert!(p8.check_pair(&p10).is_err());
    assert!(p8.check_pair(&p444).is_err());
    assert!(p8.check_pair(&p64).is_err());
}
