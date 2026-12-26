use std::ffi::CString;
use std::mem::size_of;
use std::ptr;
use vmafrs_capi::*;

#[test]
fn capi_lifecycle_and_psnr_smoke() {
    unsafe {
        let mut ctx: *mut VmafContext = ptr::null_mut();
        let cfg = VmafConfiguration {
            log_level: 0,
            n_threads: 1,
            n_subsample: 1,
            cpumask: 0,
            gpumask: 0,
        };
        assert_eq!(vmaf_init(&mut ctx, cfg), 0);
        assert!(!ctx.is_null());

        let feat = CString::new("psnr").unwrap();
        assert_eq!(vmaf_use_feature(ctx, feat.as_ptr(), ptr::null_mut()), 0);

        let mut r: VmafPicture = std::mem::zeroed();
        let mut d: VmafPicture = std::mem::zeroed();
        assert_eq!(vmaf_picture_alloc(&mut r, 1, 8, 64, 64), 0);
        assert_eq!(vmaf_picture_alloc(&mut d, 1, 8, 64, 64), 0);
        assert_eq!(vmaf_read_pictures(ctx, &mut r, &mut d, 0), 0);
        assert_eq!(vmaf_read_pictures(ctx, ptr::null_mut(), ptr::null_mut(), 0), 0);

        let psnr_y = CString::new("psnr_y").unwrap();
        let mut score = 0.0f64;
        assert_eq!(vmaf_feature_score_pooled(ctx, psnr_y.as_ptr(), 2, &mut score, 0, 0), 0);
        assert!((score - 60.0).abs() < 1e-6, "score={score}");

        assert_eq!(vmaf_close(ctx), 0);
    }
}

#[test]
fn capi_struct_sizes_match_linux_x86_64() {
    assert_eq!(size_of::<VmafConfiguration>(), 32);
    assert_eq!(size_of::<VmafModelConfig>(), 16);
    assert_eq!(size_of::<VmafPicture>(), 96);
}
