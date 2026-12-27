use std::ffi::CString;
use std::mem::{offset_of, size_of};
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
        let mut r_ref: VmafPicture = std::mem::zeroed();
        assert_eq!(vmaf_picture_alloc(&mut r, 1, 8, 64, 64), 0);
        assert_eq!(vmaf_picture_alloc(&mut d, 1, 8, 64, 64), 0);
        assert_eq!(vmaf_picture_ref(&mut r_ref, &mut r), 0);
        assert_eq!(r_ref.data[0], r.data[0]);
        assert_eq!(vmaf_picture_unref(&mut r_ref), 0);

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
fn capi_struct_sizes_and_offsets_match_libvmaf_v3_x86_64() {
    assert_eq!(size_of::<VmafConfiguration>(), 32);
    assert_eq!(offset_of!(VmafConfiguration, log_level), 0);
    assert_eq!(offset_of!(VmafConfiguration, n_threads), 4);
    assert_eq!(offset_of!(VmafConfiguration, n_subsample), 8);
    assert_eq!(offset_of!(VmafConfiguration, cpumask), 16);
    assert_eq!(offset_of!(VmafConfiguration, gpumask), 24);

    assert_eq!(size_of::<VmafModelConfig>(), 16);
    assert_eq!(offset_of!(VmafModelConfig, name), 0);
    assert_eq!(offset_of!(VmafModelConfig, flags), 8);

    assert_eq!(size_of::<VmafPicture>(), 96);
    assert_eq!(offset_of!(VmafPicture, pix_fmt), 0);
    assert_eq!(offset_of!(VmafPicture, bpc), 4);
    assert_eq!(offset_of!(VmafPicture, w), 8);
    assert_eq!(offset_of!(VmafPicture, h), 20);
    assert_eq!(offset_of!(VmafPicture, stride), 32);
    assert_eq!(offset_of!(VmafPicture, data), 56);
    assert_eq!(offset_of!(VmafPicture, ref_ptr), 80);
    assert_eq!(offset_of!(VmafPicture, priv_ptr), 88);

    assert_eq!(size_of::<VmafModelCollectionScore>(), 40);
    assert_eq!(offset_of!(VmafModelCollectionScore, score_type), 0);
    assert_eq!(offset_of!(VmafModelCollectionScore, bootstrap), 8);
}

#[test]
fn capi_null_and_invalid_input_hardening() {
    unsafe {
        let cfg = VmafConfiguration {
            log_level: 0,
            n_threads: 1,
            n_subsample: 1,
            cpumask: 0,
            gpumask: 0,
        };
        assert_ne!(vmaf_init(ptr::null_mut(), cfg), 0);
        assert_ne!(vmaf_close(ptr::null_mut()), 0);
        assert_ne!(vmaf_picture_alloc(ptr::null_mut(), 1, 8, 64, 64), 0);
        assert_ne!(vmaf_picture_ref(ptr::null_mut(), ptr::null_mut()), 0);
        assert_ne!(vmaf_picture_unref(ptr::null_mut()), 0);
        assert_ne!(
            vmaf_read_pictures(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0),
            0
        );
        assert_ne!(
            vmaf_model_load_from_path(ptr::null_mut(), ptr::null_mut(), ptr::null()),
            0
        );
        vmaf_model_destroy(ptr::null_mut());
        vmaf_model_collection_destroy(ptr::null_mut());
        assert_ne!(
            vmaf_feature_score_pooled(ptr::null_mut(), ptr::null(), 2, ptr::null_mut(), 0, 0),
            0
        );
        assert_ne!(vmaf_write_output(ptr::null_mut(), ptr::null(), 2), 0);

        let mut pic: VmafPicture = std::mem::zeroed();
        assert_ne!(vmaf_picture_alloc(&mut pic, 99, 8, 64, 64), 0);
        assert_ne!(vmaf_picture_alloc(&mut pic, 1, 9, 64, 64), 0);
        assert_ne!(vmaf_picture_alloc(&mut pic, 1, 8, 8, 8), 0);
        assert_ne!(vmaf_picture_alloc(&mut pic, 1, 8, 20_000, 16), 0);
    }
}
