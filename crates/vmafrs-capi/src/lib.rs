//! Drop-in `libvmaf.so.3` C ABI layer for `vmafrs`.
//!
//! All `unsafe` code in the workspace is strictly isolated to this crate.
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_double, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::slice;
use std::sync::Arc;
use vmafrs_core::{
    OutputFormat, Picture, PixelFormat, PoolingMethod, VmafContext as CoreContext,
    VmafModel as CoreModel, VMAF_VERSION,
};

const EINVAL: c_int = -22;
const ENOTSUP: c_int = -95;
const VERSION_CSTR: &[u8] = b"3.0.0-vmafrs-0.1.0\0";

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafConfiguration {
    pub log_level: c_int,
    pub n_threads: c_uint,
    pub n_subsample: c_uint,
    pub cpumask: u64,
    pub gpumask: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafModelConfig {
    pub name: *const c_char,
    pub flags: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafPicture {
    pub pix_fmt: c_int,
    pub bpc: c_uint,
    pub w: [c_uint; 3],
    pub h: [c_uint; 3],
    pub stride: [isize; 3],
    pub data: [*mut c_void; 3],
    pub ref_ptr: *mut c_void,
    pub priv_ptr: *mut c_void,
}

pub struct VmafContext {
    inner: CoreContext,
}

pub struct VmafModel {
    inner: CoreModel,
}

pub struct VmafFeatureDictionary {
    pairs: Vec<(String, String)>,
}

pub struct VmafModelCollection {
    _unused: (),
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafBootstrapCiP95 {
    pub lo: c_double,
    pub hi: c_double,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafBootstrapCi {
    pub p95: VmafBootstrapCiP95,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafBootstrapScore {
    pub bagging_score: c_double,
    pub stddev: c_double,
    pub ci: VmafBootstrapCi,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VmafModelCollectionScore {
    pub score_type: c_int,
    pub bootstrap: VmafBootstrapScore,
}

struct OwnedPicBuf {
    planes: [Vec<u8>; 3],
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    CStr::from_ptr(ptr).to_str().ok()
}

unsafe fn picture_from_raw(pic: *const VmafPicture) -> Option<Picture> {
    if pic.is_null() {
        return None;
    }
    let p = &*pic;
    let fmt = PixelFormat::from_c_int(p.pix_fmt)?;
    let w = p.w[0] as usize;
    let h = p.h[0] as usize;
    let stride = p.stride[0];
    if stride <= 0 || p.data[0].is_null() {
        return None;
    }
    let stride_u = stride as usize;
    if p.bpc == 8 {
        let len = stride_u.checked_mul(h.saturating_sub(1))?.checked_add(w)?;
        let bytes = slice::from_raw_parts(p.data[0] as *const u8, len);
        Picture::from_y_u8(fmt, w, h, bytes, stride_u).ok()
    } else {
        if stride_u % 2 != 0 {
            return None;
        }
        let stride_samples = stride_u / 2;
        let len = stride_samples
            .checked_mul(h.saturating_sub(1))?
            .checked_add(w)?;
        let samples = slice::from_raw_parts(p.data[0] as *const u16, len);
        Picture::from_y_u16(fmt, w, h, p.bpc, samples, stride_samples).ok()
    }
}

#[no_mangle]
pub extern "C" fn vmaf_version() -> *const c_char {
    let _ = VMAF_VERSION;
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_init(
    vmaf: *mut *mut VmafContext,
    _cfg: VmafConfiguration,
) -> c_int {
    if vmaf.is_null() {
        return EINVAL;
    }
    let ctx = Box::new(VmafContext {
        inner: CoreContext::new(),
    });
    *vmaf = Box::into_raw(ctx);
    0
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_close(vmaf: *mut VmafContext) -> c_int {
    if vmaf.is_null() {
        return EINVAL;
    }
    drop(Box::from_raw(vmaf));
    0
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_picture_alloc(
    pic: *mut VmafPicture,
    pix_fmt: c_int,
    bpc: c_uint,
    w: c_uint,
    h: c_uint,
) -> c_int {
    if pic.is_null() {
        return EINVAL;
    }
    let Some(fmt) = PixelFormat::from_c_int(pix_fmt) else {
        return EINVAL;
    };
    let Some((cw, ch)) = fmt.chroma_dimensions(w as usize, h as usize) else {
        return EINVAL;
    };
    if !matches!(bpc, 8 | 10 | 12 | 16) || w < 16 || h < 16 || w > 16_384 || h > 16_384 {
        return EINVAL;
    }
    let bps = if bpc == 8 { 1usize } else { 2usize };
    let y_bytes = (w as usize) * (h as usize) * bps;
    let c_bytes = cw * ch * bps;
    let mut owned = OwnedPicBuf {
        planes: [vec![0u8; y_bytes], vec![0u8; c_bytes], vec![0u8; c_bytes]],
    };
    let y_ptr = owned.planes[0].as_mut_ptr() as *mut c_void;
    let u_ptr = if c_bytes > 0 {
        owned.planes[1].as_mut_ptr() as *mut c_void
    } else {
        ptr::null_mut()
    };
    let v_ptr = if c_bytes > 0 {
        owned.planes[2].as_mut_ptr() as *mut c_void
    } else {
        ptr::null_mut()
    };
    let arc_ptr = Arc::into_raw(Arc::new(owned)) as *mut c_void;
    *pic = VmafPicture {
        pix_fmt,
        bpc,
        w: [w, cw as c_uint, cw as c_uint],
        h: [h, ch as c_uint, ch as c_uint],
        stride: [
            (w as usize * bps) as isize,
            (cw * bps) as isize,
            (cw * bps) as isize,
        ],
        data: [y_ptr, u_ptr, v_ptr],
        ref_ptr: ptr::null_mut(),
        priv_ptr: arc_ptr,
    };
    0
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_picture_ref(dst: *mut VmafPicture, src: *mut VmafPicture) -> c_int {
    if dst.is_null() || src.is_null() {
        return EINVAL;
    }
    let s = &*src;
    if !s.priv_ptr.is_null() {
        let arc = Arc::from_raw(s.priv_ptr as *const OwnedPicBuf);
        let cloned = Arc::clone(&arc);
        std::mem::forget(arc);
        *dst = VmafPicture {
            pix_fmt: s.pix_fmt,
            bpc: s.bpc,
            w: s.w,
            h: s.h,
            stride: s.stride,
            data: s.data,
            ref_ptr: s.ref_ptr,
            priv_ptr: Arc::into_raw(cloned) as *mut c_void,
        };
        0
    } else {
        *dst = *src;
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_picture_unref(pic: *mut VmafPicture) -> c_int {
    if pic.is_null() {
        return EINVAL;
    }
    let p = &mut *pic;
    if !p.priv_ptr.is_null() {
        drop(Arc::from_raw(p.priv_ptr as *const OwnedPicBuf));
        p.priv_ptr = ptr::null_mut();
    }
    p.data = [ptr::null_mut(); 3];
    0
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_use_feature(
    vmaf: *mut VmafContext,
    feature_name: *const c_char,
    opts_dict: *mut VmafFeatureDictionary,
) -> c_int {
    if vmaf.is_null() {
        return EINVAL;
    }
    let Some(name) = cstr_to_str(feature_name) else {
        return EINVAL;
    };
    let ctx = &mut (*vmaf).inner;
    if !opts_dict.is_null() {
        for (k, v) in &(*opts_dict).pairs {
            match k.as_str() {
                "vif_enhn_gain_limit" => {
                    if let Ok(limit) = v.parse::<f64>() {
                        ctx.set_vif_enhn_gain_limit(limit);
                    }
                }
                "adm_enhn_gain_limit" => {
                    if let Ok(limit) = v.parse::<f64>() {
                        ctx.set_adm_enhn_gain_limit(limit);
                    }
                }
                "motion_force_zero" | "force_0" => {
                    ctx.set_motion_force_zero(v == "1" || v.eq_ignore_ascii_case("true"));
                }
                _ => {}
            }
        }
    }
    match ctx.use_feature(name) {
        Ok(()) => 0,
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_use_features_from_model(
    vmaf: *mut VmafContext,
    model: *mut VmafModel,
) -> c_int {
    if vmaf.is_null() || model.is_null() {
        return EINVAL;
    }
    match (*vmaf).inner.use_features_from_model(&(*model).inner) {
        Ok(()) => 0,
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_read_pictures(
    vmaf: *mut VmafContext,
    ref_pic: *mut VmafPicture,
    dist_pic: *mut VmafPicture,
    index: c_uint,
) -> c_int {
    if vmaf.is_null() {
        return EINVAL;
    }
    let ctx = &mut (*vmaf).inner;
    if ref_pic.is_null() && dist_pic.is_null() {
        return if ctx.flush().is_ok() { 0 } else { EINVAL };
    }
    let (Some(r), Some(d)) = (picture_from_raw(ref_pic), picture_from_raw(dist_pic)) else {
        return EINVAL;
    };
    let res = ctx.push_frame(&r, &d, index as usize);
    let _ = vmaf_picture_unref(ref_pic);
    let _ = vmaf_picture_unref(dist_pic);
    if res.is_ok() { 0 } else { EINVAL }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_model_load_from_path(
    model: *mut *mut VmafModel,
    cfg: *mut VmafModelConfig,
    path: *const c_char,
) -> c_int {
    if model.is_null() {
        return EINVAL;
    }
    let Some(path_str) = cstr_to_str(path) else {
        return EINVAL;
    };
    let version = if !cfg.is_null() {
        cstr_to_str((*cfg).name).unwrap_or(path_str)
    } else {
        path_str
    };
    match CoreModel::from_path(path_str, version) {
        Ok(m) => {
            *model = Box::into_raw(Box::new(VmafModel { inner: m }));
            0
        }
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_model_destroy(model: *mut VmafModel) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_score_at_index(
    vmaf: *mut VmafContext,
    model: *mut VmafModel,
    score: *mut c_double,
    index: c_uint,
) -> c_int {
    if vmaf.is_null() || model.is_null() || score.is_null() {
        return EINVAL;
    }
    match (*vmaf).inner.score_at_index(&(*model).inner, index as usize) {
        Ok(val) => {
            *score = val;
            0
        }
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_score_pooled(
    vmaf: *mut VmafContext,
    model: *mut VmafModel,
    pool_method: c_int,
    score: *mut c_double,
    index_low: c_uint,
    index_high: c_uint,
) -> c_int {
    if vmaf.is_null() || model.is_null() || score.is_null() {
        return EINVAL;
    }
    let Some(method) = PoolingMethod::from_c_int(pool_method) else {
        return EINVAL;
    };
    match (*vmaf)
        .inner
        .score_pooled(&(*model).inner, method, index_low as usize, index_high as usize)
    {
        Ok(val) => {
            *score = val;
            0
        }
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_feature_score_at_index(
    vmaf: *mut VmafContext,
    feature_name: *const c_char,
    score: *mut c_double,
    index: c_uint,
) -> c_int {
    if vmaf.is_null() || score.is_null() {
        return EINVAL;
    }
    let Some(name) = cstr_to_str(feature_name) else {
        return EINVAL;
    };
    match (*vmaf).inner.feature_score_at_index(name, index as usize) {
        Ok(val) => {
            *score = val;
            0
        }
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_feature_score_pooled(
    vmaf: *mut VmafContext,
    feature_name: *const c_char,
    pool_method: c_int,
    score: *mut c_double,
    index_low: c_uint,
    index_high: c_uint,
) -> c_int {
    if vmaf.is_null() || score.is_null() {
        return EINVAL;
    }
    let Some(name) = cstr_to_str(feature_name) else {
        return EINVAL;
    };
    let Some(method) = PoolingMethod::from_c_int(pool_method) else {
        return EINVAL;
    };
    match (*vmaf)
        .inner
        .feature_score_pooled(name, method, index_low as usize, index_high as usize)
    {
        Ok(val) => {
            *score = val;
            0
        }
        Err(_) => EINVAL,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_feature_dictionary_set(
    dict: *mut *mut VmafFeatureDictionary,
    key: *const c_char,
    val: *const c_char,
) -> c_int {
    if dict.is_null() {
        return EINVAL;
    }
    let (Some(k), Some(v)) = (cstr_to_str(key), cstr_to_str(val)) else {
        return EINVAL;
    };
    if (*dict).is_null() {
        *dict = Box::into_raw(Box::new(VmafFeatureDictionary { pairs: Vec::new() }));
    }
    (**dict).pairs.push((k.to_string(), v.to_string()));
    0
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_feature_dictionary_free(
    dict: *mut *mut VmafFeatureDictionary,
) -> c_int {
    if !dict.is_null() && !(*dict).is_null() {
        drop(Box::from_raw(*dict));
        *dict = ptr::null_mut();
    }
    0
}

#[no_mangle]
pub extern "C" fn vmaf_model_load(
    _model: *mut *mut VmafModel,
    _cfg: *mut VmafModelConfig,
    _version: *const c_char,
) -> c_int {
    // Built-in model loading will be enabled once bundled model license assets are staged.
    ENOTSUP
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_write_output(
    vmaf: *mut VmafContext,
    output_path: *const c_char,
    fmt: c_int,
) -> c_int {
    if vmaf.is_null() {
        return EINVAL;
    }
    let Some(path) = cstr_to_str(output_path) else {
        return EINVAL;
    };
    let Some(out_fmt) = OutputFormat::from_c_int(fmt) else {
        return EINVAL;
    };
    match (*vmaf).inner.write_output(path, out_fmt) {
        Ok(()) => 0,
        Err(_) => ENOTSUP,
    }
}

#[no_mangle]
pub extern "C" fn vmaf_model_feature_overload(
    _model: *mut VmafModel,
    _feature_name: *const c_char,
    _opts_dict: *mut VmafFeatureDictionary,
) -> c_int {
    ENOTSUP
}

#[no_mangle]
pub extern "C" fn vmaf_use_features_from_model_collection(
    _vmaf: *mut VmafContext,
    _model_collection: *mut VmafModelCollection,
) -> c_int {
    ENOTSUP
}

#[no_mangle]
pub extern "C" fn vmaf_model_collection_load(
    _model: *mut *mut VmafModel,
    _model_collection: *mut *mut VmafModelCollection,
    _cfg: *mut VmafModelConfig,
    _version: *const c_char,
) -> c_int {
    ENOTSUP
}

#[no_mangle]
pub extern "C" fn vmaf_model_collection_load_from_path(
    _model: *mut *mut VmafModel,
    _model_collection: *mut *mut VmafModelCollection,
    _cfg: *mut VmafModelConfig,
    _path: *const c_char,
) -> c_int {
    ENOTSUP
}

#[no_mangle]
pub extern "C" fn vmaf_model_collection_feature_overload(
    _model: *mut VmafModel,
    _model_collection: *mut *mut VmafModelCollection,
    _feature_name: *const c_char,
    _opts_dict: *mut VmafFeatureDictionary,
) -> c_int {
    ENOTSUP
}

#[no_mangle]
pub unsafe extern "C" fn vmaf_model_collection_destroy(
    model_collection: *mut VmafModelCollection,
) {
    if !model_collection.is_null() {
        drop(Box::from_raw(model_collection));
    }
}

#[no_mangle]
pub extern "C" fn vmaf_score_at_index_model_collection(
    _vmaf: *mut VmafContext,
    _model_collection: *mut VmafModelCollection,
    _score: *mut VmafModelCollectionScore,
    _index: c_uint,
) -> c_int {
    ENOTSUP
}

#[no_mangle]
pub extern "C" fn vmaf_score_pooled_model_collection(
    _vmaf: *mut VmafContext,
    _model_collection: *mut VmafModelCollection,
    _pool_method: c_int,
    _score: *mut VmafModelCollectionScore,
    _index_low: c_uint,
    _index_high: c_uint,
) -> c_int {
    ENOTSUP
}
