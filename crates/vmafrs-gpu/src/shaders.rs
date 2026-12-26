//! WGSL compute shaders for `vmafrs-gpu`.

/// Parallel workgroup reduction computing Sum of Squared Errors (SSE) between two luma planes.
/// Input buffers hold `u32` samples (0..=(1<<bpc)-1). Output holds one partial `u32` SSE per workgroup.
pub const PSNR_SSE_WGSL: &str = r#"
struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ref_plane: array<u32>;
@group(0) @binding(2) var<storage, read> dist_plane: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_sse: array<u32>;

var<workgroup> shared_sse: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x;
    var val: u32 = 0u;
    if (idx < params.len) {
        let diff = i32(ref_plane[idx]) - i32(dist_plane[idx]);
        val = u32(diff * diff);
    }
    shared_sse[lid.x] = val;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            shared_sse[lid.x] = shared_sse[lid.x] + shared_sse[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        out_sse[wid.x] = shared_sse[0];
    }
}
"#;

/// Exact 5-tap separable Gaussian blur shader matching `Netflix/vmaf` `integer_motion.h`.
/// Filter coefficients: {3571, 16004, 26386, 16004, 3571} (sum = 65536).
pub const MOTION_BLUR_WGSL: &str = r#"
struct Dims {
    width: u32,
    height: u32,
    horizontal: u32,
    shift_bits: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn reflect_motion(idx: i32, len: i32) -> i32 {
    if (len <= 1) {
        return 0;
    }
    if (idx < 0) {
        return min(-idx, len - 1);
    }
    if (idx >= len) {
        return max(len - (idx - len + 1), 0);
    }
    return idx;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dims.width || gid.y >= dims.height) {
        return;
    }
    let coeffs = array<u32, 5>(3571u, 16004u, 26386u, 16004u, 3571u);
    let w = i32(dims.width);
    let h = i32(dims.height);
    var acc: u32 = 0u;

    for (var k: i32 = 0; k < 5; k = k + 1) {
        var sx = i32(gid.x);
        var sy = i32(gid.y);
        if (dims.horizontal != 0u) {
            sx = reflect_motion(sx - 2 + k, w);
        } else {
            sy = reflect_motion(sy - 2 + k, h);
        }
        acc = acc + coeffs[k] * src[u32(sy) * dims.width + u32(sx)];
    }

    let round = 1u << (dims.shift_bits - 1u);
    dst[gid.y * dims.width + gid.x] = (acc + round) >> dims.shift_bits;
}
"#;

/// Real-time per-pixel CAMBI contour/banding heatmap compute shader.
pub const CAMBI_HEATMAP_WGSL: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_step: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> luma_10b: array<u32>;
@group(0) @binding(2) var<storage, read_write> heatmap: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let p = i32(luma_10b[idx]);
    var edge_weight: f32 = 0.0;
    var flat_neighbors: f32 = 0.0;

    if (gid.x > 0u) {
        let d = abs(i32(luma_10b[idx - 1u]) - p);
        if (d >= 1 && d <= i32(params.max_step)) { edge_weight = edge_weight + 1.0; }
        else if (d == 0) { flat_neighbors = flat_neighbors + 1.0; }
    }
    if (gid.x + 1u < params.width) {
        let d = abs(i32(luma_10b[idx + 1u]) - p);
        if (d >= 1 && d <= i32(params.max_step)) { edge_weight = edge_weight + 1.0; }
        else if (d == 0) { flat_neighbors = flat_neighbors + 1.0; }
    }
    if (gid.y > 0u) {
        let d = abs(i32(luma_10b[idx - params.width]) - p);
        if (d >= 1 && d <= i32(params.max_step)) { edge_weight = edge_weight + 1.0; }
        else if (d == 0) { flat_neighbors = flat_neighbors + 1.0; }
    }
    if (gid.y + 1u < params.height) {
        let d = abs(i32(luma_10b[idx + params.width]) - p);
        if (d >= 1 && d <= i32(params.max_step)) { edge_weight = edge_weight + 1.0; }
        else if (d == 0) { flat_neighbors = flat_neighbors + 1.0; }
    }

    var score: f32 = 0.0;
    if (edge_weight > 0.0 && flat_neighbors > 0.0) {
        score = min((edge_weight * min(flat_neighbors / 3.0, 1.0)) / 3.0, 1.0);
    }
    heatmap[idx] = score;
}
"#;

/// Separable 1D Gaussian blur (`f32`) for VIF 4-scale pyramid (supports 17/9/5/3-tap filters).
pub const VIF_BLUR_F32_WGSL: &str = r#"
struct Params {
    width: u32,
    height: u32,
    horizontal: u32,
    scale: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn reflect_idx(idx: i32, len: i32) -> i32 {
    if (len <= 1) {
        return 0;
    }
    var i = idx;
    while (i < 0 || i >= len) {
        if (i < 0) {
            i = -i - 1;
        } else {
            i = 2 * len - i - 1;
        }
    }
    return i;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    // Exact normalized weights derived from `integer_vif.h` `vif_filter1d_table`.
    var w17 = array<f32, 17>(
        0.00746155, 0.01426697, 0.02502441, 0.04028320, 0.05944824, 0.08047485,
        0.09989929, 0.11375427, 0.11877441, 0.11375427, 0.09989929, 0.08047485,
        0.05944824, 0.04028320, 0.02502441, 0.01426697, 0.00746155
    );
    var w9 = array<f32, 9>(
        0.01898188, 0.05589275, 0.12092743, 0.19211417, 0.22418753,
        0.19211417, 0.12092743, 0.05589275, 0.01898188
    );
    var w5 = array<f32, 5>(0.05448868, 0.24420134, 0.40261995, 0.24420134, 0.05448868);
    var w3 = array<f32, 3>(0.16638184, 0.66723633, 0.16638184);

    let width = i32(params.width);
    let height = i32(params.height);
    var acc: f32 = 0.0;

    if (params.scale == 0u) {
        for (var k: i32 = 0; k < 17; k = k + 1) {
            var sx = i32(gid.x);
            var sy = i32(gid.y);
            if (params.horizontal != 0u) { sx = reflect_idx(sx + k - 8, width); }
            else { sy = reflect_idx(sy + k - 8, height); }
            acc = acc + src[u32(sy) * params.width + u32(sx)] * w17[k];
        }
    } else if (params.scale == 1u) {
        for (var k: i32 = 0; k < 9; k = k + 1) {
            var sx = i32(gid.x);
            var sy = i32(gid.y);
            if (params.horizontal != 0u) { sx = reflect_idx(sx + k - 4, width); }
            else { sy = reflect_idx(sy + k - 4, height); }
            acc = acc + src[u32(sy) * params.width + u32(sx)] * w9[k];
        }
    } else if (params.scale == 2u) {
        for (var k: i32 = 0; k < 5; k = k + 1) {
            var sx = i32(gid.x);
            var sy = i32(gid.y);
            if (params.horizontal != 0u) { sx = reflect_idx(sx + k - 2, width); }
            else { sy = reflect_idx(sy + k - 2, height); }
            acc = acc + src[u32(sy) * params.width + u32(sx)] * w5[k];
        }
    } else {
        for (var k: i32 = 0; k < 3; k = k + 1) {
            var sx = i32(gid.x);
            var sy = i32(gid.y);
            if (params.horizontal != 0u) { sx = reflect_idx(sx + k - 1, width); }
            else { sy = reflect_idx(sy + k - 1, height); }
            acc = acc + src[u32(sy) * params.width + u32(sx)] * w3[k];
        }
    }

    dst[gid.y * params.width + gid.x] = acc;
}
"#;

/// Parallel workgroup reduction computing VIF numerator and denominator sums.
/// Includes the exact flat-region non-log branch (`sigma1_sq < 2.0`) from `integer_vif.c`.
pub const VIF_REDUCE_WGSL: &str = r#"
struct Params {
    len: u32,
    gain_limit: f32,
    sigma_nsq: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mu1: array<f32>;
@group(0) @binding(2) var<storage, read> mu2: array<f32>;
@group(0) @binding(3) var<storage, read> s1_sq_raw: array<f32>;
@group(0) @binding(4) var<storage, read> s2_sq_raw: array<f32>;
@group(0) @binding(5) var<storage, read> s12_raw: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_num_den: array<vec2<f32>>;

var<workgroup> shared_nd: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x;
    var num: f32 = 0.0;
    var den: f32 = 0.0;
    if (idx < params.len) {
        let m1 = mu1[idx];
        let m2 = mu2[idx];
        let sigma1_sq = s1_sq_raw[idx] - m1 * m1;
        let sigma2_sq = max(s2_sq_raw[idx] - m2 * m2, 0.0);
        let sigma12 = s12_raw[idx] - m1 * m2;
        if (sigma1_sq >= params.sigma_nsq) {
            den = log2(1.0 + sigma1_sq / params.sigma_nsq);
            if (sigma12 > 0.0 && sigma2_sq > 0.0) {
                var g = sigma12 / (sigma1_sq + 1e-10);
                let sv_sq = max(sigma2_sq - g * sigma12, 0.0);
                g = min(g, params.gain_limit);
                num = log2(1.0 + g * g * sigma1_sq / (sv_sq + params.sigma_nsq));
            }
        } else {
            num = 1.0 - sigma2_sq / 65025.0;
            den = 1.0;
        }
    }
    shared_nd[lid.x] = vec2<f32>(num, den);
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            shared_nd[lid.x] = shared_nd[lid.x] + shared_nd[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        out_num_den[wid.x] = shared_nd[0];
    }
}
"#;

/// Horizontal 1D db2 wavelet transform pass for ADM (`width -> width/2`).
pub const ADM_DWT2_H_WGSL: &str = r#"
struct Dims {
    width: u32,
    height: u32,
    hw: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> lo_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> hi_out: array<f32>;

fn reflect_idx(idx: i32, len: i32) -> i32 {
    if (len <= 1) { return 0; }
    var i = idx;
    while (i < 0 || i >= len) {
        if (i < 0) { i = -i - 1; }
        else { i = 2 * len - i - 1; }
    }
    return i;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dims.hw || gid.y >= dims.height) {
        return;
    }
    var lo = array<f32, 4>(
        15826.0 / 32768.0, 27411.0 / 32768.0, 7345.0 / 32768.0, -4240.0 / 32768.0
    );
    var hi = array<f32, 4>(
        -4240.0 / 32768.0, -7345.0 / 32768.0, 27411.0 / 32768.0, -15826.0 / 32768.0
    );
    let base = i32(gid.x * 2u) - 1;
    let row = gid.y * dims.width;
    var s_lo: f32 = 0.0;
    var s_hi: f32 = 0.0;
    for (var k: i32 = 0; k < 4; k = k + 1) {
        let xx = u32(reflect_idx(base + k, i32(dims.width)));
        let v = src[row + xx];
        s_lo = s_lo + v * lo[k];
        s_hi = s_hi + v * hi[k];
    }
    let idx = gid.y * dims.hw + gid.x;
    lo_out[idx] = s_lo;
    hi_out[idx] = s_hi;
}
"#;

/// Vertical 1D db2 wavelet transform pass for ADM producing `(v, h, d)` detail subbands.
pub const ADM_DWT2_V_WGSL: &str = r#"
struct Dims {
    hw: u32,
    height: u32,
    hh: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> lo_in: array<f32>;
@group(0) @binding(2) var<storage, read> hi_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> band_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> band_h: array<f32>;
@group(0) @binding(5) var<storage, read_write> band_d: array<f32>;

fn reflect_idx(idx: i32, len: i32) -> i32 {
    if (len <= 1) { return 0; }
    var i = idx;
    while (i < 0 || i >= len) {
        if (i < 0) { i = -i - 1; }
        else { i = 2 * len - i - 1; }
    }
    return i;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dims.hw || gid.y >= dims.hh) {
        return;
    }
    var lo = array<f32, 4>(
        15826.0 / 32768.0, 27411.0 / 32768.0, 7345.0 / 32768.0, -4240.0 / 32768.0
    );
    var hi = array<f32, 4>(
        -4240.0 / 32768.0, -7345.0 / 32768.0, 27411.0 / 32768.0, -15826.0 / 32768.0
    );
    let base = i32(gid.y * 2u) - 1;
    var sv: f32 = 0.0;
    var sh: f32 = 0.0;
    var sd: f32 = 0.0;
    for (var k: i32 = 0; k < 4; k = k + 1) {
        let yy = u32(reflect_idx(base + k, i32(dims.height)));
        let l = lo_in[yy * dims.hw + gid.x];
        let h = hi_in[yy * dims.hw + gid.x];
        sv = sv + l * hi[k];
        sh = sh + h * lo[k];
        sd = sd + h * hi[k];
    }
    let idx = gid.y * dims.hw + gid.x;
    band_v[idx] = sv;
    band_h[idx] = sh;
    band_d[idx] = sd;
}
"#;

/// Decouple distorted ADM detail bands with `angle_flag` (`cos(1deg)^2`) and CSF weighting.
pub const ADM_DECOUPLE_CSF_WGSL: &str = r#"
struct Params {
    len: u32,
    gain_limit: f32,
    rf_hv: f32,
    rf_d: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ref_h: array<f32>;
@group(0) @binding(2) var<storage, read> ref_v: array<f32>;
@group(0) @binding(3) var<storage, read> ref_d: array<f32>;
@group(0) @binding(4) var<storage, read> dis_h: array<f32>;
@group(0) @binding(5) var<storage, read> dis_v: array<f32>;
@group(0) @binding(6) var<storage, read> dis_d: array<f32>;
@group(0) @binding(7) var<storage, read_write> dec_r_out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> csf_a_out: array<vec4<f32>>;

fn decouple_coeff(o: f32, t: f32, angle_flag: bool, gain_limit: f32) -> vec2<f32> {
    var k: f32 = 1.0;
    if (o != 0.0) {
        k = clamp(t / o, 0.0, 1.0);
    }
    var rst = k * o;
    if (angle_flag) {
        if (rst > 0.0) { rst = min(rst * gain_limit, t); }
        else if (rst < 0.0) { rst = max(rst * gain_limit, t); }
    }
    return vec2<f32>(rst, t - rst);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.len) {
        return;
    }
    let oh = ref_h[idx];
    let ov = ref_v[idx];
    let od = ref_d[idx];
    let th = dis_h[idx];
    let tv = dis_v[idx];
    let td = dis_d[idx];

    let ot_dp = oh * th + ov * tv;
    let o_sq = oh * oh + ov * ov;
    let t_sq = th * th + tv * tv;
    let cos_1deg_sq: f32 = 0.9996954135;
    let angle_flag = (ot_dp >= 0.0) && (ot_dp * ot_dp >= cos_1deg_sq * o_sq * t_sq);

    let h = decouple_coeff(oh, th, angle_flag, params.gain_limit);
    let v = decouple_coeff(ov, tv, angle_flag, params.gain_limit);
    let d = decouple_coeff(od, td, angle_flag, params.gain_limit);

    dec_r_out[idx] = vec4<f32>(h.x, v.x, d.x, 0.0);
    csf_a_out[idx] = vec4<f32>(abs(h.y) * params.rf_hv, abs(v.y) * params.rf_hv, abs(d.y) * params.rf_d, 0.0);
}
"#;

/// Contrast masking (`adm_cm`) and parallel workgroup reduction of L3 `(num^3, den^3)`.
pub const ADM_CM_REDUCE_WGSL: &str = r#"
struct Params {
    bw: u32,
    bh: u32,
    rf_hv: f32,
    rf_d: f32,
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ref_h: array<f32>;
@group(0) @binding(2) var<storage, read> ref_v: array<f32>;
@group(0) @binding(3) var<storage, read> ref_d: array<f32>;
@group(0) @binding(4) var<storage, read> dec_r: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> csf_a: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_nd: array<vec2<f32>>;

var<workgroup> shared_nd: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x;
    let total = params.bw * params.bh;
    var num3: f32 = 0.0;
    var den3: f32 = 0.0;

    if (idx < total) {
        let x = idx % params.bw;
        let y = idx / params.bw;
        if (x >= params.left && x < params.right && y >= params.top && y < params.bottom) {
            let bw_i = i32(params.bw);
            let bh_i = i32(params.bh);
            let ca0 = csf_a[idx];
            var thr = (ca0.x + ca0.y + ca0.z) * (1.0 / 15.0);
            for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
                let yy = clamp(i32(y) + dy, 0, bh_i - 1);
                for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                    if (dy == 0 && dx == 0) { continue; }
                    let xx = clamp(i32(x) + dx, 0, bw_i - 1);
                    let cn = csf_a[u32(yy) * params.bw + u32(xx)];
                    thr = thr + (cn.x + cn.y + cn.z) * (1.0 / 30.0);
                }
            }
            let r = dec_r[idx];
            let rw_h = max(abs(r.x) * params.rf_hv - thr, 0.0);
            let rw_v = max(abs(r.y) * params.rf_hv - thr, 0.0);
            let rw_d = max(abs(r.z) * params.rf_d - thr, 0.0);
            num3 = rw_h * rw_h * rw_h + rw_v * rw_v * rw_v + rw_d * rw_d * rw_d;

            let dw_h = abs(ref_h[idx]) * params.rf_hv;
            let dw_v = abs(ref_v[idx]) * params.rf_hv;
            let dw_d = abs(ref_d[idx]) * params.rf_d;
            den3 = dw_h * dw_h * dw_h + dw_v * dw_v * dw_v + dw_d * dw_d * dw_d;
        }
    }

    shared_nd[lid.x] = vec2<f32>(num3, den3);
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            shared_nd[lid.x] = shared_nd[lid.x] + shared_nd[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        out_nd[wid.x] = shared_nd[0];
    }
}
"#;
