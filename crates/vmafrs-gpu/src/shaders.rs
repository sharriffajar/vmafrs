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
