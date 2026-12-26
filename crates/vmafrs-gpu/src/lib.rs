#![forbid(unsafe_code)]

//! Optional cross-vendor `wgpu` compute backend for `vmafrs`.
//!
//! Kept strictly outside the dependency graph of `vmafrs-capi` (`libvmaf.so.3`).

pub mod shaders;

use bytemuck::{Pod, Zeroable};
use vmafrs_core::{default_max_psnr, Picture, Result, VmafError};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PsNrParams {
    len: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CambiParams {
    width: u32,
    height: u32,
    max_step: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MotionDims {
    width: u32,
    height: u32,
    horizontal: u32,
    shift_bits: u32,
}

/// Reusable GPU buffers and bind group for zero-allocation steady-state PSNR calls.
pub struct PsnrSession {
    len: usize,
    num_groups: u32,
    out_bytes: u64,
    ref_buf: wgpu::Buffer,
    dist_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Reusable GPU buffers for 2-pass exact 5-tap separable Motion Gaussian blur.
pub struct MotionBlurSession {
    width: usize,
    height: usize,
    len_bytes: u64,
    src_buf: wgpu::Buffer,
    _tmp_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    readback: wgpu::Buffer,
    dims_y_buf: wgpu::Buffer,
    dims_x_buf: wgpu::Buffer,
    bg_y: wgpu::BindGroup,
    bg_x: wgpu::BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VifBlurParams {
    width: u32,
    height: u32,
    horizontal: u32,
    scale: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VifReduceParams {
    len: u32,
    gain_limit: f32,
    sigma_nsq: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdmDwtDims {
    a: u32,
    b: u32,
    c: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdmDecoupleParams {
    len: u32,
    gain_limit: f32,
    rf_hv: f32,
    rf_d: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdmCmParams {
    bw: u32,
    bh: u32,
    rf_hv: f32,
    rf_d: f32,
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
}

/// Active `wgpu` device and queue handle.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    psnr_pipeline: wgpu::ComputePipeline,
    cambi_pipeline: wgpu::ComputePipeline,
    motion_pipeline: wgpu::ComputePipeline,
    vif_blur_pipeline: wgpu::ComputePipeline,
    vif_reduce_pipeline: wgpu::ComputePipeline,
    adm_dwt_h_pipeline: wgpu::ComputePipeline,
    adm_dwt_v_pipeline: wgpu::ComputePipeline,
    adm_decouple_pipeline: wgpu::ComputePipeline,
    adm_cm_pipeline: wgpu::ComputePipeline,
    adapter_name: String,
}

impl GpuContext {
    /// Initialize a `wgpu` compute context (returns `Err` when no compatible GPU adapter is present).
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| VmafError::Unsupported(format!("no compatible wgpu adapter: {e}")))?;

        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vmafrs-gpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|e| VmafError::Unsupported(format!("wgpu request_device failed: {e}")))?;

        let psnr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vmafrs-psnr-sse"),
            source: wgpu::ShaderSource::Wgsl(shaders::PSNR_SSE_WGSL.into()),
        });
        let psnr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vmafrs-psnr-pipeline"),
            layout: None,
            module: &psnr_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let cambi_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vmafrs-cambi-heatmap"),
            source: wgpu::ShaderSource::Wgsl(shaders::CAMBI_HEATMAP_WGSL.into()),
        });
        let cambi_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vmafrs-cambi-pipeline"),
            layout: None,
            module: &cambi_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let motion_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vmafrs-motion-blur"),
            source: wgpu::ShaderSource::Wgsl(shaders::MOTION_BLUR_WGSL.into()),
        });
        let motion_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vmafrs-motion-pipeline"),
            layout: None,
            module: &motion_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let vif_blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vmafrs-vif-blur"),
            source: wgpu::ShaderSource::Wgsl(shaders::VIF_BLUR_F32_WGSL.into()),
        });
        let vif_blur_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vmafrs-vif-blur-pipeline"),
            layout: None,
            module: &vif_blur_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let vif_reduce_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vmafrs-vif-reduce"),
            source: wgpu::ShaderSource::Wgsl(shaders::VIF_REDUCE_WGSL.into()),
        });
        let vif_reduce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vmafrs-vif-reduce-pipeline"),
            layout: None,
            module: &vif_reduce_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let mk_pipe = |label: &str, wgsl: &str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let adm_dwt_h_pipeline = mk_pipe("vmafrs-adm-dwt-h", shaders::ADM_DWT2_H_WGSL);
        let adm_dwt_v_pipeline = mk_pipe("vmafrs-adm-dwt-v", shaders::ADM_DWT2_V_WGSL);
        let adm_decouple_pipeline = mk_pipe("vmafrs-adm-decouple", shaders::ADM_DECOUPLE_CSF_WGSL);
        let adm_cm_pipeline = mk_pipe("vmafrs-adm-cm", shaders::ADM_CM_REDUCE_WGSL);

        Ok(Self {
            device,
            queue,
            psnr_pipeline,
            cambi_pipeline,
            motion_pipeline,
            vif_blur_pipeline,
            vif_reduce_pipeline,
            adm_dwt_h_pipeline,
            adm_dwt_v_pipeline,
            adm_decouple_pipeline,
            adm_cm_pipeline,
            adapter_name,
        })
    }

    /// Create a reusable PSNR session with pre-allocated GPU buffers and cached bind group.
    pub fn create_psnr_session(&self, len: usize) -> PsnrSession {
        let num_groups = len.div_ceil(256) as u32;
        let in_bytes = (len as u64) * 4;
        let out_bytes = (num_groups as u64) * 4;
        let params = PsNrParams {
            len: len as u32,
            _pad: [0; 3],
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("psnr-s-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let ref_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psnr-s-ref"),
            size: in_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dist_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psnr-s-dist"),
            size: in_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psnr-s-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psnr-s-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psnr-s-bg"),
            layout: &self.psnr_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ref_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dist_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        PsnrSession {
            len,
            num_groups,
            out_bytes,
            ref_buf,
            dist_buf,
            out_buf,
            readback,
            bind_group,
        }
    }

    /// Run PSNR using pre-allocated buffers in `session`. Set `upload = false` to measure
    /// pure device compute + readback latency when frames are already resident on GPU.
    pub fn compute_psnr_cached(
        &self,
        session: &PsnrSession,
        ref_u32: &[u32],
        dist_u32: &[u32],
        bpc: u32,
        upload: bool,
    ) -> Result<f64> {
        if ref_u32.len() != session.len || dist_u32.len() != session.len {
            return Err(VmafError::InvalidArg("psnr session size mismatch".into()));
        }
        if upload {
            self.queue.write_buffer(&session.ref_buf, 0, bytemuck::cast_slice(ref_u32));
            self.queue.write_buffer(&session.dist_buf, 0, bytemuck::cast_slice(dist_u32));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("psnr-c-enc") });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.psnr_pipeline);
            pass.set_bind_group(0, &session.bind_group, &[]);
            pass.dispatch_workgroups(session.num_groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&session.out_buf, 0, &session.readback, 0, session.out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = session.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| VmafError::Io(e.to_string()))?
            .map_err(|e| VmafError::Io(e.to_string()))?;

        let data = slice.get_mapped_range();
        let partials: &[u32] = bytemuck::cast_slice(&data);
        let sse: u128 = partials.iter().map(|&v| v as u128).sum();
        drop(data);
        session.readback.unmap();

        let cap = default_max_psnr(bpc);
        if sse == 0 {
            return Ok(cap);
        }
        let peak = ((1u32 << bpc) - 1) as f64;
        let mse = (sse as f64) / (session.len as f64);
        Ok((10.0 * ((peak * peak) / mse).log10()).min(cap))
    }

    /// Create a reusable 2-pass exact 5-tap Motion blur session (`bpc` matches input plane).
    pub fn create_motion_blur_session(&self, width: usize, height: usize, bpc: u32) -> MotionBlurSession {
        let len_bytes = (width * height) as u64 * 4;
        let src_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-src"),
            size: len_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tmp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-tmp"),
            size: len_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-dst"),
            size: len_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-readback"),
            size: len_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dims_y = MotionDims {
            width: width as u32,
            height: height as u32,
            horizontal: 0,
            shift_bits: bpc,
        };
        let dims_x = MotionDims {
            width: width as u32,
            height: height as u32,
            horizontal: 1,
            shift_bits: 16,
        };
        let dims_y_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("motion-dims-y"),
            contents: bytemuck::bytes_of(&dims_y),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dims_x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("motion-dims-x"),
            contents: bytemuck::bytes_of(&dims_x),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let layout = self.motion_pipeline.get_bind_group_layout(0);
        let bg_y = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("motion-bg-y"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_y_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tmp_buf.as_entire_binding() },
            ],
        });
        let bg_x = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("motion-bg-x"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tmp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });
        MotionBlurSession {
            width,
            height,
            len_bytes,
            src_buf,
            _tmp_buf: tmp_buf,
            dst_buf,
            readback,
            dims_y_buf,
            dims_x_buf,
            bg_y,
            bg_x,
        }
    }

    /// Compute single-scale VIF score on GPU (`scale` in `0..4`, supporting 17/9/5/3-tap filters).
    pub fn compute_vif_scale_gpu(
        &self,
        ref_f32: &[f32],
        dist_f32: &[f32],
        width: usize,
        height: usize,
        scale: u32,
        gain_limit: f32,
    ) -> Result<f64> {
        let len = width * height;
        if ref_f32.len() != len || dist_f32.len() != len {
            return Err(VmafError::InvalidArg("vif plane size mismatch".into()));
        }
        let bytes = (len as u64) * 4;
        let mk_buf = |label: &str, data: Option<&[f32]>| match data {
            Some(d) => self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(d),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            None => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        };

        let ref_sq: Vec<f32> = ref_f32.iter().map(|&v| v * v).collect();
        let dist_sq: Vec<f32> = dist_f32.iter().map(|&v| v * v).collect();
        let ref_dist: Vec<f32> = ref_f32.iter().zip(dist_f32).map(|(&r, &d)| r * d).collect();

        let b_ref = mk_buf("vif-ref", Some(ref_f32));
        let b_dis = mk_buf("vif-dis", Some(dist_f32));
        let b_rsq = mk_buf("vif-rsq", Some(&ref_sq));
        let b_dsq = mk_buf("vif-dsq", Some(&dist_sq));
        let b_rd = mk_buf("vif-rd", Some(&ref_dist));
        let b_tmp = mk_buf("vif-tmp", None);

        let b_mu1 = mk_buf("vif-mu1", None);
        let b_mu2 = mk_buf("vif-mu2", None);
        let b_s1 = mk_buf("vif-s1", None);
        let b_s2 = mk_buf("vif-s2", None);
        let b_s12 = mk_buf("vif-s12", None);

        let h_params = VifBlurParams { width: width as u32, height: height as u32, horizontal: 1, scale };
        let v_params = VifBlurParams { width: width as u32, height: height as u32, horizontal: 0, scale };
        let h_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vif-h-params"),
            contents: bytemuck::bytes_of(&h_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let v_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vif-v-params"),
            contents: bytemuck::bytes_of(&v_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let blur_layout = self.vif_blur_pipeline.get_bind_group_layout(0);
        let gx = (width as u32).div_ceil(16);
        let gy = (height as u32).div_ceil(16);

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vif-enc"),
        });

        for (src, dst) in [(&b_ref, &b_mu1), (&b_dis, &b_mu2), (&b_rsq, &b_s1), (&b_dsq, &b_s2), (&b_rd, &b_s12)] {
            let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vif-bg-h"),
                layout: &blur_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: h_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_tmp.as_entire_binding() },
                ],
            });
            let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vif-bg-v"),
                layout: &blur_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: v_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: b_tmp.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.vif_blur_pipeline);
            pass.set_bind_group(0, &bg_h, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
            pass.set_bind_group(0, &bg_v, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        let num_groups = len.div_ceil(256) as u32;
        let out_bytes = (num_groups as u64) * 8;
        let r_params = VifReduceParams {
            len: len as u32,
            gain_limit: gain_limit.max(1.0),
            sigma_nsq: 2.0,
            _pad: 0,
        };
        let r_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vif-r-params"),
            contents: bytemuck::bytes_of(&r_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vif-nd-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vif-nd-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_r = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vif-bg-r"),
            layout: &self.vif_reduce_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: r_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_mu1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_mu2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_s1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_s2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: b_s12.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: out_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.vif_reduce_pipeline);
            pass.set_bind_group(0, &bg_r, &[]);
            pass.dispatch_workgroups(num_groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| VmafError::Io(e.to_string()))?
            .map_err(|e| VmafError::Io(e.to_string()))?;

        let data = slice.get_mapped_range();
        let pairs: &[[f32; 2]] = bytemuck::cast_slice(&data);
        let mut acc_num = 0.0f64;
        let mut acc_den = 0.0f64;
        for &[n, d] in pairs {
            acc_num += n as f64;
            acc_den += d as f64;
        }
        drop(data);
        readback.unmap();
        Ok(if acc_den == 0.0 { 1.0 } else { acc_num / acc_den })
    }

    /// Compute ADM scale 0 score on GPU (db2 DWT2 + `angle_flag` decoupling + CSF + `adm_cm`).
    pub fn compute_adm_scale0_gpu(
        &self,
        ref_f32: &[f32],
        dist_f32: &[f32],
        width: usize,
        height: usize,
        gain_limit: f32,
    ) -> Result<f64> {
        let len = width * height;
        let hw = width / 2;
        let hh = height / 2;
        let sub_len = hw * hh;
        if ref_f32.len() != len || dist_f32.len() != len || hw < 3 || hh < 3 {
            return Err(VmafError::InvalidArg("invalid ADM GPU plane size".into()));
        }

        // Exact Watson (1997) `dwt_quant_step` reciprocals for scale 0 (Y, 1080p, 3H).
        let r_dvr = 3.0 * 1080.0 * std::f64::consts::PI / 180.0;
        let rf = |theta: usize, amp: f64, g: f64| -> f32 {
            let temp = (2.0 * 0.401 * g / r_dvr).log10();
            let q = 2.0 * 0.495 * 10.0_f64.powf(0.466 * temp * temp) / amp;
            let _ = theta;
            (1.0 / q) as f32
        };
        let rf_hv = rf(1, 0.67234, 1.0);
        let rf_d = rf(2, 0.72709, 0.534);

        let mk_init = |label: &str, data: &[f32]| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let mk_empty = |label: &str, bytes: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        let b_ref = mk_init("adm-ref", ref_f32);
        let b_dis = mk_init("adm-dis", dist_f32);
        let h_bytes = (hw * height) as u64 * 4;
        let s_bytes = sub_len as u64 * 4;
        let v4_bytes = sub_len as u64 * 16;

        let b_lo = mk_empty("adm-lo", h_bytes);
        let b_hi = mk_empty("adm-hi", h_bytes);
        let b_rv = mk_empty("adm-rv", s_bytes);
        let b_rh = mk_empty("adm-rh", s_bytes);
        let b_rd = mk_empty("adm-rd", s_bytes);
        let b_dv = mk_empty("adm-dv", s_bytes);
        let b_dh = mk_empty("adm-dh", s_bytes);
        let b_dd = mk_empty("adm-dd", s_bytes);
        let b_dec_r = mk_empty("adm-dec-r", v4_bytes);
        let b_csf_a = mk_empty("adm-csf-a", v4_bytes);

        let h_dims = AdmDwtDims { a: width as u32, b: height as u32, c: hw as u32, _pad: 0 };
        let v_dims = AdmDwtDims { a: hw as u32, b: height as u32, c: hh as u32, _pad: 0 };
        let h_dims_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adm-h-dims"),
            contents: bytemuck::bytes_of(&h_dims),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let v_dims_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adm-v-dims"),
            contents: bytemuck::bytes_of(&v_dims),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("adm-enc"),
        });

        let dh_layout = self.adm_dwt_h_pipeline.get_bind_group_layout(0);
        let dv_layout = self.adm_dwt_v_pipeline.get_bind_group_layout(0);
        let gh_x = (hw as u32).div_ceil(16);
        let gh_y = (height as u32).div_ceil(16);
        let gv_y = (hh as u32).div_ceil(16);

        for (src, bv, bh, bd) in [(&b_ref, &b_rv, &b_rh, &b_rd), (&b_dis, &b_dv, &b_dh, &b_dd)] {
            let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("adm-bg-h"),
                layout: &dh_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: h_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_lo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b_hi.as_entire_binding() },
                ],
            });
            let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("adm-bg-v"),
                layout: &dv_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: v_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: b_lo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_hi.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: bv.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: bh.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: bd.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.adm_dwt_h_pipeline);
            pass.set_bind_group(0, &bg_h, &[]);
            pass.dispatch_workgroups(gh_x, gh_y, 1);
            pass.set_pipeline(&self.adm_dwt_v_pipeline);
            pass.set_bind_group(0, &bg_v, &[]);
            pass.dispatch_workgroups(gh_x, gv_y, 1);
        }

        let dec_params = AdmDecoupleParams {
            len: sub_len as u32,
            gain_limit: gain_limit.max(1.0),
            rf_hv,
            rf_d,
        };
        let dec_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adm-dec-p"),
            contents: bytemuck::bytes_of(&dec_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_dec = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("adm-bg-dec"),
            layout: &self.adm_decouple_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dec_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_rh.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_rv.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_rd.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_dh.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: b_dv.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_dd.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b_dec_r.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: b_csf_a.as_entire_binding() },
            ],
        });

        let left = (hw as f64 * 0.1 - 0.5).floor().max(1.0) as u32;
        let top = (hh as f64 * 0.1 - 0.5).floor().max(1.0) as u32;
        let right = (hw as i32 - left as i32).min(hw as i32 - 1).max(left as i32) as u32;
        let bottom = (hh as i32 - top as i32).min(hh as i32 - 1).max(top as i32) as u32;

        let cm_params = AdmCmParams {
            bw: hw as u32,
            bh: hh as u32,
            rf_hv,
            rf_d,
            left,
            right,
            top,
            bottom,
        };
        let cm_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adm-cm-p"),
            contents: bytemuck::bytes_of(&cm_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let num_groups = sub_len.div_ceil(256) as u32;
        let out_bytes = (num_groups as u64) * 8;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adm-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adm-rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_cm = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("adm-bg-cm"),
            layout: &self.adm_cm_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_rh.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_rv.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_rd.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_dec_r.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: b_csf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: out_buf.as_entire_binding() },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.adm_decouple_pipeline);
            pass.set_bind_group(0, &bg_dec, &[]);
            pass.dispatch_workgroups(num_groups, 1, 1);
            pass.set_pipeline(&self.adm_cm_pipeline);
            pass.set_bind_group(0, &bg_cm, &[]);
            pass.dispatch_workgroups(num_groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| VmafError::Io(e.to_string()))?
            .map_err(|e| VmafError::Io(e.to_string()))?;

        let data = slice.get_mapped_range();
        let pairs: &[[f32; 2]] = bytemuck::cast_slice(&data);
        let mut n3 = 0.0f64;
        let mut d3 = 0.0f64;
        for &[n, d] in pairs {
            n3 += n as f64;
            d3 += d as f64;
        }
        drop(data);
        readback.unmap();
        let n_s = n3.cbrt();
        let d_s = d3.cbrt();
        Ok(if d_s <= 1e-12 { 1.0 } else { (n_s / d_s).clamp(0.0, 1.0) })
    }

    /// Execute the 2-pass exact 5-tap separable Motion blur on GPU.
    /// Set `upload = false` and `readback_out = false` to measure pure GPU kernel throughput.
    pub fn run_motion_blur(
        &self,
        session: &MotionBlurSession,
        src_u32: &[u32],
        upload: bool,
        readback_out: bool,
    ) -> Result<Vec<u32>> {
        let _ = (&session.dims_y_buf, &session.dims_x_buf);
        if upload {
            self.queue.write_buffer(&session.src_buf, 0, bytemuck::cast_slice(src_u32));
        }
        let gx = (session.width as u32).div_ceil(16);
        let gy = (session.height as u32).div_ceil(16);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("motion-enc") });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.motion_pipeline);
            pass.set_bind_group(0, &session.bg_y, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
            pass.set_bind_group(0, &session.bg_x, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        if readback_out {
            encoder.copy_buffer_to_buffer(&session.dst_buf, 0, &session.readback, 0, session.len_bytes);
        }
        self.queue.submit(Some(encoder.finish()));

        if !readback_out {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            return Ok(Vec::new());
        }

        let slice = session.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| VmafError::Io(e.to_string()))?
            .map_err(|e| VmafError::Io(e.to_string()))?;

        let data = slice.get_mapped_range();
        let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        session.readback.unmap();
        Ok(out)
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Compute luma PSNR on GPU via parallel workgroup SSE reduction.
    pub fn compute_psnr_y(&self, ref_pic: &Picture, dist_pic: &Picture) -> Result<f64> {
        ref_pic.check_pair(dist_pic)?;
        let len = ref_pic.y.len();
        let ref_u32: Vec<u32> = ref_pic.y.iter().map(|&v| v as u32).collect();
        let dist_u32: Vec<u32> = dist_pic.y.iter().map(|&v| v as u32).collect();
        let num_groups = len.div_ceil(256) as u32;

        let params = PsNrParams {
            len: len as u32,
            _pad: [0; 3],
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("psnr-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let ref_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("psnr-ref"),
                contents: bytemuck::cast_slice(&ref_u32),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dist_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("psnr-dist"),
                contents: bytemuck::cast_slice(&dist_u32),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_bytes = (num_groups as u64) * 4;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psnr-sse-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psnr-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psnr-bg"),
            layout: &self.psnr_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ref_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dist_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("psnr-enc") });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.psnr_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(num_groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| VmafError::Io(e.to_string()))?
            .map_err(|e| VmafError::Io(e.to_string()))?;

        let data = slice.get_mapped_range();
        let partials: &[u32] = bytemuck::cast_slice(&data);
        let sse: u128 = partials.iter().map(|&v| v as u128).sum();
        drop(data);
        readback.unmap();

        let cap = default_max_psnr(ref_pic.bpc);
        if sse == 0 {
            return Ok(cap);
        }
        let peak = ref_pic.peak_value() as f64;
        let mse = (sse as f64) / (len as f64);
        Ok((10.0 * ((peak * peak) / mse).log10()).min(cap))
    }

    /// Compute a per-pixel CAMBI banding heatmap on GPU (normalized `[0.0, 1.0]`).
    pub fn compute_cambi_heatmap(&self, pic: &Picture) -> Result<Vec<f32>> {
        let shift = 10i32 - pic.bpc as i32;
        let luma_10b: Vec<u32> = pic
            .y
            .iter()
            .map(|&v| {
                if shift >= 0 {
                    ((v as u32) << shift as u32).min(1023)
                } else {
                    ((v as u32) >> (-shift) as u32).min(1023)
                }
            })
            .collect();

        let params = CambiParams {
            width: pic.width as u32,
            height: pic.height as u32,
            max_step: 4,
            _pad: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cambi-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cambi-src"),
                contents: bytemuck::cast_slice(&luma_10b),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_bytes = (luma_10b.len() as u64) * 4;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cambi-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cambi-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cambi-bg"),
            layout: &self.cambi_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cambi-enc") });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.cambi_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                (pic.width as u32).div_ceil(16),
                (pic.height as u32).div_ceil(16),
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| VmafError::Io(e.to_string()))?
            .map_err(|e| VmafError::Io(e.to_string()))?;

        let data = slice.get_mapped_range();
        let heatmap: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback.unmap();
        Ok(heatmap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_shaders_are_non_empty_and_contain_entry_points() {
        for s in [
            shaders::PSNR_SSE_WGSL,
            shaders::MOTION_BLUR_WGSL,
            shaders::CAMBI_HEATMAP_WGSL,
            shaders::VIF_BLUR_F32_WGSL,
            shaders::VIF_REDUCE_WGSL,
            shaders::ADM_DWT2_H_WGSL,
            shaders::ADM_DWT2_V_WGSL,
            shaders::ADM_DECOUPLE_CSF_WGSL,
            shaders::ADM_CM_REDUCE_WGSL,
        ] {
            assert!(s.contains("@compute"));
            assert!(s.contains("fn main"));
        }
    }
}
