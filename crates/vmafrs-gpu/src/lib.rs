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
    tmp_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    readback: wgpu::Buffer,
    dims_y_buf: wgpu::Buffer,
    dims_x_buf: wgpu::Buffer,
    bg_y: wgpu::BindGroup,
    bg_x: wgpu::BindGroup,
}

/// Active `wgpu` device and queue handle.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    psnr_pipeline: wgpu::ComputePipeline,
    cambi_pipeline: wgpu::ComputePipeline,
    motion_pipeline: wgpu::ComputePipeline,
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

        Ok(Self {
            device,
            queue,
            psnr_pipeline,
            cambi_pipeline,
            motion_pipeline,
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
            tmp_buf,
            dst_buf,
            readback,
            dims_y_buf,
            dims_x_buf,
            bg_y,
            bg_x,
        }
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
        ] {
            assert!(s.contains("@compute"));
            assert!(s.contains("fn main"));
        }
    }
}
