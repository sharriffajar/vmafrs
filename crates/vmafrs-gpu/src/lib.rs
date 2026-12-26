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

/// Active `wgpu` device and queue handle.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    psnr_pipeline: wgpu::ComputePipeline,
    cambi_pipeline: wgpu::ComputePipeline,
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

        Ok(Self {
            device,
            queue,
            psnr_pipeline,
            cambi_pipeline,
            adapter_name,
        })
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
