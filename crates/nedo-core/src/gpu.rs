// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! GPU device discovery and hardware tier selection (RDNA 3.5 F16 + Subgroups -> Portable F32).

use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum NedoError {
    #[error("no suitable GPU adapter available: {0}")]
    NoAdapter(String),
    #[error("GPU device creation failed: {0}")]
    Device(String),
    #[error("invalid mesh or problem: {0}")]
    InvalidInput(String),
    #[error("GPU buffer readback failed: {0}")]
    Readback(String),
}

/// Hardware compute tier automatically chosen for the active GPU adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeTier {
    /// Native `f16` (`vec4<f16>` / RDNA 3.5 packed `v_pk_fma_f16`) + `subgroups`
    /// (`subgroupAdd`/`subgroupMax`) + B=32 cooperative tiles.
    F16Subgroup,
    /// Native `f16` (`vec4<f16>`) + B=32 cooperative tiles without subgroup ops.
    F16,
    /// Portable FP32 fallback (works on every WebGPU/Vulkan/DX12/Metal adapter).
    PortableF32,
}

impl ComputeTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16Subgroup => "f16+subgroup (RDNA 3.5 / modern GPU fast path)",
            Self::F16 => "f16 (packed half-precision fast path)",
            Self::PortableF32 => "f32 (portable fallback)",
        }
    }

    pub fn uses_f16(self) -> bool {
        matches!(self, Self::F16Subgroup | Self::F16)
    }

    pub fn tile_verts(self) -> u32 {
        if self.uses_f16() { 32 } else { 16 }
    }
}

/// Shared GPU handle owned by `nedo-core` or borrowed from a host (`atelier-engine-nedo`).
#[derive(Clone, Debug)]
pub struct NedoGpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: Option<wgpu::AdapterInfo>,
    pub tier: ComputeTier,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
}

impl NedoGpu {
    /// Creates a headless GPU device enabling the highest supported `ComputeTier`
    /// (preferring Vulkan on Linux/Strix Halo and high-performance adapters).
    pub fn new_headless() -> Result<Self, NedoError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| NedoError::NoAdapter(e.to_string()))?;

        let info = adapter.get_info();
        let avail = adapter.features();
        let adapter_limits = adapter.limits();

        let force_f32 = std::env::var("NEDO_FORCE_F32").is_ok_and(|v| v == "1" || v == "true");
        let has_f16 = !force_f32 && avail.contains(wgpu::Features::SHADER_F16);
        let has_sub = !force_f32 && avail.contains(wgpu::Features::SUBGROUP);

        let mut req_features = wgpu::Features::empty();
        let tier = if has_f16 && has_sub {
            req_features |= wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP;
            ComputeTier::F16Subgroup
        } else if has_f16 {
            req_features |= wgpu::Features::SHADER_F16;
            ComputeTier::F16
        } else {
            ComputeTier::PortableF32
        };

        let req_limits = wgpu::Limits {
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .min(65536),
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(1024 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(2 * 1024 * 1024 * 1024),
            ..wgpu::Limits::default()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nedo-strix"),
            required_features: req_features,
            required_limits: req_limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
        }))
        .map_err(|e| NedoError::Device(format!("{} ({:?}): {e}", info.name, info.backend)))?;

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info: Some(info),
            tier,
            limits: req_limits,
            features: req_features,
        })
    }

    /// Wraps an externally owned `wgpu::Device` and `wgpu::Queue` (zero-copy host interop).
    pub fn from_host(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let features = device.features();
        let limits = device.limits();
        let force_f32 = std::env::var("NEDO_FORCE_F32").is_ok_and(|v| v == "1" || v == "true");
        let tier = if !force_f32
            && features.contains(wgpu::Features::SHADER_F16)
            && features.contains(wgpu::Features::SUBGROUP)
        {
            ComputeTier::F16Subgroup
        } else if !force_f32 && features.contains(wgpu::Features::SHADER_F16) {
            ComputeTier::F16
        } else {
            ComputeTier::PortableF32
        };
        Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info: None,
            tier,
            limits,
            features,
        }
    }

    /// Reads back a `Pod` slice synchronously from a GPU storage buffer.
    pub fn read_pod<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer) -> Result<Vec<T>, NedoError> {
        let size = buf.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nedo-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nedo-readback-enc"),
            });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| NedoError::Readback(e.to_string()))?
            .map_err(|e| NedoError::Readback(e.to_string()))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| NedoError::Readback(e.to_string()))?;
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Blocks until all submitted GPU work completes (for accurate wall-clock benchmarking).
    pub fn sync(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}
