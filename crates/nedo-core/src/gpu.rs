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
    /// Hardware WMMA / Tensor Cores (`VK_KHR_cooperative_matrix` 16×16×16 FP16→FP32)
    /// + `f16` + `subgroups` with B=64 (or B=32) cooperative vertex tiles.
    WmmaCoopMat,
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
            Self::WmmaCoopMat => "wmma-16x16x16 (RDNA 3.5 / Tensor Core cooperative matrix)",
            Self::F16Subgroup => "f16+subgroup (RDNA 3.5 / modern GPU fast path)",
            Self::F16 => "f16 (packed half-precision fast path)",
            Self::PortableF32 => "f32 (portable fallback)",
        }
    }

    pub fn uses_f16(self) -> bool {
        matches!(self, Self::WmmaCoopMat | Self::F16Subgroup | Self::F16)
    }

    pub fn tile_verts(self) -> u32 {
        match self {
            Self::WmmaCoopMat => 64,
            Self::F16Subgroup | Self::F16 => 32,
            Self::PortableF32 => 16,
        }
    }
}

/// Tier restriction requested through the environment.
///
/// A forced tier is used as-is and is never replaced by the start-up self-test,
/// so `NEDO_FORCE_F16=1` / `NEDO_FORCE_F32=1` can be used to inspect one tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierOverride {
    /// Pick the fastest tier the device can run.
    Auto,
    /// `NEDO_FORCE_F16=1`: never use the cooperative-matrix tier.
    MaxF16,
    /// `NEDO_FORCE_F32=1`: portable `f32` only.
    ForceF32,
}

impl TierOverride {
    /// `force_f32` wins when both flags are set.
    pub fn from_flags(force_f32: bool, force_f16: bool) -> Self {
        if force_f32 {
            Self::ForceF32
        } else if force_f16 {
            Self::MaxF16
        } else {
            Self::Auto
        }
    }

    pub fn from_env() -> Self {
        Self::from_flags(env_flag("NEDO_FORCE_F32"), env_flag("NEDO_FORCE_F16"))
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1" || v == "true")
}

/// How `NedoGpu` chooses its tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierOptions {
    pub tier_override: TierOverride,
    /// Run the parity self-test on each candidate tier and fall back to the next
    /// one when it fails. Only applies to `TierOverride::Auto`.
    pub self_test: bool,
}

impl TierOptions {
    /// `NEDO_FORCE_F32`, `NEDO_FORCE_F16` and `NEDO_SKIP_SELFTEST` from the environment.
    pub fn from_env() -> Self {
        Self {
            tier_override: TierOverride::from_env(),
            self_test: !env_flag("NEDO_SKIP_SELFTEST"),
        }
    }

    fn verifies(self) -> bool {
        self.self_test && self.tier_override == TierOverride::Auto
    }
}

/// The device properties tier selection depends on, separated from `wgpu`
/// handles so the selection logic can be tested without a GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCaps {
    pub shader_f16: bool,
    pub subgroup: bool,
    pub cooperative_matrix: bool,
    pub passthrough_shaders: bool,
    pub max_compute_workgroup_storage_size: u32,
    /// `(min, max)` subgroup size, or `None` when unknown (host-provided device).
    pub subgroup_size: Option<(u32, u32)>,
    /// Advertised cooperative-matrix configurations, or `None` when they cannot
    /// be queried (host-provided device).
    pub coop_matrix_props: Option<Vec<wgpu::CooperativeMatrixProperties>>,
}

impl DeviceCaps {
    fn from_features(
        features: wgpu::Features,
        max_compute_workgroup_storage_size: u32,
        subgroup_size: Option<(u32, u32)>,
        coop_matrix_props: Option<Vec<wgpu::CooperativeMatrixProperties>>,
    ) -> Self {
        Self {
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            subgroup: features.contains(wgpu::Features::SUBGROUP),
            cooperative_matrix: features
                .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            passthrough_shaders: features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
            max_compute_workgroup_storage_size,
            subgroup_size,
            coop_matrix_props,
        }
    }

    /// Whether the device advertises everything the WMMA kernels can be checked
    /// for up front. This is necessary, not sufficient: a driver can advertise
    /// all of it and still produce wrong results (issue #1), which only the
    /// parity self-test detects.
    pub fn advertises_wmma_16(&self) -> bool {
        // The kernels run 256 invocations per workgroup and only handle that
        // being split into 4 subgroups of 64 or 8 subgroups of 32.
        let subgroup_ok = self
            .subgroup_size
            .is_none_or(|(min, max)| min >= 32 && max <= 64);
        let config_ok = self.coop_matrix_props.as_ref().is_none_or(|props| {
            props.iter().any(|c| {
                c.m_size == 16
                    && c.n_size == 16
                    && c.k_size == 16
                    && c.ab_type == wgpu::CooperativeScalarType::F16
                    && c.cr_type == wgpu::CooperativeScalarType::F32
            })
        });
        self.shader_f16
            && self.subgroup
            && self.cooperative_matrix
            && self.passthrough_shaders
            && self.max_compute_workgroup_storage_size >= 32_768
            && subgroup_ok
            && config_ok
    }
}

/// Tiers the device advertises support for, fastest first. Always ends with
/// `PortableF32`.
pub fn candidate_tiers(caps: &DeviceCaps, tier_override: TierOverride) -> Vec<ComputeTier> {
    let mut tiers = Vec::with_capacity(4);
    if tier_override != TierOverride::ForceF32 {
        if tier_override == TierOverride::Auto && caps.advertises_wmma_16() {
            tiers.push(ComputeTier::WmmaCoopMat);
        }
        if caps.shader_f16 && caps.subgroup {
            tiers.push(ComputeTier::F16Subgroup);
        }
        if caps.shader_f16 {
            tiers.push(ComputeTier::F16);
        }
    }
    tiers.push(ComputeTier::PortableF32);
    tiers
}

/// A tier that was advertised but not used, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierRejection {
    pub tier: ComputeTier,
    pub reason: String,
}

/// Walks `candidates` fastest first and returns the first tier `probe` accepts,
/// together with the tiers it rejected. The last candidate is the floor: it is
/// returned without being probed, since there is nothing left to fall back to.
/// With `verify == false` the first candidate is returned unprobed.
pub fn select_tier<T>(
    candidates: &[ComputeTier],
    verify: bool,
    mut probe: impl FnMut(ComputeTier, bool) -> Result<T, String>,
) -> Result<(T, Vec<TierRejection>), String> {
    let mut rejected = Vec::new();
    for (i, &tier) in candidates.iter().enumerate() {
        let is_floor = i + 1 == candidates.len();
        let check = verify && !is_floor;
        match probe(tier, check) {
            Ok(v) => return Ok((v, rejected)),
            Err(reason) if verify && !is_floor => rejected.push(TierRejection { tier, reason }),
            Err(reason) => return Err(reason),
        }
    }
    Err("no compute tier candidates".to_string())
}

fn tier_features(tier: ComputeTier) -> wgpu::Features {
    match tier {
        ComputeTier::WmmaCoopMat => {
            wgpu::Features::SHADER_F16
                | wgpu::Features::SUBGROUP
                | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
                | wgpu::Features::PASSTHROUGH_SHADERS
        }
        ComputeTier::F16Subgroup => wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP,
        ComputeTier::F16 => wgpu::Features::SHADER_F16,
        ComputeTier::PortableF32 => wgpu::Features::empty(),
    }
}

fn warn_rejected(rejected: &[TierRejection], chosen: ComputeTier) {
    for r in rejected {
        eprintln!(
            "nedo-strix: tier '{}' is advertised by this device but failed the parity self-test \
             ({}); falling back",
            r.tier.name(),
            r.reason
        );
    }
    if !rejected.is_empty() {
        eprintln!("nedo-strix: using tier '{}'", chosen.name());
    }
}

/// Self-test outcome per adapter, so a process probes each adapter only once.
type SelectionCache = std::collections::HashMap<String, (ComputeTier, Vec<TierRejection>)>;
static SELECTION_CACHE: std::sync::Mutex<Option<SelectionCache>> = std::sync::Mutex::new(None);

/// Shared GPU handle owned by `nedo-core` or borrowed from an external `wgpu` host.
#[derive(Clone, Debug)]
pub struct NedoGpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: Option<wgpu::AdapterInfo>,
    pub tier: ComputeTier,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
    pub coop_matrix_props: Vec<wgpu::CooperativeMatrixProperties>,
    /// Faster tiers the device advertises that failed the parity self-test.
    pub rejected_tiers: Vec<TierRejection>,
}

impl NedoGpu {
    /// Creates a headless GPU device on the fastest `ComputeTier` that the adapter
    /// advertises and that passes the parity self-test (preferring Vulkan on
    /// Linux/Strix Halo and high-performance adapters). `NEDO_FORCE_F32=1` and
    /// `NEDO_FORCE_F16=1` restrict the tier; `NEDO_SKIP_SELFTEST=1` trusts the
    /// advertised capabilities.
    pub fn new_headless() -> Result<Self, NedoError> {
        Self::new_headless_with(TierOptions::from_env())
    }

    /// `new_headless` with explicit options instead of environment variables.
    pub fn new_headless_with(opts: TierOptions) -> Result<Self, NedoError> {
        let mut parity = |gpu: &NedoGpu| {
            crate::parity::run_parity(gpu)
                .map_err(|e| e.to_string())?
                .failure()
                .map_or(Ok(()), Err)
        };
        Self::open_headless(opts, &mut parity, true)
    }

    /// `new_headless_with` using `self_test` in place of the parity self-test
    /// (for exercising the fallback path). The outcome is not cached.
    #[doc(hidden)]
    pub fn new_headless_probed(
        opts: TierOptions,
        self_test: &mut dyn FnMut(&NedoGpu) -> Result<(), String>,
    ) -> Result<Self, NedoError> {
        Self::open_headless(opts, self_test, false)
    }

    fn open_headless(
        opts: TierOptions,
        self_test: &mut dyn FnMut(&NedoGpu) -> Result<(), String>,
        use_cache: bool,
    ) -> Result<Self, NedoError> {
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
        let coop_matrix_props = if avail.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
            adapter.cooperative_matrix_properties()
        } else {
            Vec::new()
        };
        let caps = DeviceCaps::from_features(
            avail,
            adapter_limits.max_compute_workgroup_storage_size,
            Some((info.subgroup_min_size, info.subgroup_max_size)),
            Some(coop_matrix_props.clone()),
        );
        let candidates = candidate_tiers(&caps, opts.tier_override);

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

        let open = |tier: ComputeTier| -> Result<Self, NedoError> {
            let mut req_features = tier_features(tier);
            let exp_features = if tier == ComputeTier::WmmaCoopMat {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            };
            if avail.contains(wgpu::Features::TIMESTAMP_QUERY) {
                req_features |= wgpu::Features::TIMESTAMP_QUERY;
            }
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("nedo-strix"),
                    required_features: req_features,
                    required_limits: req_limits.clone(),
                    experimental_features: exp_features,
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::default(),
                }))
                .map_err(|e| {
                    NedoError::Device(format!("{} ({:?}): {e}", info.name, info.backend))
                })?;
            Ok(Self {
                device: Arc::new(device),
                queue: Arc::new(queue),
                adapter_info: Some(info.clone()),
                tier,
                limits: req_limits.clone(),
                features: req_features,
                coop_matrix_props: coop_matrix_props.clone(),
                rejected_tiers: Vec::new(),
            })
        };

        if !opts.verifies() {
            return open(candidates[0]);
        }

        let select = |self_test: &mut dyn FnMut(&NedoGpu) -> Result<(), String>| {
            select_tier(&candidates, true, |tier, check| {
                let gpu = open(tier).map_err(|e| e.to_string())?;
                if check {
                    self_test(&gpu)?;
                }
                Ok(gpu)
            })
            .map_err(NedoError::Device)
        };
        if !use_cache {
            let (mut gpu, rejected) = select(self_test)?;
            gpu.rejected_tiers = rejected;
            return Ok(gpu);
        }

        // One self-test per adapter per process; later callers reuse the outcome.
        let key = format!(
            "{:?}/{:#x}/{:#x}/{}/{}/{}",
            info.backend, info.vendor, info.device, info.name, info.driver, info.driver_info
        );
        let mut cache = SELECTION_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let cache = cache.get_or_insert_with(SelectionCache::new);
        if let Some((tier, rejected)) = cache.get(&key) {
            let mut gpu = open(*tier)?;
            gpu.rejected_tiers = rejected.clone();
            return Ok(gpu);
        }
        let (mut gpu, rejected) = select(self_test)?;
        warn_rejected(&rejected, gpu.tier);
        cache.insert(key, (gpu.tier, rejected.clone()));
        gpu.rejected_tiers = rejected;
        Ok(gpu)
    }

    /// Wraps an externally owned `wgpu::Device` and `wgpu::Queue` (zero-copy host interop).
    ///
    /// The tier is limited to what the device was created with. Cooperative-matrix
    /// configurations and subgroup sizes cannot be queried from a device, so the
    /// parity self-test is what guards the faster tiers here.
    pub fn from_host(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self::from_host_with(device, queue, TierOptions::from_env())
    }

    /// `from_host` with explicit options instead of environment variables.
    pub fn from_host_with(device: wgpu::Device, queue: wgpu::Queue, opts: TierOptions) -> Self {
        let features = device.features();
        let limits = device.limits();
        let caps = DeviceCaps::from_features(
            features,
            limits.max_compute_workgroup_storage_size,
            None,
            None,
        );
        let candidates = candidate_tiers(&caps, opts.tier_override);
        let mut gpu = Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info: None,
            tier: candidates[0],
            limits,
            features,
            coop_matrix_props: Vec::new(),
            rejected_tiers: Vec::new(),
        };
        let selected = select_tier(&candidates, opts.verifies(), |tier, check| {
            if check {
                let mut probe = gpu.clone();
                probe.tier = tier;
                crate::parity::run_parity(&probe)
                    .map_err(|e| e.to_string())?
                    .failure()
                    .map_or(Ok(()), Err)?;
            }
            Ok(tier)
        });
        // The floor tier is never probed, so selection cannot fail here.
        if let Ok((tier, rejected)) = selected {
            warn_rejected(&rejected, tier);
            gpu.tier = tier;
            gpu.rejected_tiers = rejected;
        }
        gpu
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

#[cfg(test)]
mod tests {
    use super::*;
    use ComputeTier::{F16, F16Subgroup, PortableF32, WmmaCoopMat};
    use wgpu::CooperativeScalarType as S;

    fn coop(m: u32, n: u32, k: u32, ab: S, cr: S, sat: bool) -> wgpu::CooperativeMatrixProperties {
        wgpu::CooperativeMatrixProperties {
            m_size: m,
            n_size: n,
            k_size: k,
            ab_type: ab,
            cr_type: cr,
            saturating_accumulation: sat,
        }
    }

    /// Radeon 8060S (RADV STRIX_HALO): the reference WMMA device.
    fn strix_halo() -> DeviceCaps {
        DeviceCaps {
            shader_f16: true,
            subgroup: true,
            cooperative_matrix: true,
            passthrough_shaders: true,
            max_compute_workgroup_storage_size: 65_536,
            subgroup_size: Some((32, 64)),
            coop_matrix_props: Some(vec![
                coop(16, 16, 16, S::F16, S::F16, false),
                coop(16, 16, 16, S::F16, S::F32, false),
            ]),
        }
    }

    /// The device from issue #1, as printed by `nedo-cli info`: RX 6900 XT
    /// (RDNA 2), Windows driver, Vulkan.
    fn rx_6900_xt_issue_1() -> DeviceCaps {
        DeviceCaps {
            shader_f16: true,
            subgroup: true,
            cooperative_matrix: true,
            passthrough_shaders: true,
            max_compute_workgroup_storage_size: 32_768,
            subgroup_size: Some((32, 64)),
            coop_matrix_props: Some(vec![
                coop(16, 16, 16, S::F16, S::F32, false),
                coop(16, 16, 16, S::F16, S::F16, false),
                coop(16, 16, 16, S::F16, S::F16, true),
            ]),
        }
    }

    /// Radeon Pro WX 8200 (RADV VEGA10): f16 and subgroups, no cooperative matrix.
    fn vega10() -> DeviceCaps {
        DeviceCaps {
            shader_f16: true,
            subgroup: true,
            cooperative_matrix: false,
            passthrough_shaders: false,
            max_compute_workgroup_storage_size: 65_536,
            subgroup_size: Some((64, 64)),
            coop_matrix_props: Some(Vec::new()),
        }
    }

    /// Parity outcomes the issue #1 reporter measured, as a self-test stand-in.
    fn issue_1_parity(tier: ComputeTier) -> Result<(), String> {
        use crate::parity::{ParityReport, ParityStep};
        let step = match tier {
            WmmaCoopMat => (3.995e0, 1.003e0, 2.701e-4),
            F16Subgroup => (6.599e-3, 2.761e-2, 7.988e-6),
            PortableF32 => (6.723e-4, 3.280e-3, 6.464e-7),
            F16 => unreachable!("not measured by the reporter"),
        };
        let report = ParityReport {
            tier,
            steps: vec![ParityStep {
                max_ls_err: step.0,
                max_dir_err: step.1,
                max_upd_err: step.2,
            }],
            gpu_error: None,
        };
        report.failure().map_or(Ok(()), Err)
    }

    /// Runs selection with `self_test`, recording which tiers were self-tested.
    fn select(
        caps: &DeviceCaps,
        opts: TierOptions,
        mut self_test: impl FnMut(ComputeTier) -> Result<(), String>,
    ) -> (ComputeTier, Vec<ComputeTier>, Vec<ComputeTier>) {
        let mut tested = Vec::new();
        let candidates = candidate_tiers(caps, opts.tier_override);
        let (tier, rejected) = select_tier(&candidates, opts.verifies(), |tier, check| {
            if check {
                tested.push(tier);
                self_test(tier)?;
            }
            Ok(tier)
        })
        .unwrap();
        (tier, tested, rejected.iter().map(|r| r.tier).collect())
    }

    const AUTO: TierOptions = TierOptions {
        tier_override: TierOverride::Auto,
        self_test: true,
    };

    #[test]
    fn strix_halo_keeps_wmma() {
        let caps = strix_halo();
        assert_eq!(
            candidate_tiers(&caps, TierOverride::Auto),
            [WmmaCoopMat, F16Subgroup, F16, PortableF32]
        );
        let (tier, tested, rejected) = select(&caps, AUTO, |_| Ok(()));
        assert_eq!(tier, WmmaCoopMat);
        assert_eq!(tested, [WmmaCoopMat]);
        assert!(rejected.is_empty());
    }

    #[test]
    fn issue_1_card_advertises_wmma_but_self_test_rejects_it() {
        let caps = rx_6900_xt_issue_1();
        // Nothing the device advertises separates it from a WMMA-capable one.
        assert!(caps.advertises_wmma_16());

        // The reporter did not measure the plain f16 tier; cover both outcomes.
        let (tier, tested, rejected) = select(&caps, AUTO, |t| match t {
            F16 => Err("direction mismatch on step 0".into()),
            t => issue_1_parity(t),
        });
        assert_eq!(tier, PortableF32);
        // The f32 floor is not self-tested.
        assert_eq!(tested, [WmmaCoopMat, F16Subgroup, F16]);
        assert_eq!(rejected, [WmmaCoopMat, F16Subgroup, F16]);

        let (tier, _, rejected) = select(&caps, AUTO, |t| match t {
            F16 => Ok(()),
            t => issue_1_parity(t),
        });
        assert_eq!(tier, F16);
        assert_eq!(rejected, [WmmaCoopMat, F16Subgroup]);
    }

    #[test]
    fn issue_1_card_without_self_test_reproduces_the_bug() {
        let opts = TierOptions {
            self_test: false,
            ..AUTO
        };
        let (tier, tested, _) = select(&rx_6900_xt_issue_1(), opts, issue_1_parity);
        assert_eq!(tier, WmmaCoopMat);
        assert!(tested.is_empty());
    }

    #[test]
    fn rejection_reason_is_recorded() {
        let candidates = candidate_tiers(&rx_6900_xt_issue_1(), TierOverride::Auto);
        let (tier, rejected) = select_tier(&candidates, true, |tier, check| {
            if check && tier != F16 {
                issue_1_parity(tier)?;
            }
            Ok(tier)
        })
        .unwrap();
        assert_eq!(tier, F16);
        assert_eq!(rejected[0].tier, WmmaCoopMat);
        assert!(rejected[0].reason.starts_with("log_scale mismatch on step 0"));
        assert!(rejected[1].reason.starts_with("direction mismatch on step 0"));
    }

    #[test]
    fn forced_tiers_are_never_self_tested_or_replaced() {
        for caps in [strix_halo(), rx_6900_xt_issue_1(), vega10()] {
            let f32_only = TierOptions {
                tier_override: TierOverride::ForceF32,
                self_test: true,
            };
            assert_eq!(candidate_tiers(&caps, TierOverride::ForceF32), [PortableF32]);
            let (tier, tested, _) = select(&caps, f32_only, |_| Err("fail".into()));
            assert_eq!(tier, PortableF32);
            assert!(tested.is_empty());

            let max_f16 = TierOptions {
                tier_override: TierOverride::MaxF16,
                self_test: true,
            };
            assert_eq!(
                candidate_tiers(&caps, TierOverride::MaxF16),
                [F16Subgroup, F16, PortableF32]
            );
            let (tier, tested, _) = select(&caps, max_f16, |_| Err("fail".into()));
            assert_eq!(tier, F16Subgroup);
            assert!(tested.is_empty());
        }
    }

    #[test]
    fn override_flags() {
        assert_eq!(TierOverride::from_flags(false, false), TierOverride::Auto);
        assert_eq!(TierOverride::from_flags(false, true), TierOverride::MaxF16);
        assert_eq!(TierOverride::from_flags(true, false), TierOverride::ForceF32);
        assert_eq!(TierOverride::from_flags(true, true), TierOverride::ForceF32);
    }

    #[test]
    fn devices_without_the_fast_features_get_lower_tiers() {
        assert_eq!(
            candidate_tiers(&vega10(), TierOverride::Auto),
            [F16Subgroup, F16, PortableF32]
        );
        let no_subgroup = DeviceCaps {
            subgroup: false,
            ..vega10()
        };
        assert_eq!(candidate_tiers(&no_subgroup, TierOverride::Auto), [F16, PortableF32]);
        let baseline = DeviceCaps {
            shader_f16: false,
            ..vega10()
        };
        assert_eq!(candidate_tiers(&baseline, TierOverride::Auto), [PortableF32]);
        // The only candidate is the floor, which is used without a self-test.
        let (tier, tested, _) = select(&baseline, AUTO, |_| Err("fail".into()));
        assert_eq!(tier, PortableF32);
        assert!(tested.is_empty());
    }

    #[test]
    fn wmma_needs_every_advertised_requirement() {
        let base = strix_halo();
        assert!(base.advertises_wmma_16());
        let without = |edit: fn(&mut DeviceCaps)| {
            let mut caps = base.clone();
            edit(&mut caps);
            caps.advertises_wmma_16()
        };
        assert!(!without(|c| c.shader_f16 = false));
        assert!(!without(|c| c.subgroup = false));
        assert!(!without(|c| c.cooperative_matrix = false));
        assert!(!without(|c| c.passthrough_shaders = false));
        assert!(!without(|c| c.max_compute_workgroup_storage_size = 32_767));
        assert!(without(|c| c.max_compute_workgroup_storage_size = 32_768));
        // 256 invocations must split into 4 or 8 subgroups.
        assert!(!without(|c| c.subgroup_size = Some((16, 64))));
        assert!(!without(|c| c.subgroup_size = Some((32, 128))));
        assert!(without(|c| c.subgroup_size = Some((32, 32))));
        assert!(without(|c| c.subgroup_size = Some((64, 64))));
        // Extension present, but not the 16x16x16 F16 -> F32 configuration.
        assert!(!without(|c| c.coop_matrix_props = Some(Vec::new())));
        assert!(!without(|c| {
            c.coop_matrix_props = Some(vec![
                coop(16, 16, 16, S::F16, S::F16, false),
                coop(16, 8, 16, S::F16, S::F32, false),
                coop(8, 8, 8, S::F16, S::F32, false),
                coop(16, 16, 16, S::F32, S::F32, false),
                coop(16, 16, 16, S::I32, S::I32, false),
            ])
        }));
        // Host devices cannot report sizes or configurations; the self-test decides.
        assert!(without(|c| {
            c.subgroup_size = None;
            c.coop_matrix_props = None;
        }));
    }

    #[test]
    fn failing_floor_is_an_error_only_when_it_cannot_open() {
        let r = select_tier(&[F16, PortableF32], true, |tier, _| {
            if tier == PortableF32 { Err("device lost".to_string()) } else { Err("bad".to_string()) }
        });
        assert_eq!(r.map(|(t, _): (ComputeTier, _)| t), Err("device lost".to_string()));
    }
}
