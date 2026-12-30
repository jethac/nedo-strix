// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! Tier selection against the real adapter. The capability logic itself is
//! covered without a GPU by the unit tests in `src/gpu.rs`.

use nedo_core::parity::run_parity;
use nedo_core::{ComputeTier, NedoGpu, TierOptions, TierOverride};

const AUTO: TierOptions = TierOptions {
    tier_override: TierOverride::Auto,
    self_test: true,
};

#[test]
fn auto_selected_tier_passes_parity() {
    let gpu = NedoGpu::new_headless_with(AUTO).expect("GPU adapter");
    let report = run_parity(&gpu).expect("parity run");
    assert_eq!(report.steps.len(), 3);
    assert_eq!(report.failure(), None, "tier {:?}", gpu.tier);
}

#[test]
fn forced_f32_is_honoured_and_passes_parity() {
    let gpu = NedoGpu::new_headless_with(TierOptions {
        tier_override: TierOverride::ForceF32,
        self_test: true,
    })
    .expect("GPU adapter");
    assert_eq!(gpu.tier, ComputeTier::PortableF32);
    assert!(!gpu.features.contains(wgpu::Features::SHADER_F16));
    assert!(gpu.rejected_tiers.is_empty());
    assert_eq!(run_parity(&gpu).expect("parity run").failure(), None);
}

/// Fails the self-test of every tier above the floor and checks that selection
/// re-opens the device on each lower tier and ends on a working `f32` device.
#[test]
fn failed_self_test_falls_back_to_a_working_lower_tier() {
    let mut tested = Vec::new();
    let gpu = NedoGpu::new_headless_probed(AUTO, &mut |gpu| {
        tested.push(gpu.tier);
        Err("injected failure".to_string())
    })
    .expect("GPU adapter");
    assert_eq!(gpu.tier, ComputeTier::PortableF32);
    assert!(!tested.contains(&ComputeTier::PortableF32));
    let rejected: Vec<_> = gpu.rejected_tiers.iter().map(|r| r.tier).collect();
    assert_eq!(rejected, tested);
    assert_eq!(run_parity(&gpu).expect("parity run").failure(), None);
}

/// A device that only has the features of a lower tier must not be given a
/// higher one by `from_host`.
#[test]
fn from_host_respects_the_device_features() {
    let f32_gpu = NedoGpu::new_headless_with(TierOptions {
        tier_override: TierOverride::ForceF32,
        self_test: false,
    })
    .expect("GPU adapter");
    let device = (*f32_gpu.device).clone();
    let queue = (*f32_gpu.queue).clone();
    let host = NedoGpu::from_host_with(device, queue, AUTO);
    assert_eq!(host.tier, ComputeTier::PortableF32);
}
