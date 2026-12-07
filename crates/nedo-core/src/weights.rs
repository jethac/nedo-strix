// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! Embedded Apache-2.0 pretrained NeDO weights (`checkpoints/2026-12-05.pt`).

use half::f16;

/// WMMA/F16-aligned matrix weights (115,200 `f16` elements = 230,400 bytes).
pub const WEIGHTS_F16_BYTES: &[u8] = include_bytes!("../assets/nedo_2026_12_05_f16.bin");

/// FP32 biases and LayerNorm gamma/beta vectors (1,568 `f32` elements = 6,272 bytes).
pub const VECS_F32_BYTES: &[u8] = include_bytes!("../assets/nedo_2026_12_05_vecs.bin");

/// Default initial step scale from `checkpoints/2026-12-05.pt` (`1e-4` m).
pub const INITIAL_SCALE: f32 = 1.0e-4;

/// Upcasts the embedded FP16 matrix blob to FP32 for the portable fallback tier.
pub fn weights_as_f32() -> Vec<f32> {
    WEIGHTS_F16_BYTES
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}
