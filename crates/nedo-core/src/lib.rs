// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! `nedo-core`: Standalone Apache-2.0 GPU Neural Deformable Optimizer (NeDO)
//! optimized for AMD Strix Halo (RDNA 3.5 / Radeon 8060S) and Vulkan/wgpu.

pub mod gpu;
pub mod mesh;
pub mod parity;
pub mod solver;
pub mod weights;

pub use gpu::{
    ComputeTier, DeviceCaps, NedoError, NedoGpu, TierOptions, TierOverride, TierRejection,
    candidate_tiers, select_tier,
};
pub use mesh::{
    ClothMaterial, ColliderMesh, CompliantAttachment, CordSegment, CreaseRule, InitMode, Problem,
    RestAngle, RodBend, SeamSample, SimConfig, SlidingCord, Spring, SpringResponse, TetMaterial,
    Topology, lumped_cloth_masses,
};
pub use solver::{NedoChunkKind, NedoOp, NedoSolver, NedoStepChunk, StepProfile, StepStats};
