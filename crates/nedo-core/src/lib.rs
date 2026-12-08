// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! `nedo-core`: Standalone Apache-2.0 GPU Neural Deformable Optimizer (NeDO)
//! optimized for AMD Strix Halo (RDNA 3.5 / Radeon 8060S) and Vulkan/wgpu.

pub mod gpu;
pub mod mesh;
pub mod solver;
pub mod weights;

pub use gpu::{ComputeTier, NedoError, NedoGpu};
pub use mesh::{
    ClothMaterial, ColliderMesh, CompliantAttachment, InitMode, Problem, RestAngle, SeamSample,
    SimConfig, Spring, TetMaterial, Topology, lumped_cloth_masses,
};
pub use solver::{NedoSolver, StepProfile, StepStats};
