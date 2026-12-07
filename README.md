# nedo-strix

Standalone **Apache-2.0** Rust + Vulkan/`wgpu` implementation of **Neural Deformable Optimizer (NeDO)** (Zhou, Zhou, Cao, Macklin, Chen, 2026), optimized for **AMD Strix Halo (RDNA 3.5 / Radeon 8060S, 128 GB unified LPDDR5X)** and cross-vendor modern GPUs.

## Highlights

- **Native RDNA 3.5 Fast Path (`ComputeTier::F16Subgroup`):**
  - `enable f16;` packed `vec4<f16>` FMA (`v_pk_fma_f16`) with **`B = 32` cooperative vertex tiles** per workgroup (`12.6 KiB` LDS) — 8× higher weight-cache reuse than naive tiles.
  - Subgroup-size-agnostic `subgroupAdd` / `subgroupMax` cutting LayerNorm & RMS barriers by 3.5× on both RDNA 3.5 `wave64` and NVIDIA `warp32`.
  - Chunked `4×96` fused `96 → 384 (GELU) → 96` MLP entirely inside LDS (**zero VRAM/LPDDR5X spill**).
  - Embedded `225 KiB` WMMA/F16-aligned weights (`checkpoints/2026-12-05.pt`, Apache-2.0) stay 100% cache-resident in RDNA 3.5 MALL/L2.
  - Automatic `PortableF32` fallback (`NEDO_FORCE_F32=1` to force) + TDR-safe chunked command submissions.
- **Full Standalone Physics & Collision (zero proprietary dependencies):**
  - Cloth elasticity: isotropic StVK and **exact orthotropic `C2D` plane-stress + Choi–Ko post-buckling + Rayleigh damping**.
  - Directional discrete dihedral hinge bending (`B(ψ) · L₀ / Aₑ`) + damping.
  - Volumetric **Stable Neo-Hookean tetrahedra**.
  - Lock-free per-vertex CSR constraints: springs, **barycentric seams with activation ramps**, compliant attachments.
  - GPU spatial-hash VT self-contact (repulsion + Coulomb friction) + body collider contact (normal damping + friction) + **Divide-and-Truncate (DAT)** separating-plane projection.

## Measured Benchmarks (AMD Strix Halo — Radeon 8060S, RADV Mesa 26.2.5)

| Workload | Strix Halo `f16+subgroup` (`B=32`) | Strix Halo `f32` (`B=16`) | Speedup | Residual RMS |
|---|---:|---:|---:|---:|
| 45.4K tris (no-SC, 5 it, `h=1/300`) | **7.64 ms/step** (26.2 eff. FPS) | 17.35 ms/step | **2.27×** | `1.84e-3` |
| 45.4K tris (SC+DAT+VT, 5 it, `h=1/300`) | **7.76 ms/step** (25.8 eff. FPS) | 17.01 ms/step | **2.19×** | `1.71e-3` |
| 45.4K tris (SC+DAT+VT, 10 it, `h=1/300`) | **15.70 ms/step** (12.7 eff. FPS) | 34.99 ms/step | **2.23×** | `4.00e-4` |
| 45.4K tris (SC+DAT+VT, 20 it, `h=1/300`) | **32.13 ms/step** (6.2 eff. FPS) | 71.39 ms/step | **2.22×** | `7.81e-5` |
| 100:1 mixed 1K verts (15 it) | **4.64 ms/step** | 4.58 ms/step | 0.99× | `5.82e-2` |
| Volumetric 6K tets (15 it) | **4.63 ms/step** | 4.69 ms/step | 1.01× | `3.10e-3` |
| 2-layer DAT sphere (10 it, `r=0.20m`) | **4.90 ms/step** (`min_r=0.1989m`) | 4.82 ms/step | 0.98× | `8.55e-2` |
| Couture 150K verts / 300K tris (10 it) | **113.48 ms/step** | 227.78 ms/step | **2.01×** | `9.89e-4` |

3-step PyTorch numerical parity (`checkpoints/2026-12-05.pt`):
- `f16+subgroup`: `max_upd_err <= 4.80e-6`
- `f32`: `max_upd_err <= 6.46e-7`

## Quick Start

```bash
cargo test -- --nocapture
cargo run --release -p nedo-cli -- info
cargo run --release -p nedo-cli -- parity
cargo run --release -p nedo-cli -- bench --steps 30
```
