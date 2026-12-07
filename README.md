# nedo-strix

Standalone **Apache-2.0** Rust + Vulkan/`wgpu` implementation of **Neural Deformable Optimizer (NeDO)** (Zhou, Zhou, Cao, Macklin, Chen, 2026), engineered for **AMD Strix Halo (RDNA 3.5 / Radeon 8060S, 128 GB unified LPDDR5X)** and cross-vendor modern GPUs.

## Highlights

- **3-Tier Automatic GPU Dispatch (`WMMA 16×16×16` → `f16+subgroup` → `f32`):**
  - **Tier 0 (`ComputeTier::WmmaCoopMat`, automatic on RDNA 3.5 & NVIDIA Tensor Cores):**
    - Hand-tuned GLSL 460 `GL_KHR_cooperative_matrix` (`16×16×16 FP16 → FP32`) SPIR-V kernels with **`B = 64` cooperative vertex tiles**, `K_STEP = 32` coalesced 128-bit `uvec4` weight slabs (`uint16BitsToHalf`), `stride = 0` bias broadcast, in-register residual / `SiLU` / Padé-tanh `GELU`, and 4-thread `subgroupShuffleXor` LayerNorm.
    - Reuses `smem_h` as the chunked `4×96` MLP & direction-head scratch buffer, keeping total LDS at **`30.375 KiB` (`< 32 KiB`)** to unlock **2 concurrent `B = 64` workgroups per RDNA 3.5 CU** with zero VRAM/LPDDR5X spill.
    - Embedded `225 KiB` WMMA/F16-aligned weights (`checkpoints/2026-12-05.pt`, Apache-2.0) stay 100% resident in L2/MALL cache.
  - **Tier 1 (`ComputeTier::F16Subgroup`, `NEDO_FORCE_F16=1`):** Packed `vec4<f16>` FMA (`v_pk_fma_f16`) + `B = 32` tiles + `subgroupAdd`/`subgroupMax`.
  - **Tier 2 (`ComputeTier::PortableF32`, `NEDO_FORCE_F32=1`):** Portable WebGPU-baseline `f32` fallback.
  - Hardware `TIMESTAMP_QUERY` GPU stage profiler (`nedo-cli profile`) and TDR-safe chunked command submissions.
- **Full Standalone Physics & Collision (zero proprietary dependencies):**
  - Cloth elasticity: isotropic StVK and **exact orthotropic `C2D` plane-stress + Choi–Ko post-buckling + Rayleigh damping** + per-triangle normal **pressure loads**.
  - Directional discrete dihedral hinge bending (`B(ψ) · L₀ / Aₑ`) + damping (`inverseSqrt`-accelerated).
  - Volumetric **Stable Neo-Hookean tetrahedra**.
  - Lock-free per-vertex CSR constraints: springs, **barycentric seams with activation ramps**, compliant attachments, and live target/collider/pin updates.
  - GPU spatial-hash **VT + strict-interior Edge–Edge (EE) self-contact** (`BUCKET_CAP = 48`, C¹ barrier + normal contact damping, canonical cell deduplication), **per-solid Baerentzen–Aanaes CSG-union SDF hashed body colliders** (supporting keyframed & LBS-skinned dynamic bodies), regularized Coulomb friction, and **Divide-and-Truncate (DAT)** separating-plane projection with physical thickness clearance.

## Measured Benchmarks (AMD Strix Halo vs NVIDIA RTX 5060 Ti)

| Workload | Strix Halo `WMMA` (`B=64`) | RTX 5060 Ti `WMMA` (`B=64`) | Strix `f16+sg` (`B=32`) | Strix `f32` (`B=16`) | Speedup (`WMMA` vs `f32`) |
|---|---:|---:|---:|---:|---:|
| 45.4K tris (no-SC, 5 it, `h=1/300`) | **3.455 ms** (57.89 eff. FPS) | 3.773 ms (53.01 FPS) | 5.992 ms | 17.194 ms | **4.98×** |
| 45.4K tris (SC+DAT+VT+EE, 5 it) | **4.107 ms** (48.70 eff. FPS) | 4.276 ms (46.77 FPS) | 6.271 ms | 16.171 ms | **3.94×** |
| 45.4K tris (SC+DAT+VT+EE, 10 it) | **8.134 ms** (24.59 eff. FPS) | 9.024 ms (22.16 FPS) | 12.822 ms | 34.545 ms | **4.25×** |
| 45.4K tris (SC+DAT+VT+EE, 20 it) | **16.055 ms** (12.46 eff. FPS) | 16.732 ms (11.95 FPS) | 32.816 ms | 70.684 ms | **4.40×** |
| 100:1 mixed 1K verts (15 it) | **1.576 ms** | 1.682 ms | 4.099 ms | 4.435 ms | **2.81×** |
| Volumetric 6K tets (15 it) | **1.657 ms** | 1.698 ms | 4.689 ms | 5.042 ms | **3.04×** |
| 2-layer DAT sphere (10 it, `r=0.20m`) | **3.059 ms** (`res_rms=4.68e-2`) | 2.994 ms | 4.703 ms | 4.939 ms | **1.61×** |
| Couture 150K verts / 300K tris (10 it) | **49.674 ms** | 46.405 ms | 114.313 ms | 201.989 ms | **4.07×** |

Measured on **AMD Radeon 8060S Graphics (RADV STRIX_HALO, Mesa 26.2.5)** vs **NVIDIA GeForce RTX 5060 Ti (Vulkan)** with full `BUCKET_CAP = 48` VT+EE self-contact & DAT thickness clearance. On `45.4K tris (SC+DAT, 5 it)`, Strix Halo `WMMA` outperforms RTX 5060 Ti (`4.11 ms` vs `4.28 ms`), is **30.9× faster** than Apple M1 `NeDO-Metal` (`127 ms`), and is within **1.33×** of RTX 4090 CUDA (`3.08 ms`).

3-step PyTorch numerical parity (`checkpoints/2026-12-05.pt`):
- `wmma-16x16x16` (FP16×FP16→FP32 acc): **`max_upd_err <= 8.81e-7`** (Strix Halo) / **`<= 1.06e-6`** (RTX 5060 Ti)
- `f16+subgroup`: `max_upd_err <= 4.80e-6`
- `f32`: `max_upd_err <= 6.46e-7`

## Quick Start

```bash
cargo test --release -- --nocapture
cargo run --release -p nedo-cli -- info
cargo run --release -p nedo-cli -- parity
cargo run --release -p nedo-cli -- profile
cargo run --release -p nedo-cli -- bench --steps 30
```
