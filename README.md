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
  - **Self-tested selection:** a tier is used only if the adapter advertises what its kernels need *and* it passes the 3-step parity check at start-up; otherwise selection falls back to the next tier (`nedo-cli info` lists rejected tiers). `NEDO_FORCE_F16=1` / `NEDO_FORCE_F32=1` pin a tier without the check, and `NEDO_SKIP_SELFTEST=1` trusts the advertised capabilities.
  - Hardware `TIMESTAMP_QUERY` GPU stage profiler (`nedo-cli profile`) and TDR-safe chunked command submissions.
- **Full Standalone Physics & Collision (zero proprietary dependencies):**
  - Cloth elasticity: isotropic StVK and **exact orthotropic `C2D` plane-stress + Choi–Ko post-buckling + Rayleigh damping** + per-triangle normal **pressure loads**.
  - Directional discrete dihedral hinge bending (`B(ψ) · L₀ / Aₑ`) + damping (`inverseSqrt`-accelerated).
  - Volumetric **Stable Neo-Hookean tetrahedra**.
  - Lock-free per-vertex CSR constraints: springs, **barycentric seams with activation ramps**, compliant attachments, and live target/collider/pin updates.
  - GPU spatial-hash **VT + strict-interior Edge–Edge (EE) self-contact** (zero-overflow unpadded triangle/edge inserts, `65536 × 48` table with canonical VT & EE cell deduplication, C¹ barrier + normal contact damping), **per-solid Baerentzen–Aanaes CSG-union SDF hashed body colliders** (supporting keyframed & LBS-skinned dynamic bodies), regularized Coulomb friction, and **Divide-and-Truncate (DAT)** separating-plane projection with physical thickness clearance.

## Measured Benchmarks (AMD Strix Halo vs NVIDIA RTX 5060 Ti)

| Workload | Strix Halo `WMMA` (`B=64`) | RTX 5060 Ti `WMMA` (`B=64`) | Strix `f16+sg` (`B=32`) | Strix `f32` (`B=16`) | Speedup (`WMMA` vs `f32`) |
|---|---:|---:|---:|---:|---:|
| 45.4K tris (no-SC, 5 it, `h=1/300`) | **3.493 ms** (57.25 eff. FPS) | 4.565 ms (43.81 FPS) | 5.992 ms | 17.194 ms | **4.92×** |
| 45.4K tris (SC+DAT+VT+EE, 5 it) | **4.412 ms** (45.33 eff. FPS) | 5.186 ms (38.57 FPS) | 6.271 ms | 16.171 ms | **3.67×** |
| 45.4K tris (SC+DAT+VT+EE, 10 it) | **8.578 ms** (23.32 eff. FPS) | 10.359 ms (19.31 FPS) | 12.822 ms | 34.545 ms | **4.03×** |
| 45.4K tris (SC+DAT+VT+EE, 20 it) | **16.972 ms** (11.78 eff. FPS) | 20.185 ms (9.91 FPS) | 32.816 ms | 70.684 ms | **4.16×** |
| 100:1 mixed 1K verts (15 it) | **1.637 ms** | 1.902 ms | 4.099 ms | 4.435 ms | **2.71×** |
| Volumetric 6K tets (15 it) | **1.722 ms** | 2.089 ms | 4.689 ms | 5.042 ms | **2.93×** |
| 2-layer DAT sphere (10 it, `r=0.20m`) | **3.513 ms** (`min_r=0.1991m`) | 3.692 ms | 4.703 ms | 4.939 ms | **1.41×** |
| Couture 150K verts / 300K tris (10 it) | **45.160 ms** | 52.338 ms | 114.313 ms | 201.989 ms | **4.47×** |

Measured on **AMD Radeon 8060S Graphics (RADV STRIX_HALO, Mesa 26.2.5)** vs **NVIDIA GeForce RTX 5060 Ti (Vulkan)** with full zero-overflow unpadded VT+EE self-contact (`45,598` active VT pairs on 45.4K tris, 0 inter-layer crossings on two-layer silk over sphere). On `45.4K tris (SC+DAT, 5 it)`, Strix Halo `WMMA` outperforms RTX 5060 Ti (`4.41 ms` vs `5.19 ms`, **1.18×**), is **28.8× faster** than Apple M1 `NeDO-Metal` (`127 ms`), and is within **1.43×** of RTX 4090 CUDA (`3.08 ms`).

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
