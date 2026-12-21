// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! Standalone GPU Neural Deformable Optimizer (NeDO) solver.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu::{ComputeTier, NedoError, NedoGpu};
use crate::mesh::{Problem, SimConfig, Topology};
use crate::weights;

const NET_F16_WGSL: &str = include_str!("../wgsl/nedo_net_f16.wgsl");
const NET_F32_WGSL: &str = include_str!("../wgsl/nedo_net_f32.wgsl");
const PHYSICS_WGSL: &str = include_str!("../wgsl/physics.wgsl");
const COLLISION_DAT_WGSL: &str = include_str!("../wgsl/collision_dat.wgsl");
const CHEB_WGSL: &str = include_str!("../wgsl/chebyshev.wgsl");
const SOLVE_COLOR_WGSL: &str = include_str!("../wgsl/solve_color.wgsl");
const PREP_INDIRECT_WGSL: &str = r#"
struct IndirectCfg {
    off_pairs: u32,
    max_vt_pairs: u32,
    off_ee_pairs: u32,
    max_ee_pairs: u32,
    self_contact: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}
@group(0) @binding(0) var<uniform> icfg: IndirectCfg;
@group(0) @binding(1) var<storage, read> hash_ro: array<u32>;
@group(0) @binding(2) var<storage, read_write> indirect_args: array<u32>;

@compute @workgroup_size(1)
fn prep_contact_indirect() {
    let sc_on = icfg.self_contact != 0u;
    let vt_cnt = select(0u, min(hash_ro[icfg.off_pairs], icfg.max_vt_pairs), sc_on);
    indirect_args[0] = min((vt_cnt + 63u) / 64u, 65535u);
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;
    let ee_cnt = select(0u, min(hash_ro[icfg.off_ee_pairs], icfg.max_ee_pairs), sc_on && icfg.max_ee_pairs > 0u);
    indirect_args[4] = min((ee_cnt + 63u) / 64u, 65535u);
    indirect_args[5] = 1u;
    indirect_args[6] = 1u;
}
"#;
const ENCODE_WMMA_B64_SPV: &[u8] = include_bytes!("../assets/nedo_encode_wmma_b64.spv");
const UPDATE_WMMA_B64_SPV: &[u8] = include_bytes!("../assets/nedo_update_wmma_b64.spv");

const NEDO_W: u32 = 96;
const NEDO_POOL_BUCKETS: u32 = 16;
const META_F32_LEN: usize = 196;
const META_LOG_SCALE_OFF: usize = 192;
const HASH_SIZE: u32 = 65536;
const BUCKET_CAP: u32 = 96;
const COL_HASH_SIZE: u32 = 65536;
const COL_HASH_MIN_TRIS: u32 = 256;

fn hash_col_cell_u32(cx: i32, cy: i32, cz: i32, mask: u32) -> usize {
    let hx = (cx as u32).wrapping_mul(73_856_093);
    let hy = (cy as u32).wrapping_mul(19_349_663);
    let hz = (cz as u32).wrapping_mul(83_492_791);
    ((hx ^ hy ^ hz) & mask) as usize
}

/// Builds a lossless CSR spatial hash for collider triangles (zero bucket overflow).
fn build_col_bvh(
    col_verts: &[[f32; 4]],
    col_tris_packed: &mut Vec<[f32; 4]>,
    col_tris_cpu: &mut Vec<[u32; 3]>,
) -> (Vec<[f32; 4]>, Vec<(u32, u32)>) {
    let n = col_tris_cpu.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..n).collect();
    let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(n);
    let mut tri_lo: Vec<[f32; 3]> = Vec::with_capacity(n);
    let mut tri_hi: Vec<[f32; 3]> = Vec::with_capacity(n);
    for &[ia, ib, ic] in col_tris_cpu.iter() {
        let a = col_verts[ia as usize];
        let b = col_verts[ib as usize];
        let c = col_verts[ic as usize];
        let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])];
        let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])];
        tri_lo.push(lo);
        tri_hi.push(hi);
        centroids.push([
            (a[0] + b[0] + c[0]) * (1.0 / 3.0),
            (a[1] + b[1] + c[1]) * (1.0 / 3.0),
            (a[2] + b[2] + c[2]) * (1.0 / 3.0),
        ]);
    }
    let mut nodes: Vec<[f32; 4]> = Vec::with_capacity(n);
    let mut meta: Vec<(u32, u32)> = Vec::with_capacity(n / 2 + 1);

    #[allow(clippy::too_many_arguments)]
    fn rec(
        start: usize,
        end: usize,
        order: &mut [usize],
        centroids: &[[f32; 3]],
        tri_lo: &[[f32; 3]],
        tri_hi: &[[f32; 3]],
        nodes: &mut Vec<[f32; 4]>,
        meta: &mut Vec<(u32, u32)>,
    ) -> u32 {
        let idx = meta.len() as u32;
        meta.push((0, 0));
        nodes.push([0.0; 4]);
        nodes.push([0.0; 4]);

        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut clo = [f32::INFINITY; 3];
        let mut chi = [f32::NEG_INFINITY; 3];
        for &oi in &order[start..end] {
            let tlo = tri_lo[oi];
            let thi = tri_hi[oi];
            let ct = centroids[oi];
            for ax in 0..3 {
                lo[ax] = lo[ax].min(tlo[ax]);
                hi[ax] = hi[ax].max(thi[ax]);
                clo[ax] = clo[ax].min(ct[ax]);
                chi[ax] = chi[ax].max(ct[ax]);
            }
        }
        let cnt = end - start;
        if cnt <= 4 {
            let w0 = start as u32;
            let w1 = 0x8000_0000u32 | (cnt as u32);
            meta[idx as usize] = (w0, w1);
            nodes[idx as usize * 2] = [lo[0], lo[1], lo[2], f32::from_bits(w0)];
            nodes[idx as usize * 2 + 1] = [hi[0], hi[1], hi[2], f32::from_bits(w1)];
            return idx;
        }
        let ext = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
        let ax = if ext[1] > ext[0] && ext[1] >= ext[2] {
            1
        } else if ext[2] > ext[0] && ext[2] >= ext[1] {
            2
        } else {
            0
        };
        let mid = start + cnt / 2;
        order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            centroids[a][ax].total_cmp(&centroids[b][ax])
        });
        let left = rec(start, mid, order, centroids, tri_lo, tri_hi, nodes, meta);
        let right = rec(mid, end, order, centroids, tri_lo, tri_hi, nodes, meta);
        meta[idx as usize] = (left, right);
        nodes[idx as usize * 2] = [lo[0], lo[1], lo[2], f32::from_bits(left)];
        nodes[idx as usize * 2 + 1] = [hi[0], hi[1], hi[2], f32::from_bits(right)];
        idx
    }

    rec(0, n, &mut order, &centroids, &tri_lo, &tri_hi, &mut nodes, &mut meta);

    let orig_packed = std::mem::take(col_tris_packed);
    let orig_cpu = std::mem::take(col_tris_cpu);
    *col_tris_packed = order.iter().map(|&oi| orig_packed[oi]).collect();
    *col_tris_cpu = order.iter().map(|&oi| orig_cpu[oi]).collect();
    (nodes, meta)
}

fn refit_col_bvh(
    col_verts: &[[f32; 4]],
    col_tris_cpu: &[[u32; 3]],
    meta: &[(u32, u32)],
) -> Vec<[f32; 4]> {
    let n_nodes = meta.len();
    let mut nodes = vec![[0.0f32; 4]; n_nodes * 2];
    for idx in (0..n_nodes).rev() {
        let (w0, w1) = meta[idx];
        let (lo, hi) = if (w1 & 0x8000_0000) != 0 {
            let start = w0 as usize;
            let cnt = (w1 & 0x7fff_ffff) as usize;
            let mut l = [f32::INFINITY; 3];
            let mut h = [f32::NEG_INFINITY; 3];
            for &[ia, ib, ic] in &col_tris_cpu[start..start + cnt] {
                let a = col_verts[ia as usize];
                let b = col_verts[ib as usize];
                let c = col_verts[ic as usize];
                for ax in 0..3 {
                    l[ax] = l[ax].min(a[ax]).min(b[ax]).min(c[ax]);
                    h[ax] = h[ax].max(a[ax]).max(b[ax]).max(c[ax]);
                }
            }
            (l, h)
        } else {
            let l0 = nodes[w0 as usize * 2];
            let h0 = nodes[w0 as usize * 2 + 1];
            let l1 = nodes[w1 as usize * 2];
            let h1 = nodes[w1 as usize * 2 + 1];
            (
                [l0[0].min(l1[0]), l0[1].min(l1[1]), l0[2].min(l1[2])],
                [h0[0].max(h1[0]), h0[1].max(h1[1]), h0[2].max(h1[2])],
            )
        };
        nodes[idx * 2] = [lo[0], lo[1], lo[2], f32::from_bits(w0)];
        nodes[idx * 2 + 1] = [hi[0], hi[1], hi[2], f32::from_bits(w1)];
    }
    nodes
}

fn build_col_csr(
    col_verts: &[[f32; 4]],
    col_tris: &[[u32; 3]],
    pad: f32,
    col_cell: f32,
    hash_size: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mask = hash_size - 1;
    let inv_c = 1.0f32 / col_cell;
    let mut counts = vec![0u32; hash_size as usize];
    for &[ia, ib, ic] in col_tris {
        let a = col_verts[ia as usize];
        let b = col_verts[ib as usize];
        let c = col_verts[ic as usize];
        let lo = [
            a[0].min(b[0]).min(c[0]) - pad,
            a[1].min(b[1]).min(c[1]) - pad,
            a[2].min(b[2]).min(c[2]) - pad,
        ];
        let hi = [
            a[0].max(b[0]).max(c[0]) + pad,
            a[1].max(b[1]).max(c[1]) + pad,
            a[2].max(b[2]).max(c[2]) + pad,
        ];
        let cmin = [
            (lo[0] * inv_c).floor() as i32,
            (lo[1] * inv_c).floor() as i32,
            (lo[2] * inv_c).floor() as i32,
        ];
        let cmax = [
            (hi[0] * inv_c).floor() as i32,
            (hi[1] * inv_c).floor() as i32,
            (hi[2] * inv_c).floor() as i32,
        ];
        for cx in cmin[0]..=cmax[0] {
            for cy in cmin[1]..=cmax[1] {
                for cz in cmin[2]..=cmax[2] {
                    counts[hash_col_cell_u32(cx, cy, cz, mask)] += 1;
                }
            }
        }
    }
    let mut offsets = vec![0u32; hash_size as usize + 1];
    for h in 0..hash_size as usize {
        offsets[h + 1] = offsets[h] + counts[h];
    }
    let total = offsets[hash_size as usize] as usize;
    let mut items = vec![0u32; total.max(1)];
    let mut cursor = offsets[..hash_size as usize].to_vec();
    for (ti, &[ia, ib, ic]) in col_tris.iter().enumerate() {
        let a = col_verts[ia as usize];
        let b = col_verts[ib as usize];
        let c = col_verts[ic as usize];
        let lo = [
            a[0].min(b[0]).min(c[0]) - pad,
            a[1].min(b[1]).min(c[1]) - pad,
            a[2].min(b[2]).min(c[2]) - pad,
        ];
        let hi = [
            a[0].max(b[0]).max(c[0]) + pad,
            a[1].max(b[1]).max(c[1]) + pad,
            a[2].max(b[2]).max(c[2]) + pad,
        ];
        let cmin = [
            (lo[0] * inv_c).floor() as i32,
            (lo[1] * inv_c).floor() as i32,
            (lo[2] * inv_c).floor() as i32,
        ];
        let cmax = [
            (hi[0] * inv_c).floor() as i32,
            (hi[1] * inv_c).floor() as i32,
            (hi[2] * inv_c).floor() as i32,
        ];
        for cx in cmin[0]..=cmax[0] {
            for cy in cmin[1]..=cmax[1] {
                for cz in cmin[2]..=cmax[2] {
                    let h = hash_col_cell_u32(cx, cy, cz, mask);
                    let idx = cursor[h] as usize;
                    cursor[h] += 1;
                    items[idx] = ti as u32;
                }
            }
        }
    }
    items.truncate(total);
    (offsets, items)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct NedoParamsGpu {
    n_verts: u32,
    n_parts: u32,
    v_off_f16: u32,
    graph_nbr_off: u32,
    pool_scale: f32,
    initial_log_scale: f32,
    max_log_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PhysConfigGpu {
    n_verts: u32,
    n_tris: u32,
    n_hinges: u32,
    n_tets: u32,
    n_springs: u32,
    n_seams: u32,
    n_attach: u32,
    has_ground: u32,
    h: f32,
    inv_h: f32,
    vel_damp: f32,
    time_s: f32,
    gravity_x: f32,
    gravity_y: f32,
    gravity_z: f32,
    ground_y: f32,
    ground_k: f32,
    ground_mu: f32,
    friction_eps: f32,
    max_log_scale: f32,
    initial_log_scale: f32,
    use_neural_dir: u32,
    off_color_verts: u32,
    implicit_drag: f32,
    off_vt_off: u32,
    off_vt_items: u32,
    off_vh_off: u32,
    off_vh_items: u32,
    off_vtet_off: u32,
    off_vtet_items: u32,
    off_vc_off: u32,
    off_vc_items: u32,
    n_cords: u32,
    n_rods: u32,
    _pad3: u32,
    _pad4: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct TriDataGpu {
    idx: [u32; 4],
    dm_inv: [f32; 4],
    c2d: [f32; 4],
    params: [f32; 4],
    press_ramp: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HingeDataGpu {
    idx: [u32; 4],
    params: [f32; 4],
    crease: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct TetDataGpu {
    idx: [u32; 4],
    dm0: [f32; 4],
    dm1: [f32; 4],
    dm2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ContactParamsGpu {
    n_verts: u32,
    n_tris: u32,
    n_col_tris: u32,
    n_seams: u32,
    n_springs: u32,
    n_attach: u32,
    hash_mask: u32,
    bucket_cap: u32,
    inv_cell: f32,
    query_radius: f32,
    cloth_radius: f32,
    cloth_k: f32,
    cloth_mu: f32,
    body_radius: f32,
    body_k: f32,
    body_mu: f32,
    friction_eps_h: f32,
    dat_gamma: f32,
    iso_bound: f32,
    time_s: f32,
    inv_h: f32,
    self_contact: u32,
    enable_dat: u32,
    max_vt_pairs: u32,
    cloth_damping: f32,
    off_col_cands: u32,
    off_vert_vt: u32,
    off_vert_ee: u32,
    layer_clearance: f32,
    al_gamma: f32,
    al_fmax: f32,
    polarity_k: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct IndirectCfgGpu {
    off_pairs: u32,
    max_vt_pairs: u32,
    off_ee_pairs: u32,
    max_ee_pairs: u32,
    self_contact: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HashLayoutGpu {
    off_buckets: u32,
    off_pairs: u32,
    off_dat: u32,
    off_vt_grad: u32,
    off_col_prev: u32,
    off_col_tris: u32,
    off_seams: u32,
    off_attach: u32,
    off_vc_off: u32,
    off_vc_items: u32,
    off_col_hash: u32,
    off_col_buckets: u32,
    col_hash_mask: u32,
    col_bucket_cap: u32,
    col_inv_cell_bits: u32,
    off_edges: u32,
    n_edges: u32,
    off_ee_pairs: u32,
    max_ee_pairs: u32,
    off_se_off: u32,
    off_se_items: u32,
    off_vt_hess: u32,
    off_col_params: u32,
    off_color_verts: u32,
    off_al_seams: u32,
    off_cord_segs: u32,
    off_cords: u32,
    off_cord_lens: u32,
    off_rods: u32,
    off_vert_layers: u32,
    n_cords: u32,
    n_rods: u32,
}

/// Coarse cost category for predictive wall-time budget guarding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NedoChunkKind {
    Other,
    Detect,
    Colour,
    SweepTail,
}

/// One GPU operation inside a resumable physics step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NedoOp {
    BeginStep,
    DetectAll,
    DetectHashClearAndTris,
    DetectTriSlice { slice_slot: u32, count: u32 },
    DetectVtSlice { slice_slot: u32, count: u32 },
    DetectEePrep,
    DetectEeInsertSlice { slice_slot: u32, count: u32 },
    DetectEeSlice { slice_slot: u32, count: u32 },
    DetectPrepIndirect,
    DetectBodySlice { slice_slot: u32, count: u32 },
    PredictAndDat,
    ResetRef,
    ReduceCords,
    ColourSweep { slice_slot: u32, count: u32, dat_apply: bool },
    SweepTail { cheb_iter: u32 },
    JacobiIter { cheb_iter: u32 },
    FinishStep,
}

/// One resumable execution slice of a single physics step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NedoStepChunk {
    pub ops: Vec<NedoOp>,
    pub kind: NedoChunkKind,
    /// Completed outer sweep index after this chunk runs (`0..=iterations`).
    pub iterate_after: u32,
    /// True when this chunk finishes one outer sweep.
    pub sweep_completed: bool,
    /// True only for the final chunk containing `NedoOp::FinishStep`.
    pub finishes_step: bool,
}

const DETECT_SLICE_SIZE: u32 = 8192;
const COLOUR_SLICE_SIZE: u32 = 16384;

#[derive(Clone, Copy, Debug)]
struct TriUpdateMeta {
    idx: [u32; 4],
    dm_inv: [f32; 4],
    area: f32,
    mat_idx: u32,
    press_ramp: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct HingeUpdateMeta {
    idx: [u32; 4],
    t0: u32,
    t1: u32,
    psi0: f64,
    psi1: f64,
    len0: f32,
    area_e: f32,
    theta0: f32,
    crease: [f32; 4],
}

/// Output of a single network-only forward pass `(log_scale, directions, updates)`.
pub type NetworkStepOutput = ([f32; 3], Vec<[f32; 3]>, Vec<[f32; 3]>);

/// GPU hardware timestamp breakdown (milliseconds) for one physics step.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepProfile {
    pub detect_ms: f64,
    pub eval_elem_ms: f64,
    pub extra_grad_ms: f64,
    pub reduce_ms: f64,
    pub encode_ms: f64,
    pub update_ms: f64,
    pub scale_ms: f64,
    pub propose_accept_ms: f64,
    pub dat_ms: f64,
    pub total_ms: f64,
}

/// Summary statistics for a completed simulation batch.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub residual_rms: f64,
    pub residual_max: f64,
    pub velocity_max: f64,
    pub kinetic_energy_j: f64,
    pub nonfinite: u32,
    pub vt_pairs: u32,
    pub ee_pairs: u32,
}

fn dispatch_2d(n_groups: u32) -> (u32, u32) {
    const MAX: u32 = 65535;
    if n_groups <= MAX {
        (n_groups.max(1), 1)
    } else {
        (MAX, n_groups.div_ceil(MAX))
    }
}

fn mat3_inv(a: [[f64; 3]; 3]) -> Option<([[f64; 3]; 3], f64)> {
    // Columns a[0], a[1], a[2]
    let c0 = [
        a[1][1] * a[2][2] - a[1][2] * a[2][1],
        a[1][2] * a[2][0] - a[1][0] * a[2][2],
        a[1][0] * a[2][1] - a[1][1] * a[2][0],
    ];
    let det = a[0][0] * c0[0] + a[0][1] * c0[1] + a[0][2] * c0[2];
    if det.abs() < 1e-18 {
        return None;
    }
    let inv_d = 1.0 / det;
    let c1 = [
        a[2][1] * a[0][2] - a[2][2] * a[0][1],
        a[2][2] * a[0][0] - a[2][0] * a[0][2],
        a[2][0] * a[0][1] - a[2][1] * a[0][0],
    ];
    let c2 = [
        a[0][1] * a[1][2] - a[0][2] * a[1][1],
        a[0][2] * a[1][0] - a[0][0] * a[1][2],
        a[0][0] * a[1][1] - a[0][1] * a[1][0],
    ];
    // Transpose of cofactor matrix / det, stored column-major
    let inv = [
        [c0[0] * inv_d, c1[0] * inv_d, c2[0] * inv_d],
        [c0[1] * inv_d, c1[1] * inv_d, c2[1] * inv_d],
        [c0[2] * inv_d, c1[2] * inv_d, c2[2] * inv_d],
    ];
    Some((inv, det))
}

/// Complete GPU-resident NeDO solver session.
pub struct NedoSolver {
    pub gpu: NedoGpu,
    pub cfg: SimConfig,
    pub n_verts: u32,
    pub n_tris: u32,
    pub n_edges: u32,
    pub n_col_verts: u32,
    pub n_col_tris: u32,
    pub n_attach: u32,
    pub n_seams: u32,
    pub n_cords: u32,
    pub n_rods: u32,
    pub has_al_seams: bool,
    pub has_constraints: bool,
    pub has_ramped_constraints: bool,
    pub max_ramp_end_s: f64,
    pub max_vt_pairs: u32,
    pub max_ee_pairs: u32,
    pub n_parts: u32,
    pub tile_verts: u32,
    pub time_s: f64,
    pub step_count: u64,

    pcfg_gpu: PhysConfigGpu,
    ccfg_gpu: ContactParamsGpu,
    hlay_gpu: HashLayoutGpu,
    col_curr_cpu: Vec<[f32; 4]>,
    col_tris_cpu: Vec<[u32; 3]>,
    col_cell: f32,
    col_pad: f32,
    col_items_cap: u32,
    col_bvh_meta: Vec<(u32, u32)>,
    attach_verts: Vec<u32>,
    materials_cpu: Vec<crate::mesh::ClothMaterial>,
    tri_meta: Vec<TriUpdateMeta>,
    hinge_meta: Vec<HingeUpdateMeta>,

    pub pos_buf: wgpu::Buffer,
    pub state_buf: wgpu::Buffer,
    pub vecs_buf: wgpu::Buffer,
    pub meta_buf: wgpu::Buffer,
    pub hash_buf: wgpu::Buffer,
    col_data_buf: wgpu::Buffer,
    cons_buf: wgpu::Buffer,
    pcfg_buf: wgpu::Buffer,
    ccfg_buf: wgpu::Buffer,

    // Network pipelines
    bg_net: wgpu::BindGroup,
    bg_net_octs: Vec<wgpu::BindGroup>,
    pl_reduce: wgpu::ComputePipeline,
    pl_encode: wgpu::ComputePipeline,
    pl_update: wgpu::ComputePipeline,
    pl_scale: wgpu::ComputePipeline,

    // Physics pipelines
    bg_phys: wgpu::BindGroup,
    pl_begin: wgpu::ComputePipeline,
    pl_predict: wgpu::ComputePipeline,
    pl_reset_ref: wgpu::ComputePipeline,
    pl_eval_elem: wgpu::ComputePipeline,
    pl_propose: wgpu::ComputePipeline,
    pl_propose_raw: wgpu::ComputePipeline,
    pl_accept: wgpu::ComputePipeline,
    pl_finish_vel: wgpu::ComputePipeline,
    pl_update_inv_mass: wgpu::ComputePipeline,

    // Chebyshev semi-iterative acceleration
    cheb_slots: u32,
    cheb_stride: u32,
    _cheb_buf: Option<wgpu::Buffer>,
    bg_cheb: Option<wgpu::BindGroup>,
    pl_cheb: Option<wgpu::ComputePipeline>,

    // Collision + DAT pipelines
    bg_col: wgpu::BindGroup,
    pl_eval_cons: wgpu::ComputePipeline,
    pl_prep_al_normals: wgpu::ComputePipeline,
    pl_update_al_seams: wgpu::ComputePipeline,
    pl_reduce_cords: wgpu::ComputePipeline,
    pl_hash_clear: wgpu::ComputePipeline,
    pl_hash_clear_counts: wgpu::ComputePipeline,
    pl_hash_insert: wgpu::ComputePipeline,
    pl_detect_vt: wgpu::ComputePipeline,
    pl_hash_insert_edges: wgpu::ComputePipeline,
    pl_detect_ee: wgpu::ComputePipeline,
    pl_vt_contact: wgpu::ComputePipeline,
    pl_ee_contact: wgpu::ComputePipeline,
    pl_vt_apply: wgpu::ComputePipeline,
    pl_body_contact: wgpu::ComputePipeline,
    pl_detect_body: wgpu::ComputePipeline,
    pl_dat_vt: wgpu::ComputePipeline,
    pl_dat_ee: wgpu::ComputePipeline,
    pl_dat_col: wgpu::ComputePipeline,
    pl_dat_apply: wgpu::ComputePipeline,

    // Vertex-colored Gauss-Seidel & sliced detection pipelines
    color_ranges: Vec<(u32, u32)>,
    color_sub_slices: Vec<Vec<(u32, u32)>>,
    color_stride: u32,
    _color_slice_buf: wgpu::Buffer,
    bg_color_slice: wgpu::BindGroup,
    _detect_slice_buf: wgpu::Buffer,
    bg_detect_slice: wgpu::BindGroup,
    detect_slice_stride: u32,
    bg_solve_color: wgpu::BindGroup,
    pl_solve_color: wgpu::ComputePipeline,
    indirect_buf: wgpu::Buffer,
    _icfg_buf: wgpu::Buffer,
    bg_indirect: wgpu::BindGroup,
    pl_prep_indirect: wgpu::ComputePipeline,
    tris_buf: wgpu::Buffer,
    hinges_buf: wgpu::Buffer,
}

impl NedoSolver {
    pub fn new(gpu: NedoGpu, prob: &Problem, cfg: SimConfig) -> Result<Self, NedoError> {
        let topo = Topology::build_with_depth(prob, cfg.self_contact_topo_depth)?;
        let n = topo.n_verts;
        let n_safe = n.max(1);
        let tile_verts = gpu.tier.tile_verts();
        let use_f16_sg = matches!(gpu.tier, ComputeTier::WmmaCoopMat | ComputeTier::F16Subgroup);
        let use_wmma = gpu.tier == ComputeTier::WmmaCoopMat;
        let n_parts = n_safe.div_ceil(64).clamp(1, 64);

        let n_wg = n_safe.div_ceil(tile_verts);
        let max_wg_per_bucket = n_wg.div_ceil(NEDO_POOL_BUCKETS).max(1) as f32;
        let max_sum_per_wg = match tile_verts {
            64 => 1024.0,
            32 => 512.0,
            _ => 256.0,
        };
        let pool_scale = (1.0e9 / (max_wg_per_bucket * max_sum_per_wg)).clamp(16.0, 65536.0);

        // Pack 1-ring graph CSR: [offsets(N+1), items(E)]
        let mut graph_words = Vec::with_capacity(topo.graph.offsets.len() + topo.graph.items.len());
        graph_words.extend_from_slice(&topo.graph.offsets);
        let graph_nbr_off = graph_words.len() as u32;
        graph_words.extend_from_slice(&topo.graph.items);

        let init_ls = cfg.initial_scale.max(1e-9).ln();
        let nedo_params = NedoParamsGpu {
            n_verts: n,
            n_parts,
            v_off_f16: n_safe.saturating_mul(NEDO_W),
            graph_nbr_off,
            pool_scale,
            initial_log_scale: init_ls,
            max_log_scale: -3.0, // max single-iter step guard
            _pad: 0,
        };

        // Pack initial positions (xyz, inv_mass) and velocities
        let mut pos_init = Vec::with_capacity(n_safe as usize);
        let mut vel_init = Vec::with_capacity(n_safe as usize);
        for i in 0..n as usize {
            let p = prob.positions[i];
            let pin = prob.pinned.get(i).copied().unwrap_or(false);
            let m = prob.masses.get(i).copied().unwrap_or(0.0);
            let inv_m = if pin || m <= 0.0 { 0.0 } else { (1.0 / m) as f32 };
            pos_init.push([p[0] as f32, p[1] as f32, p[2] as f32, inv_m]);
            let v = prob.velocities.get(i).copied().unwrap_or([0.0; 3]);
            vel_init.push([v[0] as f32, v[1] as f32, v[2] as f32, 0.0]);
        }
        // state_buf = [xt, xref, vel, y_pred, dx, H_diag(xx,yy,zz,xy), H_off(xz,yz,0,0), cheb_dx_k, cheb_dx_km1]
        let mut state_init = Vec::with_capacity(9 * n_safe as usize);
        state_init.extend_from_slice(&pos_init); // xt
        state_init.extend_from_slice(&pos_init); // xref
        state_init.extend_from_slice(&vel_init); // vel
        state_init.extend_from_slice(&pos_init); // y_pred
        state_init.extend(std::iter::repeat_n([0.0f32; 4], 5 * n_safe as usize)); // dx + H3x3 + cheb

        // Build cloth TriDataGpu + cloth_tris
        let mut tris_gpu = Vec::with_capacity(prob.tris.len().max(1));
        let mut cloth_tri_idx = Vec::with_capacity(prob.tris.len().max(1));
        let mut tri_meta = Vec::with_capacity(prob.tris.len());
        let mut tri_areas = Vec::with_capacity(prob.tris.len());
        for (ti, tri) in prob.tris.iter().enumerate() {
            let [i0, i1, i2] = *tri;
            cloth_tri_idx.push([i0, i1, i2, 0]);
            let (dm_inv, area) = if prob.uv.len() == n as usize {
                let u0 = prob.uv[i0 as usize];
                let u1 = prob.uv[i1 as usize];
                let u2 = prob.uv[i2 as usize];
                let warp = prob.tri_warp.get(ti).copied().unwrap_or(0.0);
                let (cw, sw) = (warp.cos(), warp.sin());
                let rot = |d: [f64; 2]| [d[0] * cw + d[1] * sw, -d[0] * sw + d[1] * cw];
                let e1 = rot([u1[0] - u0[0], u1[1] - u0[1]]);
                let e2 = rot([u2[0] - u0[0], u2[1] - u0[1]]);
                let det = e1[0] * e2[1] - e2[0] * e1[1];
                let a = 0.5 * det.abs();
                if det.abs() > 1e-16 {
                    let inv = 1.0 / det;
                    (
                        [
                            (e2[1] * inv) as f32,
                            (-e2[0] * inv) as f32,
                            (-e1[1] * inv) as f32,
                            (e1[0] * inv) as f32,
                        ],
                        a as f32,
                    )
                } else {
                    ([0.0; 4], 0.0)
                }
            } else {
                // Rest positions in 3D -> local 2D tangent frame
                let p0 = glam::DVec3::from_array(prob.positions[i0 as usize]);
                let p1 = glam::DVec3::from_array(prob.positions[i1 as usize]);
                let p2 = glam::DVec3::from_array(prob.positions[i2 as usize]);
                let e1 = p1 - p0;
                let e2 = p2 - p0;
                let nrm = e1.cross(e2);
                let a = 0.5 * nrm.length();
                if a > 1e-12 {
                    let b0 = e1.normalize();
                    let b1 = nrm.normalize().cross(b0).normalize();
                    let m00 = b0.dot(e1);
                    let m01 = b0.dot(e2);
                    let m10 = b1.dot(e1);
                    let m11 = b1.dot(e2);
                    let det = m00 * m11 - m01 * m10;
                    let inv = 1.0 / det;
                    (
                        [
                            (m11 * inv) as f32,
                            (-m01 * inv) as f32,
                            (-m10 * inv) as f32,
                            (m00 * inv) as f32,
                        ],
                        a as f32,
                    )
                } else {
                    ([0.0; 4], 0.0)
                }
            };
            let mi = prob.tri_material.get(ti).copied().unwrap_or(0);
            let mat = prob
                .materials
                .get(mi as usize)
                .copied()
                .unwrap_or_else(|| crate::mesh::ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.2));
            let press = prob.pressure.get(ti).copied().unwrap_or(0.0) as f32;
            let pramp = prob.pressure_ramp.get(ti).copied().unwrap_or([-1.0, 0.0]);
            tri_areas.push(area);
            tri_meta.push(TriUpdateMeta {
                idx: [i0, i1, i2, 0],
                dm_inv,
                area,
                mat_idx: mi,
                press_ramp: [press, pramp[0] as f32, pramp[1] as f32],
            });
            tris_gpu.push(TriDataGpu {
                idx: [i0, i1, i2, 0],
                dm_inv,
                c2d: [
                    mat.c11 as f32,
                    mat.c22 as f32,
                    mat.c12 as f32,
                    mat.c66 as f32,
                ],
                params: [
                    area,
                    mat.kappa as f32,
                    mat.buckling_warp as f32,
                    mat.buckling_weft as f32,
                ],
                press_ramp: [press, pramp[0] as f32, pramp[1] as f32, mat.density as f32],
            });
        }
        if tris_gpu.is_empty() {
            tris_gpu.push(TriDataGpu::default());
            cloth_tri_idx.push([0; 4]);
        }
        // Append cloth edges right after cloth triangles in `cloth_tri_buf` (keeps <= 8 storage buffers).
        let off_edges = cloth_tri_idx.len() as u32;
        let n_edges = topo.edges.len() as u32;
        for &[ea, eb] in &topo.edges {
            cloth_tri_idx.push([ea, eb, 0, 0]);
        }

        // Build HingeDataGpu
        let mut hinges_gpu = Vec::with_capacity(topo.hinges.len().max(1));
        let mut hinge_meta = Vec::with_capacity(topo.hinges.len());
        for hi in 0..topo.hinges.len() {
            let h = topo.hinges[hi];
            let [t0, t1] = topo.hinge_tris[hi];
            let (p, q) = (h[2] as usize, h[3] as usize);
            let edge_psi = |ti: u32| -> f64 {
                if prob.uv.len() == n as usize {
                    let warp = prob.tri_warp.get(ti as usize).copied().unwrap_or(0.0);
                    let du = prob.uv[q][0] - prob.uv[p][0];
                    let dv = prob.uv[q][1] - prob.uv[p][1];
                    dv.atan2(du) - warp + std::f64::consts::FRAC_PI_2
                } else {
                    0.0
                }
            };
            let area_e = (tri_areas.get(t0 as usize).copied().unwrap_or(0.0)
                + tri_areas.get(t1 as usize).copied().unwrap_or(0.0))
            .max(1e-12);
            let crease = match topo.hinge_creases[hi] {
                Some(cr) => [
                    cr.stiffness_scale as f32,
                    cr.ramp_start as f32,
                    cr.ramp_duration as f32,
                    cr.rest_angle_rad as f32,
                ],
                None => [1.0, -1.0, 0.0, 0.0],
            };
            hinge_meta.push(HingeUpdateMeta {
                idx: h,
                t0,
                t1,
                psi0: edge_psi(t0),
                psi1: edge_psi(t1),
                len0: topo.hinge_len0[hi],
                area_e,
                theta0: topo.hinge_theta0[hi],
                crease,
            });
            hinges_gpu.push(HingeDataGpu {
                idx: h,
                params: [
                    topo.hinge_theta0[hi],
                    topo.hinge_len0[hi],
                    topo.hinge_kb[hi],
                    topo.hinge_kappa_b[hi],
                ],
                crease,
            });
        }
        if hinges_gpu.is_empty() {
            hinges_gpu.push(HingeDataGpu::default());
        }

        // Build volumetric TetDataGpu
        let mut tets_gpu = Vec::with_capacity(prob.tets.len().max(1));
        for (ti, tet) in prob.tets.iter().enumerate() {
            let p0 = prob.positions[tet[0] as usize];
            let p1 = prob.positions[tet[1] as usize];
            let p2 = prob.positions[tet[2] as usize];
            let p3 = prob.positions[tet[3] as usize];
            let dm = [
                [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]],
            ];
            let (inv, det) = mat3_inv(dm).unwrap_or(([[0.0; 3]; 3], 0.0));
            let vol = (det.abs() / 6.0) as f32;
            let mi = prob.tet_material.get(ti).copied().unwrap_or(0) as usize;
            let tm = prob
                .tet_materials
                .get(mi)
                .copied()
                .unwrap_or_else(|| crate::mesh::TetMaterial::from_young_poisson(1e5, 0.4, 1000.0));
            tets_gpu.push(TetDataGpu {
                idx: *tet,
                dm0: [inv[0][0] as f32, inv[0][1] as f32, inv[0][2] as f32, vol],
                dm1: [
                    inv[1][0] as f32,
                    inv[1][1] as f32,
                    inv[1][2] as f32,
                    tm.lambda as f32,
                ],
                dm2: [
                    inv[2][0] as f32,
                    inv[2][1] as f32,
                    inv[2][2] as f32,
                    tm.mu as f32,
                ],
            });
        }
        if tets_gpu.is_empty() {
            tets_gpu.push(TetDataGpu::default());
        }

        // Pack element CSR tables into one `topo` buffer
        let mut topo_blob = Vec::new();
        let off_vt_off = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_tris.offsets);
        let off_vt_items = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_tris.items);
        let off_vh_off = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_hinges.offsets);
        let off_vh_items = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_hinges.items);
        let off_vtet_off = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_tets.offsets);
        let off_vtet_items = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_tets.items);
        let off_vc_off = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_cons.offsets);
        let off_vc_items = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.vert_cons.items);
        let off_se_off = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.seam_excl.offsets);
        let off_se_items = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.seam_excl.items);
        let off_color_verts = topo_blob.len() as u32;
        topo_blob.extend_from_slice(&topo.color_verts);
        let off_vert_layers = if prob.vert_layers.len() == n as usize {
            let off = topo_blob.len() as u32;
            for &l in &prob.vert_layers {
                topo_blob.push(l as u32);
            }
            off
        } else {
            u32::MAX
        };
        if topo_blob.is_empty() {
            topo_blob.push(0);
        }
        let color_ranges: Vec<(u32, u32)> = topo
            .color_offsets
            .windows(2)
            .map(|w| (w[0], w[1] - w[0]))
            .collect();

        // Pack colliders into `col_data`: [curr_verts, prev_verts, tri_indices, col_params]
        let mut col_verts: Vec<[f32; 4]> = Vec::new();
        let mut col_prev: Vec<[f32; 4]> = Vec::new();
        let mut col_tris: Vec<[f32; 4]> = Vec::new();
        let mut col_params: Vec<[f32; 4]> = Vec::new();
        let mut col_tris_cpu: Vec<[u32; 3]> = Vec::new();
        let mut body_r = 0.0f32;
        let mut body_k = 0.0f32;
        let mut body_mu = 0.0f32;
        for (ci, c) in prob.colliders.iter().enumerate() {
            let base = col_verts.len() as u32;
            let r_c = c.radius as f32;
            let k_c = c.stiffness as f32;
            let mu_c = c.friction as f32;
            let kd_c = prob.collider_damping.get(ci).copied().unwrap_or(0.0) as f32;
            body_r = body_r.max(r_c);
            body_k = body_k.max(k_c);
            body_mu = body_mu.max(mu_c);
            col_params.push([r_c, k_c, mu_c, kd_c]);
            for (idx, p) in c.positions.iter().enumerate() {
                col_verts.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
                let pp = c.prev_positions.get(idx).copied().unwrap_or(*p);
                col_prev.push([pp[0] as f32, pp[1] as f32, pp[2] as f32, 0.0]);
            }
            for t in &c.tris {
                let tri_u = [base + t[0], base + t[1], base + t[2]];
                col_tris_cpu.push(tri_u);
                col_tris.push([
                    f32::from_bits(tri_u[0]),
                    f32::from_bits(tri_u[1]),
                    f32::from_bits(tri_u[2]),
                    f32::from_bits(ci as u32),
                ]);
            }
        }
        let n_col_verts = col_verts.len() as u32;
        let n_col_tris = col_tris.len() as u32;
        let col_curr_cpu = col_verts.clone();
        let off_col_prev = n_col_verts;
        let use_col_cands = cfg.colored_gauss_seidel && n_col_tris > 2_000;
        let use_col_bvh = use_col_cands;
        let (col_bvh_nodes, col_bvh_meta) = if use_col_bvh {
            build_col_bvh(&col_curr_cpu, &mut col_tris, &mut col_tris_cpu)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut col_data = col_verts;
        col_data.extend_from_slice(&col_prev);
        let off_col_tris = col_data.len() as u32;
        col_data.extend_from_slice(&col_tris);
        let off_col_params = col_data.len() as u32;
        col_data.extend_from_slice(&col_params);
        let off_col_bvh = if !col_bvh_nodes.is_empty() {
            let off = col_data.len() as u32;
            col_data.extend_from_slice(&col_bvh_nodes);
            off
        } else {
            0
        };
        if col_data.is_empty() {
            col_data.push([0.0; 4]);
        }

        // Compute adaptive collider spatial-hash cell size for meshes > COL_HASH_MIN_TRIS (unless BVH handles collider queries).
        let use_col_hash = n_col_tris > COL_HASH_MIN_TRIS && !use_col_bvh;
        let col_pad = body_r + if use_col_cands { 0.0261 } else { 0.0081 };
        let (mut col_cell, init_col_csr) = if use_col_hash {
            let mut extents = Vec::with_capacity(n_col_tris as usize);
            for c in &prob.colliders {
                for t in &c.tris {
                    let a = c.positions[t[0] as usize];
                    let b = c.positions[t[1] as usize];
                    let cc = c.positions[t[2] as usize];
                    let mut ex = 0.0f64;
                    for ax in 0..3 {
                        let lo = a[ax].min(b[ax]).min(cc[ax]);
                        let hi = a[ax].max(b[ax]).max(cc[ax]);
                        ex = ex.max(hi - lo);
                    }
                    extents.push(ex as f32);
                }
            }
            extents.sort_by(|a, b| a.total_cmp(b));
            let p90 = extents
                .get((extents.len() * 9) / 10)
                .copied()
                .unwrap_or(0.035);
            let min_cell = if use_col_cands { 0.026 } else { 0.028 };
            let mut cell = (p90 * 0.85).max(body_r * 4.5).clamp(min_cell, 0.06);
            let mut csr = build_col_csr(&col_curr_cpu, &col_tris_cpu, col_pad, cell, COL_HASH_SIZE);
            for _ in 0..5 {
                if csr.1.len() <= 2_000_000 {
                    break;
                }
                cell *= 2.0;
                csr = build_col_csr(&col_curr_cpu, &col_tris_cpu, col_pad, cell, COL_HASH_SIZE);
            }
            (cell, Some(csr))
        } else {
            (0.05, None)
        };

        // Pack constraints buffer: springs (2 vec4s), seams (5 vec4s), compliant attachments (2 vec4s),
        // cord segments (4 vec4s), cords (2 vec4s), rod bends (2 vec4s).
        let mut cons_data: Vec<[f32; 4]> = Vec::new();
        for sp in &prob.springs {
            cons_data.push([
                f32::from_bits(sp.a),
                f32::from_bits(sp.b),
                sp.rest_len as f32,
                sp.stiffness as f32,
            ]);
            cons_data.push([
                sp.damping as f32,
                f32::from_bits(sp.response as u32),
                sp.ramp_start as f32,
                sp.ramp_duration as f32,
            ]);
        }
        let off_seams = cons_data.len() as u32;
        let mut has_al_seams = false;
        let mut has_normal_offset_seams = false;
        for sm in &prob.seams {
            if sm.al_enabled {
                has_al_seams = true;
            }
            if sm.normal_offset_m != 0.0 {
                has_normal_offset_seams = true;
            }
            cons_data.push([
                f32::from_bits(sm.tri_a[0]),
                f32::from_bits(sm.tri_a[1]),
                f32::from_bits(sm.tri_a[2]),
                f32::from_bits(sm.tri_b[0]),
            ]);
            cons_data.push([
                f32::from_bits(sm.tri_b[1]),
                f32::from_bits(sm.tri_b[2]),
                sm.rest_len as f32,
                sm.stiffness as f32,
            ]);
            cons_data.push([
                sm.bary_a[0] as f32,
                sm.bary_a[1] as f32,
                sm.bary_a[2] as f32,
                sm.damping as f32,
            ]);
            cons_data.push([
                sm.bary_b[0] as f32,
                sm.bary_b[1] as f32,
                sm.bary_b[2] as f32,
                sm.ramp_start as f32,
            ]);
            cons_data.push([
                sm.ramp_duration as f32,
                sm.normal_offset_m as f32,
                f32::from_bits(sm.response as u32),
                f32::from_bits(u32::from(sm.al_enabled)),
            ]);
        }
        let off_attach = cons_data.len() as u32;
        let mut attach_verts = Vec::with_capacity(prob.compliant_attachments.len());
        for (ai, att) in prob.compliant_attachments.iter().enumerate() {
            attach_verts.push(att.vertex);
            let rel_s = prob
                .attachment_release
                .get(ai)
                .copied()
                .filter(|r| r.is_finite() && *r >= 0.0)
                .unwrap_or(-1.0) as f32;
            cons_data.push([
                att.target[0] as f32,
                att.target[1] as f32,
                att.target[2] as f32,
                f32::from_bits(att.vertex),
            ]);
            cons_data.push([
                att.stiffness as f32,
                att.ramp_start as f32,
                att.ramp_duration as f32,
                rel_s,
            ]);
        }
        let off_cord_segs = cons_data.len() as u32;
        let mut cord_ranges: Vec<(u32, u32)> = Vec::with_capacity(prob.sliding_cords.len());
        let mut seg_cursor = 0u32;
        for (ci, cord) in prob.sliding_cords.iter().enumerate() {
            let start = seg_cursor;
            for seg in &cord.segments {
                cons_data.push([
                    f32::from_bits(seg.tri_a[0]),
                    f32::from_bits(seg.tri_a[1]),
                    f32::from_bits(seg.tri_a[2]),
                    f32::from_bits(seg.tri_b[0]),
                ]);
                cons_data.push([
                    f32::from_bits(seg.tri_b[1]),
                    f32::from_bits(seg.tri_b[2]),
                    f32::from_bits(ci as u32),
                    0.0,
                ]);
                cons_data.push([
                    seg.bary_a[0] as f32,
                    seg.bary_a[1] as f32,
                    seg.bary_a[2] as f32,
                    0.0,
                ]);
                cons_data.push([
                    seg.bary_b[0] as f32,
                    seg.bary_b[1] as f32,
                    seg.bary_b[2] as f32,
                    0.0,
                ]);
                seg_cursor += 1;
            }
            cord_ranges.push((start, cord.segments.len() as u32));
        }
        let off_cords = cons_data.len() as u32;
        for (ci, cord) in prob.sliding_cords.iter().enumerate() {
            let (seg_start, seg_count) = cord_ranges[ci];
            let k_cord = cord.axial_modulus_n / cord.rest_total_length_m.max(1e-3);
            let max_seg = cord.max_segment_length_m.unwrap_or(-1.0);
            cons_data.push([
                f32::from_bits(seg_start),
                f32::from_bits(seg_count),
                cord.initial_total_length_m as f32,
                cord.rest_total_length_m as f32,
            ]);
            cons_data.push([
                k_cord as f32,
                max_seg as f32,
                cord.ramp_start as f32,
                cord.ramp_duration as f32,
            ]);
        }
        let off_rods = cons_data.len() as u32;
        for rb in &prob.rod_bends {
            cons_data.push([
                f32::from_bits(rb.verts[0]),
                f32::from_bits(rb.verts[1]),
                f32::from_bits(rb.verts[2]),
                rb.l_bar,
            ]);
            cons_data.push([rb.ei, rb.phi0, rb.ramp[0], rb.ramp[1]]);
        }
        let n_attach = prob.compliant_attachments.len() as u32;
        let n_seams = prob.seams.len() as u32;
        let n_cords = prob.sliding_cords.len() as u32;
        let n_rods = prob.rod_bends.len() as u32;
        if cons_data.is_empty() {
            cons_data.push([0.0; 4]);
        }

        let max_vt_pairs = (n_safe * 32).max(8192);
        let max_ee_pairs = if cfg.self_contact && cfg.enable_ee_self_contact && n_edges > 0 {
            (n_safe * 16).max(2048)
        } else {
            0
        };
        let off_buckets = HASH_SIZE;
        let off_pairs = off_buckets + HASH_SIZE * BUCKET_CAP;
        let off_dat = off_pairs + 2 + max_vt_pairs * 2;
        let off_vt_grad = off_dat + n_safe;
        let off_vt_hess = off_vt_grad + n_safe * 3;
        let off_ee_pairs = off_vt_hess + n_safe * 6;
        let off_col_hash = if max_ee_pairs > 0 {
            off_ee_pairs + 1 + max_ee_pairs * 2
        } else {
            off_ee_pairs
        };
        let (off_col_buckets, col_hash_mask, col_items_cap, hash_after_col) = if let Some((_, ref items)) = init_col_csr {
            let ob = off_col_hash + COL_HASH_SIZE + 1;
            let cap = (items.len() as u32 * 2).max(n_col_tris * 16).max(1);
            (ob, COL_HASH_SIZE - 1, cap, ob + cap)
        } else {
            (off_col_hash, 0, 0, off_col_hash)
        };
        let use_vert_sc = cfg.colored_gauss_seidel && cfg.self_contact && !prob.tris.is_empty();
        let off_vert_vt = if use_vert_sc { hash_after_col } else { 0 };
        let after_vt = if use_vert_sc {
            hash_after_col + n_safe * (1 + 2 * 56)
        } else {
            hash_after_col
        };
        let off_vert_ee = if use_vert_sc && max_ee_pairs > 0 {
            after_vt
        } else {
            0
        };
        let after_ee = if off_vert_ee != 0 {
            after_vt + n_safe * (1 + 4 * 16)
        } else {
            after_vt
        };
        let off_col_cands = if use_col_cands { after_ee } else { 0 };
        let hash_after_cands = if off_col_cands != 0 {
            after_ee + n_safe * 13
        } else {
            after_ee
        };
        let off_al_seams = hash_after_cands;
        let after_al = if has_al_seams || has_normal_offset_seams {
            off_al_seams + n_seams * 8
        } else {
            off_al_seams
        };
        let off_cord_lens = after_al;
        let hash_total_u32 = off_cord_lens + n_cords;
        let col_bucket_cap = if off_col_bvh != 0 { off_col_bvh } else { col_items_cap };

        let hlay_gpu = HashLayoutGpu {
            off_buckets,
            off_pairs,
            off_dat,
            off_vt_grad,
            off_col_prev,
            off_col_tris,
            off_seams,
            off_attach,
            off_vc_off,
            off_vc_items,
            off_col_hash,
            off_col_buckets,
            col_hash_mask,
            col_bucket_cap,
            col_inv_cell_bits: (1.0f32 / col_cell).to_bits(),
            off_edges,
            n_edges,
            off_ee_pairs,
            max_ee_pairs,
            off_se_off,
            off_se_items,
            off_vt_hess,
            off_col_params,
            off_color_verts,
            off_al_seams,
            off_cord_segs,
            off_cords,
            off_cord_lens,
            off_rods,
            off_vert_layers,
            n_cords,
            n_rods,
        };

        let vel_damp = if cfg.damping_rate > 0.0 {
            ((-cfg.damping_rate * cfg.dt).exp() as f32).clamp(0.5, 1.0)
        } else {
            1.0
        };
        let pcfg_gpu = PhysConfigGpu {
            n_verts: n,
            n_tris: prob.tris.len() as u32,
            n_hinges: topo.hinges.len() as u32,
            n_tets: prob.tets.len() as u32,
            n_springs: prob.springs.len() as u32,
            n_seams: prob.seams.len() as u32,
            n_attach: prob.compliant_attachments.len() as u32,
            has_ground: u32::from(prob.ground_y.is_some()),
            h: cfg.dt as f32,
            inv_h: (1.0 / cfg.dt) as f32,
            vel_damp,
            time_s: 0.0,
            gravity_x: cfg.gravity[0] as f32,
            gravity_y: cfg.gravity[1] as f32,
            gravity_z: cfg.gravity[2] as f32,
            ground_y: prob.ground_y.unwrap_or(0.0) as f32,
            ground_k: prob.ground_stiffness as f32,
            ground_mu: prob.ground_friction as f32,
            friction_eps: cfg.friction_eps as f32,
            max_log_scale: -3.0,
            initial_log_scale: init_ls,
            use_neural_dir: u32::from(cfg.use_neural_direction && cfg.reflection_equivariance),
            off_color_verts,
            implicit_drag: cfg.implicit_drag.max(0.0) as f32,
            off_vt_off,
            off_vt_items,
            off_vh_off,
            off_vh_items,
            off_vtet_off,
            off_vtet_items,
            off_vc_off,
            off_vc_items,
            n_cords,
            n_rods,
            _pad3: 0,
            _pad4: 0,
        };

        let max_layer_diff = if prob.vert_layers.len() == n as usize {
            let min_l = prob.vert_layers.iter().copied().min().unwrap_or(0);
            let max_l = prob.vert_layers.iter().copied().max().unwrap_or(0);
            (max_l - min_l).min(16)
        } else {
            0
        };
        let eff_query_radius = cfg.query_radius.max(
            2.0 * cfg.cloth_contact_radius
                + max_layer_diff as f64 * cfg.layer_clearance
                + 0.001,
        );
        let cell_size = eff_query_radius.max(0.015) as f32;
        let mut iso_bound = if cfg.self_contact {
            0.5 * cfg.dat_gamma * eff_query_radius
        } else {
            f64::MAX
        };
        if !prob.colliders.is_empty() {
            let r_gap = (eff_query_radius - 2.0 * cfg.cloth_contact_radius).max(0.0);
            for col in &prob.colliders {
                iso_bound = iso_bound.min(cfg.dat_gamma * (col.radius + r_gap));
            }
        }
        let iso_bound = if iso_bound == f64::MAX {
            cfg.min_iso_bound.unwrap_or(0.005) as f32
        } else {
            let floor = cfg.min_iso_bound.unwrap_or(0.0005);
            iso_bound.max(floor) as f32
        };
        let ccfg_gpu = ContactParamsGpu {
            n_verts: n,
            n_tris: prob.tris.len() as u32,
            n_col_tris,
            n_seams: prob.seams.len() as u32,
            n_springs: prob.springs.len() as u32,
            n_attach: prob.compliant_attachments.len() as u32,
            hash_mask: HASH_SIZE - 1,
            bucket_cap: BUCKET_CAP,
            inv_cell: 1.0 / cell_size,
            query_radius: eff_query_radius as f32,
            cloth_radius: cfg.cloth_contact_radius as f32,
            cloth_k: cfg.cloth_contact_stiffness as f32,
            cloth_mu: cfg.cloth_friction as f32,
            body_radius: body_r,
            body_k,
            body_mu,
            friction_eps_h: (cfg.friction_eps * cfg.dt) as f32,
            dat_gamma: cfg.dat_gamma as f32,
            iso_bound,
            time_s: 0.0,
            inv_h: (1.0 / cfg.dt) as f32,
            self_contact: u32::from(cfg.self_contact && !prob.tris.is_empty()),
            enable_dat: u32::from(cfg.enable_dat),
            max_vt_pairs,
            cloth_damping: cfg.cloth_contact_damping as f32,
            off_col_cands,
            off_vert_vt,
            off_vert_ee,
            layer_clearance: cfg.layer_clearance as f32,
            al_gamma: cfg.al_gamma as f32,
            al_fmax: cfg.al_fmax as f32,
            polarity_k: cfg.layer_polarity_k as f32,
        };

        let dev = &gpu.device;
        let mk_storage = |label: &str, bytes: &[u8]| {
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
        };
        let mk_uniform = |label: &str, bytes: &[u8]| {
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let mk_zero = |label: &str, size: u64| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let ncfg_buf = mk_uniform("nedo-params", bytemuck::bytes_of(&nedo_params));
        let pcfg_buf = mk_uniform("phys-cfg", bytemuck::bytes_of(&pcfg_gpu));
        let ccfg_buf = mk_uniform("col-cfg", bytemuck::bytes_of(&ccfg_gpu));
        let hlay_buf = mk_uniform("hash-lay", bytemuck::bytes_of(&hlay_gpu));

        let w_mat_buf = if use_f16_sg {
            mk_storage("nedo-w-f16", weights::WEIGHTS_F16_BYTES)
        } else {
            let wf32 = weights::weights_as_f32();
            mk_storage("nedo-w-f32", bytemuck::cast_slice(&wf32))
        };
        let w_vec_buf = mk_storage("nedo-w-vec", weights::VECS_F32_BYTES);
        let graph_buf = mk_storage("nedo-graph", bytemuck::cast_slice(&graph_words));
        let pos_buf = mk_storage("pos", bytemuck::cast_slice(&pos_init));
        let state_buf = mk_storage("state", bytemuck::cast_slice(&state_init));
        let vecs_buf = mk_zero("nedo-vecs", n_safe as u64 * 6 * 16);
        let hv_elem_bytes = if use_f16_sg { 2u64 } else { 4u64 };
        let hv_buf = mk_zero("nedo-hv", n_safe as u64 * NEDO_W as u64 * 2 * hv_elem_bytes);

        let mut meta_init = vec![0.0f32; META_F32_LEN];
        meta_init[META_LOG_SCALE_OFF..META_LOG_SCALE_OFF + 3].fill(init_ls);
        let meta_buf = mk_storage("nedo-meta", bytemuck::cast_slice(&meta_init));
        let pool_buf = mk_zero("nedo-pool", (NEDO_POOL_BUCKETS * NEDO_W) as u64 * 4);

        let tris_buf = mk_storage("tris", bytemuck::cast_slice(&tris_gpu));
        let hinges_buf = mk_storage("hinges", bytemuck::cast_slice(&hinges_gpu));
        let tets_buf = mk_storage("tets", bytemuck::cast_slice(&tets_gpu));
        let topo_buf = mk_storage("topo", bytemuck::cast_slice(&topo_blob));

        let cloth_tri_buf = mk_storage("cloth-tris", bytemuck::cast_slice(&cloth_tri_idx));
        let col_data_buf = mk_storage("col-data", bytemuck::cast_slice(&col_data));
        let hash_buf = mk_zero("hash-dat", hash_total_u32 as u64 * 4);
        let cons_buf = mk_storage("cons", bytemuck::cast_slice(&cons_data));

        // Compile shader modules
        let net_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if use_f16_sg { "nedo-net-f16" } else { "nedo-net-f32" }),
            source: wgpu::ShaderSource::Wgsl(if use_f16_sg { NET_F16_WGSL } else { NET_F32_WGSL }.into()),
        });
        let phys_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nedo-physics"),
            source: wgpu::ShaderSource::Wgsl(PHYSICS_WGSL.into()),
        });
        let col_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nedo-collision-dat"),
            source: wgpu::ShaderSource::Wgsl(COLLISION_DAT_WGSL.into()),
        });

        let mk_bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let u_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mk_pl = |label: &str, pl: &wgpu::PipelineLayout, m: &wgpu::ShaderModule, entry: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(pl),
                module: m,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        // Network bind group & pipelines
        let bgl_net = mk_bgl(
            "bgl-net",
            &[
                u_ent(0),
                ro_ent(1),
                ro_ent(2),
                ro_ent(3),
                rw_ent(4),
                rw_ent(5),
                rw_ent(6),
                rw_ent(7),
            ],
        );
        let pl_lay_net = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl-net"),
            bind_group_layouts: &[Some(&bgl_net)],
            immediate_size: 0,
        });
        let bg_net = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-net"),
            layout: &bgl_net,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ncfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: w_mat_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_vec_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: graph_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: vecs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: hv_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: pool_buf.as_entire_binding() },
            ],
        });
        let bg_net_octs: Vec<wgpu::BindGroup> = (1..=8u32)
            .map(|oct| {
                let mut np = nedo_params;
                np._pad = oct;
                let buf = mk_uniform("nedo-params-oct", bytemuck::bytes_of(&np));
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg-net-oct"),
                    layout: &bgl_net,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: w_mat_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: w_vec_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: graph_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: vecs_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: hv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: pool_buf.as_entire_binding() },
                    ],
                })
            })
            .collect();
        let pl_reduce = mk_pl("nedo_reduce", &pl_lay_net, &net_mod, "nedo_reduce");
        let (pl_encode, pl_update) = if use_wmma {
            let ep = [wgpu::PassthroughShaderEntryPoint {
                name: std::borrow::Cow::Borrowed("main"),
                workgroup_size: (256, 1, 1),
            }];
            let enc_mod = unsafe {
                dev.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("nedo-encode-wmma"),
                    entry_points: std::borrow::Cow::Borrowed(&ep),
                    spirv: Some(wgpu::util::make_spirv_raw(ENCODE_WMMA_B64_SPV)),
                    ..Default::default()
                })
            };
            let upd_mod = unsafe {
                dev.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("nedo-update-wmma"),
                    entry_points: std::borrow::Cow::Borrowed(&ep),
                    spirv: Some(wgpu::util::make_spirv_raw(UPDATE_WMMA_B64_SPV)),
                    ..Default::default()
                })
            };
            (
                mk_pl("nedo_encode_wmma", &pl_lay_net, &enc_mod, "main"),
                mk_pl("nedo_update_wmma", &pl_lay_net, &upd_mod, "main"),
            )
        } else {
            (
                mk_pl("nedo_encode", &pl_lay_net, &net_mod, "nedo_encode"),
                mk_pl("nedo_update", &pl_lay_net, &net_mod, "nedo_update"),
            )
        };
        let pl_scale = mk_pl("nedo_scale_step", &pl_lay_net, &net_mod, "nedo_scale_step");

        // Physics bind group & pipelines
        let bgl_phys = mk_bgl(
            "bgl-phys",
            &[
                u_ent(0),
                rw_ent(1),
                rw_ent(2),
                rw_ent(3),
                ro_ent(4),
                ro_ent(5),
                ro_ent(6),
                ro_ent(7),
                rw_ent(8),
            ],
        );
        let pl_lay_phys = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl-phys"),
            bind_group_layouts: &[Some(&bgl_phys)],
            immediate_size: 0,
        });
        let bg_phys = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-phys"),
            layout: &bgl_phys,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pcfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: vecs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: hinges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: tets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: topo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: meta_buf.as_entire_binding() },
            ],
        });
        let pl_begin = mk_pl("begin_step", &pl_lay_phys, &phys_mod, "begin_step");
        let pl_predict = mk_pl("predict", &pl_lay_phys, &phys_mod, "predict");
        let pl_reset_ref = mk_pl("reset_reference", &pl_lay_phys, &phys_mod, "reset_reference");
        let pl_eval_elem = mk_pl("eval_grad_elements", &pl_lay_phys, &phys_mod, "eval_grad_elements");
        let pl_propose = mk_pl("propose_step", &pl_lay_phys, &phys_mod, "propose_step");
        let pl_propose_raw = mk_pl("propose_raw", &pl_lay_phys, &phys_mod, "propose_raw");
        let pl_accept = mk_pl("accept_step", &pl_lay_phys, &phys_mod, "accept_step");
        let pl_finish_vel = mk_pl("finish_velocity", &pl_lay_phys, &phys_mod, "finish_velocity");
        let pl_update_inv_mass = mk_pl("update_inv_mass", &pl_lay_phys, &phys_mod, "update_inv_mass");

        // Collision + DAT bind group & pipelines (8 storage buffers <= WebGPU baseline)
        let bgl_col = mk_bgl(
            "bgl-col",
            &[
                u_ent(0),
                u_ent(1),
                rw_ent(2),
                rw_ent(3),
                rw_ent(4),
                ro_ent(5),
                ro_ent(6),
                rw_ent(7),
                ro_ent(8),
                ro_ent(9),
            ],
        );
        let bgl_color_slice = mk_bgl(
            "bgl-color-slice",
            &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(16),
                },
                count: None,
            }],
        );
        let pl_lay_col = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl-col"),
            bind_group_layouts: &[Some(&bgl_col)],
            immediate_size: 0,
        });
        let pl_lay_col_slice = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl-col-slice"),
            bind_group_layouts: &[Some(&bgl_col), Some(&bgl_color_slice)],
            immediate_size: 0,
        });
        let bg_col = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-col"),
            layout: &bgl_col,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ccfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: hlay_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: vecs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: cloth_tri_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: col_data_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: hash_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: cons_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: topo_buf.as_entire_binding() },
            ],
        });
        let pl_eval_cons = mk_pl("eval_constraints_grad", &pl_lay_col, &col_mod, "eval_constraints_grad");
        let pl_prep_al_normals = mk_pl("prep_al_normals", &pl_lay_col, &col_mod, "prep_al_normals");
        let pl_update_al_seams = mk_pl("update_al_seams", &pl_lay_col, &col_mod, "update_al_seams");
        let pl_reduce_cords = mk_pl("reduce_cord_lengths", &pl_lay_col, &col_mod, "reduce_cord_lengths");
        let pl_hash_clear = mk_pl("hash_clear", &pl_lay_col, &col_mod, "hash_clear");
        let pl_hash_clear_counts = mk_pl("hash_clear_counts", &pl_lay_col, &col_mod, "hash_clear_counts");
        let pl_hash_insert = mk_pl("hash_insert_cloth_tris", &pl_lay_col_slice, &col_mod, "hash_insert_cloth_tris");
        let pl_detect_vt = mk_pl("detect_vt_pairs", &pl_lay_col_slice, &col_mod, "detect_vt_pairs");
        let pl_hash_insert_edges = mk_pl("hash_insert_cloth_edges", &pl_lay_col_slice, &col_mod, "hash_insert_cloth_edges");
        let pl_detect_ee = mk_pl("detect_ee_pairs", &pl_lay_col_slice, &col_mod, "detect_ee_pairs");
        let pl_vt_contact = mk_pl("eval_vt_contact_grad", &pl_lay_col, &col_mod, "eval_vt_contact_grad");
        let pl_ee_contact = mk_pl("eval_ee_contact_grad", &pl_lay_col, &col_mod, "eval_ee_contact_grad");
        let pl_vt_apply = mk_pl("apply_vt_contact_grad", &pl_lay_col, &col_mod, "apply_vt_contact_grad");
        let pl_body_contact = mk_pl("eval_body_contact_grad", &pl_lay_col, &col_mod, "eval_body_contact_grad");
        let pl_detect_body = mk_pl("detect_body_cands", &pl_lay_col_slice, &col_mod, "detect_body_cands");
        let pl_dat_vt = mk_pl("dat_vt_pass", &pl_lay_col, &col_mod, "dat_vt_pass");
        let pl_dat_ee = mk_pl("dat_ee_pass", &pl_lay_col, &col_mod, "dat_ee_pass");
        let pl_dat_col = mk_pl("dat_col_pass", &pl_lay_col, &col_mod, "dat_col_pass");
        let pl_dat_apply = mk_pl("dat_apply", &pl_lay_col, &col_mod, "dat_apply");

        let color_stride = dev.limits().min_uniform_buffer_offset_alignment.max(256);
        let mut color_entries: Vec<[u32; 4]> = Vec::new();
        for (ci, &(c_off, c_len)) in color_ranges.iter().enumerate() {
            color_entries.push([c_off, c_len, ci as u32, 0u32]);
        }
        let mut color_sub_slices: Vec<Vec<(u32, u32)>> = Vec::with_capacity(color_ranges.len());
        for (ci, &(c_off, c_len)) in color_ranges.iter().enumerate() {
            if c_len == 0 {
                color_sub_slices.push(Vec::new());
            } else if c_len <= COLOUR_SLICE_SIZE {
                color_sub_slices.push(vec![(ci as u32, c_len)]);
            } else {
                let mut subs = Vec::new();
                let mut pos_s = 0u32;
                while pos_s < c_len {
                    let sub_len = (c_len - pos_s).min(COLOUR_SLICE_SIZE);
                    let slot_idx = color_entries.len() as u32;
                    color_entries.push([c_off + pos_s, sub_len, ci as u32, 0u32]);
                    subs.push((slot_idx, sub_len));
                    pos_s += sub_len;
                }
                color_sub_slices.push(subs);
            }
        }
        if color_entries.is_empty() {
            color_entries.push([0; 4]);
        }
        let mut color_table = vec![0u8; color_entries.len() * color_stride as usize];
        for (si, words) in color_entries.iter().enumerate() {
            let off = si * color_stride as usize;
            color_table[off..off + 16].copy_from_slice(bytemuck::bytes_of(words));
        }
        let color_slice_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nedo-color-slice"),
            contents: &color_table,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg_color_slice = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-color-slice"),
            layout: &bgl_color_slice,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &color_slice_buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(16),
                }),
            }],
        });

        let detect_slice_stride = color_stride;
        let max_detect_items = n.max(prob.tris.len() as u32).max(n_edges);
        let n_detect_slices = max_detect_items.div_ceil(DETECT_SLICE_SIZE).max(1);
        let mut detect_table = vec![0u8; (1 + n_detect_slices as usize) * detect_slice_stride as usize];
        // Slot 0 = full range
        detect_table[0..16].copy_from_slice(bytemuck::bytes_of(&[0u32, u32::MAX, 0u32, 0u32]));
        for k in 0..n_detect_slices {
            let off = (1 + k as usize) * detect_slice_stride as usize;
            let words = [k * DETECT_SLICE_SIZE, DETECT_SLICE_SIZE, 0u32, 0u32];
            detect_table[off..off + 16].copy_from_slice(bytemuck::bytes_of(&words));
        }
        let detect_slice_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nedo-detect-slice"),
            contents: &detect_table,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg_detect_slice = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-detect-slice"),
            layout: &bgl_color_slice,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &detect_slice_buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(16),
                }),
            }],
        });
        let bgl_solve_color = mk_bgl(
            "bgl-solve-color",
            &[
                u_ent(0),
                u_ent(1),
                u_ent(2),
                rw_ent(3),
                rw_ent(4),
                ro_ent(5),
                ro_ent(6),
                ro_ent(7),
                ro_ent(8),
                ro_ent(9),
                ro_ent(10),
            ],
        );
        let pl_lay_solve_color = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl-solve-color"),
            bind_group_layouts: &[Some(&bgl_solve_color), Some(&bgl_color_slice)],
            immediate_size: 0,
        });
        let bg_solve_color = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-solve-color"),
            layout: &bgl_solve_color,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pcfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ccfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: hlay_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: hinges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: topo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: col_data_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: hash_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: cons_buf.as_entire_binding() },
            ],
        });
        let solve_color_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nedo-solve-color"),
            source: wgpu::ShaderSource::Wgsl(SOLVE_COLOR_WGSL.into()),
        });
        let pl_solve_color = mk_pl("solve_color", &pl_lay_solve_color, &solve_color_mod, "solve_color");

        let icfg_gpu = IndirectCfgGpu {
            off_pairs,
            max_vt_pairs,
            off_ee_pairs,
            max_ee_pairs,
            self_contact: u32::from(cfg.self_contact && !prob.tris.is_empty()),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let icfg_buf = mk_uniform("nedo-icfg", bytemuck::bytes_of(&icfg_gpu));
        let indirect_init = [0u32, 1, 1, 0, 0, 1, 1, 0];
        let indirect_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nedo-contact-indirect"),
            contents: bytemuck::cast_slice(&indirect_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        });
        let bgl_indirect = mk_bgl("bgl-indirect", &[u_ent(0), ro_ent(1), rw_ent(2)]);
        let pl_lay_indirect = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl-indirect"),
            bind_group_layouts: &[Some(&bgl_indirect)],
            immediate_size: 0,
        });
        let bg_indirect = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-indirect"),
            layout: &bgl_indirect,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: icfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: hash_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: indirect_buf.as_entire_binding() },
            ],
        });
        let ind_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nedo-prep-indirect"),
            source: wgpu::ShaderSource::Wgsl(PREP_INDIRECT_WGSL.into()),
        });
        let pl_prep_indirect = mk_pl("prep_contact_indirect", &pl_lay_indirect, &ind_mod, "prep_contact_indirect");

        let cheb_stride = dev.limits().min_uniform_buffer_offset_alignment.max(256);
        let cheb_slots = cfg.iterations.max(1);
        let (_cheb_buf, bg_cheb, pl_cheb) = if let Some(rho) = cfg
            .chebyshev_rho
            .filter(|r| r.is_finite() && *r > 0.0 && *r < 1.0)
        {
            let rho2 = rho * rho;
            const CHEB_WARMUP: u32 = 2;
            let mut table = vec![0u8; cheb_slots as usize * cheb_stride as usize];
            let mut omega = 1.0f64;
            for k in 0..cheb_slots {
                omega = if k <= CHEB_WARMUP || (cheb_slots > CHEB_WARMUP + 2 && k + 1 == cheb_slots) {
                    1.0
                } else if k == CHEB_WARMUP + 1 {
                    2.0 / (2.0 - rho2)
                } else {
                    4.0 / (4.0 - rho2 * omega)
                };
                let off = k as usize * cheb_stride as usize;
                let words = [omega as f32, 0.0, 0.0, 0.0];
                table[off..off + 16].copy_from_slice(bytemuck::bytes_of(&words));
            }
            let cbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nedo-cheb"),
                contents: &table,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bgl_cheb = mk_bgl(
                "bgl-cheb",
                &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(16),
                        },
                        count: None,
                    },
                    u_ent(1),
                    rw_ent(2),
                    rw_ent(3),
                ],
            );
            let pl_lay_cheb = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pl-cheb"),
                bind_group_layouts: &[Some(&bgl_cheb)],
                immediate_size: 0,
            });
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-cheb"),
                layout: &bgl_cheb,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &cbuf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: pcfg_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: pos_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: state_buf.as_entire_binding() },
                ],
            });
            let cheb_mod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nedo-chebyshev"),
                source: wgpu::ShaderSource::Wgsl(CHEB_WGSL.into()),
            });
            let pl = mk_pl("cheb_apply", &pl_lay_cheb, &cheb_mod, "cheb_apply");
            (Some(cbuf), Some(bg), Some(pl))
        } else {
            (None, None, None)
        };

        let has_constraints = !prob.springs.is_empty()
            || !prob.seams.is_empty()
            || !prob.compliant_attachments.is_empty()
            || !prob.sliding_cords.is_empty()
            || !prob.rod_bends.is_empty();
        let has_ramped_constraints = prob
            .springs
            .iter()
            .any(|s| s.ramp_duration > 0.0 || s.ramp_start > 0.0)
            || prob
                .seams
                .iter()
                .any(|s| s.ramp_duration > 0.0 || s.ramp_start > 0.0)
            || prob
                .compliant_attachments
                .iter()
                .any(|a| a.ramp_duration > 0.0 || a.ramp_start > 0.0)
            || prob
                .attachment_release
                .iter()
                .any(|r| r.is_finite() && *r >= 0.0)
            || prob
                .pressure_ramp
                .iter()
                .any(|r| r[1] > 0.0 || r[0] > 0.0)
            || prob
                .creases
                .values()
                .any(|c| c.ramp_duration > 0.0 || c.ramp_start > 0.0)
            || prob
                .sliding_cords
                .iter()
                .any(|c| c.ramp_duration > 0.0 || c.ramp_start > 0.0)
            || prob
                .rod_bends
                .iter()
                .any(|r| r.ramp[1] > 0.0 || r.ramp[0] > 0.0);
        let max_ramp_end_s = prob
            .springs
            .iter()
            .map(|s| s.ramp_start + s.ramp_duration)
            .chain(prob.seams.iter().map(|s| s.ramp_start + s.ramp_duration))
            .chain(
                prob.compliant_attachments
                    .iter()
                    .map(|a| a.ramp_start + a.ramp_duration),
            )
            .chain(
                prob.attachment_release
                    .iter()
                    .copied()
                    .filter(|r| r.is_finite() && *r >= 0.0),
            )
            .chain(prob.pressure_ramp.iter().map(|r| (r[0] + r[1]).max(0.0)))
            .chain(
                prob.creases
                    .values()
                    .map(|c| c.ramp_start + c.ramp_duration),
            )
            .chain(
                prob.sliding_cords
                    .iter()
                    .map(|c| c.ramp_start + c.ramp_duration),
            )
            .chain(
                prob.rod_bends
                    .iter()
                    .map(|r| (r.ramp[0] + r.ramp[1]).max(0.0) as f64),
            )
            .fold(0.0f64, f64::max);

        let solver = Self {
            gpu,
            cfg,
            n_verts: n,
            n_tris: prob.tris.len() as u32,
            n_edges,
            n_col_verts,
            n_col_tris,
            n_attach,
            n_seams,
            n_cords,
            n_rods,
            has_al_seams: has_al_seams || has_normal_offset_seams,
            has_constraints,
            has_ramped_constraints,
            max_ramp_end_s,
            max_vt_pairs,
            max_ee_pairs,
            n_parts,
            tile_verts,
            time_s: 0.0,
            step_count: 0,
            pcfg_gpu,
            ccfg_gpu,
            hlay_gpu,
            col_curr_cpu,
            col_tris_cpu,
            col_cell,
            col_pad,
            col_items_cap,
            col_bvh_meta,
            attach_verts,
            materials_cpu: prob.materials.clone(),
            tri_meta,
            hinge_meta,
            pos_buf,
            state_buf,
            vecs_buf,
            meta_buf,
            hash_buf,
            col_data_buf,
            cons_buf,
            pcfg_buf,
            ccfg_buf,
            bg_net,
            bg_net_octs,
            pl_reduce,
            pl_encode,
            pl_update,
            pl_scale,
            bg_phys,
            pl_begin,
            pl_predict,
            pl_reset_ref,
            pl_eval_elem,
            pl_propose,
            pl_propose_raw,
            pl_accept,
            pl_finish_vel,
            pl_update_inv_mass,
            cheb_slots,
            cheb_stride,
            _cheb_buf,
            bg_cheb,
            pl_cheb,
            bg_col,
            pl_eval_cons,
            pl_prep_al_normals,
            pl_update_al_seams,
            pl_reduce_cords,
            pl_hash_clear,
            pl_hash_clear_counts,
            pl_hash_insert,
            pl_detect_vt,
            pl_hash_insert_edges,
            pl_detect_ee,
            pl_vt_contact,
            pl_ee_contact,
            pl_vt_apply,
            pl_body_contact,
            pl_detect_body,
            pl_dat_vt,
            pl_dat_ee,
            pl_dat_col,
            pl_dat_apply,
            color_ranges,
            color_sub_slices,
            color_stride,
            _color_slice_buf: color_slice_buf,
            bg_color_slice,
            _detect_slice_buf: detect_slice_buf,
            bg_detect_slice,
            detect_slice_stride,
            bg_solve_color,
            pl_solve_color,
            indirect_buf,
            _icfg_buf: icfg_buf,
            bg_indirect,
            pl_prep_indirect,
            tris_buf,
            hinges_buf,
        };
        if let Some((offsets, items)) = init_col_csr {
            solver.gpu.queue.write_buffer(
                &solver.hash_buf,
                solver.hlay_gpu.off_col_hash as u64 * 4,
                bytemuck::cast_slice(&offsets),
            );
            if !items.is_empty() {
                solver.gpu.queue.write_buffer(
                    &solver.hash_buf,
                    solver.hlay_gpu.off_col_buckets as u64 * 4,
                    bytemuck::cast_slice(&items),
                );
            }
        }
        let _ = &mut col_cell;
        Ok(solver)
    }

    pub fn num_colors(&self) -> usize {
        self.color_ranges.len()
    }

    /// Rebuilds the GPU body-collider CSR spatial hash from `col_curr_cpu`.
    /// Called automatically after `update_collider_positions`.
    pub fn rebuild_collider_hash(&self) {
        if !self.col_bvh_meta.is_empty() && self.n_col_tris > 0 {
            let nodes = refit_col_bvh(&self.col_curr_cpu, &self.col_tris_cpu, &self.col_bvh_meta);
            self.gpu.queue.write_buffer(
                &self.col_data_buf,
                self.hlay_gpu.col_bucket_cap as u64 * 16,
                bytemuck::cast_slice(&nodes),
            );
            return;
        }
        if self.hlay_gpu.col_hash_mask == 0 || self.n_col_tris == 0 {
            return;
        }
        let (offsets, items) = build_col_csr(
            &self.col_curr_cpu,
            &self.col_tris_cpu,
            self.col_pad,
            self.col_cell,
            self.hlay_gpu.col_hash_mask + 1,
        );
        if items.len() <= self.col_items_cap as usize {
            self.gpu.queue.write_buffer(
                &self.hash_buf,
                self.hlay_gpu.off_col_hash as u64 * 4,
                bytemuck::cast_slice(&offsets),
            );
            if !items.is_empty() {
                self.gpu.queue.write_buffer(
                    &self.hash_buf,
                    self.hlay_gpu.off_col_buckets as u64 * 4,
                    bytemuck::cast_slice(&items),
                );
            }
        }
    }

    /// Updates all collider vertex positions for keyframed or skinned body motion,
    /// shifting previous positions to `col_prev` for exact contact velocity/friction,
    /// and rebuilds the GPU collider spatial hash when active.
    pub fn update_collider_positions(&mut self, positions: &[[f64; 3]]) -> Result<(), NedoError> {
        if positions.len() != self.n_col_verts as usize {
            return Err(NedoError::InvalidInput(format!(
                "collider position count mismatch: got {}, expected {}",
                positions.len(),
                self.n_col_verts
            )));
        }
        if self.n_col_verts == 0 {
            return Ok(());
        }
        // Upload old current positions into col_prev slot
        self.gpu.queue.write_buffer(
            &self.col_data_buf,
            self.hlay_gpu.off_col_prev as u64 * 16,
            bytemuck::cast_slice(&self.col_curr_cpu),
        );
        for (dst, src) in self.col_curr_cpu.iter_mut().zip(positions.iter()) {
            *dst = [src[0] as f32, src[1] as f32, src[2] as f32, 0.0];
        }
        self.gpu
            .queue
            .write_buffer(&self.col_data_buf, 0, bytemuck::cast_slice(&self.col_curr_cpu));
        self.rebuild_collider_hash();
        Ok(())
    }

    /// Updates a compliant attachment's 3D target position on GPU (for live interactive grabs/targets).
    pub fn update_attachment_target(&self, attach_idx: usize, target: [f64; 3]) -> Result<(), NedoError> {
        if attach_idx >= self.n_attach as usize {
            return Err(NedoError::InvalidInput(format!(
                "attachment index {attach_idx} out of range ({})",
                self.n_attach
            )));
        }
        let v = self.attach_verts[attach_idx];
        let rec = [
            target[0] as f32,
            target[1] as f32,
            target[2] as f32,
            f32::from_bits(v),
        ];
        let byte_off = (self.hlay_gpu.off_attach as u64 + attach_idx as u64 * 2) * 16;
        self.gpu
            .queue
            .write_buffer(&self.cons_buf, byte_off, bytemuck::bytes_of(&rec));
        Ok(())
    }

    /// Moves a pinned vertex (or pins a vertex at `pos`) directly in GPU state buffers.
    pub fn set_pinned_vertex(&self, vertex: u32, pos: [f64; 3]) -> Result<(), NedoError> {
        if vertex >= self.n_verts {
            return Err(NedoError::InvalidInput(format!(
                "vertex index {vertex} out of range ({})",
                self.n_verts
            )));
        }
        let rec = [pos[0] as f32, pos[1] as f32, pos[2] as f32, 0.0f32];
        let bytes = bytemuck::bytes_of(&rec);
        let n = self.n_verts as u64;
        let v = vertex as u64;
        self.gpu.queue.write_buffer(&self.pos_buf, v * 16, bytes);
        // Sync xt, xref, y_pred in state_buf so pinned vertex velocity stays zero
        self.gpu.queue.write_buffer(&self.state_buf, v * 16, bytes);
        self.gpu.queue.write_buffer(&self.state_buf, (n + v) * 16, bytes);
        self.gpu.queue.write_buffer(&self.state_buf, (3 * n + v) * 16, bytes);
        Ok(())
    }

    /// Updates a vertex's inverse mass (`0.0` = pinned, `1.0 / mass` = free) without moving it.
    pub fn set_vertex_inv_mass(&self, vertex: u32, inv_mass: f32) -> Result<(), NedoError> {
        if vertex >= self.n_verts {
            return Err(NedoError::InvalidInput(format!(
                "vertex index {vertex} out of range ({})",
                self.n_verts
            )));
        }
        let bytes = bytemuck::bytes_of(&inv_mass);
        let n = self.n_verts as u64;
        let v = vertex as u64;
        self.gpu.queue.write_buffer(&self.pos_buf, v * 16 + 12, bytes);
        self.gpu.queue.write_buffer(&self.state_buf, v * 16 + 12, bytes);
        self.gpu
            .queue
            .write_buffer(&self.state_buf, (n + v) * 16 + 12, bytes);
        Ok(())
    }

    /// Live-updates cloth material tables on GPU (`LiveMaterialUpdate`).
    pub fn update_materials(&mut self, materials: &[crate::mesh::ClothMaterial]) -> Result<(), NedoError> {
        let mut density_changed = false;
        let mut max_fric = 0.0f64;
        for (mi, new_m) in materials.iter().enumerate() {
            max_fric = max_fric.max(new_m.friction);
            if let Some(old_m) = self.materials_cpu.get(mi)
                && (old_m.density - new_m.density).abs() > 1e-12
            {
                density_changed = true;
            }
        }
        self.materials_cpu = materials.to_vec();

        if !self.tri_meta.is_empty() {
            let mut tris_gpu = Vec::with_capacity(self.tri_meta.len());
            for tm in &self.tri_meta {
                let mat = materials
                    .get(tm.mat_idx as usize)
                    .copied()
                    .unwrap_or_else(|| crate::mesh::ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.2));
                tris_gpu.push(TriDataGpu {
                    idx: tm.idx,
                    dm_inv: tm.dm_inv,
                    c2d: [
                        mat.c11 as f32,
                        mat.c22 as f32,
                        mat.c12 as f32,
                        mat.c66 as f32,
                    ],
                    params: [
                        tm.area,
                        mat.kappa as f32,
                        mat.buckling_warp as f32,
                        mat.buckling_weft as f32,
                    ],
                    press_ramp: [
                        tm.press_ramp[0],
                        tm.press_ramp[1],
                        tm.press_ramp[2],
                        mat.density as f32,
                    ],
                });
            }
            self.gpu
                .queue
                .write_buffer(&self.tris_buf, 0, bytemuck::cast_slice(&tris_gpu));
        }

        if !self.hinge_meta.is_empty() {
            let dir_bend = |m: &crate::mesh::ClothMaterial, psi: f64| -> f64 {
                let a = (m.bend_warp + m.bend_weft + 2.0 * m.bend_bias) * 0.25;
                let b = (m.bend_warp - m.bend_weft) * 0.5;
                let c = (m.bend_warp + m.bend_weft - 2.0 * m.bend_bias) * 0.25;
                (a + b * (2.0 * psi).cos() + c * (4.0 * psi).cos()).max(0.0)
            };
            let mut hinges_gpu = Vec::with_capacity(self.hinge_meta.len());
            for hm in &self.hinge_meta {
                let m0 = self
                    .tri_meta
                    .get(hm.t0 as usize)
                    .and_then(|tm| materials.get(tm.mat_idx as usize));
                let m1 = self
                    .tri_meta
                    .get(hm.t1 as usize)
                    .and_then(|tm| materials.get(tm.mat_idx as usize));
                let (b_val, kap_val) = match (m0, m1) {
                    (Some(a), Some(b)) => {
                        let b0 = dir_bend(a, hm.psi0);
                        let b1 = dir_bend(b, hm.psi1);
                        use crate::mesh::RestAngle;
                        match (a.rest_angle, b.rest_angle) {
                            (RestAngle::Flat, RestAngle::FromPositions) => (b0, a.kappa_bend),
                            (RestAngle::FromPositions, RestAngle::Flat) => (b1, b.kappa_bend),
                            _ => (0.5 * (b0 + b1), 0.5 * (a.kappa_bend + b.kappa_bend)),
                        }
                    }
                    (Some(a), None) => (dir_bend(a, hm.psi0), a.kappa_bend),
                    (None, Some(b)) => (dir_bend(b, hm.psi1), b.kappa_bend),
                    (None, None) => (0.0, 0.0),
                };
                let mut kb = (b_val * hm.len0 as f64 / hm.area_e as f64) as f32;
                if hm.crease[1] <= 0.0 && hm.crease[2] <= 0.0 && hm.crease[1] >= 0.0 {
                    kb *= hm.crease[0].max(0.0);
                }
                hinges_gpu.push(HingeDataGpu {
                    idx: hm.idx,
                    params: [hm.theta0, hm.len0, kb, kap_val as f32],
                    crease: hm.crease,
                });
            }
            self.gpu
                .queue
                .write_buffer(&self.hinges_buf, 0, bytemuck::cast_slice(&hinges_gpu));
        }

        if (self.ccfg_gpu.cloth_mu - max_fric as f32).abs() > 1e-6 {
            self.ccfg_gpu.cloth_mu = max_fric as f32;
            self.gpu
                .queue
                .write_buffer(&self.ccfg_buf, 0, bytemuck::bytes_of(&self.ccfg_gpu));
        }

        if density_changed && !self.tri_meta.is_empty() {
            let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bg_phys, &[]);
                pass.set_pipeline(&self.pl_update_inv_mass);
                pass.dispatch_workgroups(vx, vy, 1);
            }
            self.gpu.queue.submit([enc.finish()]);
        }
        Ok(())
    }

    fn record_detect(&self, pass: &mut wgpu::ComputePass<'_>) {
        let (hx, hy) = dispatch_2d(HASH_SIZE.max(self.n_verts).div_ceil(64));
        pass.set_bind_group(0, &self.bg_col, &[]);
        pass.set_pipeline(&self.pl_hash_clear);
        pass.dispatch_workgroups(hx, hy, 1);

        if self.cfg.self_contact && self.n_tris > 0 {
            let (tx, ty) = dispatch_2d(self.n_tris.div_ceil(64));
            pass.set_bind_group(1, &self.bg_detect_slice, &[0]);
            pass.set_pipeline(&self.pl_hash_insert);
            pass.dispatch_workgroups(tx, ty, 1);

            let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
            pass.set_pipeline(&self.pl_detect_vt);
            pass.dispatch_workgroups(vx, vy, 1);

            if self.max_ee_pairs > 0 && self.n_edges > 0 {
                let (cx, cy) = dispatch_2d(HASH_SIZE.div_ceil(64));
                pass.set_pipeline(&self.pl_hash_clear_counts);
                pass.dispatch_workgroups(cx, cy, 1);

                let (ex, ey) = dispatch_2d(self.n_edges.div_ceil(64));
                pass.set_bind_group(1, &self.bg_detect_slice, &[0]);
                pass.set_pipeline(&self.pl_hash_insert_edges);
                pass.dispatch_workgroups(ex, ey, 1);
                pass.set_pipeline(&self.pl_detect_ee);
                pass.dispatch_workgroups(ex, ey, 1);
            }
            pass.set_bind_group(0, &self.bg_indirect, &[]);
            pass.set_pipeline(&self.pl_prep_indirect);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if self.ccfg_gpu.off_col_cands != 0 {
            let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
            pass.set_bind_group(0, &self.bg_col, &[]);
            pass.set_bind_group(1, &self.bg_detect_slice, &[0]);
            pass.set_pipeline(&self.pl_detect_body);
            pass.dispatch_workgroups(vx, vy, 1);
        }
    }

    fn record_extra_grads(&self, pass: &mut wgpu::ComputePass<'_>, vx: u32, vy: u32) {
        let do_vt = self.cfg.self_contact && self.n_tris > 0 && self.cfg.cloth_contact_stiffness > 0.0;
        if !self.has_constraints && self.n_col_tris == 0 && !do_vt {
            return;
        }
        pass.set_bind_group(0, &self.bg_col, &[]);
        if self.n_cords > 0 {
            pass.set_pipeline(&self.pl_reduce_cords);
            pass.dispatch_workgroups(self.n_cords, 1, 1);
        }
        if self.has_constraints {
            pass.set_pipeline(&self.pl_eval_cons);
            pass.dispatch_workgroups(vx, vy, 1);
        }
        if self.n_col_tris > 0 {
            pass.set_pipeline(&self.pl_body_contact);
            pass.dispatch_workgroups(vx, vy, 1);
        }
        if do_vt {
            pass.set_pipeline(&self.pl_vt_contact);
            pass.dispatch_workgroups_indirect(&self.indirect_buf, 0);
            if self.max_ee_pairs > 0 {
                pass.set_pipeline(&self.pl_ee_contact);
                pass.dispatch_workgroups_indirect(&self.indirect_buf, 16);
            }
            pass.set_pipeline(&self.pl_vt_apply);
            pass.dispatch_workgroups(vx, vy, 1);
        }
    }

    fn record_dat(&self, pass: &mut wgpu::ComputePass<'_>) {
        if !self.cfg.enable_dat {
            return;
        }
        let body_active = self.n_col_tris > 0;
        let self_active = self.cfg.self_contact && self.n_tris > 0;
        if !body_active && !self_active {
            return;
        }
        pass.set_bind_group(0, &self.bg_col, &[]);
        if body_active {
            let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
            pass.set_pipeline(&self.pl_dat_col);
            pass.dispatch_workgroups(vx, vy, 1);
        }
        if self_active {
            pass.set_pipeline(&self.pl_dat_vt);
            pass.dispatch_workgroups_indirect(&self.indirect_buf, 0);
            if self.max_ee_pairs > 0 {
                pass.set_pipeline(&self.pl_dat_ee);
                pass.dispatch_workgroups_indirect(&self.indirect_buf, 16);
            }
        }
        let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
        pass.set_pipeline(&self.pl_dat_apply);
        pass.dispatch_workgroups(vx, vy, 1);
    }

    /// Runs ONE pure network forward + propose + accept step on pre-uploaded `vecs[0..N]` gradients
    /// (used for exact PyTorch numerical parity verification).
    pub fn run_network_only_step(
        &self,
        grads: &[[f32; 3]],
        pinned: &[bool],
    ) -> Result<NetworkStepOutput, NedoError> {
        let n = self.n_verts as usize;
        let g4: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let g = grads[i];
                let free = if pinned[i] { 0.0 } else { 1.0 };
                [g[0], g[1], g[2], free]
            })
            .collect();
        self.gpu.queue.write_buffer(&self.vecs_buf, 0, bytemuck::cast_slice(&g4));

        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let (tx, ty) = dispatch_2d(self.n_verts.div_ceil(self.tile_verts));
            let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
            pass.set_bind_group(0, &self.bg_net, &[]);
            pass.set_pipeline(&self.pl_reduce);
            pass.dispatch_workgroups(self.n_parts, 1, 1);
            pass.set_pipeline(&self.pl_encode);
            pass.dispatch_workgroups(tx, ty, 1);
            pass.set_pipeline(&self.pl_update);
            pass.dispatch_workgroups(tx, ty, 1);
            pass.set_pipeline(&self.pl_scale);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_bind_group(0, &self.bg_phys, &[]);
            pass.set_pipeline(&self.pl_propose_raw);
            pass.dispatch_workgroups(vx, vy, 1);
            pass.set_pipeline(&self.pl_accept);
            pass.dispatch_workgroups(vx, vy, 1);
        }
        self.gpu.queue.submit([enc.finish()]);

        let meta: Vec<f32> = self.gpu.read_pod(&self.meta_buf)?;
        let vecs: Vec<[f32; 4]> = self.gpu.read_pod(&self.vecs_buf)?;
        let ls = [
            meta[META_LOG_SCALE_OFF],
            meta[META_LOG_SCALE_OFF + 1],
            meta[META_LOG_SCALE_OFF + 2],
        ];
        let dirs: Vec<[f32; 3]> = (0..n).map(|i| [vecs[4 * n + i][0], vecs[4 * n + i][1], vecs[4 * n + i][2]]).collect();
        let upds: Vec<[f32; 3]> = (0..n).map(|i| [vecs[3 * n + i][0], vecs[3 * n + i][1], vecs[3 * n + i][2]]).collect();
        Ok((ls, dirs, upds))
    }

    /// Encodes `steps` full physics steps into chunked GPU command submissions
    /// (zero host sync between steps, while staying well under amdgpu/Windows TDR
    /// command-buffer watchdog limits on large meshes).
    pub fn step_many(&mut self, steps: u32) {

        if steps == 0 {
            return;
        }
        // A small but tightly folded mesh can have both the full edge/edge
        // broad phase and a BVH body. Vertex count alone underestimates this
        // work. Rebuild contacts every substep and apply DAT every sweep,
        // as in the resumable solver. Keep detection and each colour sweep
        // group in separate submissions instead of batching up to 100 sweeps.
        if self.max_ee_pairs != 0 && self.ccfg_gpu.off_col_cands != 0 {
            let chunks = self.step_chunks(1);
            for _ in 0..steps {
                self.begin_resumable_step_time();
                for chunk in &chunks {
                    self.encode_ops(&chunk.ops);
                }
            }
            return;
        }
        // Cap work per Vulkan command buffer to avoid amdgpu 2s CS lockup timeout
        // on heavy 20-iter / 150K-vert workloads.
        let iters_per_step = self.cfg.iterations.max(1);
        let vert_scale = (self.n_verts / 25_000).max(1);
        let base_chunk = (100u32 / (iters_per_step * vert_scale)).clamp(1, 16);
        let mut remaining = steps;
        while remaining > 0 {
            let max_steps_per_cmd = if self.has_ramped_constraints && self.time_s < self.max_ramp_end_s + self.cfg.dt {
                1
            } else {
                base_chunk
            };
            let chunk = remaining.min(max_steps_per_cmd);
            self.submit_chunk(chunk);
            remaining -= chunk;
        }
    }

    fn submit_chunk(&mut self, steps: u32) {
        // Advance time_s uniform to target time of this chunk before encoding so ramped seams/attachments activate cleanly.
        let target_t = (self.time_s + self.cfg.dt * steps as f64) as f32;
        if self.has_ramped_constraints {
            self.pcfg_gpu.time_s = target_t;
            self.ccfg_gpu.time_s = target_t;
            self.gpu.queue.write_buffer(&self.pcfg_buf, 0, bytemuck::bytes_of(&self.pcfg_gpu));
            self.gpu.queue.write_buffer(&self.ccfg_buf, 0, bytemuck::bytes_of(&self.ccfg_gpu));
        }
        let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
        let (tx, ty) = dispatch_2d(self.n_verts.div_ceil(self.tile_verts));
        let has_contact = (self.cfg.self_contact && self.n_tris > 0) || self.n_col_tris > 0;

        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nedo-steps"),
                timestamp_writes: None,
            });
            for _ in 0..steps {
                pass.set_bind_group(0, &self.bg_phys, &[]);
                pass.set_pipeline(&self.pl_begin);
                pass.dispatch_workgroups(vx, vy, 1);

                if self.has_al_seams && self.n_seams > 0 {
                    let (sx, sy) = dispatch_2d(self.n_seams.div_ceil(64));
                    pass.set_bind_group(0, &self.bg_col, &[]);
                    pass.set_pipeline(&self.pl_prep_al_normals);
                    pass.dispatch_workgroups(sx, sy, 1);
                }

                // During static relaxation a seam can cross a narrow contact
                // patch within one correction. Rebuild against this step's
                // reference positions, even at small h, as in step_chunks.
                if has_contact && (self.cfg.implicit_drag > 0.0
                    || self.cfg.dt > 0.0018
                    || self.step_count.is_multiple_of(2))
                {
                    self.record_detect(&mut pass);
                }

                pass.set_bind_group(0, &self.bg_phys, &[]);
                pass.set_pipeline(&self.pl_predict);
                pass.dispatch_workgroups(vx, vy, 1);
                self.record_dat(&mut pass);

                let mut cheb_iter = 0u32;
                for iter in 0..self.cfg.iterations {
                    if has_contact
                        && self.cfg.detect_every_iters > 0
                        && iter > 0
                        && iter % self.cfg.detect_every_iters == 0
                    {
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_reset_ref);
                        pass.dispatch_workgroups(vx, vy, 1);
                        self.record_detect(&mut pass);
                        cheb_iter = 0;
                    }

                    if self.cfg.colored_gauss_seidel {
                        if self.n_cords > 0 {
                            pass.set_bind_group(0, &self.bg_col, &[]);
                            pass.set_pipeline(&self.pl_reduce_cords);
                            pass.dispatch_workgroups(self.n_cords, 1, 1);
                        }
                        for (ci, &(_, c_len)) in self.color_ranges.iter().enumerate() {
                            if c_len == 0 {
                                continue;
                            }
                            let slice_off = ci as u32 * self.color_stride;
                            let (cx, cy) = dispatch_2d(c_len.div_ceil(64));
                            pass.set_bind_group(0, &self.bg_solve_color, &[]);
                            pass.set_pipeline(&self.pl_solve_color);
                            pass.set_bind_group(1, &self.bg_color_slice, &[slice_off]);
                            pass.dispatch_workgroups(cx, cy, 1);

                        }
                        if let (Some(pl_ch), Some(bg_ch)) = (&self.pl_cheb, &self.bg_cheb) {
                            let off = cheb_iter.min(self.cheb_slots - 1) * self.cheb_stride;
                            pass.set_bind_group(0, bg_ch, &[off]);
                            pass.set_pipeline(pl_ch);
                            pass.dispatch_workgroups(vx, vy, 1);
                            cheb_iter += 1;
                        }
                        if iter % 6 == 5 || iter + 1 == self.cfg.iterations {
                            self.record_dat(&mut pass);
                        }
                    } else {
                        // 1. Evaluate analytical incremental potential gradient
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_eval_elem);
                        pass.dispatch_workgroups(vx, vy, 1);
                        self.record_extra_grads(&mut pass, vx, vy);

                        // 2. 4-stage fused GNN forward pass (single pass or 8-octant equivariant)
                        pass.set_bind_group(0, &self.bg_net, &[]);
                        pass.set_pipeline(&self.pl_reduce);
                        pass.dispatch_workgroups(self.n_parts, 1, 1);
                        if self.cfg.reflection_equivariance {
                            for bg_oct in &self.bg_net_octs {
                                pass.set_bind_group(0, bg_oct, &[]);
                                pass.set_pipeline(&self.pl_encode);
                                pass.dispatch_workgroups(tx, ty, 1);
                                pass.set_pipeline(&self.pl_update);
                                pass.dispatch_workgroups(tx, ty, 1);
                                pass.set_pipeline(&self.pl_scale);
                                pass.dispatch_workgroups(1, 1, 1);
                            }
                        } else {
                            pass.set_bind_group(0, &self.bg_net, &[]);
                            pass.set_pipeline(&self.pl_encode);
                            pass.dispatch_workgroups(tx, ty, 1);
                            pass.set_pipeline(&self.pl_update);
                            pass.dispatch_workgroups(tx, ty, 1);
                            pass.set_pipeline(&self.pl_scale);
                            pass.dispatch_workgroups(1, 1, 1);
                        }

                        // 3. Propose + optional Chebyshev + DAT truncation + accept history
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_propose);
                        pass.dispatch_workgroups(vx, vy, 1);
                        if let (Some(pl_ch), Some(bg_ch)) = (&self.pl_cheb, &self.bg_cheb) {
                            let off = cheb_iter.min(self.cheb_slots - 1) * self.cheb_stride;
                            pass.set_bind_group(0, bg_ch, &[off]);
                            pass.set_pipeline(pl_ch);
                            pass.dispatch_workgroups(vx, vy, 1);
                            cheb_iter += 1;
                        }
                        self.record_dat(&mut pass);

                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_accept);
                        pass.dispatch_workgroups(vx, vy, 1);
                    }
                }

                // Final residual gradient evaluation & velocity update
                pass.set_bind_group(0, &self.bg_phys, &[]);
                pass.set_pipeline(&self.pl_eval_elem);
                pass.dispatch_workgroups(vx, vy, 1);
                self.record_extra_grads(&mut pass, vx, vy);
                pass.set_bind_group(0, &self.bg_phys, &[]);
                pass.set_pipeline(&self.pl_finish_vel);
                pass.dispatch_workgroups(vx, vy, 1);

                self.step_count += 1;
                self.time_s += self.cfg.dt;
                if self.has_al_seams
                    && self.n_seams > 0
                    && self.step_count.is_multiple_of(self.cfg.al_update_interval.max(1) as u64)
                {
                    let (sx, sy) = dispatch_2d(self.n_seams.div_ceil(64));
                    pass.set_bind_group(0, &self.bg_col, &[]);
                    pass.set_pipeline(&self.pl_update_al_seams);
                    pass.dispatch_workgroups(sx, sy, 1);
                }
            }
        }
        self.gpu.queue.submit([enc.finish()]);
        self.pcfg_gpu.time_s = self.time_s as f32;
        self.ccfg_gpu.time_s = self.time_s as f32;
        self.gpu.queue.write_buffer(&self.pcfg_buf, 0, bytemuck::bytes_of(&self.pcfg_gpu));
        self.gpu.queue.write_buffer(&self.ccfg_buf, 0, bytemuck::bytes_of(&self.ccfg_gpu));
    }

    /// Writes the target substep `time_s` uniforms before executing a resumable step's chunks.
    pub fn begin_resumable_step_time(&mut self) {
        let target_t = (self.time_s + self.cfg.dt) as f32;
        if self.has_ramped_constraints {
            self.pcfg_gpu.time_s = target_t;
            self.ccfg_gpu.time_s = target_t;
            self.gpu
                .queue
                .write_buffer(&self.pcfg_buf, 0, bytemuck::bytes_of(&self.pcfg_gpu));
            self.gpu
                .queue
                .write_buffer(&self.ccfg_buf, 0, bytemuck::bytes_of(&self.ccfg_gpu));
        }
    }

    /// Builds the resumable chunk list for one physics substep (`level == 1` coarse, `level >= 2` fine sliced).
    pub fn step_chunks(&self, level: u8) -> Vec<NedoStepChunk> {
        let has_contact = (self.cfg.self_contact && self.n_tris > 0) || self.n_col_tris > 0;
        let mut chunks = Vec::new();
        let push_detect = |chunks: &mut Vec<NedoStepChunk>, iterate_after: u32, with_reset: bool| {
            if !has_contact {
                if with_reset {
                    chunks.push(NedoStepChunk {
                        ops: vec![NedoOp::ResetRef],
                        kind: NedoChunkKind::Other,
                        iterate_after,
                        sweep_completed: false,
                        finishes_step: false,
                    });
                }
                return;
            }
            if level < 2 {
                let mut ops = Vec::new();
                if with_reset {
                    ops.push(NedoOp::ResetRef);
                }
                ops.push(NedoOp::DetectAll);
                chunks.push(NedoStepChunk {
                    ops,
                    kind: NedoChunkKind::Detect,
                    iterate_after,
                    sweep_completed: false,
                    finishes_step: false,
                });
                return;
            }
            if with_reset {
                chunks.push(NedoStepChunk {
                    ops: vec![NedoOp::ResetRef],
                    kind: NedoChunkKind::Other,
                    iterate_after,
                    sweep_completed: false,
                    finishes_step: false,
                });
            }
            chunks.push(NedoStepChunk {
                ops: vec![NedoOp::DetectHashClearAndTris],
                kind: NedoChunkKind::Detect,
                iterate_after,
                sweep_completed: false,
                finishes_step: false,
            });
            if self.cfg.self_contact && self.n_tris > 0 {
                let mut off = 0u32;
                let mut slot = 1u32;
                while off < self.n_tris {
                    let count = (self.n_tris - off).min(DETECT_SLICE_SIZE);
                    chunks.push(NedoStepChunk {
                        ops: vec![NedoOp::DetectTriSlice {
                            slice_slot: slot,
                            count,
                        }],
                        kind: NedoChunkKind::Detect,
                        iterate_after,
                        sweep_completed: false,
                        finishes_step: false,
                    });
                    off += count;
                    slot += 1;
                }
                off = 0;
                slot = 1;
                while off < self.n_verts {
                    let count = (self.n_verts - off).min(DETECT_SLICE_SIZE);
                    chunks.push(NedoStepChunk {
                        ops: vec![NedoOp::DetectVtSlice {
                            slice_slot: slot,
                            count,
                        }],
                        kind: NedoChunkKind::Detect,
                        iterate_after,
                        sweep_completed: false,
                        finishes_step: false,
                    });
                    off += count;
                    slot += 1;
                }
                if self.max_ee_pairs > 0 && self.n_edges > 0 {
                    chunks.push(NedoStepChunk {
                        ops: vec![NedoOp::DetectEePrep],
                        kind: NedoChunkKind::Detect,
                        iterate_after,
                        sweep_completed: false,
                        finishes_step: false,
                    });
                    off = 0;
                    slot = 1;
                    while off < self.n_edges {
                        let count = (self.n_edges - off).min(DETECT_SLICE_SIZE);
                        chunks.push(NedoStepChunk {
                            ops: vec![NedoOp::DetectEeInsertSlice {
                                slice_slot: slot,
                                count,
                            }],
                            kind: NedoChunkKind::Detect,
                            iterate_after,
                            sweep_completed: false,
                            finishes_step: false,
                        });
                        off += count;
                        slot += 1;
                    }
                    off = 0;
                    slot = 1;
                    while off < self.n_edges {
                        let count = (self.n_edges - off).min(DETECT_SLICE_SIZE);
                        chunks.push(NedoStepChunk {
                            ops: vec![NedoOp::DetectEeSlice {
                                slice_slot: slot,
                                count,
                            }],
                            kind: NedoChunkKind::Detect,
                            iterate_after,
                            sweep_completed: false,
                            finishes_step: false,
                        });
                        off += count;
                        slot += 1;
                    }
                }
                chunks.push(NedoStepChunk {
                    ops: vec![NedoOp::DetectPrepIndirect],
                    kind: NedoChunkKind::Detect,
                    iterate_after,
                    sweep_completed: false,
                    finishes_step: false,
                });
            }
            if self.ccfg_gpu.off_col_cands != 0 {
                let mut off = 0u32;
                let mut slot = 1u32;
                while off < self.n_verts {
                    let count = (self.n_verts - off).min(DETECT_SLICE_SIZE);
                    chunks.push(NedoStepChunk {
                        ops: vec![NedoOp::DetectBodySlice {
                            slice_slot: slot,
                            count,
                        }],
                        kind: NedoChunkKind::Detect,
                        iterate_after,
                        sweep_completed: false,
                        finishes_step: false,
                    });
                    off += count;
                    slot += 1;
                }
            }
        };

        chunks.push(NedoStepChunk {
            ops: vec![NedoOp::BeginStep],
            kind: NedoChunkKind::Other,
            iterate_after: 0,
            sweep_completed: false,
            finishes_step: false,
        });
        push_detect(&mut chunks, 0, false);
        chunks.push(NedoStepChunk {
            ops: vec![NedoOp::PredictAndDat],
            kind: NedoChunkKind::Other,
            iterate_after: 0,
            sweep_completed: false,
            finishes_step: false,
        });

        let mut cheb_iter = 0u32;
        for iter in 0..self.cfg.iterations {
            if has_contact
                && self.cfg.detect_every_iters > 0
                && iter > 0
                && iter % self.cfg.detect_every_iters == 0
            {
                push_detect(&mut chunks, iter, true);
                cheb_iter = 0;
            }
            if self.cfg.colored_gauss_seidel {
                if level < 2 {
                    let mut ops = Vec::new();
                    if self.n_cords > 0 {
                        ops.push(NedoOp::ReduceCords);
                    }
                    for (ci, &(_, c_len)) in self.color_ranges.iter().enumerate() {
                        if c_len == 0 {
                            continue;
                        }
                        ops.push(NedoOp::ColourSweep {
                            slice_slot: ci as u32,
                            count: c_len,
                            dat_apply: has_contact && self.cfg.enable_dat,
                        });
                    }
                    ops.push(NedoOp::SweepTail { cheb_iter });
                    chunks.push(NedoStepChunk {
                        ops,
                        kind: NedoChunkKind::Colour,
                        iterate_after: iter + 1,
                        sweep_completed: true,
                        finishes_step: false,
                    });
                } else {
                    if self.n_cords > 0 {
                        chunks.push(NedoStepChunk {
                            ops: vec![NedoOp::ReduceCords],
                            kind: NedoChunkKind::Other,
                            iterate_after: iter,
                            sweep_completed: false,
                            finishes_step: false,
                        });
                    }
                    for subs in &self.color_sub_slices {
                        let last_idx = subs.len().saturating_sub(1);
                        for (si, &(slot, sub_len)) in subs.iter().enumerate() {
                            chunks.push(NedoStepChunk {
                                ops: vec![NedoOp::ColourSweep {
                                    slice_slot: slot,
                                    count: sub_len,
                                    dat_apply: si == last_idx && has_contact && self.cfg.enable_dat,
                                }],
                                kind: NedoChunkKind::Colour,
                                iterate_after: iter,
                                sweep_completed: false,
                                finishes_step: false,
                            });
                        }
                    }
                    chunks.push(NedoStepChunk {
                        ops: vec![NedoOp::SweepTail { cheb_iter }],
                        kind: NedoChunkKind::SweepTail,
                        iterate_after: iter + 1,
                        sweep_completed: true,
                        finishes_step: false,
                    });
                }
                if self.pl_cheb.is_some() {
                    cheb_iter += 1;
                }
            } else {
                let mut ops = Vec::new();
                if self.n_cords > 0 {
                    ops.push(NedoOp::ReduceCords);
                }
                ops.push(NedoOp::JacobiIter { cheb_iter });
                chunks.push(NedoStepChunk {
                    ops,
                    kind: NedoChunkKind::Colour,
                    iterate_after: iter + 1,
                    sweep_completed: true,
                    finishes_step: false,
                });
                if self.pl_cheb.is_some() {
                    cheb_iter += 1;
                }
            }
        }

        chunks.push(NedoStepChunk {
            ops: vec![NedoOp::FinishStep],
            kind: NedoChunkKind::Other,
            iterate_after: self.cfg.iterations,
            sweep_completed: false,
            finishes_step: true,
        });
        chunks
    }

    /// Encodes a batch of `NedoOp`s into one compute pass and advances `step_count`/`time_s` on `FinishStep`.
    pub fn encode_ops(&mut self, ops: &[NedoOp]) {
        let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
        let (tx, ty) = dispatch_2d(self.n_verts.div_ceil(self.tile_verts));
        let mut finished = false;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nedo-slice"),
                timestamp_writes: None,
            });
            for op in ops {
                match *op {
                    NedoOp::BeginStep => {
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_begin);
                        pass.dispatch_workgroups(vx, vy, 1);
                        if self.has_al_seams && self.n_seams > 0 {
                            let (sx, sy) = dispatch_2d(self.n_seams.div_ceil(64));
                            pass.set_bind_group(0, &self.bg_col, &[]);
                            pass.set_pipeline(&self.pl_prep_al_normals);
                            pass.dispatch_workgroups(sx, sy, 1);
                        }
                    }
                    NedoOp::DetectAll => {
                        self.record_detect(&mut pass);
                    }
                    NedoOp::DetectHashClearAndTris => {
                        let (hx, hy) = dispatch_2d(HASH_SIZE.max(self.n_verts).div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_pipeline(&self.pl_hash_clear);
                        pass.dispatch_workgroups(hx, hy, 1);
                    }
                    NedoOp::DetectTriSlice { slice_slot, count } => {
                        let (sx, sy) = dispatch_2d(count.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_bind_group(1, &self.bg_detect_slice, &[slice_slot * self.detect_slice_stride]);
                        pass.set_pipeline(&self.pl_hash_insert);
                        pass.dispatch_workgroups(sx, sy, 1);
                    }
                    NedoOp::DetectVtSlice { slice_slot, count } => {
                        let (sx, sy) = dispatch_2d(count.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_bind_group(1, &self.bg_detect_slice, &[slice_slot * self.detect_slice_stride]);
                        pass.set_pipeline(&self.pl_detect_vt);
                        pass.dispatch_workgroups(sx, sy, 1);
                    }
                    NedoOp::DetectEePrep => {
                        let (cx, cy) = dispatch_2d(HASH_SIZE.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_pipeline(&self.pl_hash_clear_counts);
                        pass.dispatch_workgroups(cx, cy, 1);
                    }
                    NedoOp::DetectEeInsertSlice { slice_slot, count } => {
                        let (sx, sy) = dispatch_2d(count.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_bind_group(1, &self.bg_detect_slice, &[slice_slot * self.detect_slice_stride]);
                        pass.set_pipeline(&self.pl_hash_insert_edges);
                        pass.dispatch_workgroups(sx, sy, 1);
                    }
                    NedoOp::DetectEeSlice { slice_slot, count } => {
                        let (sx, sy) = dispatch_2d(count.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_bind_group(1, &self.bg_detect_slice, &[slice_slot * self.detect_slice_stride]);
                        pass.set_pipeline(&self.pl_detect_ee);
                        pass.dispatch_workgroups(sx, sy, 1);
                    }
                    NedoOp::DetectPrepIndirect => {
                        pass.set_bind_group(0, &self.bg_indirect, &[]);
                        pass.set_pipeline(&self.pl_prep_indirect);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    NedoOp::DetectBodySlice { slice_slot, count } => {
                        let (sx, sy) = dispatch_2d(count.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_col, &[]);
                        pass.set_bind_group(1, &self.bg_detect_slice, &[slice_slot * self.detect_slice_stride]);
                        pass.set_pipeline(&self.pl_detect_body);
                        pass.dispatch_workgroups(sx, sy, 1);
                    }
                    NedoOp::PredictAndDat => {
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_predict);
                        pass.dispatch_workgroups(vx, vy, 1);
                        self.record_dat(&mut pass);
                    }
                    NedoOp::ResetRef => {
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_reset_ref);
                        pass.dispatch_workgroups(vx, vy, 1);
                    }
                    NedoOp::ReduceCords => {
                        if self.n_cords > 0 {
                            pass.set_bind_group(0, &self.bg_col, &[]);
                            pass.set_pipeline(&self.pl_reduce_cords);
                            pass.dispatch_workgroups(self.n_cords, 1, 1);
                        }
                    }
                    NedoOp::ColourSweep {
                        slice_slot,
                        count,
                        dat_apply,
                    } => {
                        let slice_off = slice_slot * self.color_stride;
                        let (cx, cy) = dispatch_2d(count.div_ceil(64));
                        pass.set_bind_group(0, &self.bg_solve_color, &[]);
                        pass.set_pipeline(&self.pl_solve_color);
                        pass.set_bind_group(1, &self.bg_color_slice, &[slice_off]);
                        pass.dispatch_workgroups(cx, cy, 1);
                        if dat_apply {
                            pass.set_bind_group(0, &self.bg_col, &[]);
                            pass.set_pipeline(&self.pl_dat_apply);
                            pass.dispatch_workgroups(vx, vy, 1);
                        }
                    }
                    NedoOp::SweepTail { cheb_iter } => {
                        if let (Some(pl_ch), Some(bg_ch)) = (&self.pl_cheb, &self.bg_cheb) {
                            let off = cheb_iter.min(self.cheb_slots - 1) * self.cheb_stride;
                            pass.set_bind_group(0, bg_ch, &[off]);
                            pass.set_pipeline(pl_ch);
                            pass.dispatch_workgroups(vx, vy, 1);
                        }
                        self.record_dat(&mut pass);
                    }
                    NedoOp::JacobiIter { cheb_iter } => {
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_eval_elem);
                        pass.dispatch_workgroups(vx, vy, 1);
                        self.record_extra_grads(&mut pass, vx, vy);

                        pass.set_bind_group(0, &self.bg_net, &[]);
                        pass.set_pipeline(&self.pl_reduce);
                        pass.dispatch_workgroups(self.n_parts, 1, 1);
                        if self.cfg.reflection_equivariance {
                            for bg_oct in &self.bg_net_octs {
                                pass.set_bind_group(0, bg_oct, &[]);
                                pass.set_pipeline(&self.pl_encode);
                                pass.dispatch_workgroups(tx, ty, 1);
                                pass.set_pipeline(&self.pl_update);
                                pass.dispatch_workgroups(tx, ty, 1);
                                pass.set_pipeline(&self.pl_scale);
                                pass.dispatch_workgroups(1, 1, 1);
                            }
                        } else {
                            pass.set_bind_group(0, &self.bg_net, &[]);
                            pass.set_pipeline(&self.pl_encode);
                            pass.dispatch_workgroups(tx, ty, 1);
                            pass.set_pipeline(&self.pl_update);
                            pass.dispatch_workgroups(tx, ty, 1);
                            pass.set_pipeline(&self.pl_scale);
                            pass.dispatch_workgroups(1, 1, 1);
                        }

                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_propose);
                        pass.dispatch_workgroups(vx, vy, 1);
                        if let (Some(pl_ch), Some(bg_ch)) = (&self.pl_cheb, &self.bg_cheb) {
                            let off = cheb_iter.min(self.cheb_slots - 1) * self.cheb_stride;
                            pass.set_bind_group(0, bg_ch, &[off]);
                            pass.set_pipeline(pl_ch);
                            pass.dispatch_workgroups(vx, vy, 1);
                        }
                        self.record_dat(&mut pass);

                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_accept);
                        pass.dispatch_workgroups(vx, vy, 1);
                    }
                    NedoOp::FinishStep => {
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_eval_elem);
                        pass.dispatch_workgroups(vx, vy, 1);
                        self.record_extra_grads(&mut pass, vx, vy);
                        pass.set_bind_group(0, &self.bg_phys, &[]);
                        pass.set_pipeline(&self.pl_finish_vel);
                        pass.dispatch_workgroups(vx, vy, 1);
                        finished = true;
                    }
                }
            }
            if finished {
                self.step_count += 1;
                self.time_s += self.cfg.dt;
                if self.has_al_seams
                    && self.n_seams > 0
                    && self.step_count.is_multiple_of(self.cfg.al_update_interval.max(1) as u64)
                {
                    let (sx, sy) = dispatch_2d(self.n_seams.div_ceil(64));
                    pass.set_bind_group(0, &self.bg_col, &[]);
                    pass.set_pipeline(&self.pl_update_al_seams);
                    pass.dispatch_workgroups(sx, sy, 1);
                }
            }
        }
        self.gpu.queue.submit([enc.finish()]);
        if finished {
            self.pcfg_gpu.time_s = self.time_s as f32;
            self.ccfg_gpu.time_s = self.time_s as f32;
            self.gpu
                .queue
                .write_buffer(&self.pcfg_buf, 0, bytemuck::bytes_of(&self.pcfg_gpu));
            self.gpu
                .queue
                .write_buffer(&self.ccfg_buf, 0, bytemuck::bytes_of(&self.ccfg_gpu));
        }
    }

    /// Runs one physics step with per-stage GPU hardware timestamps (`TIMESTAMP_QUERY`).
    pub fn profile_step(&mut self) -> Result<StepProfile, NedoError> {
        if !self.gpu.features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Err(NedoError::Device("TIMESTAMP_QUERY feature not available".into()));
        }
        let period_ns = self.gpu.queue.get_timestamp_period() as f64;
        let iters = self.cfg.iterations;
        // Max passes per step: 4 (begin/detect/predict/dat) + iters * 9 + 3 (final)
        let cap = (16 + iters * 12) * 2;
        let qs = self.gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("nedo-prof-qs"),
            ty: wgpu::QueryType::Timestamp,
            count: cap,
        });
        let resolve_buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nedo-prof-buf"),
            size: cap as u64 * 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let (vx, vy) = dispatch_2d(self.n_verts.div_ceil(64));
        let (tx, ty) = dispatch_2d(self.n_verts.div_ceil(self.tile_verts));
        let has_contact = (self.cfg.self_contact && self.n_tris > 0) || self.n_col_tris > 0;

        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut qidx = 0u32;
        let mut labels: Vec<(&'static str, u32, u32)> = Vec::new();
        let mut timed = |tag: &'static str, enc: &mut wgpu::CommandEncoder, f: &dyn Fn(&mut wgpu::ComputePass<'_>)| {
            let b = qidx;
            let e = qidx + 1;
            qidx += 2;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(tag),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &qs,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: Some(e),
                }),
            });
            f(&mut pass);
            labels.push((tag, b, e));
        };

        timed("other", &mut enc, &|p| {
            p.set_bind_group(0, &self.bg_phys, &[]);
            p.set_pipeline(&self.pl_begin);
            p.dispatch_workgroups(vx, vy, 1);
        });
        if has_contact {
            timed("detect", &mut enc, &|p| self.record_detect(p));
        }
        timed("other", &mut enc, &|p| {
            p.set_bind_group(0, &self.bg_phys, &[]);
            p.set_pipeline(&self.pl_predict);
            p.dispatch_workgroups(vx, vy, 1);
        });
        if self.cfg.enable_dat && has_contact {
            timed("dat", &mut enc, &|p| self.record_dat(p));
        }
        let mut cheb_iter = 0u32;
        for iter in 0..iters {
            if has_contact
                && self.cfg.detect_every_iters > 0
                && iter > 0
                && iter % self.cfg.detect_every_iters == 0
            {
                timed("detect", &mut enc, &|p| {
                    p.set_bind_group(0, &self.bg_phys, &[]);
                    p.set_pipeline(&self.pl_reset_ref);
                    p.dispatch_workgroups(vx, vy, 1);
                    self.record_detect(p);
                });
                cheb_iter = 0;
            }
            timed("eval_elem", &mut enc, &|p| {
                p.set_bind_group(0, &self.bg_phys, &[]);
                p.set_pipeline(&self.pl_eval_elem);
                p.dispatch_workgroups(vx, vy, 1);
            });
            if self.has_constraints
                || self.n_col_tris > 0
                || (self.cfg.self_contact && self.n_tris > 0 && self.cfg.cloth_contact_stiffness > 0.0)
            {
                timed("extra_grad", &mut enc, &|p| self.record_extra_grads(p, vx, vy));
            }
            timed("reduce", &mut enc, &|p| {
                p.set_bind_group(0, &self.bg_net, &[]);
                p.set_pipeline(&self.pl_reduce);
                p.dispatch_workgroups(self.n_parts, 1, 1);
            });
            if self.cfg.reflection_equivariance {
                for bg_oct in &self.bg_net_octs {
                    timed("encode", &mut enc, &|p| {
                        p.set_bind_group(0, bg_oct, &[]);
                        p.set_pipeline(&self.pl_encode);
                        p.dispatch_workgroups(tx, ty, 1);
                    });
                    timed("update", &mut enc, &|p| {
                        p.set_bind_group(0, bg_oct, &[]);
                        p.set_pipeline(&self.pl_update);
                        p.dispatch_workgroups(tx, ty, 1);
                    });
                    timed("scale", &mut enc, &|p| {
                        p.set_bind_group(0, bg_oct, &[]);
                        p.set_pipeline(&self.pl_scale);
                        p.dispatch_workgroups(1, 1, 1);
                    });
                }
            } else {
                timed("encode", &mut enc, &|p| {
                    p.set_bind_group(0, &self.bg_net, &[]);
                    p.set_pipeline(&self.pl_encode);
                    p.dispatch_workgroups(tx, ty, 1);
                });
                timed("update", &mut enc, &|p| {
                    p.set_bind_group(0, &self.bg_net, &[]);
                    p.set_pipeline(&self.pl_update);
                    p.dispatch_workgroups(tx, ty, 1);
                });
                timed("scale", &mut enc, &|p| {
                    p.set_bind_group(0, &self.bg_net, &[]);
                    p.set_pipeline(&self.pl_scale);
                    p.dispatch_workgroups(1, 1, 1);
                });
            }
            let cur_cheb_iter = cheb_iter;
            timed("propose", &mut enc, &|p| {
                p.set_bind_group(0, &self.bg_phys, &[]);
                p.set_pipeline(&self.pl_propose);
                p.dispatch_workgroups(vx, vy, 1);
                if let (Some(pl_ch), Some(bg_ch)) = (&self.pl_cheb, &self.bg_cheb) {
                    let off = cur_cheb_iter.min(self.cheb_slots - 1) * self.cheb_stride;
                    p.set_bind_group(0, bg_ch, &[off]);
                    p.set_pipeline(pl_ch);
                    p.dispatch_workgroups(vx, vy, 1);
                }
            });
            if self.pl_cheb.is_some() {
                cheb_iter += 1;
            }
            if self.cfg.enable_dat && has_contact {
                timed("dat", &mut enc, &|p| self.record_dat(p));
            }
            timed("propose", &mut enc, &|p| {
                p.set_bind_group(0, &self.bg_phys, &[]);
                p.set_pipeline(&self.pl_accept);
                p.dispatch_workgroups(vx, vy, 1);
            });
        }
        timed("eval_elem", &mut enc, &|p| {
            p.set_bind_group(0, &self.bg_phys, &[]);
            p.set_pipeline(&self.pl_eval_elem);
            p.dispatch_workgroups(vx, vy, 1);
        });
        timed("other", &mut enc, &|p| {
            p.set_bind_group(0, &self.bg_phys, &[]);
            p.set_pipeline(&self.pl_finish_vel);
            p.dispatch_workgroups(vx, vy, 1);
        });
        
        self.gpu.queue.submit([enc.finish()]);
        self.step_count += 1;
        self.time_s += self.cfg.dt;

        let ts: Vec<u64> = self.gpu.read_pod(&resolve_buf)?;
        let mut prof = StepProfile::default();
        for (tag, b, e) in labels {
            let dt_ms = ts[e as usize].saturating_sub(ts[b as usize]) as f64 * period_ns * 1e-6;
            match tag {
                "detect" => prof.detect_ms += dt_ms,
                "eval_elem" => prof.eval_elem_ms += dt_ms,
                "extra_grad" => prof.extra_grad_ms += dt_ms,
                "reduce" => prof.reduce_ms += dt_ms,
                "encode" => prof.encode_ms += dt_ms,
                "update" => prof.update_ms += dt_ms,
                "scale" => prof.scale_ms += dt_ms,
                "propose" => prof.propose_accept_ms += dt_ms,
                "dat" => prof.dat_ms += dt_ms,
                _ => {}
            }
            prof.total_ms += dt_ms;
        }
        Ok(prof)
    }

    pub fn read_positions(&self) -> Result<Vec<[f32; 4]>, NedoError> {
        self.gpu.read_pod(&self.pos_buf)
    }

    pub fn read_velocities(&self) -> Result<Vec<[f32; 4]>, NedoError> {
        let all: Vec<[f32; 4]> = self.gpu.read_pod(&self.state_buf)?;
        let n = self.n_verts as usize;
        Ok(all[2 * n..3 * n].to_vec())
    }

    pub fn read_stats(&self) -> Result<StepStats, NedoError> {
        let pos: Vec<[f32; 4]> = self.gpu.read_pod(&self.pos_buf)?;
        let state: Vec<[f32; 4]> = self.gpu.read_pod(&self.state_buf)?;
        let vecs: Vec<[f32; 4]> = self.gpu.read_pod(&self.vecs_buf)?;
        let n = self.n_verts as usize;
        let mut ss = 0.0f64;
        let mut rmax = 0.0f64;
        let mut vmax = 0.0f64;
        let mut kinetic_energy_j = 0.0;
        let mut n_free = 0usize;
        let mut nonfinite = 0u32;
        for i in 0..n {
            let p = pos[i];
            let v = state[2 * n + i];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                nonfinite += 1;
                continue;
            }
            if p[3] > 0.0 {
                let g = vecs[i];
                let gn = ((g[0] as f64).powi(2) + (g[1] as f64).powi(2) + (g[2] as f64).powi(2)).sqrt();
                ss += gn * gn;
                rmax = rmax.max(gn);
                let vn = ((v[0] as f64).powi(2) + (v[1] as f64).powi(2) + (v[2] as f64).powi(2)).sqrt();
                vmax = vmax.max(vn);
                kinetic_energy_j += 0.5 * vn * vn / f64::from(p[3]);
                n_free += 1;
            }
        }
        let (vt_pairs, ee_pairs) = if self.cfg.self_contact && self.n_tris > 0 {
            let hb: Vec<u32> = self.gpu.read_pod(&self.hash_buf)?;
            let vt = hb.get(self.hlay_gpu.off_pairs as usize).copied().unwrap_or(0);
            let ee = if self.max_ee_pairs > 0 {
                hb.get(self.hlay_gpu.off_ee_pairs as usize).copied().unwrap_or(0)
            } else {
                0
            };
            (vt, ee)
        } else {
            (0, 0)
        };
        Ok(StepStats {
            residual_rms: if n_free > 0 { (ss / n_free as f64).sqrt() } else { 0.0 },
            residual_max: rmax,
            velocity_max: vmax,
            kinetic_energy_j,
            nonfinite,
            vt_pairs,
            ee_pairs,
        })
    }
}
