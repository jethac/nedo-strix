// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! Problem, material, topology, and scene definitions for `nedo-core`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::gpu::NedoError;

/// Rest dihedral angle mode for cloth bending hinges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RestAngle {
    /// Unfolded flat rest state (`theta0 = 0`).
    #[default]
    Flat,
    /// Preserve initial 3D dihedral angle when both adjacent triangles share this mode.
    FromPositions,
}

/// Cloth elasticity model: orthotropic C2D plane-stress with optional
/// post-buckling compressive scaling and directional dihedral bending.
#[derive(Clone, Copy, Debug)]
pub struct ClothMaterial {
    /// Orthotropic plane-stress stiffness `C2D = (c11, c22, c12, c66)` (N/m).
    pub c11: f64,
    pub c22: f64,
    pub c12: f64,
    pub c66: f64,
    /// Post-buckling compressive modulus scale `(warp, weft)` in `[0.05, 1.0]`.
    pub buckling_warp: f64,
    pub buckling_weft: f64,
    /// Membrane Rayleigh damping `kappa` (N·s/m).
    pub kappa: f64,
    /// Bending stiffness along `(warp, weft, bias)` (N·m).
    pub bend_warp: f64,
    pub bend_weft: f64,
    pub bend_bias: f64,
    /// Bending damping (N·m·s/m).
    pub kappa_bend: f64,
    /// Rest dihedral angle policy.
    pub rest_angle: RestAngle,
    /// Areal density (kg/m²).
    pub density: f64,
    /// Friction coefficient.
    pub friction: f64,
}

impl ClothMaterial {
    /// Isotropic plane-stress material from Lamé parameters `(lambda, mu)` (N/m).
    pub fn isotropic(lambda: f64, mu: f64, bend: f64, density: f64) -> Self {
        Self {
            c11: lambda + 2.0 * mu,
            c22: lambda + 2.0 * mu,
            c12: lambda,
            c66: mu,
            buckling_warp: 1.0,
            buckling_weft: 1.0,
            kappa: 0.0,
            bend_warp: bend,
            bend_weft: bend,
            bend_bias: bend,
            kappa_bend: 0.0,
            rest_angle: RestAngle::Flat,
            density,
            friction: 0.6,
        }
    }

    /// Orthotropic cloth material from `C2D = (c11, c22, c12, c66)` (N/m).
    pub fn orthotropic(c11: f64, c22: f64, c12: f64, c66: f64) -> Self {
        Self {
            c11,
            c22,
            c12,
            c66,
            ..Self::isotropic(25.0, 15.0, 5e-4, 0.2)
        }
    }
}

/// Volumetric Stable Neo-Hookean tetrahedral material (matching upstream `nedo/energy/tet.py`).
#[derive(Clone, Copy, Debug)]
pub struct TetMaterial {
    /// First Lamé parameter `lambda` (Pa).
    pub lambda: f64,
    /// Second Lamé parameter `mu` (Pa).
    pub mu: f64,
    /// Mass density (kg/m³).
    pub density: f64,
}

impl TetMaterial {
    /// Constructs from Young's modulus `E` (Pa) and Poisson's ratio `nu`.
    pub fn from_young_poisson(e: f64, nu: f64, density: f64) -> Self {
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        Self { lambda, mu, density }
    }
}

/// Force-response law for distance constraints (springs and seams).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum SpringResponse {
    /// Resists both extension and compression.
    #[default]
    Bilateral = 0,
    /// Tension-only (C2 unilateral cubic transition): active only when `len > rest_len`.
    TensionOnly = 1,
    /// Compression-only (C2 unilateral cubic transition): active only when `len < rest_len`.
    CompressionOnly = 2,
}

/// Point-to-point spring constraint.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spring {
    pub a: u32,
    pub b: u32,
    pub rest_len: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub response: SpringResponse,
    pub ramp_start: f64,
    pub ramp_duration: f64,
}

/// Barycentric seam sample joining two triangle points (garment sewing / `StitchEnergy`).
#[derive(Clone, Copy, Debug)]
pub struct SeamSample {
    pub tri_a: [u32; 3],
    pub bary_a: [f64; 3],
    pub tri_b: [u32; 3],
    pub bary_b: [f64; 3],
    pub rest_len: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub ramp_start: f64,
    pub ramp_duration: f64,
    pub response: SpringResponse,
    pub normal_offset_m: f64,
    pub al_enabled: bool,
    pub exclude_self_contact: bool,
}

impl Default for SeamSample {
    fn default() -> Self {
        Self {
            tri_a: [0; 3],
            bary_a: [1.0, 0.0, 0.0],
            tri_b: [0; 3],
            bary_b: [1.0, 0.0, 0.0],
            rest_len: 0.0,
            stiffness: 0.0,
            damping: 0.0,
            ramp_start: 0.0,
            ramp_duration: 0.0,
            response: SpringResponse::Bilateral,
            normal_offset_m: 0.0,
            al_enabled: false,
            exclude_self_contact: true,
        }
    }
}

/// Per-hinge explicit crease target dihedral angle & stiffness multiplier.
#[derive(Clone, Copy, Debug)]
pub struct CreaseRule {
    pub rest_angle_rad: f64,
    pub stiffness_scale: f64,
    pub ramp_start: f64,
    pub ramp_duration: f64,
}

impl Default for CreaseRule {
    fn default() -> Self {
        Self {
            rest_angle_rad: 0.0,
            stiffness_scale: 1.0,
            ramp_start: 0.0,
            ramp_duration: 0.0,
        }
    }
}

/// One segment of a continuous sliding cord constraint.
#[derive(Clone, Copy, Debug)]
pub struct CordSegment {
    pub tri_a: [u32; 3],
    pub bary_a: [f64; 3],
    pub tri_b: [u32; 3],
    pub bary_b: [f64; 3],
}

/// Continuous multi-segment sliding cord (corset lacing / drawstring casing).
#[derive(Clone, Debug, Default)]
pub struct SlidingCord {
    pub segments: Vec<CordSegment>,
    pub initial_total_length_m: f64,
    pub rest_total_length_m: f64,
    pub axial_modulus_n: f64,
    pub max_segment_length_m: Option<f64>,
    pub ramp_start: f64,
    pub ramp_duration: f64,
}

/// Discrete 3-vertex Kirchhoff rod bending element (boning / busks / underwires).
#[derive(Clone, Copy, Debug, Default)]
pub struct RodBend {
    pub verts: [u32; 3],
    pub l_bar: f32,
    pub ei: f32,
    pub phi0: f32,
    pub ramp: [f32; 2],
}

/// Compliant attachment pulling vertex `v` toward `target` with spring stiffness `k`.
#[derive(Clone, Copy, Debug)]
pub struct CompliantAttachment {
    pub vertex: u32,
    pub target: [f64; 3],
    pub stiffness: f64,
    pub ramp_start: f64,
    pub ramp_duration: f64,
}

/// Static or moving triangle collider mesh (body, floor, sphere).
#[derive(Clone, Debug)]
pub struct ColliderMesh {
    pub positions: Vec<[f64; 3]>,
    pub prev_positions: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub radius: f64,
    pub stiffness: f64,
    pub friction: f64,
}

/// Initialization mode for inertial prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitMode {
    /// Full inertial + gravity prediction: `y = x + h v + h² g`.
    Inertia,
    /// Upstream NeDO adaptive gravity scaling for smooth contact starts.
    Adaptive,
}

/// Complete simulation configuration.
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub dt: f64,
    pub iterations: u32,
    pub gravity: [f64; 3],
    /// Exponential velocity damping rate `exp(-damping_rate * dt)`.
    pub damping_rate: f64,
    /// Optional nodal dashpot (N s/m) for static relaxation. Applied
    /// implicitly to the current displacement, ramped in over 0.2 seconds
    /// independently of predictor drag.
    pub implicit_drag: f64,
    pub self_contact: bool,
    pub cloth_contact_radius: f64,
    pub cloth_contact_stiffness: f64,
    /// Self-contact normal approach damping (N·s/m).
    pub cloth_contact_damping: f64,
    pub cloth_friction: f64,
    pub friction_eps: f64,
    pub query_radius: f64,
    pub enable_dat: bool,
    pub dat_gamma: f64,
    pub detect_every_iters: u32,
    pub init_mode: InitMode,
    pub initial_scale: f32,
    /// Opt-in 8-octant reflection averaging of the neural step (8x network cost; default `false`).
    pub reflection_equivariance: bool,
    /// Topological BFS exclusion depth for self-contact (default `2`).
    pub self_contact_topo_depth: u32,
    /// Enable edge-edge self-contact detection/forces (default `true`).
    pub enable_ee_self_contact: bool,
    /// Optional Chebyshev semi-iterative spectral radius `rho in (0, 1)` (default `None`).
    pub chebyshev_rho: Option<f64>,
    /// Blend aligned neural direction into local block-Newton steps (default `true`).
    pub use_neural_direction: bool,
    /// Optional minimum isotropic displacement bound (m) per detection (default `None`).
    pub min_iso_bound: Option<f64>,
    /// Enable vertex-colored Gauss-Seidel sweeps (`1.0 * H^-1 (-g)` per color) instead of simultaneous Jacobi updates (default `false`).
    pub colored_gauss_seidel: bool,
    /// Cross-layer contact clearance increment per composite layer difference (default `0.00025` m).
    pub layer_clearance: f64,
    /// Augmented-Lagrangian step factor `gamma` for unwelded seams (default `0.85`).
    pub al_gamma: f64,
    /// Augmented-Lagrangian force norm clamp `F_max` in N (default `250.0`).
    pub al_fmax: f64,
    /// Substeps between AL multiplier updates (default `4`).
    pub al_update_interval: u32,
    /// Phase-1 layer polarity outward bias stiffness in N/m (`0.0` = disabled).
    pub layer_polarity_k: f64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 300.0,
            iterations: 10,
            gravity: [0.0, -9.80665, 0.0],
            damping_rate: 0.0,
            implicit_drag: 0.0,
            self_contact: true,
            cloth_contact_radius: 0.002,
            cloth_contact_stiffness: 1.0e3,
            cloth_contact_damping: 0.0,
            cloth_friction: 0.6,
            friction_eps: 0.01,
            query_radius: 0.008,
            enable_dat: true,
            dat_gamma: 0.85,
            detect_every_iters: 5,
            init_mode: InitMode::Inertia,
            initial_scale: crate::weights::INITIAL_SCALE,
            reflection_equivariance: false,
            self_contact_topo_depth: 2,
            enable_ee_self_contact: true,
            min_iso_bound: None,
            chebyshev_rho: None,
            use_neural_direction: true,
            colored_gauss_seidel: false,
            layer_clearance: 0.00025,
            al_gamma: 0.85,
            al_fmax: 250.0,
            al_update_interval: 4,
            layer_polarity_k: 0.0,
        }
    }
}

/// Full deformable problem (cloth triangles, volumetric tets, seams, springs, colliders).
#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub positions: Vec<[f64; 3]>,
    pub velocities: Vec<[f64; 3]>,
    pub masses: Vec<f64>,
    pub pinned: Vec<bool>,
    /// Material-space 2D rest coordinates (m) per vertex for cloth triangles.
    pub uv: Vec<[f64; 2]>,
    pub tris: Vec<[u32; 3]>,
    pub tri_material: Vec<u32>,
    pub tri_warp: Vec<f64>,
    pub materials: Vec<ClothMaterial>,
    /// Optional volumetric tetrahedra (4 vertex indices each).
    pub tets: Vec<[u32; 4]>,
    pub tet_material: Vec<u32>,
    pub tet_materials: Vec<TetMaterial>,
    pub springs: Vec<Spring>,
    pub seams: Vec<SeamSample>,
    pub compliant_attachments: Vec<CompliantAttachment>,
    /// Optional release time (s) per compliant attachment (`None`/negative/inf = active forever).
    pub attachment_release: Vec<f64>,
    /// Optional pressure load per cloth triangle (Pa).
    pub pressure: Vec<f64>,
    /// Optional `[ramp_start_s, ramp_duration_s]` per cloth triangle for pressure loads.
    pub pressure_ramp: Vec<[f64; 2]>,
    pub colliders: Vec<ColliderMesh>,
    /// Optional per-collider normal approach damping (N·s/m), parallel to `colliders`.
    pub collider_damping: Vec<f64>,
    /// Optional ground plane at `y = ground_y`.
    pub ground_y: Option<f64>,
    pub ground_stiffness: f64,
    pub ground_friction: f64,
    /// Per-edge explicit crease rest dihedral rules keyed by `(v0.min(v1), v0.max(v1))`.
    pub creases: BTreeMap<(u32, u32), CreaseRule>,
    /// Coupled multi-segment sliding cords (lacing / drawstring casings).
    pub sliding_cords: Vec<SlidingCord>,
    /// Discrete 3-vertex Kirchhoff rod bends (boning / busks / underwires).
    pub rod_bends: Vec<RodBend>,
    /// Per-vertex composite layer index `16 * layer_order + sub_layer` (empty = all 0).
    pub vert_layers: Vec<i32>,
}

/// Compressed sparse row table.
#[derive(Clone, Debug, Default)]
pub struct Csr {
    pub offsets: Vec<u32>,
    pub items: Vec<u32>,
}

impl Csr {
    pub fn from_adj(n: usize, adj: &[Vec<u32>]) -> Self {
        let mut offsets = Vec::with_capacity(n + 1);
        let mut items = Vec::new();
        offsets.push(0);
        for row in adj {
            items.extend_from_slice(row);
            offsets.push(items.len() as u32);
        }
        Self { offsets, items }
    }
}

/// Precomputed cloth + tet mesh topology.
#[derive(Clone, Debug)]
pub struct Topology {
    pub n_verts: u32,
    pub edges: Vec<[u32; 2]>,
    /// Interior hinges `(o0, o1, p, q)` with `(o0, p, q)` and `(o1, q, p)` winding.
    pub hinges: Vec<[u32; 4]>,
    pub hinge_len0: Vec<f32>,
    pub hinge_theta0: Vec<f32>,
    pub hinge_kb: Vec<f32>,
    pub hinge_kappa_b: Vec<f32>,
    /// Adjacent triangle indices `(t0, t1)` for each interior hinge.
    pub hinge_tris: Vec<[u32; 2]>,
    /// Hinge crease overrides parallel to `hinges` (`Some` when authored via `Problem::creases`).
    pub hinge_creases: Vec<Option<CreaseRule>>,
    /// 1-ring graph CSR including self-loop (for NeDO GNN mean aggregation).
    pub graph: Csr,
    /// Vertex -> packed `(tri_idx << 2) | corner`.
    pub vert_tris: Csr,
    /// Vertex -> packed `(hinge_idx << 2) | slot`.
    pub vert_hinges: Csr,
    /// Vertex -> packed `(tet_idx << 2) | corner`.
    pub vert_tets: Csr,
    /// Vertex -> incident constraint items `(kind << 29) | (slot << 26) | idx`.
    pub vert_cons: Csr,
    /// Vertex -> seam-partner vertices excluded from cloth-cloth self-contact.
    pub seam_excl: Csr,
    /// Vertex coloring CSR offsets (`num_colors + 1`) into `color_verts`.
    pub color_offsets: Vec<u32>,
    /// Vertices grouped by independent color.
    pub color_verts: Vec<u32>,
    /// Color index assigned to each vertex `0..n_verts`.
    pub vert_colors: Vec<u32>,
}

fn compute_vertex_coloring(
    prob: &Problem,
    hinges: &[[u32; 4]],
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = prob.positions.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut add_clique = |verts: &[u32]| {
        for (i, &a) in verts.iter().enumerate() {
            for &b in verts.iter().skip(i + 1) {
                if a != b {
                    adj[a as usize].push(b);
                    adj[b as usize].push(a);
                }
            }
        }
    };
    for tri in &prob.tris {
        add_clique(tri);
    }
    for h in hinges {
        add_clique(h);
    }
    for tet in &prob.tets {
        add_clique(tet);
    }
    for sp in &prob.springs {
        add_clique(&[sp.a, sp.b]);
    }
    let mut add_bary_pair = |tri_a: [u32; 3], bary_a: [f64; 3], tri_b: [u32; 3], bary_b: [f64; 3]| {
        let mut verts = Vec::with_capacity(6);
        for c in 0..3 {
            if bary_a[c] > 1e-4 {
                verts.push(tri_a[c]);
            }
        }
        for c in 0..3 {
            if bary_b[c] > 1e-4 {
                verts.push(tri_b[c]);
            }
        }
        if verts.len() < 2 {
            verts.clear();
            verts.extend_from_slice(&tri_a);
            verts.extend_from_slice(&tri_b);
        }
        add_clique(&verts);
    };
    for sm in &prob.seams {
        add_bary_pair(sm.tri_a, sm.bary_a, sm.tri_b, sm.bary_b);
    }
    for cord in &prob.sliding_cords {
        for seg in &cord.segments {
            add_bary_pair(seg.tri_a, seg.bary_a, seg.tri_b, seg.bary_b);
        }
    }
    for rb in &prob.rod_bends {
        add_clique(&rb.verts);
    }
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        adj[b as usize]
            .len()
            .cmp(&adj[a as usize].len())
            .then_with(|| a.cmp(&b))
    });
    let mut vert_colors = vec![u32::MAX; n];
    let mut used_stamp: Vec<u32> = Vec::new();
    let mut stamp = 0u32;
    let mut max_color = 0usize;
    for &v in &order {
        stamp += 1;
        for &nb in &adj[v as usize] {
            let c = vert_colors[nb as usize];
            if c != u32::MAX {
                let ci = c as usize;
                if ci >= used_stamp.len() {
                    used_stamp.resize(ci + 1, 0);
                }
                used_stamp[ci] = stamp;
            }
        }
        let mut chosen = 0usize;
        while chosen < used_stamp.len() && used_stamp[chosen] == stamp {
            chosen += 1;
        }
        vert_colors[v as usize] = chosen as u32;
        max_color = max_color.max(chosen + 1);
    }
    let num_colors = max_color.max(1);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_colors];
    for (v, &c) in vert_colors.iter().enumerate() {
        buckets[c as usize].push(v as u32);
    }
    let mut color_offsets = Vec::with_capacity(num_colors + 1);
    let mut color_verts = Vec::with_capacity(n);
    color_offsets.push(0);
    for b in buckets {
        color_verts.extend_from_slice(&b);
        color_offsets.push(color_verts.len() as u32);
    }
    (color_offsets, color_verts, vert_colors)
}

fn dihedral_angle_f64(o0: [f64; 3], o1: [f64; 3], p: [f64; 3], q: [f64; 3]) -> Option<f64> {
    let p0 = glam::DVec3::from_array(o0);
    let p1 = glam::DVec3::from_array(o1);
    let pp = glam::DVec3::from_array(p);
    let pq = glam::DVec3::from_array(q);
    let e = pq - pp;
    let le = e.length();
    let n1 = (pp - p0).cross(pq - p0);
    let n2 = (pq - p1).cross(pp - p1);
    let l1 = n1.length();
    let l2 = n2.length();
    if le < 1e-6 || l1 < 1e-6 || l2 < 1e-6 {
        return None;
    }
    let eh = e / le;
    let u1 = n1 / l1;
    let u2 = n2 / l2;
    Some(u1.cross(u2).dot(eh).atan2(u1.dot(u2)))
}

impl Topology {
    pub fn build(prob: &Problem) -> Result<Self, NedoError> {
        Self::build_with_depth(prob, 2)
    }

    pub fn build_with_depth(prob: &Problem, k_topo: u32) -> Result<Self, NedoError> {
        let n = prob.positions.len();
        if n == 0 {
            return Err(NedoError::InvalidInput("problem has zero vertices".into()));
        }
        let mut nbr_sets: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        for (i, s) in nbr_sets.iter_mut().enumerate() {
            s.insert(i as u32); // self-loop required by NeDO
        }

        type EdgeUses = Vec<(u32, u32, bool)>;
        let mut edge_map: BTreeMap<(u32, u32), EdgeUses> = BTreeMap::new();
        let mut vt_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (ti, tri) in prob.tris.iter().enumerate() {
            for c in 0..3 {
                let v = tri[c] as usize;
                if v >= n {
                    return Err(NedoError::InvalidInput(format!(
                        "triangle {ti} vertex {v} >= {n}"
                    )));
                }
                vt_adj[v].push(((ti as u32) << 2) | (c as u32));
                let a = tri[c];
                let b = tri[(c + 1) % 3];
                let opp = tri[(c + 2) % 3];
                nbr_sets[a as usize].insert(b);
                nbr_sets[b as usize].insert(a);
                let key = (a.min(b), a.max(b));
                edge_map.entry(key).or_default().push((ti as u32, opp, a < b));
            }
        }

        let mut vtet_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (ti, tet) in prob.tets.iter().enumerate() {
            for c in 0..4 {
                let v = tet[c] as usize;
                if v >= n {
                    return Err(NedoError::InvalidInput(format!(
                        "tet {ti} vertex {v} >= {n}"
                    )));
                }
                vtet_adj[v].push(((ti as u32) << 2) | (c as u32));
                for &u_idx in tet.iter().skip(c + 1) {
                    let u = u_idx as usize;
                    nbr_sets[v].insert(u_idx);
                    nbr_sets[u].insert(v as u32);
                }
            }
        }

        let edges: Vec<[u32; 2]> = edge_map.keys().map(|&(a, b)| [a, b]).collect();

        // Build interior hinges with flat rest angle (theta0 = 0) and directional bending stiffness.
        let mut hinges = Vec::new();
        let mut hinge_len0 = Vec::new();
        let mut hinge_theta0 = Vec::new();
        let mut hinge_kb = Vec::new();
        let mut hinge_kappa_b = Vec::new();
        let mut hinge_tris = Vec::new();
        let mut hinge_creases = Vec::new();
        let mut vh_adj: Vec<Vec<u32>> = vec![Vec::new(); n];

        for (&(a, b), uses) in &edge_map {
            if uses.len() == 2 && uses[0].2 != uses[1].2 {
                let (t0, o0, fwd0) = uses[0];
                let (t1, o1, _) = uses[1];
                let (p, q) = if fwd0 { (a, b) } else { (b, a) };
                let hi = hinges.len() as u32;
                let h_verts = [o0, o1, p, q];
                hinges.push(h_verts);
                for (slot, &v) in h_verts.iter().enumerate() {
                    vh_adj[v as usize].push((hi << 2) | (slot as u32));
                }
                let l0 = if prob.uv.len() == n {
                    let du = prob.uv[q as usize][0] - prob.uv[p as usize][0];
                    let dv = prob.uv[q as usize][1] - prob.uv[p as usize][1];
                    (du * du + dv * dv).sqrt()
                } else {
                    let dp = [
                        prob.positions[q as usize][0] - prob.positions[p as usize][0],
                        prob.positions[q as usize][1] - prob.positions[p as usize][1],
                        prob.positions[q as usize][2] - prob.positions[p as usize][2],
                    ];
                    (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt()
                };
                let tri_area = |ti: u32| -> f64 {
                    let t = prob.tris[ti as usize];
                    if prob.uv.len() == n {
                        let a = prob.uv[t[0] as usize];
                        let b = prob.uv[t[1] as usize];
                        let c = prob.uv[t[2] as usize];
                        0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs()
                    } else {
                        let p0 = glam::DVec3::from_array(prob.positions[t[0] as usize]);
                        let p1 = glam::DVec3::from_array(prob.positions[t[1] as usize]);
                        let p2 = glam::DVec3::from_array(prob.positions[t[2] as usize]);
                        0.5 * (p1 - p0).cross(p2 - p0).length()
                    }
                };
                let area_e = (tri_area(t0) + tri_area(t1)).max(1e-12);
                let dir_bend = |m: &ClothMaterial, ti: u32| -> f64 {
                    let warp = prob.tri_warp.get(ti as usize).copied().unwrap_or(0.0);
                    let psi = if prob.uv.len() == n {
                        let du = prob.uv[q as usize][0] - prob.uv[p as usize][0];
                        let dv = prob.uv[q as usize][1] - prob.uv[p as usize][1];
                        dv.atan2(du) - warp + std::f64::consts::FRAC_PI_2
                    } else {
                        0.0
                    };
                    let a = (m.bend_warp + m.bend_weft + 2.0 * m.bend_bias) * 0.25;
                    let b = (m.bend_warp - m.bend_weft) * 0.5;
                    let c = (m.bend_warp + m.bend_weft - 2.0 * m.bend_bias) * 0.25;
                    (a + b * (2.0 * psi).cos() + c * (4.0 * psi).cos()).max(0.0)
                };
                let m0 = prob
                    .tri_material
                    .get(t0 as usize)
                    .and_then(|&mi| prob.materials.get(mi as usize));
                let m1 = prob
                    .tri_material
                    .get(t1 as usize)
                    .and_then(|&mi| prob.materials.get(mi as usize));
                let b0 = m0.map(|a| dir_bend(a, t0)).unwrap_or(0.0);
                let b1 = m1.map(|b| dir_bend(b, t1)).unwrap_or(0.0);
                let (b_val, kap_val, theta0) = match (m0, m1) {
                    (Some(a), Some(b)) => match (a.rest_angle, b.rest_angle) {
                        (RestAngle::FromPositions, RestAngle::FromPositions) => (
                            0.5 * (b0 + b1),
                            0.5 * (a.kappa_bend + b.kappa_bend),
                            dihedral_angle_f64(
                                prob.positions[o0 as usize],
                                prob.positions[o1 as usize],
                                prob.positions[p as usize],
                                prob.positions[q as usize],
                            )
                            .unwrap_or(0.0),
                        ),
                        (RestAngle::Flat, RestAngle::Flat) => (
                            0.5 * (b0 + b1),
                            0.5 * (a.kappa_bend + b.kappa_bend),
                            0.0,
                        ),
                        (RestAngle::Flat, RestAngle::FromPositions) => (b0, a.kappa_bend, 0.0),
                        (RestAngle::FromPositions, RestAngle::Flat) => (b1, b.kappa_bend, 0.0),
                    },
                    (Some(a), None) => (b0, a.kappa_bend, 0.0),
                    (None, Some(b)) => (b1, b.kappa_bend, 0.0),
                    _ => (0.0, 0.0, 0.0),
                };
                // Discrete hinge stiffness k_B = B * len0 / area_e (so energy = 0.5 * B * len0^2 / area_e * theta^2);
                // hinge damping kappa_b is already in N*m*s/m (multiplied by len0 in the kernel).
                let mut kb = b_val * l0 / area_e;
                let mut eff_theta0 = theta0;
                let crease_rule = prob.creases.get(&(a, b)).copied();
                if let Some(cr) = crease_rule
                    && cr.ramp_start <= 0.0
                    && cr.ramp_duration <= 0.0
                {
                    eff_theta0 = cr.rest_angle_rad;
                    kb *= cr.stiffness_scale.max(0.0);
                }
                let kap = kap_val;
                hinge_len0.push(l0.max(1e-6) as f32);
                hinge_theta0.push(eff_theta0 as f32);
                hinge_kb.push(kb as f32);
                hinge_kappa_b.push(kap as f32);
                hinge_tris.push([t0, t1]);
                hinge_creases.push(crease_rule);
            }
        }

        // Constraint adjacency (3-bit kind packing: (kind << 29) | (slot << 26) | idx):
        // kind 0 = spring, 1 = seam, 2 = compliant attachment, 3 = cord segment, 4 = rod bend.
        let mut vc_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut excl_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &[ea, eb] in &edges {
            if ea != eb {
                excl_adj[ea as usize].push(eb);
                excl_adj[eb as usize].push(ea);
            }
        }
        let mut explicit_excl: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        for (i, set) in explicit_excl.iter_mut().enumerate() {
            set.insert(i as u32);
        }
        for (si, sp) in prob.springs.iter().enumerate() {
            let (a, b) = (sp.a as usize, sp.b as usize);
            if a >= n || b >= n {
                return Err(NedoError::InvalidInput(format!(
                    "spring {si} vertices ({a}, {b}) out of range ({n})"
                )));
            }
            vc_adj[a].push(si as u32);
            vc_adj[b].push((1u32 << 26) | (si as u32));
            nbr_sets[a].insert(sp.b);
            nbr_sets[b].insert(sp.a);
            if a != b {
                excl_adj[a].push(sp.b);
                excl_adj[b].push(sp.a);
            }
        }
        for (si, sm) in prob.seams.iter().enumerate() {
            for c in 0..3 {
                let va = sm.tri_a[c] as usize;
                let vb = sm.tri_b[c] as usize;
                if va >= n || vb >= n {
                    return Err(NedoError::InvalidInput(format!(
                        "seam {si} vertices ({va}, {vb}) out of range ({n})"
                    )));
                }
                vc_adj[va].push((1u32 << 29) | ((c as u32) << 26) | (si as u32));
                vc_adj[vb].push((1u32 << 29) | (((c + 3) as u32) << 26) | (si as u32));
            }
            for &va in &sm.tri_a {
                for &vb in &sm.tri_b {
                    if va != vb {
                        if sm.exclude_self_contact {
                            explicit_excl[va as usize].insert(vb);
                            explicit_excl[vb as usize].insert(va);
                        }
                        excl_adj[va as usize].push(vb);
                        excl_adj[vb as usize].push(va);
                        nbr_sets[va as usize].insert(vb);
                        nbr_sets[vb as usize].insert(va);
                    }
                }
            }
        }
        for (ai, att) in prob.compliant_attachments.iter().enumerate() {
            let v = att.vertex as usize;
            if v >= n {
                return Err(NedoError::InvalidInput(format!(
                    "compliant attachment {ai} vertex {v} >= {n}"
                )));
            }
            vc_adj[v].push((2u32 << 29) | (ai as u32));
        }
        let mut cord_seg_idx = 0u32;
        for (ci, cord) in prob.sliding_cords.iter().enumerate() {
            for (si, seg) in cord.segments.iter().enumerate() {
                for c in 0..3 {
                    let va = seg.tri_a[c] as usize;
                    let vb = seg.tri_b[c] as usize;
                    if va >= n || vb >= n {
                        return Err(NedoError::InvalidInput(format!(
                            "sliding cord {ci} seg {si} vertices ({va}, {vb}) out of range ({n})"
                        )));
                    }
                    vc_adj[va].push((3u32 << 29) | ((c as u32) << 26) | cord_seg_idx);
                    vc_adj[vb].push((3u32 << 29) | (((c + 3) as u32) << 26) | cord_seg_idx);
                }
                for &va in &seg.tri_a {
                    for &vb in &seg.tri_b {
                        if va != vb {
                            nbr_sets[va as usize].insert(vb);
                            nbr_sets[vb as usize].insert(va);
                        }
                    }
                }
                cord_seg_idx += 1;
            }
        }
        for (ri, rb) in prob.rod_bends.iter().enumerate() {
            for (slot, &v_u32) in rb.verts.iter().enumerate() {
                let v = v_u32 as usize;
                if v >= n {
                    return Err(NedoError::InvalidInput(format!(
                        "rod bend {ri} vertex {v} >= {n}"
                    )));
                }
                vc_adj[v].push((4u32 << 29) | ((slot as u32) << 26) | (ri as u32));
            }
            for a in 0..3 {
                for b in (a + 1)..3 {
                    let va = rb.verts[a];
                    let vb = rb.verts[b];
                    if va != vb {
                        nbr_sets[va as usize].insert(vb);
                        nbr_sets[vb as usize].insert(va);
                        excl_adj[va as usize].push(vb);
                        excl_adj[vb as usize].push(va);
                    }
                }
            }
        }

        for row in &mut excl_adj {
            row.sort_unstable();
            row.dedup();
        }
        let mut seam_excl_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        if k_topo == 0 {
            for (s, set) in explicit_excl.into_iter().enumerate() {
                seam_excl_adj[s] = set.into_iter().collect();
            }
        } else {
            let mut dist = vec![u32::MAX; n];
            let mut touched: Vec<u32> = Vec::new();
            let mut queue = VecDeque::new();
            for (s, dst) in seam_excl_adj.iter_mut().enumerate() {
                let mut row: Vec<u32> = explicit_excl[s].iter().copied().collect();
                dist[s] = 0;
                touched.push(s as u32);
                queue.push_back(s as u32);
                while let Some(u) = queue.pop_front() {
                    row.push(u);
                    let du = dist[u as usize];
                    if du == k_topo {
                        continue;
                    }
                    for &w in &excl_adj[u as usize] {
                        if dist[w as usize] == u32::MAX {
                            dist[w as usize] = du + 1;
                            touched.push(w);
                            queue.push_back(w);
                        }
                    }
                }
                for t in touched.drain(..) {
                    dist[t as usize] = u32::MAX;
                }
                row.sort_unstable();
                row.dedup();
                *dst = row;
            }
        }

        let graph_adj: Vec<Vec<u32>> = nbr_sets
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect();
        let (color_offsets, color_verts, vert_colors) = compute_vertex_coloring(prob, &hinges);

        Ok(Topology {
            n_verts: n as u32,
            edges,
            hinges,
            hinge_len0,
            hinge_theta0,
            hinge_kb,
            hinge_kappa_b,
            hinge_tris,
            hinge_creases,
            graph: Csr::from_adj(n, &graph_adj),
            vert_tris: Csr::from_adj(n, &vt_adj),
            vert_hinges: Csr::from_adj(n, &vh_adj),
            vert_tets: Csr::from_adj(n, &vtet_adj),
            vert_cons: Csr::from_adj(n, &vc_adj),
            seam_excl: Csr::from_adj(n, &seam_excl_adj),
            color_offsets,
            color_verts,
            vert_colors,
        })
    }
}

/// Computes lumped cloth vertex masses `m_i = sum_{T ni i} rho * A_T / 3`.
pub fn lumped_cloth_masses(
    n: usize,
    tris: &[[u32; 3]],
    uv: &[[f64; 2]],
    rho: f64,
) -> Vec<f64> {
    let mut m = vec![0.0; n];
    for t in tris {
        let a = uv[t[0] as usize];
        let b = uv[t[1] as usize];
        let c = uv[t[2] as usize];
        let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
        for &v in t {
            m[v as usize] += rho * area / 3.0;
        }
    }
    m
}
