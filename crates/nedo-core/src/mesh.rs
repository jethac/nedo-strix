// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! Problem, material, topology, and scene definitions for `nedo-core`.

use std::collections::{BTreeMap, BTreeSet};

use crate::gpu::NedoError;

/// Cloth elasticity model: either upstream NeDO isotropic StVK/Neo-Hookean or
/// exact orthotropic C2D plane-stress (with optional Choi–Ko post-buckling).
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

/// Point-to-point spring constraint.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub a: u32,
    pub b: u32,
    pub rest_len: f64,
    pub stiffness: f64,
    pub damping: f64,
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
    pub self_contact: bool,
    pub cloth_contact_radius: f64,
    pub cloth_contact_stiffness: f64,
    pub cloth_friction: f64,
    pub friction_eps: f64,
    pub query_radius: f64,
    pub enable_dat: bool,
    pub dat_gamma: f64,
    pub detect_every_iters: u32,
    pub init_mode: InitMode,
    pub initial_scale: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 300.0,
            iterations: 10,
            gravity: [0.0, -9.80665, 0.0],
            damping_rate: 0.0,
            self_contact: true,
            cloth_contact_radius: 0.002,
            cloth_contact_stiffness: 1.0e3,
            cloth_friction: 0.6,
            friction_eps: 0.01,
            query_radius: 0.008,
            enable_dat: true,
            dat_gamma: 0.85,
            detect_every_iters: 5,
            init_mode: InitMode::Inertia,
            initial_scale: crate::weights::INITIAL_SCALE,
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
    /// Optional pressure load per cloth triangle (Pa).
    pub pressure: Vec<f64>,
    pub colliders: Vec<ColliderMesh>,
    /// Optional ground plane at `y = ground_y`.
    pub ground_y: Option<f64>,
    pub ground_stiffness: f64,
    pub ground_friction: f64,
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
    /// 1-ring graph CSR including self-loop (for NeDO GNN mean aggregation).
    pub graph: Csr,
    /// Vertex -> packed `(tri_idx << 2) | corner`.
    pub vert_tris: Csr,
    /// Vertex -> packed `(hinge_idx << 2) | slot`.
    pub vert_hinges: Csr,
    /// Vertex -> packed `(tet_idx << 2) | corner`.
    pub vert_tets: Csr,
    /// Vertex -> incident constraint items `(kind << 30) | (slot << 27) | idx`.
    pub vert_cons: Csr,
    /// Vertex -> seam-partner vertices excluded from cloth-cloth self-contact.
    pub seam_excl: Csr,
}

impl Topology {
    pub fn build(prob: &Problem) -> Result<Self, NedoError> {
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
                let b_val = match (m0, m1) {
                    (Some(a), Some(b)) => 0.5 * (dir_bend(a, t0) + dir_bend(b, t1)),
                    (Some(a), None) => dir_bend(a, t0),
                    (None, Some(b)) => dir_bend(b, t1),
                    _ => 0.0,
                };
                let kap_val = match (m0, m1) {
                    (Some(a), Some(b)) => 0.5 * (a.kappa_bend + b.kappa_bend),
                    (Some(a), None) | (None, Some(a)) => a.kappa_bend,
                    _ => 0.0,
                };
                // Discrete hinge stiffness k_B = B * len0 / area_e (so energy = 0.5 * B * len0^2 / area_e * theta^2)
                let kb = b_val * l0 / area_e;
                let kap = kap_val * l0 / area_e;
                hinge_len0.push(l0.max(1e-6) as f32);
                hinge_theta0.push(0.0);
                hinge_kb.push(kb as f32);
                hinge_kappa_b.push(kap as f32);
            }
        }

        // Constraint adjacency: kind 0 = spring, 1 = seam, 2 = compliant attachment.
        let mut vc_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut seam_excl_sets: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        for (si, sp) in prob.springs.iter().enumerate() {
            let (a, b) = (sp.a as usize, sp.b as usize);
            if a >= n || b >= n {
                return Err(NedoError::InvalidInput(format!(
                    "spring {si} vertices ({a}, {b}) out of range ({n})"
                )));
            }
            vc_adj[a].push(si as u32);
            vc_adj[b].push((1u32 << 27) | (si as u32));
            nbr_sets[a].insert(sp.b);
            nbr_sets[b].insert(sp.a);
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
                vc_adj[va].push((1u32 << 30) | ((c as u32) << 27) | (si as u32));
                vc_adj[vb].push((1u32 << 30) | (((c + 3) as u32) << 27) | (si as u32));
            }
            let mut active_a: Vec<u32> = (0..3)
                .filter(|&c| sm.bary_a[c] > 1e-4)
                .map(|c| sm.tri_a[c])
                .collect();
            if active_a.is_empty() {
                active_a.extend_from_slice(&sm.tri_a);
            }
            let mut active_b: Vec<u32> = (0..3)
                .filter(|&c| sm.bary_b[c] > 1e-4)
                .map(|c| sm.tri_b[c])
                .collect();
            if active_b.is_empty() {
                active_b.extend_from_slice(&sm.tri_b);
            }
            for &va in &active_a {
                for &vb in &active_b {
                    if va != vb {
                        seam_excl_sets[va as usize].insert(vb);
                        seam_excl_sets[vb as usize].insert(va);
                    }
                }
            }
            // Bridge sewn panels in the 1-ring GNN graph via each side's dominant vertex.
            let dom_a = sm
                .bary_a
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .map(|(i, _)| sm.tri_a[i])
                .unwrap_or(sm.tri_a[0]);
            let dom_b = sm
                .bary_b
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .map(|(i, _)| sm.tri_b[i])
                .unwrap_or(sm.tri_b[0]);
            nbr_sets[dom_a as usize].insert(dom_b);
            nbr_sets[dom_b as usize].insert(dom_a);
        }
        for (ai, att) in prob.compliant_attachments.iter().enumerate() {
            let v = att.vertex as usize;
            if v >= n {
                return Err(NedoError::InvalidInput(format!(
                    "compliant attachment {ai} vertex {v} >= {n}"
                )));
            }
            vc_adj[v].push((2u32 << 30) | (ai as u32));
        }

        let graph_adj: Vec<Vec<u32>> = nbr_sets
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect();
        let seam_excl_adj: Vec<Vec<u32>> = seam_excl_sets
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect();

        Ok(Topology {
            n_verts: n as u32,
            edges,
            hinges,
            hinge_len0,
            hinge_theta0,
            hinge_kb,
            hinge_kappa_b,
            graph: Csr::from_adj(n, &graph_adj),
            vert_tris: Csr::from_adj(n, &vt_adj),
            vert_hinges: Csr::from_adj(n, &vh_adj),
            vert_tets: Csr::from_adj(n, &vtet_adj),
            vert_cons: Csr::from_adj(n, &vc_adj),
            seam_excl: Csr::from_adj(n, &seam_excl_adj),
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
