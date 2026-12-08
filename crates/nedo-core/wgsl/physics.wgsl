// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
// Standalone GPU deformable physics kernels for nedo-core:
// - Orthotropic C2D plane-stress membrane + Choi-Ko post-buckling + Rayleigh damping
// - Discrete dihedral hinge bending + damping
// - Volumetric Stable Neo-Hookean tetrahedra (Smith et al. 2018)
// - Springs, barycentric seams with activation ramps, compliant attachments, pressure
// - Ground-plane contact + regularized Coulomb friction
// - Step lifecycle: begin_step, predict, propose_step, accept_step, finish_velocity, stats

struct PhysConfig {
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
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    off_vt_off: u32,
    off_vt_items: u32,
    off_vh_off: u32,
    off_vh_items: u32,
    off_vtet_off: u32,
    off_vtet_items: u32,
    off_vc_off: u32,
    off_vc_items: u32,
}

struct TriData {
    idx: vec4<u32>,      // (i0, i1, i2, mat_id)
    dm_inv: vec4<f32>,   // row-major 2x2 rest inverse (m00, m01, m10, m11)
    c2d: vec4<f32>,      // (c11, c22, c12, c66) N/m
    params: vec4<f32>,   // (area, kappa, buck_warp, buck_weft)
}

struct HingeData {
    idx: vec4<u32>,      // (o0, o1, p, q)
    params: vec4<f32>,   // (theta0, len0, kb, kappa_b)
}

struct TetData {
    idx: vec4<u32>,      // (i0, i1, i2, i3)
    dm0: vec4<f32>,      // col 0 of Dm^-1 + volume in .w
    dm1: vec4<f32>,      // col 1 of Dm^-1 + lambda in .w
    dm2: vec4<f32>,      // col 2 of Dm^-1 + mu in .w
}

struct ConstraintRecord {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

const META_LOG_SCALE: u32 = 192u;
const NEDO_MIN_LOG_SCALE: f32 = -20.0;

// Buffer bindings (8 storage buffers max):
//   0: pcfg (uniform)
//   1: pos (rw, vec4: xyz = pos, w = inv_mass; 0 = pinned)
//   2: state_buf (rw, 4*N vec4: [0*N]=xt, [1*N]=xref, [2*N]=vel, [3*N]=y_pred)
//   3: dx_buf (rw, 2*N vec4: [0*N]=dx from xref, [1*N]=contact_grad_accum)
//   4: vecs (rw, 6*N vec4: [0*N]=grad_in, [1*N]=raw, [2*N]=last_grad, [3*N]=last_upd, [4*N]=dir, [5*N]=x_before)
//   5: elem_tris (r)
//   6: elem_hinges (r)
//   7: elem_tets (r)
//   8: topo_csr (r)
// Note: split into two clean bind groups so EVERY kernel binds <= 8 storage buffers!

@group(0) @binding(0) var<uniform> pcfg: PhysConfig;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
// state_buf layout (7 * N vec4): [0]=xt, [1]=xref, [2]=vel, [3]=y_pred, [4]=dx, [5]=(Hxx,Hyy,Hzz,Hxy), [6]=(Hxz,Hyz,0,0)
@group(0) @binding(2) var<storage, read_write> state_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vecs: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tris: array<TriData>;
@group(0) @binding(5) var<storage, read> hinges: array<HingeData>;
@group(0) @binding(6) var<storage, read> tets: array<TetData>;
@group(0) @binding(7) var<storage, read> topo: array<u32>;
@group(0) @binding(8) var<storage, read_write> meta_stats: array<f32>;

fn lin_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 64u;
}

@compute @workgroup_size(64)
fn begin_step(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x = pos[i];
    state_buf[i] = x;            // xt
    state_buf[n + i] = x;        // xref
    state_buf[4u * n + i] = vec4<f32>(0.0); // dx
    vecs[2u * n + i] = vec4<f32>(0.0);      // reset last_grad per time step
    vecs[3u * n + i] = vec4<f32>(0.0);      // reset last_upd per time step
    if (i == 0u) {
        let ls0 = pcfg.initial_log_scale;
        meta_stats[META_LOG_SCALE] = ls0;
        meta_stats[META_LOG_SCALE + 1u] = ls0;
        meta_stats[META_LOG_SCALE + 2u] = ls0;
    }
}

@compute @workgroup_size(64)
fn predict(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x0 = state_buf[i];
    if (x0.w <= 0.0) {
        state_buf[3u * n + i] = vec4<f32>(x0.xyz, 0.0);
        state_buf[4u * n + i] = vec4<f32>(0.0);
        return;
    }
    let v = state_buf[2u * n + i].xyz * pcfg.vel_damp;
    let g = vec3<f32>(pcfg.gravity_x, pcfg.gravity_y, pcfg.gravity_z);
    let y = x0.xyz + pcfg.h * v + (pcfg.h * pcfg.h) * g;
    let xr = state_buf[n + i].xyz;
    let dx = y - xr;
    state_buf[3u * n + i] = vec4<f32>(y, 0.0);
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    pos[i] = vec4<f32>(xr + dx, x0.w);
}

@compute @workgroup_size(64)
fn reset_reference(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    state_buf[n + i] = pos[i];
    state_buf[4u * n + i] = vec4<f32>(0.0);
}

fn add_hess_rank1(
    h_diag: ptr<function, vec3<f32>>,
    h_off: ptr<function, vec3<f32>>,
    w: f32,
    v: vec3<f32>,
) {
    if (w <= 0.0) { return; }
    *h_diag = *h_diag + w * (v * v);
    *h_off = *h_off + w * vec3<f32>(v.x * v.y, v.x * v.z, v.y * v.z);
}

// Orthotropic C2D Green-Lagrange plane-stress membrane gradient + Choi-Ko post-buckling + Rayleigh damping.
fn membrane_grad(
    t: TriData,
    corner: u32,
    h_diag: ptr<function, vec3<f32>>,
    h_off: ptr<function, vec3<f32>>,
) -> vec3<f32> {
    let x0 = pos[t.idx.x].xyz;
    let x1 = pos[t.idx.y].xyz;
    let x2 = pos[t.idx.z].xyz;
    let e1 = x1 - x0;
    let e2 = x2 - x0;
    let dm = t.dm_inv; // (m00, m01, m10, m11)
    let f0 = e1 * dm.x + e2 * dm.z;
    let f1 = e1 * dm.y + e2 * dm.w;

    // Green-Lagrange strain E = 0.5 * (F^T F - I)
    let e00 = 0.5 * (dot(f0, f0) - 1.0);
    let e11 = 0.5 * (dot(f1, f1) - 1.0);
    let e01 = 0.5 * dot(f0, f1);

    // Choi-Ko post-buckling compressive modulus scaling
    let bw = select(1.0, t.params.z, e00 < 0.0);
    let bv = select(1.0, t.params.w, e11 < 0.0);
    let b12 = sqrt(bw * bv);
    let c11 = t.c2d.x * bw;
    let c22 = t.c2d.y * bv;
    let c12 = t.c2d.z * b12;
    let c66 = t.c2d.w;

    // Second Piola-Kirchhoff stress S
    let s00 = c11 * e00 + c12 * e11;
    let s11 = c12 * e00 + c22 * e11;
    let s01 = 2.0 * c66 * e01;

    // First Piola-Kirchhoff stress P = F * S
    var p0 = f0 * s00 + f1 * s01;
    var p1 = f0 * s01 + f1 * s11;

    // Rayleigh membrane damping: S_d = kappa * (F^T dF/dt + dF^T/dt F) / 2
    let kappa = t.params.y;
    if (kappa > 0.0) {
        let xt0 = state_buf[t.idx.x].xyz;
        let xt1 = state_buf[t.idx.y].xyz;
        let xt2 = state_buf[t.idx.z].xyz;
        let de1 = (x1 - xt1) - (x0 - xt0);
        let de2 = (x2 - xt2) - (x0 - xt0);
        let df0 = (de1 * dm.x + de2 * dm.z) * pcfg.inv_h;
        let df1 = (de1 * dm.y + de2 * dm.w) * pcfg.inv_h;
        let ed00 = dot(f0, df0);
        let ed11 = dot(f1, df1);
        let ed01 = 0.5 * (dot(f0, df1) + dot(f1, df0));
        p0 = p0 + kappa * (f0 * ed00 + f1 * ed01);
        p1 = p1 + kappa * (f0 * ed01 + f1 * ed11);
    }

    let area = t.params.x;
    var b_vec = vec2<f32>(-(dm.x + dm.z), -(dm.y + dm.w));
    var g = -area * (p0 * (dm.x + dm.z) + p1 * (dm.y + dm.w));
    if (corner == 1u) {
        b_vec = vec2<f32>(dm.x, dm.y);
        g = area * (p0 * dm.x + p1 * dm.y);
    } else if (corner == 2u) {
        b_vec = vec2<f32>(dm.z, dm.w);
        g = area * (p0 * dm.z + p1 * dm.w);
    }
    let stretch_sq = max(1.0, max(dot(f0, f0), dot(f1, f1)));
    let abx2 = min(area * b_vec.x * b_vec.x, 1.5);
    let aby2 = min(area * b_vec.y * b_vec.y, 1.5);
    let k_mem = (c11 * stretch_sq + c66 + kappa * pcfg.inv_h) * abx2
        + (c22 * stretch_sq + c66 + kappa * pcfg.inv_h) * aby2
        + max(max(s00, s11), 0.0) * (abx2 + aby2);
    let bb_sq = dot(b_vec, b_vec);
    let b_cap = select(1.0, sqrt(1.5 / max(area * bb_sq, 1.0e-12)), area * bb_sq > 1.5);
    let be = b_vec * b_cap;
    let vu = be.x * f0;
    let vv = be.y * f1;
    let vs = be.y * f0 + be.x * f1;
    let kd = kappa * pcfg.inv_h;
    add_hess_rank1(h_diag, h_off, 0.50 * area * (c11 + kd), vu);
    add_hess_rank1(h_diag, h_off, 0.50 * area * (c22 + kd), vv);
    add_hess_rank1(h_diag, h_off, 0.50 * area * (c66 + 0.5 * kd), vs);
    let geom_s = area * max(max(s00, s11), 0.0) * dot(be, be);
    let grav_m = vec3<f32>(pcfg.gravity_x, pcfg.gravity_y, pcfg.gravity_z);
    let k_iso_w = select(0.20, 0.0, dot(grav_m, grav_m) < 0.01);
    *h_diag = *h_diag + vec3<f32>(0.5 * geom_s + k_iso_w * max(k_mem, 0.0));
    // Optional normal pressure load (Pa) stored as f32 bits in t.idx.w:
    // Force per corner = (pressure / 6) * (e1 x e2); gradient = -force.
    let press = bitcast<f32>(t.idx.w);
    if (press != 0.0) {
        g = g - (press * (1.0 / 6.0)) * cross(e1, e2);
    }
    return g;
}

// Discrete dihedral hinge bending gradient (Bridson / Tamstorf-Grinspun).
fn hinge_grad(
    hg: HingeData,
    slot: u32,
    h_diag: ptr<function, vec3<f32>>,
    h_off: ptr<function, vec3<f32>>,
) -> vec3<f32> {
    let kb = hg.params.z;
    if (kb <= 0.0) { return vec3<f32>(0.0); }
    let xo0 = pos[hg.idx.x].xyz;
    let xo1 = pos[hg.idx.y].xyz;
    let xp = pos[hg.idx.z].xyz;
    let xq = pos[hg.idx.w].xyz;

    let e = xq - xp;
    let e_sq = dot(e, e);
    if (e_sq < 1.0e-14) { return vec3<f32>(0.0); }
    let n1 = cross(xp - xo0, xq - xo0);
    let n2 = cross(xq - xo1, xp - xo1);
    let l1_sq = dot(n1, n1);
    let l2_sq = dot(n2, n2);
    if (l1_sq < 1.0e-14 || l2_sq < 1.0e-14) { return vec3<f32>(0.0); }
    let inv_e = inverseSqrt(e_sq);
    let inv_l1 = inverseSqrt(l1_sq);
    let inv_l2 = inverseSqrt(l2_sq);
    let elen = e_sq * inv_e;
    let u1 = n1 * inv_l1;
    let u2 = n2 * inv_l2;
    let cos_t = clamp(dot(u1, u2), -1.0, 1.0);
    // Positive theta when o0, o1 fold toward +u1/+u2, matching dtheta/dxo0 = +(elen/l1_sq)*n1.
    let sin_t = dot(cross(u2, u1), e * inv_e);
    let theta = atan2(sin_t, cos_t);

    let len0 = hg.params.y;
    var coeff = kb * len0 * (theta - hg.params.x);
    let kappa_b = hg.params.w;
    if (kappa_b > 0.0) {
        let xto0 = state_buf[hg.idx.x].xyz;
        let xto1 = state_buf[hg.idx.y].xyz;
        let xtp = state_buf[hg.idx.z].xyz;
        let xtq = state_buf[hg.idx.w].xyz;
        let et = xtq - xtp;
        let et_sq = dot(et, et);
        let nt1 = cross(xtp - xto0, xtq - xto0);
        let nt2 = cross(xtq - xto1, xtp - xto1);
        let lt1_sq = dot(nt1, nt1);
        let lt2_sq = dot(nt2, nt2);
        if (et_sq > 1.0e-14 && lt1_sq > 1.0e-14 && lt2_sq > 1.0e-14) {
            let ut1 = nt1 * inverseSqrt(lt1_sq);
            let ut2 = nt2 * inverseSqrt(lt2_sq);
            let th_prev = atan2(dot(cross(ut2, ut1), et * inverseSqrt(et_sq)), clamp(dot(ut1, ut2), -1.0, 1.0));
            coeff = coeff + kappa_b * len0 * (theta - th_prev) * pcfg.inv_h;
        }
    }

    let k_eff = (kb + kappa_b * pcfg.inv_h) * len0;
    let inv_l1_sq = inv_l1 * inv_l1;
    let inv_l1_safe = min(inv_l1_sq, 1.0e4);
    if (slot == 0u) {
        add_hess_rank1(h_diag, h_off, k_eff * e_sq * inv_l1_safe, u1);
        return (coeff * elen * inv_l1_sq) * n1;
    }
    let inv_l2_sq = inv_l2 * inv_l2;
    let inv_l2_safe = min(inv_l2_sq, 1.0e4);
    if (slot == 1u) {
        add_hess_rank1(h_diag, h_off, k_eff * e_sq * inv_l2_safe, u2);
        return (coeff * elen * inv_l2_sq) * n2;
    }
    if (slot == 2u) {
        let d_p1 = dot(xq - xo0, e) * inv_e;
        let d_p2 = dot(xq - xo1, e) * inv_e;
        add_hess_rank1(h_diag, h_off, k_eff * d_p1 * d_p1 * inv_l1_safe, u1);
        add_hess_rank1(h_diag, h_off, k_eff * d_p2 * d_p2 * inv_l2_safe, u2);
        return coeff * (-(d_p1 * inv_l1_sq) * n1 - (d_p2 * inv_l2_sq) * n2);
    }
    let d_q1 = dot(xo0 - xp, e) * inv_e;
    let d_q2 = dot(xo1 - xp, e) * inv_e;
    add_hess_rank1(h_diag, h_off, k_eff * d_q1 * d_q1 * inv_l1_safe, u1);
    add_hess_rank1(h_diag, h_off, k_eff * d_q2 * d_q2 * inv_l2_safe, u2);
    return coeff * (-(d_q1 * inv_l1_sq) * n1 - (d_q2 * inv_l2_sq) * n2);
}

// Stable Neo-Hookean volumetric tetrahedron gradient (Smith et al. 2018).
fn tet_grad(td: TetData, corner: u32, h_diag: ptr<function, vec3<f32>>) -> vec3<f32> {
    let x0 = pos[td.idx.x].xyz;
    let x1 = pos[td.idx.y].xyz;
    let x2 = pos[td.idx.z].xyz;
    let x3 = pos[td.idx.w].xyz;
    let ds = mat3x3<f32>(x1 - x0, x2 - x0, x3 - x0);
    let dm_inv = mat3x3<f32>(td.dm0.xyz, td.dm1.xyz, td.dm2.xyz);
    let f = ds * dm_inv;
    let vol = td.dm0.w;
    let lam = td.dm1.w;
    let mu = td.dm2.w;

    let j = determinant(f);
    let alpha = 1.0 + mu / max(lam, 1.0e-6);
    let c0 = cross(f[1], f[2]);
    let c1 = cross(f[2], f[0]);
    let c2 = cross(f[0], f[1]);
    let dj_df = mat3x3<f32>(c0, c1, c2);
    let s_j = lam * (j - alpha);
    let p = mat3x3<f32>(
        mu * f[0] + s_j * dj_df[0],
        mu * f[1] + s_j * dj_df[1],
        mu * f[2] + s_j * dj_df[2],
    );
    // H = vol * P * Dm^-T
    let b1 = vec3<f32>(dm_inv[0].x, dm_inv[1].x, dm_inv[2].x);
    let b2 = vec3<f32>(dm_inv[0].y, dm_inv[1].y, dm_inv[2].y);
    let b3 = vec3<f32>(dm_inv[0].z, dm_inv[1].z, dm_inv[2].z);
    let b0 = -(b1 + b2 + b3);
    let bc = select(b0, select(b1, select(b2, b3, corner == 3u), corner == 2u), corner == 1u);
    *h_diag = *h_diag + vec3<f32>(vol * (mu + lam) * dot(bc, bc));
    let g1 = vol * (p[0] * dm_inv[0].x + p[1] * dm_inv[1].x + p[2] * dm_inv[2].x);
    let g2 = vol * (p[0] * dm_inv[0].y + p[1] * dm_inv[1].y + p[2] * dm_inv[2].y);
    let g3 = vol * (p[0] * dm_inv[0].z + p[1] * dm_inv[1].z + p[2] * dm_inv[2].z);
    if (corner == 1u) { return g1; }
    if (corner == 2u) { return g2; }
    if (corner == 3u) { return g3; }
    return -(g1 + g2 + g3);
}

// Smooth Coulomb friction gradient (matching upstream nedo/energy/contact.py).
fn friction_grad(slip: vec3<f32>, normal: vec3<f32>, load: f32, eps: f32) -> vec3<f32> {
    let tang = slip - dot(slip, normal) * normal;
    let dist = length(tang);
    if (dist <= 1.0e-12 || load <= 0.0) { return vec3<f32>(0.0); }
    let ratio = min(dist / max(eps, 1.0e-9), 1.0);
    let deriv = select(load, load * ratio * (2.0 - ratio), dist < eps);
    let g = deriv * (tang / dist);
    return g - dot(g, normal) * normal;
}

@compute @workgroup_size(64)
fn eval_grad_elements(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let xi = pos[i];
    if (xi.w <= 0.0) {
        vecs[i] = vec4<f32>(0.0); // w = 0 marks pinned/kinematic
        return;
    }
    let mass = 1.0 / xi.w;
    let mh = mass * pcfg.inv_h * pcfg.inv_h;
    let yi = state_buf[3u * n + i].xyz;
    var grad = mh * (xi.xyz - yi);
    var h_diag = vec3<f32>(mh);
    var h_off = vec3<f32>(0.0);

    // Cloth membrane triangles
    let t0 = topo[pcfg.off_vt_off + i];
    let t1 = topo[pcfg.off_vt_off + i + 1u];
    for (var a = t0; a < t1; a++) {
        let item = topo[pcfg.off_vt_items + a];
        grad = grad + membrane_grad(tris[item >> 2u], item & 3u, &h_diag, &h_off);
    }

    // Cloth bending hinges
    let h0 = topo[pcfg.off_vh_off + i];
    let h1 = topo[pcfg.off_vh_off + i + 1u];
    for (var a = h0; a < h1; a++) {
        let item = topo[pcfg.off_vh_items + a];
        grad = grad + hinge_grad(hinges[item >> 2u], item & 3u, &h_diag, &h_off);
    }

    // Volumetric Stable Neo-Hookean tets
    if (pcfg.n_tets > 0u) {
        let e0 = topo[pcfg.off_vtet_off + i];
        let e1 = topo[pcfg.off_vtet_off + i + 1u];
        for (var a = e0; a < e1; a++) {
            let item = topo[pcfg.off_vtet_items + a];
            grad = grad + tet_grad(tets[item >> 2u], item & 3u, &h_diag);
        }
    }

    // Ground plane contact + friction
    if (pcfg.has_ground != 0u) {
        let pen = pcfg.ground_y - xi.y;
        if (pen > 0.0) {
            let load = pcfg.ground_k * pen;
            grad.y = grad.y - load;
            h_diag.y = h_diag.y + pcfg.ground_k;
            if (pcfg.ground_mu > 0.0) {
                let slip = xi.xyz - state_buf[i].xyz;
                grad = grad + friction_grad(slip, vec3<f32>(0.0, 1.0, 0.0), pcfg.ground_mu * load, pcfg.friction_eps * pcfg.h);
            }
        }
    }

    state_buf[5u * n + i] = vec4<f32>(h_diag, h_off.x);
    state_buf[6u * n + i] = vec4<f32>(h_off.y, h_off.z, 0.0, 0.0);
    vecs[i] = vec4<f32>(grad, 1.0); // w = 1 marks free dynamic vertex
}

@compute @workgroup_size(64)
fn propose_step(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x = pos[i];
    vecs[5u * n + i] = x; // x_before
    if (x.w <= 0.0) { return; }
    let scale_vec = exp(clamp(
        vec3<f32>(meta_stats[META_LOG_SCALE], meta_stats[META_LOG_SCALE + 1u], meta_stats[META_LOG_SCALE + 2u]),
        vec3<f32>(NEDO_MIN_LOG_SCALE),
        vec3<f32>(pcfg.max_log_scale),
    ));
    let scale_iso = (scale_vec.x + scale_vec.y + scale_vec.z) * (1.0 / 3.0);
    let d = vecs[4u * n + i].xyz;
    let g = vecs[i].xyz;
    let hd4 = state_buf[5u * n + i];
    let ho4 = state_buf[6u * n + i];
    let tr = max(hd4.x + hd4.y + hd4.z, 1.0e-6);
    let reg = 1.0e-5 * tr;
    let h00 = max(hd4.x, 1.0e-6) + reg;
    let h11 = max(hd4.y, 1.0e-6) + reg;
    let h22 = max(hd4.z, 1.0e-6) + reg;
    let h01 = hd4.w;
    let h02 = ho4.x;
    let h12 = ho4.y;
    let g_len = length(g);
    let d_len = length(d);
    let grav_vec = vec3<f32>(pcfg.gravity_x, pcfg.gravity_y, pcfg.gravity_z);
    let is_zero_g = dot(grav_vec, grav_vec) < 0.01;
    let seam_floor = select(0.0003, 0.0008, is_zero_g);
    let cap = select(min(scale_iso, 0.002), min(max(scale_iso, seam_floor), 0.002), pcfg.n_seams > 0u);
    var delta = vec3<f32>(0.0);
    if (g_len > 1.0e-12) {
        let neg_g = -g;
        let c00 = h11 * h22 - h12 * h12;
        let c11 = h00 * h22 - h02 * h02;
        let c22 = h00 * h11 - h01 * h01;
        let c01 = h02 * h12 - h01 * h22;
        let c02 = h01 * h12 - h02 * h11;
        let c12 = h01 * h02 - h00 * h12;
        let det = h00 * c00 + h01 * c01 + h02 * c02;
        var g_newton = neg_g / vec3<f32>(h00, h11, h22);
        if (det > 1.0e-15 * tr * tr * tr) {
            let inv_det = 1.0 / det;
            let cand = inv_det * vec3<f32>(
                c00 * neg_g.x + c01 * neg_g.y + c02 * neg_g.z,
                c01 * neg_g.x + c11 * neg_g.y + c12 * neg_g.z,
                c02 * neg_g.x + c12 * neg_g.y + c22 * neg_g.z,
            );
            if (dot(cand, neg_g) > 0.0) {
                g_newton = cand;
            }
        }
        var raw_step = 0.5 * g_newton;
        let gn_len = length(g_newton);
        if (gn_len > 1.0e-12 && d_len > 1.0e-12) {
            let n_hat = g_newton / gn_len;
            let d_par_mag = dot(n_hat, d);
            if (d_par_mag > 0.0) {
                let d_par = d_par_mag * n_hat;
                let d_perp = d - d_par;
                let perp_len = length(d_perp);
                let max_perp = 0.5 * d_par_mag;
                let d_safe = d_par + select(d_perp, d_perp * (max_perp / perp_len), perp_len > max_perp && perp_len > 1.0e-12);
                let g_dot_d = -dot(g, d_safe);
                if (g_dot_d > 0.0) {
                    let hd = vec3<f32>(
                        h00 * d_safe.x + h01 * d_safe.y + h02 * d_safe.z,
                        h01 * d_safe.x + h11 * d_safe.y + h12 * d_safe.z,
                        h02 * d_safe.x + h12 * d_safe.y + h22 * d_safe.z,
                    );
                    let dhd = dot(d_safe, hd);
                    if (dhd > 1.0e-16) {
                        let alpha_q = g_dot_d / dhd;
                        raw_step = (0.5 * alpha_q) * d_safe;
                    }
                }
            }
        }
        let sl = length(raw_step);
        delta = select(raw_step, raw_step * (cap / sl), sl > cap && sl > 1.0e-12);
    }
    let dx = state_buf[4u * n + i].xyz + delta;
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    pos[i] = vec4<f32>(state_buf[n + i].xyz + dx, x.w);
}

@compute @workgroup_size(64)
fn propose_raw(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x = pos[i];
    vecs[5u * n + i] = x;
    if (x.w <= 0.0) { return; }
    let scale_vec = exp(clamp(
        vec3<f32>(meta_stats[META_LOG_SCALE], meta_stats[META_LOG_SCALE + 1u], meta_stats[META_LOG_SCALE + 2u]),
        vec3<f32>(NEDO_MIN_LOG_SCALE),
        vec3<f32>(pcfg.max_log_scale),
    ));
    let d = vecs[4u * n + i].xyz;
    let dx = state_buf[4u * n + i].xyz + scale_vec * d;
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    pos[i] = vec4<f32>(state_buf[n + i].xyz + dx, x.w);
}

@compute @workgroup_size(64)
fn accept_step(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x = pos[i];
    let is_free = x.w > 0.0;
    vecs[2u * n + i] = select(vec4<f32>(0.0), vecs[n + i], is_free); // last_grad = raw_grad
    let actual = select(vec3<f32>(0.0), x.xyz - vecs[5u * n + i].xyz, is_free);
    vecs[3u * n + i] = vec4<f32>(actual, 0.0); // last_upd = pos - x_before
}

@compute @workgroup_size(64)
fn finish_velocity(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x = pos[i];
    if (x.w <= 0.0) { return; }
    let v = (x.xyz - state_buf[i].xyz) * pcfg.inv_h;
    state_buf[2u * n + i] = vec4<f32>(v, 0.0);
}
