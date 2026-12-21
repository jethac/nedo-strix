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

struct TriData {
    idx: vec4<u32>,      // (i0, i1, i2, mat_id)
    dm_inv: vec4<f32>,   // row-major 2x2 rest inverse (m00, m01, m10, m11)
    c2d: vec4<f32>,      // (c11, c22, c12, c66) N/m
    params: vec4<f32>,   // (area, kappa, buck_warp, buck_weft)
    press_ramp: vec4<f32>, // (pressure_pa, ramp_start_s, ramp_duration_s, 0.0)
}

struct HingeData {
    idx: vec4<u32>,      // (o0, o1, p, q)
    params: vec4<f32>,   // (theta0, len0, kb, kappa_b)
    crease: vec4<f32>,   // (stiffness_scale, ramp_start, ramp_dur, theta_target)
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
// state_buf layout (9 * N vec4): [0]=xt, [1]=xref, [2]=vel, [3]=y_pred, [4]=dx, [5]=(Hxx,Hyy,Hzz,Hxy), [6]=(Hxz,Hyz,0,0), [7]=cheb_dx_k, [8]=cheb_dx_km1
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
    state_buf[7u * n + i] = vec4<f32>(0.0); // cheb_dx_k
    state_buf[8u * n + i] = vec4<f32>(0.0); // cheb_dx_km1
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
        state_buf[7u * n + i] = vec4<f32>(0.0);
        state_buf[8u * n + i] = vec4<f32>(0.0);
        return;
    }
    let v = state_buf[2u * n + i].xyz * pcfg.vel_damp;
    let g = vec3<f32>(pcfg.gravity_x, pcfg.gravity_y, pcfg.gravity_z);
    let y = x0.xyz + pcfg.h * v + (pcfg.h * pcfg.h) * g;
    let xr = state_buf[n + i].xyz;
    let dx = y - xr;
    state_buf[3u * n + i] = vec4<f32>(y, 0.0);
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    state_buf[7u * n + i] = vec4<f32>(dx, 0.0);
    state_buf[8u * n + i] = vec4<f32>(dx, 0.0);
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
    state_buf[7u * n + i] = vec4<f32>(0.0);
    state_buf[8u * n + i] = vec4<f32>(0.0);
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

fn add_hess_sym(
    h_diag: ptr<function, vec3<f32>>,
    h_off: ptr<function, vec3<f32>>,
    w: f32,
    a: vec3<f32>,
    b: vec3<f32>,
) {
    if (w == 0.0) { return; }
    *h_diag = *h_diag + (2.0 * w) * (a * b);
    *h_off = *h_off + w * vec3<f32>(
        a.x * b.y + a.y * b.x,
        a.x * b.z + a.z * b.x,
        a.y * b.z + a.z * b.y,
    );
}

fn phys_ramp(t: f32, start: f32, dur: f32) -> f32 {
    if (start < 0.0) { return 1.0; }
    if (t < start) { return 0.0; }
    if (dur <= 0.0) { return 1.0; }
    return clamp((t - start) / dur, 0.0, 1.0);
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

    // Green-Lagrange strain (Voigt: e0 = E11, e1 = E22, e2 = 2*E12)
    let e0 = 0.5 * (dot(f0, f0) - 1.0);
    let e1_s = 0.5 * (dot(f1, f1) - 1.0);
    let e2_s = dot(f0, f1);

    // Choi-Ko post-buckling compressive modulus scaling
    let bw = select(1.0, clamp(t.params.z, 0.05, 1.0), e0 < 0.0);
    let bv = select(1.0, clamp(t.params.w, 0.05, 1.0), e1_s < 0.0);
    let b12 = sqrt(bw * bv);
    let c11 = t.c2d.x * bw;
    let c22 = t.c2d.y * bv;
    let c12 = t.c2d.z * b12;
    let c66 = t.c2d.w;

    // Second Piola-Kirchhoff stress resultants S
    let s0 = c11 * e0 + c12 * e1_s;
    let s1 = c12 * e0 + c22 * e1_s;
    let s2 = c66 * e2_s;

    var w = vec2<f32>(-(dm.x + dm.z), -(dm.y + dm.w));
    if (corner == 1u) {
        w = vec2<f32>(dm.x, dm.y);
    } else if (corner == 2u) {
        w = vec2<f32>(dm.z, dm.w);
    }

    let g0 = w.x * f0;
    let g1 = w.y * f1;
    let g2 = w.x * f1 + w.y * f0;
    let area = t.params.x;
    var g = area * (s0 * g0 + s1 * g1 + s2 * g2);

    // Exact PSD material Hessian + normal-floored geometric stiffness
    add_hess_rank1(h_diag, h_off, area * c11, g0);
    add_hess_rank1(h_diag, h_off, area * c22, g1);
    add_hess_sym(h_diag, h_off, area * c12, g0, g1);
    add_hess_rank1(h_diag, h_off, area * c66, g2);

    let sw = s0 * w.x * w.x + s1 * w.y * w.y + 2.0 * s2 * w.x * w.y;
    let abs_sw = abs(sw);
    let sw_n = max(abs_sw, c66 * (w.x * w.x + w.y * w.y));
    let fnrm = cross(f0, f1);
    let nl = length(fnrm);
    if (nl > 1.0e-10) {
        let nh = fnrm / nl;
        *h_diag = *h_diag + vec3<f32>(area * abs_sw);
        add_hess_rank1(h_diag, h_off, area * max(sw_n - abs_sw, 0.0), nh);
    } else {
        *h_diag = *h_diag + vec3<f32>(area * sw_n);
    }

    // Strain-rate Rayleigh membrane damping: R = (kappa * A / 2) ||dC/dt||_F^2
    let kappa = t.params.y;
    if (kappa > 0.0) {
        let xt0 = state_buf[t.idx.x].xyz;
        let xt1 = state_buf[t.idx.y].xyz;
        let xt2 = state_buf[t.idx.z].xyz;
        let et1 = xt1 - xt0;
        let et2 = xt2 - xt0;
        let ft0 = et1 * dm.x + et2 * dm.z;
        let ft1 = et1 * dm.y + et2 * dm.w;
        let r00 = (dot(f0, f0) - dot(ft0, ft0)) * pcfg.inv_h;
        let r11 = (dot(f1, f1) - dot(ft1, ft1)) * pcfg.inv_h;
        let r01 = (dot(f0, f1) - dot(ft0, ft1)) * pcfg.inv_h;
        let d00 = 2.0 * g0;
        let d11 = 2.0 * g1;
        let ka = kappa * area;
        g = g + ka * (r00 * d00 + r11 * d11 + 2.0 * r01 * g2);
        let kah = ka * pcfg.inv_h;
        add_hess_rank1(h_diag, h_off, kah, d00);
        add_hess_rank1(h_diag, h_off, kah, d11);
        add_hess_rank1(h_diag, h_off, 2.0 * kah, g2);
    }

    // Optional normal pressure load (Pa) with optional activation ramp:
    // Force per corner = (pressure / 6) * (e1 x e2); gradient = -force.
    let press = t.press_ramp.x;
    if (press != 0.0) {
        let rf = phys_ramp(pcfg.time_s, t.press_ramp.y, t.press_ramp.z);
        if (rf > 0.0) {
            g = g - (press * rf * (1.0 / 6.0)) * cross(e1, e2);
        }
    }
    return g;
}

const HINGE_EPS: f32 = 1.0e-6;
const PI_F: f32 = 3.14159265358979;
const TWO_PI_F: f32 = 6.28318530717959;

fn wrap_angle(a: f32) -> f32 {
    var r = a - round(a / TWO_PI_F) * TWO_PI_F;
    if (r > PI_F) {
        r = r - TWO_PI_F;
    } else if (r <= -PI_F) {
        r = r + TWO_PI_F;
    }
    return r;
}

// Discrete dihedral hinge bending gradient + exact Gauss-Newton Hessian (Bridson / Tamstorf-Grinspun).
fn hinge_grad(
    hg: HingeData,
    slot: u32,
    h_diag: ptr<function, vec3<f32>>,
    h_off: ptr<function, vec3<f32>>,
) -> vec3<f32> {
    var kb = hg.params.z;
    var theta0 = hg.params.x;
    if (hg.crease.y >= 0.0) {
        let rf = phys_ramp(pcfg.time_s, hg.crease.y, hg.crease.z);
        theta0 = mix(theta0, hg.crease.w, rf);
        kb = kb * (1.0 + rf * (hg.crease.x - 1.0));
    }
    let kappa_b = hg.params.w;
    if (kb <= 0.0 && kappa_b <= 0.0) { return vec3<f32>(0.0); }
    let xo0 = pos[hg.idx.x].xyz;
    let xo1 = pos[hg.idx.y].xyz;
    let xp = pos[hg.idx.z].xyz;
    let xq = pos[hg.idx.w].xyz;

    let e = xq - xp;
    let n1 = cross(xp - xo0, xq - xo0);
    let n2 = cross(xq - xo1, xp - xo1);
    let l1 = length(n1);
    let l2 = length(n2);
    let le = length(e);
    if (l1 < HINGE_EPS || l2 < HINGE_EPS || le < HINGE_EPS) { return vec3<f32>(0.0); }

    let eh = e / le;
    let u1 = n1 / l1;
    let u2 = n2 / l2;
    let theta = atan2(dot(cross(u1, u2), eh), dot(u1, u2));

    let len0 = hg.params.y;
    var coeff = kb * len0 * wrap_angle(theta - theta0);
    var k_eff = kb * len0;
    if (kappa_b > 0.0) {
        let xto0 = state_buf[hg.idx.x].xyz;
        let xto1 = state_buf[hg.idx.y].xyz;
        let xtp = state_buf[hg.idx.z].xyz;
        let xtq = state_buf[hg.idx.w].xyz;
        let et = xtq - xtp;
        let nt1 = cross(xtp - xto0, xtq - xto0);
        let nt2 = cross(xtq - xto1, xtp - xto1);
        let lt1 = length(nt1);
        let lt2 = length(nt2);
        let let_e = length(et);
        if (lt1 >= HINGE_EPS && lt2 >= HINGE_EPS && let_e >= HINGE_EPS) {
            let ut1 = nt1 / lt1;
            let ut2 = nt2 / lt2;
            let eth = et / let_e;
            let th_prev = atan2(dot(cross(ut1, ut2), eth), dot(ut1, ut2));
            coeff = coeff + kappa_b * len0 * wrap_angle(theta - th_prev) * pcfg.inv_h;
            k_eff = k_eff + kappa_b * len0 * pcfg.inv_h;
        }
    }

    let m1 = n1 / (l1 * l1);
    let m2 = n2 / (l2 * l2);
    var di = -le * m1;
    if (slot == 1u) {
        di = -le * m2;
    } else if (slot == 2u) {
        di = -(dot(xo0 - xq, eh) * m1 + dot(xo1 - xq, eh) * m2);
    } else if (slot == 3u) {
        di = dot(xo0 - xp, eh) * m1 + dot(xo1 - xp, eh) * m2;
    }
    add_hess_rank1(h_diag, h_off, k_eff, di);
    return coeff * di;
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

fn eval_vertex_elements(i: u32) {
    let n = pcfg.n_verts;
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
    if (pcfg.implicit_drag > 0.0) {
        // Backward Euler: D v = D (x - x_t) / h. No restoring force at rest.
        let drag_h = pcfg.implicit_drag * smoothstep(0.0, 0.20, pcfg.time_s) * pcfg.inv_h;
        grad += drag_h * (xi.xyz - state_buf[i].xyz);
        h_diag += vec3<f32>(drag_h);
    }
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
                let tang = vec3<f32>(slip.x, 0.0, slip.z);
                let un = length(tang);
                if (un > 1.0e-12) {
                    let eps_h = max(pcfg.friction_eps * pcfg.h, 1.0e-9);
                    let phi = select((2.0 - un / eps_h) / eps_h, 1.0 / un, un > eps_h);
                    let s = pcfg.ground_mu * load * phi;
                    grad = grad + s * tang;
                    h_diag.x = h_diag.x + s;
                    h_diag.z = h_diag.z + s;
                }
            }
        }
    }

    state_buf[5u * n + i] = vec4<f32>(h_diag, h_off.x);
    state_buf[6u * n + i] = vec4<f32>(h_off.y, h_off.z, 0.0, 0.0);
    vecs[i] = vec4<f32>(grad, 1.0); // w = 1 marks free dynamic vertex
}

@compute @workgroup_size(64)
fn eval_grad_elements(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i >= pcfg.n_verts) { return; }
    eval_vertex_elements(i);
}

fn propose_vertex(i: u32, step_scale: f32, cap: f32, allow_neural: bool) {
    let n = pcfg.n_verts;
    let x = pos[i];
    vecs[5u * n + i] = x; // x_before
    let dx_k = state_buf[4u * n + i].xyz;
    state_buf[7u * n + i] = vec4<f32>(dx_k, 0.0);
    if (x.w <= 0.0) { return; }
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
        var raw_step = step_scale * g_newton;
        let q_newton = dot(neg_g, g_newton);
        let gn_len = length(g_newton);
        if (allow_neural && gn_len > 1.0e-12 && d_len > 1.0e-12) {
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
                    if (dhd > 1.0e-16 && g_dot_d * g_dot_d >= 0.25 * q_newton * dhd) {
                        let alpha_q = g_dot_d / dhd;
                        raw_step = (step_scale * alpha_q) * d_safe;
                    }
                }
            }
        }
        let sl = length(raw_step);
        delta = select(raw_step, raw_step * (cap / sl), sl > cap && sl > 1.0e-12);
    }
    let dx = dx_k + delta;
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    pos[i] = vec4<f32>(state_buf[n + i].xyz + dx, x.w);
}

@compute @workgroup_size(64)
fn propose_step(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i >= pcfg.n_verts) { return; }
    propose_vertex(i, 0.5, 0.01, pcfg.use_neural_dir != 0u);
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

@compute @workgroup_size(64)
fn update_inv_mass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let x = pos[i];
    if (x.w <= 0.0) { return; }
    let t0 = topo[pcfg.off_vt_off + i];
    let t1 = topo[pcfg.off_vt_off + i + 1u];
    var mass = 0.0;
    for (var a = t0; a < t1; a++) {
        let item = topo[pcfg.off_vt_items + a];
        let td = tris[item >> 2u];
        mass = mass + td.params.x * td.press_ramp.w * (1.0 / 3.0);
    }
    if (mass > 0.0) {
        let inv_m = 1.0 / mass;
        pos[i].w = inv_m;
        state_buf[i].w = inv_m;
        state_buf[n + i].w = inv_m;
    }
}
