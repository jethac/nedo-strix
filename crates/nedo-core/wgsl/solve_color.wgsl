// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
// Fused single-pass vertex-colored Gauss-Seidel solver kernel:
// evaluates membrane, hinge, ground, constraints (springs/seams/attachments),
// body contact, and per-vertex self-contact in registers and applies a full
// local 3x3 block-Newton update per color vertex.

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

struct ContactParams {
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

struct HashLayout {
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

struct TriData {
    idx: vec4<u32>,
    dm_inv: vec4<f32>,
    c2d: vec4<f32>,
    params: vec4<f32>,
    press_ramp: vec4<f32>,
}

struct HingeData {
    idx: vec4<u32>,
    params: vec4<f32>,
    crease: vec4<f32>,
}

const HINGE_EPS: f32 = 1.0e-6;
const PI_F: f32 = 3.14159265358979;
const TWO_PI_F: f32 = 6.28318530717959;
const MAX_VERT_VT: u32 = 56u;
const MAX_VERT_EE: u32 = 16u;

@group(0) @binding(0) var<uniform> pcfg: PhysConfig;
@group(0) @binding(1) var<uniform> ccfg: ContactParams;
@group(0) @binding(2) var<uniform> hlay: HashLayout;
@group(0) @binding(3) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> state_buf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> tris: array<TriData>;
@group(0) @binding(6) var<storage, read> hinges: array<HingeData>;
@group(0) @binding(7) var<storage, read> topo: array<u32>;
@group(0) @binding(8) var<storage, read> col_data: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> hash_buf: array<u32>;
@group(0) @binding(10) var<storage, read> cons_buf: array<vec4<f32>>;
@group(1) @binding(0) var<uniform> color_slice: vec4<u32>; // (off, len, color_id, 0)

fn lin_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 64u;
}

fn add_hess_rank1(h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>, w: f32, v: vec3<f32>) {
    if (w <= 0.0) { return; }
    *h_diag = *h_diag + w * (v * v);
    *h_off = *h_off + w * vec3<f32>(v.x * v.y, v.x * v.z, v.y * v.z);
}

fn add_hess_sym(h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>, w: f32, a: vec3<f32>, b: vec3<f32>) {
    if (w == 0.0) { return; }
    *h_diag = *h_diag + (2.0 * w) * (a * b);
    *h_off = *h_off + w * vec3<f32>(
        a.x * b.y + a.y * b.x,
        a.x * b.z + a.z * b.x,
        a.y * b.z + a.z * b.y,
    );
}

fn ramp_factor(t: f32, start: f32, dur: f32) -> f32 {
    if (dur > 0.0) { return clamp((t - start) / dur, 0.0, 1.0); }
    return select(1.0, 0.0, t < start);
}

fn phys_ramp(t: f32, start: f32, dur: f32) -> f32 {
    if (start < 0.0) { return 1.0; }
    if (t < start) { return 0.0; }
    if (dur <= 0.0) { return 1.0; }
    return clamp((t - start) / dur, 0.0, 1.0);
}

fn wrap_angle(a: f32) -> f32 {
    var r = a - round(a / TWO_PI_F) * TWO_PI_F;
    if (r > PI_F) { r = r - TWO_PI_F; } else if (r <= -PI_F) { r = r + TWO_PI_F; }
    return r;
}

fn membrane_grad(t: TriData, corner: u32, h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>) -> vec3<f32> {
    let x0 = pos[t.idx.x].xyz;
    let x1 = pos[t.idx.y].xyz;
    let x2 = pos[t.idx.z].xyz;
    let e1 = x1 - x0;
    let e2 = x2 - x0;
    let dm = t.dm_inv;
    let f0 = e1 * dm.x + e2 * dm.z;
    let f1 = e1 * dm.y + e2 * dm.w;

    let e0 = 0.5 * (dot(f0, f0) - 1.0);
    let e1_s = 0.5 * (dot(f1, f1) - 1.0);
    let e2_s = dot(f0, f1);

    let bw = select(1.0, clamp(t.params.z, 0.05, 1.0), e0 < 0.0);
    let bv = select(1.0, clamp(t.params.w, 0.05, 1.0), e1_s < 0.0);
    let b12 = sqrt(bw * bv);
    let c11 = t.c2d.x * bw;
    let c22 = t.c2d.y * bv;
    let c12 = t.c2d.z * b12;
    let c66 = t.c2d.w;

    let s0 = c11 * e0 + c12 * e1_s;
    let s1 = c12 * e0 + c22 * e1_s;
    let s2 = c66 * e2_s;

    var w = vec2<f32>(-(dm.x + dm.z), -(dm.y + dm.w));
    if (corner == 1u) { w = vec2<f32>(dm.x, dm.y); }
    else if (corner == 2u) { w = vec2<f32>(dm.z, dm.w); }

    let g0 = w.x * f0;
    let g1 = w.y * f1;
    let g2 = w.x * f1 + w.y * f0;
    let area = t.params.x;
    var g = area * (s0 * g0 + s1 * g1 + s2 * g2);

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

    let press = t.press_ramp.x;
    if (press != 0.0) {
        let rf = phys_ramp(pcfg.time_s, t.press_ramp.y, t.press_ramp.z);
        if (rf > 0.0) {
            g = g - (press * rf * (1.0 / 6.0)) * cross(e1, e2);
        }
    }
    return g;
}

fn psi_unilateral(xi: f32) -> vec2<f32> {
    let eps = 2.5e-4;
    if (xi <= 0.0) { return vec2<f32>(0.0, 0.0); }
    // First and second derivatives of the C2 unilateral spring energy.
    // The linear branch must meet the smoothed force at 2 eps / 3.
    if (xi < eps) {
        let t = xi / eps;
        return vec2<f32>(xi * t * (1.0 - t / 3.0), t * (2.0 - t));
    }
    return vec2<f32>(xi - eps / 3.0, 1.0);
}

fn layer_of_vert(v: u32) -> i32 {
    if (hlay.off_vert_layers == 0xffffffffu) { return 0; }
    return bitcast<i32>(topo[hlay.off_vert_layers + v]);
}

fn layer_diff_offset(la: i32, lb: i32) -> f32 {
    let d = abs(la - lb);
    if (d <= 0) { return 0.0; }
    return f32(min(d, 16)) * ccfg.layer_clearance;
}

fn hinge_grad(hg: HingeData, slot: u32, h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>) -> vec3<f32> {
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
    if (slot == 1u) { di = -le * m2; }
    else if (slot == 2u) { di = -(dot(xo0 - xq, eh) * m1 + dot(xo1 - xq, eh) * m2); }
    else if (slot == 3u) { di = dot(xo0 - xp, eh) * m1 + dot(xo1 - xp, eh) * m2; }
    add_hess_rank1(h_diag, h_off, k_eff, di);
    return coeff * di;
}

fn normal_law(d: f32, r: f32, k: f32) -> vec2<f32> {
    if (r <= 0.0) {
        if (d >= r) { return vec2<f32>(0.0); }
        return vec2<f32>(k * (r - d), k);
    }
    if (d >= r) { return vec2<f32>(0.0); }
    let tau = 0.5 * r;
    if (d >= tau) { return vec2<f32>(k * (r - d), k); }
    let dmin = min(1.0e-5, 0.5 * tau);
    let kt2 = k * tau * tau;
    if (d > dmin) { return vec2<f32>(kt2 / d, kt2 / (d * d)); }
    return vec2<f32>(-kt2 * (d - 2.0 * dmin) / (dmin * dmin), kt2 / (dmin * dmin));
}

struct ClosestTri {
    p: vec3<f32>,
    bary: vec3<f32>,
}

fn closest_on_tri(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> ClosestTri {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return ClosestTri(a, vec3<f32>(1.0, 0.0, 0.0)); }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return ClosestTri(b, vec3<f32>(0.0, 1.0, 0.0)); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return ClosestTri(a + v * ab, vec3<f32>(1.0 - v, v, 0.0));
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return ClosestTri(c, vec3<f32>(0.0, 0.0, 1.0)); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / (d2 - d6);
        return ClosestTri(a + w * ac, vec3<f32>(1.0 - w, 0.0, w));
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ClosestTri(b + w * (c - b), vec3<f32>(0.0, 1.0 - w, w));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    return ClosestTri(a * u + b * v + c * w, vec3<f32>(u, v, w));
}

struct ClosestSeg {
    s: f32,
    t: f32,
    c1: vec3<f32>,
    c2: vec3<f32>,
}

fn closest_seg_seg(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> ClosestSeg {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a <= 1.0e-12 && e <= 1.0e-12) { return ClosestSeg(0.0, 0.0, p1, p2); }
    if (a <= 1.0e-12) { t = clamp(f / e, 0.0, 1.0); }
    else {
        let c = dot(d1, r);
        if (e <= 1.0e-12) { s = clamp(-c / a, 0.0, 1.0); }
        else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1.0e-12) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    return ClosestSeg(s, t, p1 + d1 * s, p2 + d2 * t);
}

fn hash_col_cell(cx: i32, cy: i32, cz: i32) -> u32 {
    let hx = bitcast<u32>(cx) * 73856093u;
    let hy = bitcast<u32>(cy) * 19349663u;
    let hz = bitcast<u32>(cz) * 83492791u;
    return (hx ^ hy ^ hz) & hlay.col_hash_mask;
}

struct ColSlot {
    cid: u32,
    hit: u32,
    best_d2: f32,
    best_dv: vec3<f32>,
    best_face_sum: vec3<f32>,
    best_p: vec3<f32>,
    best_pt: vec3<f32>,
}

fn empty_col_slot() -> ColSlot {
    return ColSlot(0xffffffffu, 0u, 1.0e30, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
}

fn update_col_slot(slot: ColSlot, cid: u32, d2: f32, dv: vec3<f32>, face: vec3<f32>, p: vec3<f32>, pt: vec3<f32>) -> ColSlot {
    var out = slot;
    let eps2 = max(out.best_d2 * 1.0e-5, 1.0e-9);
    if (out.hit == 0u || d2 < out.best_d2 - eps2) {
        out.cid = cid;
        out.hit = 1u;
        out.best_d2 = d2;
        out.best_dv = dv;
        out.best_face_sum = face;
        out.best_p = p;
        out.best_pt = pt;
    } else if (d2 <= out.best_d2 + eps2) {
        out.best_face_sum = out.best_face_sum + face;
        if (d2 < out.best_d2) {
            out.best_d2 = d2;
            out.best_dv = dv;
            out.best_p = p;
            out.best_pt = pt;
        }
    }
    return out;
}

fn accum_constraints(i: u32, grad: ptr<function, vec3<f32>>, h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>) {
    let c0 = topo[hlay.off_vc_off + i];
    let c1 = topo[hlay.off_vc_off + i + 1u];
    if (c0 == c1) { return; }

    for (var k = c0; k < c1; k++) {
        let item = topo[hlay.off_vc_items + k];
        let kind = item >> 29u;
        let slot = (item >> 26u) & 7u;
        let idx = item & 0x03ffffffu;

        if (kind == 0u) {
            let base = idx * 2u;
            let s0 = cons_buf[base];
            let s1 = cons_buf[base + 1u];
            let ia = bitcast<u32>(s0.x);
            let ib = bitcast<u32>(s0.y);
            let rest_len = s0.z;
            let rf = ramp_factor(ccfg.time_s, s1.z, s1.w);
            let stiff = s0.w * rf;
            let damp = s1.x * rf;
            if (stiff <= 0.0 && damp <= 0.0) { continue; }
            let resp = bitcast<u32>(s1.y);
            let pa = pos[ia].xyz;
            let pb = pos[ib].xyz;
            let d = pa - pb;
            var g_a = vec3<f32>(0.0);
            if (rest_len <= 1.0e-9 && resp == 0u) {
                let k_tot = stiff + damp * ccfg.inv_h;
                let vrel = ((pa - state_buf[ia].xyz) - (pb - state_buf[ib].xyz)) * ccfg.inv_h;
                g_a = stiff * d + damp * vrel;
                *h_diag = *h_diag + vec3<f32>(k_tot);
            } else {
                let len = max(length(d), 1.0e-8);
                let dir = d / len;
                let lt = max(length(state_buf[ia].xyz - state_buf[ib].xyz), 1.0e-8);
                let xi = len - rest_len;
                if (resp == 0u) {
                    let k_tot = stiff + damp * ccfg.inv_h;
                    g_a = (stiff * xi + damp * (len - lt) * ccfg.inv_h) * dir;
                    let k_trans = stiff * max(1.0 - rest_len / len, 0.0);
                    let k_ax = k_tot - k_trans;
                    *h_diag = *h_diag + vec3<f32>(k_trans) + k_ax * (dir * dir);
                    *h_off = *h_off + k_ax * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else if (resp == 1u) {
                    let psi = psi_unilateral(xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi > 0.0);
                    g_a = (stiff * psi.x + d_act * damp * max(len - lt, 0.0) * ccfg.inv_h) * dir;
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    let k_trans = stiff * psi.x / len;
                    *h_diag = *h_diag + k_trans * (vec3<f32>(1.0) - dir * dir) + k_ax * (dir * dir);
                    *h_off = *h_off + (k_ax - k_trans) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else {
                    let psi = psi_unilateral(-xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi < 0.0);
                    g_a = (-stiff * psi.x + d_act * damp * min(len - lt, 0.0) * ccfg.inv_h) * dir;
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    *h_diag = *h_diag + k_ax * (dir * dir);
                    *h_off = *h_off + k_ax * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                }
            }
            *grad = *grad + select(-g_a, g_a, slot == 0u);
        } else if (kind == 1u) {
            let base = hlay.off_seams + idx * 5u;
            let s0 = cons_buf[base];
            let s1 = cons_buf[base + 1u];
            let s2 = cons_buf[base + 2u];
            let s3 = cons_buf[base + 3u];
            let s4 = cons_buf[base + 4u];
            let rf = ramp_factor(ccfg.time_s, s3.w, s4.x);
            let stiff = s1.w * rf;
            let damp = s2.w * rf;
            if (stiff <= 0.0 && damp <= 0.0) { continue; }

            let a0 = bitcast<u32>(s0.x);
            let a1 = bitcast<u32>(s0.y);
            let a2 = bitcast<u32>(s0.z);
            let b0 = bitcast<u32>(s0.w);
            let b1 = bitcast<u32>(s1.x);
            let b2 = bitcast<u32>(s1.y);
            let wa = s2.xyz;
            let wb = s3.xyz;
            var w = wa.x;
            if (slot == 1u) { w = wa.y; }
            else if (slot == 2u) { w = wa.z; }
            else if (slot == 3u) { w = -wb.x; }
            else if (slot == 4u) { w = -wb.y; }
            else if (slot == 5u) { w = -wb.z; }
            if (abs(w) <= 1.0e-7) { continue; }

            let pa = wa.x * pos[a0].xyz + wa.y * pos[a1].xyz + wa.z * pos[a2].xyz;
            let pb = wb.x * pos[b0].xyz + wb.y * pos[b1].xyz + wb.z * pos[b2].xyz;
            let pta = wa.x * state_buf[a0].xyz + wa.y * state_buf[a1].xyz + wa.z * state_buf[a2].xyz;
            let ptb = wb.x * state_buf[b0].xyz + wb.y * state_buf[b1].xyz + wb.z * state_buf[b2].xyz;
            let norm_off = s4.y;
            let resp = bitcast<u32>(s4.z);
            let al_on = bitcast<u32>(s4.w) != 0u;
            var n_lag = vec3<f32>(0.0);
            var lam_al = vec3<f32>(0.0);
            if (norm_off != 0.0 || al_on) {
                let al_base = hlay.off_al_seams + idx * 8u;
                lam_al = vec3<f32>(
                    bitcast<f32>(hash_buf[al_base]),
                    bitcast<f32>(hash_buf[al_base + 1u]),
                    bitcast<f32>(hash_buf[al_base + 2u]),
                );
                n_lag = vec3<f32>(
                    bitcast<f32>(hash_buf[al_base + 4u]),
                    bitcast<f32>(hash_buf[al_base + 5u]),
                    bitcast<f32>(hash_buf[al_base + 6u]),
                );
            }
            let d = pa - (pb + norm_off * n_lag);
            let dt_prev = pta - (ptb + norm_off * n_lag);
            let rest_len = s1.z;
            let ww = w * w;
            var g_pa = vec3<f32>(0.0);
            if (rest_len <= 1.0e-9 && resp == 0u) {
                let k_tot = stiff + damp * ccfg.inv_h;
                let vrel = (d - dt_prev) * ccfg.inv_h;
                g_pa = stiff * d + damp * vrel + select(vec3<f32>(0.0), lam_al, al_on && rf >= 1.0 - 1.0e-6);
                *h_diag = *h_diag + vec3<f32>(ww * k_tot);
            } else {
                let len = max(length(d), 1.0e-8);
                let dir = d / len;
                let lt = max(length(dt_prev), 1.0e-8);
                let xi = len - rest_len;
                if (resp == 0u) {
                    let k_tot = stiff + damp * ccfg.inv_h;
                    g_pa = (stiff * xi + damp * (len - lt) * ccfg.inv_h) * dir;
                    if (al_on && rf >= 1.0 - 1.0e-6) {
                        let ld = dot(lam_al, dir);
                        g_pa = g_pa + ld * dir + (xi / len) * (lam_al - ld * dir);
                    }
                    let k_trans = stiff * max(1.0 - rest_len / len, 0.0);
                    let k_ax = k_tot - k_trans;
                    *h_diag = *h_diag + ww * (vec3<f32>(k_trans) + k_ax * (dir * dir));
                    *h_off = *h_off + (ww * k_ax) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else if (resp == 1u) {
                    let psi = psi_unilateral(xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi > 0.0);
                    g_pa = (stiff * psi.x + d_act * damp * max(len - lt, 0.0) * ccfg.inv_h) * dir;
                    if (al_on && rf >= 1.0 - 1.0e-6) {
                        g_pa = g_pa + max(dot(lam_al, dir), 0.0) * psi.y * dir;
                    }
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    let k_trans = stiff * psi.x / len;
                    *h_diag = *h_diag + ww * (k_trans * (vec3<f32>(1.0) - dir * dir) + k_ax * (dir * dir));
                    *h_off = *h_off + (ww * (k_ax - k_trans)) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else {
                    let psi = psi_unilateral(-xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi < 0.0);
                    g_pa = (-stiff * psi.x + d_act * damp * min(len - lt, 0.0) * ccfg.inv_h) * dir;
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    *h_diag = *h_diag + (ww * k_ax) * (dir * dir);
                    *h_off = *h_off + (ww * k_ax) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                }
            }
            *grad = *grad + w * g_pa;
        } else if (kind == 2u) {
            let base = hlay.off_attach + idx * 2u;
            let a0 = cons_buf[base];
            let a1 = cons_buf[base + 1u];
            if (a1.w >= 0.0 && ccfg.time_s >= a1.w) { continue; }
            let rf = ramp_factor(ccfg.time_s, a1.y, a1.z);
            let stiff = a1.x * rf;
            if (stiff > 0.0) {
                *grad = *grad + stiff * (pos[i].xyz - a0.xyz);
                *h_diag = *h_diag + vec3<f32>(stiff);
            }
        } else if (kind == 3u) {
            let sbase = hlay.off_cord_segs + idx * 4u;
            let s0 = cons_buf[sbase];
            let s1 = cons_buf[sbase + 1u];
            let s2 = cons_buf[sbase + 2u];
            let s3 = cons_buf[sbase + 3u];
            let a0 = bitcast<u32>(s0.x);
            let a1 = bitcast<u32>(s0.y);
            let a2 = bitcast<u32>(s0.z);
            let b0 = bitcast<u32>(s0.w);
            let b1 = bitcast<u32>(s1.x);
            let b2 = bitcast<u32>(s1.y);
            let cord_idx = bitcast<u32>(s1.z);
            let wa = s2.xyz;
            let wb = s3.xyz;
            var w = -wa.x;
            if (slot == 1u) { w = -wa.y; }
            else if (slot == 2u) { w = -wa.z; }
            else if (slot == 3u) { w = wb.x; }
            else if (slot == 4u) { w = wb.y; }
            else if (slot == 5u) { w = wb.z; }
            if (abs(w) <= 1.0e-7) { continue; }

            let cbase = hlay.off_cords + cord_idx * 2u;
            let cm0 = cons_buf[cbase];
            let cm1 = cons_buf[cbase + 1u];
            let init_len = cm0.z;
            let rest_len = cm0.w;
            let k_cord = cm1.x;
            let max_seg_len = cm1.y;
            let rf = ramp_factor(ccfg.time_s, cm1.z, cm1.w);
            let l_bar = mix(init_len, rest_len, rf);
            let total_len = bitcast<f32>(hash_buf[hlay.off_cord_lens + cord_idx]);
            let psi = psi_unilateral(total_len - l_bar);

            let pa = wa.x * pos[a0].xyz + wa.y * pos[a1].xyz + wa.z * pos[a2].xyz;
            let pb = wb.x * pos[b0].xyz + wb.y * pos[b1].xyz + wb.z * pos[b2].xyz;
            let dv = pb - pa;
            let len = max(length(dv), 1.0e-8);
            let dir = dv / len;

            var tension = k_cord * psi.x;
            var k_ax = k_cord * psi.y;
            var k_trans = tension / len;
            if (max_seg_len > 0.0 && len > max_seg_len) {
                let k_guard = k_cord * (max(rest_len, 1.0e-3) / max(max_seg_len, 1.0e-3));
                let psig = psi_unilateral(len - max_seg_len);
                tension = tension + k_guard * psig.x;
                k_ax = k_ax + k_guard * psig.y;
                k_trans = k_trans + k_guard * psig.x / len;
            }
            if (tension <= 0.0 && k_ax <= 0.0) { continue; }
            let ww = w * w;
            *grad = *grad + (w * tension) * dir;
            *h_diag = *h_diag + ww * (k_trans * (vec3<f32>(1.0) - dir * dir) + k_ax * (dir * dir));
            *h_off = *h_off + (ww * (k_ax - k_trans)) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
        } else if (kind == 4u) {
            let rbase = hlay.off_rods + idx * 2u;
            let r0 = cons_buf[rbase];
            let r1 = cons_buf[rbase + 1u];
            let rf = ramp_factor(ccfg.time_s, r1.z, r1.w);
            let w_rod = (r1.x / max(r0.w, 1.0e-6)) * rf;
            if (w_rod <= 0.0) { continue; }

            let v0 = bitcast<u32>(r0.x);
            let v1 = bitcast<u32>(r0.y);
            let v2 = bitcast<u32>(r0.z);
            let a = pos[v1].xyz - pos[v0].xyz;
            let b = pos[v2].xyz - pos[v1].xyz;
            let la = length(a);
            let lb = length(b);
            if (la < 1.0e-6 || lb < 1.0e-6) { continue; }
            let a_hat = a / la;
            let b_hat = b / lb;
            let chi = max(la * lb + dot(a, b), 1.0e-4 * la * lb);
            let kb_vec = (2.0 / chi) * cross(a, b);
            var res = kb_vec;
            if (abs(r1.y) > 1.0e-6) {
                let klen = length(kb_vec);
                if (klen > 1.0e-6) {
                    let kb_target = 2.0 * tan(0.5 * clamp(r1.y, -2.5, 2.5));
                    res = kb_vec - kb_target * (kb_vec / klen);
                }
            }

            let ua = lb * a_hat + b;
            let ub = la * b_hat + a;
            let ma0 = (-2.0 * cross(b, vec3<f32>(1.0, 0.0, 0.0)) - kb_vec * ua.x) / chi;
            let ma1 = (-2.0 * cross(b, vec3<f32>(0.0, 1.0, 0.0)) - kb_vec * ua.y) / chi;
            let ma2 = (-2.0 * cross(b, vec3<f32>(0.0, 0.0, 1.0)) - kb_vec * ua.z) / chi;
            let mb0 = (2.0 * cross(a, vec3<f32>(1.0, 0.0, 0.0)) - kb_vec * ub.x) / chi;
            let mb1 = (2.0 * cross(a, vec3<f32>(0.0, 1.0, 0.0)) - kb_vec * ub.y) / chi;
            let mb2 = (2.0 * cross(a, vec3<f32>(0.0, 0.0, 1.0)) - kb_vec * ub.z) / chi;
            var c0 = -ma0;
            var c1_j = -ma1;
            var c2 = -ma2;
            if (slot == 1u) {
                c0 = ma0 - mb0;
                c1_j = ma1 - mb1;
                c2 = ma2 - mb2;
            } else if (slot == 2u) {
                c0 = mb0;
                c1_j = mb1;
                c2 = mb2;
            }
            *grad = *grad + w_rod * vec3<f32>(dot(c0, res), dot(c1_j, res), dot(c2, res));
            *h_diag = *h_diag + w_rod * vec3<f32>(dot(c0, c0), dot(c1_j, c1_j), dot(c2, c2));
            *h_off = *h_off + w_rod * vec3<f32>(dot(c0, c1_j), dot(c0, c2), dot(c1_j, c2));
        }
    }
}

fn accum_body_contact(i: u32, x: vec3<f32>, xt: vec3<f32>, grad: ptr<function, vec3<f32>>, h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>) {
    let search_r = ccfg.body_radius + 0.008;
    let search_r2 = search_r * search_r;
    var slots = array<ColSlot, 3>(empty_col_slot(), empty_col_slot(), empty_col_slot());
    let use_cands = ccfg.off_col_cands != 0u;
    let cand_base = ccfg.off_col_cands + i * 13u;
    let use_hash = !use_cands && hlay.col_hash_mask != 0u;
    var count = ccfg.n_col_tris;
    var bucket_base = 0u;
    if (use_cands) {
        count = min(hash_buf[cand_base], 12u);
        if (count == 0u) { return; }
        bucket_base = cand_base + 1u;
    } else if (use_hash) {
        let inv_c = bitcast<f32>(hlay.col_inv_cell_bits);
        let cell = vec3<i32>(floor(x * inv_c));
        let h = hash_col_cell(cell.x, cell.y, cell.z);
        let start = hash_buf[hlay.off_col_hash + h];
        let end = hash_buf[hlay.off_col_hash + h + 1u];
        count = end - start;
        bucket_base = hlay.off_col_buckets + start;
    }

    for (var s = 0u; s < count; s++) {
        let ti = select(s, hash_buf[bucket_base + s], use_cands || use_hash);
        let tri = col_data[hlay.off_col_tris + ti];
        let ia = bitcast<u32>(tri.x);
        let ib = bitcast<u32>(tri.y);
        let ic = bitcast<u32>(tri.z);
        let cid = bitcast<u32>(tri.w);
        let a = col_data[ia].xyz;
        let b = col_data[ib].xyz;
        let c = col_data[ic].xyz;
        let lo = min(a, min(b, c)) - vec3<f32>(search_r);
        let hi = max(a, max(b, c)) + vec3<f32>(search_r);
        if (any(x < lo) || any(x > hi)) { continue; }
        let ct = closest_on_tri(x, a, b, c);
        let dv = x - ct.p;
        let d2 = dot(dv, dv);
        if (d2 >= search_r2) { continue; }
        let face_raw = cross(b - a, c - a);
        let flen = length(face_raw);
        if (flen <= 1.0e-12) { continue; }
        let face = face_raw / flen;
        let pa = col_data[hlay.off_col_prev + ia].xyz;
        let pb = col_data[hlay.off_col_prev + ib].xyz;
        let pc = col_data[hlay.off_col_prev + ic].xyz;
        let pt = pa * ct.bary.x + pb * ct.bary.y + pc * ct.bary.z;

        if (slots[0].hit == 0u || slots[0].cid == cid) {
            slots[0] = update_col_slot(slots[0], cid, d2, dv, face, ct.p, pt);
        } else if (slots[1].hit == 0u || slots[1].cid == cid) {
            slots[1] = update_col_slot(slots[1], cid, d2, dv, face, ct.p, pt);
        } else if (slots[2].hit == 0u || slots[2].cid == cid) {
            slots[2] = update_col_slot(slots[2], cid, d2, dv, face, ct.p, pt);
        } else {
            var far_k = 0u;
            if (slots[1].best_d2 > slots[far_k].best_d2) { far_k = 1u; }
            if (slots[2].best_d2 > slots[far_k].best_d2) { far_k = 2u; }
            if (d2 < slots[far_k].best_d2) {
                slots[far_k] = update_col_slot(empty_col_slot(), cid, d2, dv, face, ct.p, pt);
            }
        }
    }

    var best_pen_score = 1.0e30;
    var best_sd = 1.0e30;
    var best_cid = 0u;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_p = vec3<f32>(0.0);
    var best_pt = vec3<f32>(0.0);
    var any_hit = false;

    for (var k = 0u; k < 3u; k++) {
        let sl = slots[k];
        if (sl.hit == 0u) { continue; }
        let prm = col_data[hlay.off_col_params + sl.cid];
        let r_c = prm.x;
        let d = sqrt(sl.best_d2);
        let plen = length(sl.best_face_sum);
        let pseudo_n = select(vec3<f32>(0.0, 1.0, 0.0), sl.best_face_sum / plen, plen > 1.0e-12);
        let inside = dot(sl.best_dv, pseudo_n) < 0.0;
        if (!inside && d >= r_c) { continue; }
        let sd = select(d, -d, inside);
        let score = sd - r_c;
        if (!any_hit || score < best_pen_score) {
            best_pen_score = score;
            best_sd = sd;
            best_cid = sl.cid;
            best_n = select(pseudo_n, select(sl.best_dv / d, -sl.best_dv / d, inside), d > 1.0e-7);
            best_p = sl.best_p;
            best_pt = sl.best_pt;
            any_hit = true;
        }
    }

    if (!any_hit) { return; }
    let prm = col_data[hlay.off_col_params + best_cid];
    let r_c = prm.x;
    let k_c = prm.y;
    let mu_c = prm.z;
    let k_d = prm.w;
    if (best_sd >= r_c || k_c <= 0.0) { return; }
    let pen = min(r_c - best_sd, 0.05);
    if (pen > 0.0) {
        let lam = k_c * pen;
        let rel_disp = (x - xt) - (best_p - best_pt);
        let dn = dot(best_n, rel_disp);
        var g = -lam * best_n;
        var h_n = k_c;
        if (dn < 0.0 && k_d > 0.0) {
            let kh = k_d * ccfg.inv_h;
            g = g + (kh * dn) * best_n;
            h_n = h_n + kh;
        }
        *h_diag = *h_diag + h_n * (best_n * best_n);
        *h_off = *h_off + h_n * vec3<f32>(best_n.x * best_n.y, best_n.x * best_n.z, best_n.y * best_n.z);
        if (mu_c > 0.0 && lam > 0.0) {
            let ut = rel_disp - dn * best_n;
            let un = length(ut);
            if (un > 1.0e-12) {
                let eps_h = max(ccfg.friction_eps_h, 1.0e-9);
                let phi = select((2.0 - un / eps_h) / eps_h, 1.0 / un, un > eps_h);
                let s = mu_c * lam * phi;
                g = g + s * ut;
                *h_diag = *h_diag + s * (vec3<f32>(1.0) - best_n * best_n);
                *h_off = *h_off - s * vec3<f32>(best_n.x * best_n.y, best_n.x * best_n.z, best_n.y * best_n.z);
            }
        }
        *grad = *grad + g;
    }
}

fn accum_self_contact(i: u32, grad: ptr<function, vec3<f32>>, h_diag: ptr<function, vec3<f32>>, h_off: ptr<function, vec3<f32>>) {
    let n = ccfg.n_verts;
    let r = 2.0 * ccfg.cloth_radius;
    if (ccfg.off_vert_vt != 0u) {
        let cnt = min(hash_buf[ccfg.off_vert_vt + i], MAX_VERT_VT);
        let base_items = ccfg.off_vert_vt + n + i * MAX_VERT_VT * 2u;
        for (var s = 0u; s < cnt; s++) {
            let v = hash_buf[base_items + s * 2u];
            let packed = hash_buf[base_items + s * 2u + 1u];
            let ti = packed >> 2u;
            let role = packed & 3u;
            let tri = tris[ti].idx;
            let xv = pos[v].xyz;
            let xa = pos[tri.x].xyz;
            let xb = pos[tri.y].xyz;
            let xc = pos[tri.z].xyz;
            let ct = closest_on_tri(xv, xa, xb, xc);
            let dv = xv - ct.p;
            let d = length(dv);
            let lv = layer_of_vert(v);
            let l_tri = (layer_of_vert(tri.x) + layer_of_vert(tri.y) + layer_of_vert(tri.z)) / 3;
            let r_eff = r + layer_diff_offset(lv, l_tri);
            var w = 1.0;
            if (role == 1u) { w = -ct.bary.x; }
            else if (role == 2u) { w = -ct.bary.y; }
            else if (role == 3u) { w = -ct.bary.z; }
            if (abs(w) <= 1.0e-7) { continue; }

            var pol_handled = false;
            if (ccfg.polarity_k > 0.0 && lv != l_tri) {
                let f_raw = cross(xb - xa, xc - xa);
                let fl = length(f_raw);
                if (fl > 1.0e-12) {
                    let tri_n = f_raw / fl;
                    if (lv > l_tri) {
                        let s_pq = dot(xv - ct.p, tri_n);
                        if (s_pq >= -3.0 * r_eff && s_pq < r_eff) {
                            let pen_pol = r_eff - s_pq;
                            let gv_pol = -ccfg.polarity_k * pen_pol * tri_n;
                            let ww = w * w;
                            *grad = *grad + w * gv_pol;
                            *h_diag = *h_diag + (ww * ccfg.polarity_k) * (tri_n * tri_n);
                            *h_off = *h_off + (ww * ccfg.polarity_k) * vec3<f32>(tri_n.x * tri_n.y, tri_n.x * tri_n.z, tri_n.y * tri_n.z);
                            if (s_pq < 0.0) { pol_handled = true; }
                        }
                    } else {
                        let s_qp = dot(ct.p - xv, tri_n);
                        if (s_qp >= -3.0 * r_eff && s_qp < r_eff) {
                            let pen_pol = r_eff - s_qp;
                            let gv_pol = ccfg.polarity_k * pen_pol * tri_n;
                            let ww = w * w;
                            *grad = *grad + w * gv_pol;
                            *h_diag = *h_diag + (ww * ccfg.polarity_k) * (tri_n * tri_n);
                            *h_off = *h_off + (ww * ccfg.polarity_k) * vec3<f32>(tri_n.x * tri_n.y, tri_n.x * tri_n.z, tri_n.y * tri_n.z);
                            if (s_qp < 0.0) { pol_handled = true; }
                        }
                    }
                }
            }
            if (pol_handled || d >= r_eff) { continue; }

            var nrm = vec3<f32>(0.0, 1.0, 0.0);
            if (d > 1.0e-7) {
                nrm = dv / d;
            } else {
                let f = cross(xb - xa, xc - xa);
                let fl = length(f);
                if (fl > 1.0e-12) { nrm = f / fl; }
            }
            let law = normal_law(d, r_eff, ccfg.cloth_k);
            let lam = law.x;
            let d2e = law.y;
            let p_prev = ct.bary.x * state_buf[tri.x].xyz
                + ct.bary.y * state_buf[tri.y].xyz
                + ct.bary.z * state_buf[tri.z].xyz;
            let rel_disp = (xv - state_buf[v].xyz) - (ct.p - p_prev);
            let dn = dot(nrm, rel_disp);
            var gv = -lam * nrm;
            var h_n = d2e;
            if (dn < 0.0 && ccfg.cloth_damping > 0.0) {
                let kh = ccfg.cloth_damping * ccfg.inv_h;
                gv = gv + (kh * dn) * nrm;
                h_n = h_n + kh;
            }
            var hd = h_n * (nrm * nrm);
            var ho = h_n * vec3<f32>(nrm.x * nrm.y, nrm.x * nrm.z, nrm.y * nrm.z);
            if (ccfg.cloth_mu > 0.0 && lam > 0.0) {
                let ut = rel_disp - dn * nrm;
                let un = length(ut);
                if (un > 1.0e-12) {
                    let eps_h = max(ccfg.friction_eps_h, 1.0e-9);
                    let phi = select((2.0 - un / eps_h) / eps_h, 1.0 / un, un > eps_h);
                    let s_f = ccfg.cloth_mu * lam * phi;
                    gv = gv + s_f * ut;
                    hd = hd + s_f * (vec3<f32>(1.0) - nrm * nrm);
                    ho = ho - s_f * vec3<f32>(nrm.x * nrm.y, nrm.x * nrm.z, nrm.y * nrm.z);
                }
            }
            let ww = w * w;
            *grad = *grad + w * gv;
            *h_diag = *h_diag + ww * hd;
            *h_off = *h_off + ww * ho;
        }
    }

    if (ccfg.off_vert_ee != 0u) {
        let cnt = min(hash_buf[ccfg.off_vert_ee + i], MAX_VERT_EE);
        let base_items = ccfg.off_vert_ee + n + i * MAX_VERT_EE * 4u;
        for (var s = 0u; s < cnt; s++) {
            let ea0 = hash_buf[base_items + s * 4u];
            let ea1 = hash_buf[base_items + s * 4u + 1u];
            let eb0 = hash_buf[base_items + s * 4u + 2u];
            let packed = hash_buf[base_items + s * 4u + 3u];
            let eb1 = packed >> 2u;
            let role = packed & 3u;
            let cs = closest_seg_seg(pos[ea0].xyz, pos[ea1].xyz, pos[eb0].xyz, pos[eb1].xyz);
            let dv = cs.c1 - cs.c2;
            let d = length(dv);
            let la = (layer_of_vert(ea0) + layer_of_vert(ea1)) / 2;
            let lb = (layer_of_vert(eb0) + layer_of_vert(eb1)) / 2;
            let r_eff = r + layer_diff_offset(la, lb);
            if (d >= r_eff || d <= 1.0e-7) { continue; }
            var w = 1.0 - cs.s;
            if (role == 1u) { w = cs.s; }
            else if (role == 2u) { w = -(1.0 - cs.t); }
            else if (role == 3u) { w = -cs.t; }
            if (abs(w) <= 1.0e-7) { continue; }

            let nrm = dv / d;
            let law = normal_law(d, r_eff, ccfg.cloth_k);
            let lam = law.x;
            let d2e = law.y;
            let p0_prev = (1.0 - cs.s) * state_buf[ea0].xyz + cs.s * state_buf[ea1].xyz;
            let p1_prev = (1.0 - cs.t) * state_buf[eb0].xyz + cs.t * state_buf[eb1].xyz;
            let rel_disp = (cs.c1 - p0_prev) - (cs.c2 - p1_prev);
            let dn = dot(nrm, rel_disp);
            var gv = -lam * nrm;
            var h_n = d2e;
            if (dn < 0.0 && ccfg.cloth_damping > 0.0) {
                let kh = ccfg.cloth_damping * ccfg.inv_h;
                gv = gv + (kh * dn) * nrm;
                h_n = h_n + kh;
            }
            var hd = h_n * (nrm * nrm);
            var ho = h_n * vec3<f32>(nrm.x * nrm.y, nrm.x * nrm.z, nrm.y * nrm.z);
            if (ccfg.cloth_mu > 0.0 && lam > 0.0) {
                let ut = rel_disp - dn * nrm;
                let un = length(ut);
                if (un > 1.0e-12) {
                    let eps_h = max(ccfg.friction_eps_h, 1.0e-9);
                    let phi = select((2.0 - un / eps_h) / eps_h, 1.0 / un, un > eps_h);
                    let s_f = ccfg.cloth_mu * lam * phi;
                    gv = gv + s_f * ut;
                    hd = hd + s_f * (vec3<f32>(1.0) - nrm * nrm);
                    ho = ho - s_f * vec3<f32>(nrm.x * nrm.y, nrm.x * nrm.z, nrm.y * nrm.z);
                }
            }
            let ww = w * w;
            *grad = *grad + w * gv;
            *h_diag = *h_diag + ww * hd;
            *h_off = *h_off + ww * ho;
        }
    }
}

@compute @workgroup_size(64)
fn solve_color(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k = lin_id(gid, nwg);
    if (k >= color_slice.y) { return; }
    let i = topo[pcfg.off_color_verts + color_slice.x + k];
    let n = pcfg.n_verts;
    let xi = pos[i];
    let dx_k = state_buf[4u * n + i].xyz;
    state_buf[7u * n + i] = vec4<f32>(dx_k, 0.0);
    if (xi.w <= 0.0) { return; }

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

    let t0 = topo[pcfg.off_vt_off + i];
    let t1 = topo[pcfg.off_vt_off + i + 1u];
    for (var a = t0; a < t1; a++) {
        let item = topo[pcfg.off_vt_items + a];
        grad = grad + membrane_grad(tris[item >> 2u], item & 3u, &h_diag, &h_off);
    }

    let h0 = topo[pcfg.off_vh_off + i];
    let h1 = topo[pcfg.off_vh_off + i + 1u];
    for (var a = h0; a < h1; a++) {
        let item = topo[pcfg.off_vh_items + a];
        grad = grad + hinge_grad(hinges[item >> 2u], item & 3u, &h_diag, &h_off);
    }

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

    if (pcfg.n_springs > 0u || pcfg.n_seams > 0u || pcfg.n_attach > 0u || pcfg.n_cords > 0u || pcfg.n_rods > 0u) {
        accum_constraints(i, &grad, &h_diag, &h_off);
    }

    if (ccfg.n_col_tris > 0u) {
        accum_body_contact(i, xi.xyz, state_buf[i].xyz, &grad, &h_diag, &h_off);
    }

    if (ccfg.self_contact != 0u && ccfg.cloth_k > 0.0) {
        accum_self_contact(i, &grad, &h_diag, &h_off);
    }

    let g_len = length(grad);
    var delta = vec3<f32>(0.0);
    if (g_len > 1.0e-12) {
        let tr = max(h_diag.x + h_diag.y + h_diag.z, 1.0e-6);
        let reg = 1.0e-5 * tr;
        let h00 = max(h_diag.x, 1.0e-6) + reg;
        let h11 = max(h_diag.y, 1.0e-6) + reg;
        let h22 = max(h_diag.z, 1.0e-6) + reg;
        let h01 = h_off.x;
        let h02 = h_off.y;
        let h12 = h_off.z;
        let neg_g = -grad;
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
        let sl = length(g_newton);
        let cap = 0.05;
        delta = select(g_newton, g_newton * (cap / sl), sl > cap && sl > 1.0e-12);
    }
    let dx = dx_k + delta;
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    pos[i] = vec4<f32>(state_buf[n + i].xyz + dx, xi.w);
}
