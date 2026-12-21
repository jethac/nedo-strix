// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
// Standalone GPU constraints (springs, barycentric seams, compliant attachments)
// + GPU Spatial-Hash Self/Body Contact + Regularized Friction + Divide-and-Truncate (DAT).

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

// Binding layout (8 storage buffers <= WebGPU baseline):
//   0: ccfg (uniform)
//   1: hlay (uniform)
//   2: pos (rw, vec4: xyz, inv_mass)
//   3: state_buf (rw, 7*N: xt, xref, vel, y_pred, dx, H_diag, H_off)
//   4: vecs (rw, 6*N: [0*N]=grad_in += contact/constraint gradients)
//   5: cloth_tris (r, array<vec4<u32>>: i0, i1, i2, pad)
//   6: col_data (r, array<vec4<f32>>: collider verts + prev verts + packed tri indices)
//   7: hash_buf (rw, array<atomic<u32>>: counts + buckets + pair buffers + dat_t + vt_grad)
//   8: cons_buf (r, array<vec4<f32>>: springs, seams, attachments)
//   9: topo (r, array<u32>: per-vertex CSR tables including vert_cons)
//
// Partitioning hash_buf cleanly:
//   [0 .. H):                       hash bucket counts (H = hash_mask + 1)
//   [H .. H + H*B):                 hash bucket primitive IDs
//   [P_CNT]:                        atomic VT pair count (index = off_pairs)
//   [P_CNT + 1]:                    atomic body pair count
//   [P_CNT + 2 .. +2*max_vt]:       VT pairs (v, tri)
//   [DAT_OFF .. DAT_OFF + N]:       per-vertex atomicMin bitcast<u32>(t)
//   [VTG_OFF .. VTG_OFF + 3*N]:     fixed-point i32 VT contact gradient accumulator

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

const VT_GRAD_SCALE: f32 = 65536.0;
const VT_GRAD_INV_SCALE: f32 = 1.0 / 65536.0;
const VT_GRAD_CLAMP: f32 = 4096.0;
const MAX_VERT_VT: u32 = 56u;
const MAX_VERT_EE: u32 = 16u;
const MAX_COL_CANDS: u32 = 12u;

@group(0) @binding(0) var<uniform> ccfg: ContactParams;
@group(0) @binding(1) var<uniform> hlay: HashLayout;
@group(0) @binding(2) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vecs: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> cloth_tris: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> col_data: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> hash_buf: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> cons_buf: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> topo: array<u32>;
@group(1) @binding(0) var<uniform> detect_slice: vec4<u32>; // (offset, count, 0, 0)

fn lin_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 64u;
}

fn hash_cell(cx: i32, cy: i32, cz: i32) -> u32 {
    let hx = bitcast<u32>(cx) * 73856093u;
    let hy = bitcast<u32>(cy) * 19349663u;
    let hz = bitcast<u32>(cz) * 83492791u;
    return (hx ^ hy ^ hz) & ccfg.hash_mask;
}

fn hash_col_cell(cx: i32, cy: i32, cz: i32) -> u32 {
    let hx = bitcast<u32>(cx) * 73856093u;
    let hy = bitcast<u32>(cy) * 19349663u;
    let hz = bitcast<u32>(cz) * 83492791u;
    return (hx ^ hy ^ hz) & hlay.col_hash_mask;
}

fn is_excluded(u: u32, v: u32) -> bool {
    var lo = topo[hlay.off_se_off + u];
    var hi = topo[hlay.off_se_off + u + 1u];
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let val = topo[hlay.off_se_items + mid];
        if (val == v) { return true; }
        if (val < v) { lo = mid + 1u; } else { hi = mid; }
    }
    return false;
}

struct ClosestTri {
    p: vec3<f32>,
    bary: vec3<f32>,
}

// Ericson closest point on triangle (a, b, c) to query p.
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

// Ericson 5.1.9 closest points between line segments (p1, q1) and (p2, q2).
fn closest_seg_seg(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> ClosestSeg {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a <= 1.0e-12 && e <= 1.0e-12) {
        return ClosestSeg(0.0, 0.0, p1, p2);
    }
    if (a <= 1.0e-12) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if (e <= 1.0e-12) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1.0e-12) {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return ClosestSeg(s, t, p1 + d1 * s, p2 + d2 * t);
}

fn c_friction_grad(slip: vec3<f32>, normal: vec3<f32>, load: f32, eps: f32) -> vec3<f32> {
    let tang = slip - dot(slip, normal) * normal;
    let dist = length(tang);
    if (dist <= 1.0e-12 || load <= 0.0) { return vec3<f32>(0.0); }
    let ratio = min(dist / max(eps, 1.0e-9), 1.0);
    let deriv = select(load, load * ratio * (2.0 - ratio), dist < eps);
    let g = deriv * (tang / dist);
    return g - dot(g, normal) * normal;
}

// ---------- Constraints (lock-free per-vertex CSR: springs, barycentric seams, compliant attachments) ----------

fn ramp_factor(time_s: f32, start: f32, dur: f32) -> f32 {
    if (dur > 0.0) {
        return clamp((time_s - start) / dur, 0.0, 1.0);
    }
    return select(1.0, 0.0, time_s < start);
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

@compute @workgroup_size(64)
fn prep_al_normals(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let si = lin_id(gid, nwg);
    if (si >= ccfg.n_seams) { return; }
    let base = hlay.off_seams + si * 5u;
    let s0 = cons_buf[base];
    let s1 = cons_buf[base + 1u];
    let s4 = cons_buf[base + 4u];
    if (s4.y == 0.0 && bitcast<u32>(s4.w) == 0u) { return; }
    let b0 = bitcast<u32>(s0.w);
    let b1 = bitcast<u32>(s1.x);
    let b2 = bitcast<u32>(s1.y);
    let x0 = pos[b0].xyz;
    let x1 = pos[b1].xyz;
    let x2 = pos[b2].xyz;
    let f = cross(x1 - x0, x2 - x0);
    let fl = length(f);
    let nrm = select(vec3<f32>(0.0, 1.0, 0.0), f / fl, fl > 1.0e-12);
    let al_base = hlay.off_al_seams + si * 8u;
    atomicStore(&hash_buf[al_base + 4u], bitcast<u32>(nrm.x));
    atomicStore(&hash_buf[al_base + 5u], bitcast<u32>(nrm.y));
    atomicStore(&hash_buf[al_base + 6u], bitcast<u32>(nrm.z));
}

@compute @workgroup_size(64)
fn update_al_seams(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let si = lin_id(gid, nwg);
    if (si >= ccfg.n_seams) { return; }
    let base = hlay.off_seams + si * 5u;
    let s0 = cons_buf[base];
    let s1 = cons_buf[base + 1u];
    let s2 = cons_buf[base + 2u];
    let s3 = cons_buf[base + 3u];
    let s4 = cons_buf[base + 4u];
    if (bitcast<u32>(s4.w) == 0u) { return; }
    let rf = ramp_factor(ccfg.time_s, s3.w, s4.x);
    if (rf < 1.0 - 1.0e-6 || s1.w <= 0.0) { return; }

    let a0 = bitcast<u32>(s0.x);
    let a1 = bitcast<u32>(s0.y);
    let a2 = bitcast<u32>(s0.z);
    let b0 = bitcast<u32>(s0.w);
    let b1 = bitcast<u32>(s1.x);
    let b2 = bitcast<u32>(s1.y);
    let wa = s2.xyz;
    let wb = s3.xyz;
    let pa = wa.x * pos[a0].xyz + wa.y * pos[a1].xyz + wa.z * pos[a2].xyz;
    let pb = wb.x * pos[b0].xyz + wb.y * pos[b1].xyz + wb.z * pos[b2].xyz;
    let al_base = hlay.off_al_seams + si * 8u;
    let n_lag = vec3<f32>(
        bitcast<f32>(atomicLoad(&hash_buf[al_base + 4u])),
        bitcast<f32>(atomicLoad(&hash_buf[al_base + 5u])),
        bitcast<f32>(atomicLoad(&hash_buf[al_base + 6u])),
    );
    let r = pa - (pb + s4.y * n_lag);
    let rest_len = s1.z;
    let stiff = s1.w;
    let resp = bitcast<u32>(s4.z);
    var lam = vec3<f32>(
        bitcast<f32>(atomicLoad(&hash_buf[al_base])),
        bitcast<f32>(atomicLoad(&hash_buf[al_base + 1u])),
        bitcast<f32>(atomicLoad(&hash_buf[al_base + 2u])),
    );
    if (rest_len <= 1.0e-9 && resp == 0u) {
        lam = lam + (ccfg.al_gamma * stiff) * r;
    } else {
        let len = length(r);
        if (len > 1.0e-8) {
            let dir = r / len;
            let xi = len - rest_len;
            if (resp == 0u) {
                lam = lam + (ccfg.al_gamma * stiff * xi) * dir;
            } else if (resp == 1u) {
                if (xi > 0.0) {
                    let psi = psi_unilateral(xi);
                    let cand = lam + (ccfg.al_gamma * stiff * psi.x) * dir;
                    lam = max(dot(cand, dir), 0.0) * dir;
                } else {
                    lam = vec3<f32>(0.0);
                }
            } else {
                if (xi < 0.0) {
                    let psi = psi_unilateral(-xi);
                    let cand = lam - (ccfg.al_gamma * stiff * psi.x) * dir;
                    lam = min(dot(cand, dir), 0.0) * dir;
                } else {
                    lam = vec3<f32>(0.0);
                }
            }
        }
    }
    let ln = length(lam);
    if (ln > ccfg.al_fmax && ln > 1.0e-8) {
        lam = lam * (ccfg.al_fmax / ln);
    }
    atomicStore(&hash_buf[al_base], bitcast<u32>(lam.x));
    atomicStore(&hash_buf[al_base + 1u], bitcast<u32>(lam.y));
    atomicStore(&hash_buf[al_base + 2u], bitcast<u32>(lam.z));
}

var<workgroup> cord_sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn reduce_cord_lengths(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cord_idx = wgid.x;
    if (cord_idx >= hlay.n_cords) { return; }
    let cbase = hlay.off_cords + cord_idx * 2u;
    let cm0 = cons_buf[cbase];
    let seg_start = bitcast<u32>(cm0.x);
    let seg_count = bitcast<u32>(cm0.y);
    var sum = 0.0;
    for (var s = lid.x; s < seg_count; s = s + 64u) {
        let sbase = hlay.off_cord_segs + (seg_start + s) * 4u;
        let s0 = cons_buf[sbase];
        let s1 = cons_buf[sbase + 1u];
        let s2 = cons_buf[sbase + 2u];
        let s3 = cons_buf[sbase + 3u];
        let pa = s2.x * pos[bitcast<u32>(s0.x)].xyz
               + s2.y * pos[bitcast<u32>(s0.y)].xyz
               + s2.z * pos[bitcast<u32>(s0.z)].xyz;
        let pb = s3.x * pos[bitcast<u32>(s0.w)].xyz
               + s3.y * pos[bitcast<u32>(s1.x)].xyz
               + s3.z * pos[bitcast<u32>(s1.y)].xyz;
        sum = sum + length(pb - pa);
    }
    cord_sdata[lid.x] = sum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            cord_sdata[lid.x] = cord_sdata[lid.x] + cord_sdata[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        atomicStore(&hash_buf[hlay.off_cord_lens + cord_idx], bitcast<u32>(cord_sdata[0]));
    }
}

fn eval_vertex_constraints(i: u32) {
    let n = ccfg.n_verts;
    if (pos[i].w <= 0.0) { return; }

    let c0 = topo[hlay.off_vc_off + i];
    let c1 = topo[hlay.off_vc_off + i + 1u];
    if (c0 == c1) { return; }

    var g_acc = vec3<f32>(0.0);
    var h_diag = vec3<f32>(0.0);
    var h_off = vec3<f32>(0.0);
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
                h_diag = h_diag + vec3<f32>(k_tot);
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
                    h_diag = h_diag + vec3<f32>(k_trans) + k_ax * (dir * dir);
                    h_off = h_off + k_ax * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else if (resp == 1u) {
                    let psi = psi_unilateral(xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi > 0.0);
                    g_a = (stiff * psi.x + d_act * damp * max(len - lt, 0.0) * ccfg.inv_h) * dir;
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    let k_trans = stiff * psi.x / len;
                    h_diag = h_diag + k_trans * (vec3<f32>(1.0) - dir * dir) + k_ax * (dir * dir);
                    h_off = h_off + (k_ax - k_trans) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else {
                    let psi = psi_unilateral(-xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi < 0.0);
                    g_a = (-stiff * psi.x + d_act * damp * min(len - lt, 0.0) * ccfg.inv_h) * dir;
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    h_diag = h_diag + k_ax * (dir * dir);
                    h_off = h_off + k_ax * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                }
            }
            if (slot == 0u) {
                g_acc = g_acc + g_a;
            } else {
                g_acc = g_acc - g_a;
            }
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
            var w = 0.0;
            if (slot == 0u) { w = wa.x; }
            else if (slot == 1u) { w = wa.y; }
            else if (slot == 2u) { w = wa.z; }
            else if (slot == 3u) { w = -wb.x; }
            else if (slot == 4u) { w = -wb.y; }
            else { w = -wb.z; }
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
                    bitcast<f32>(atomicLoad(&hash_buf[al_base])),
                    bitcast<f32>(atomicLoad(&hash_buf[al_base + 1u])),
                    bitcast<f32>(atomicLoad(&hash_buf[al_base + 2u])),
                );
                n_lag = vec3<f32>(
                    bitcast<f32>(atomicLoad(&hash_buf[al_base + 4u])),
                    bitcast<f32>(atomicLoad(&hash_buf[al_base + 5u])),
                    bitcast<f32>(atomicLoad(&hash_buf[al_base + 6u])),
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
                h_diag = h_diag + vec3<f32>(ww * k_tot);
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
                    h_diag = h_diag + ww * (vec3<f32>(k_trans) + k_ax * (dir * dir));
                    h_off = h_off + (ww * k_ax) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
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
                    h_diag = h_diag + ww * (k_trans * (vec3<f32>(1.0) - dir * dir) + k_ax * (dir * dir));
                    h_off = h_off + (ww * (k_ax - k_trans)) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                } else {
                    let psi = psi_unilateral(-xi);
                    if (psi.x <= 0.0 && psi.y <= 0.0) { continue; }
                    let d_act = select(0.0, 1.0, xi < 0.0);
                    g_pa = (-stiff * psi.x + d_act * damp * min(len - lt, 0.0) * ccfg.inv_h) * dir;
                    let k_ax = stiff * psi.y + d_act * damp * ccfg.inv_h;
                    h_diag = h_diag + (ww * k_ax) * (dir * dir);
                    h_off = h_off + (ww * k_ax) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
                }
            }
            g_acc = g_acc + w * g_pa;
        } else if (kind == 2u) {
            let base = hlay.off_attach + idx * 2u;
            let a0 = cons_buf[base];
            let a1 = cons_buf[base + 1u];
            if (a1.w >= 0.0 && ccfg.time_s >= a1.w) { continue; }
            let rf = ramp_factor(ccfg.time_s, a1.y, a1.z);
            let stiff = a1.x * rf;
            if (stiff > 0.0) {
                g_acc = g_acc + stiff * (pos[i].xyz - a0.xyz);
                h_diag = h_diag + vec3<f32>(stiff);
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
            let total_len = bitcast<f32>(atomicLoad(&hash_buf[hlay.off_cord_lens + cord_idx]));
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
            g_acc = g_acc + (w * tension) * dir;
            h_diag = h_diag + ww * (k_trans * (vec3<f32>(1.0) - dir * dir) + k_ax * (dir * dir));
            h_off = h_off + (ww * (k_ax - k_trans)) * vec3<f32>(dir.x * dir.y, dir.x * dir.z, dir.y * dir.z);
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
            var rc0 = -ma0;
            var rc1 = -ma1;
            var rc2 = -ma2;
            if (slot == 1u) {
                rc0 = ma0 - mb0;
                rc1 = ma1 - mb1;
                rc2 = ma2 - mb2;
            } else if (slot == 2u) {
                rc0 = mb0;
                rc1 = mb1;
                rc2 = mb2;
            }
            g_acc = g_acc + w_rod * vec3<f32>(dot(rc0, res), dot(rc1, res), dot(rc2, res));
            h_diag = h_diag + w_rod * vec3<f32>(dot(rc0, rc0), dot(rc1, rc1), dot(rc2, rc2));
            h_off = h_off + w_rod * vec3<f32>(dot(rc0, rc1), dot(rc0, rc2), dot(rc1, rc2));
        }
    }

    vecs[i] = vec4<f32>(vecs[i].xyz + g_acc, vecs[i].w);
    let hd = state_buf[5u * n + i];
    let ho = state_buf[6u * n + i];
    state_buf[5u * n + i] = vec4<f32>(hd.xyz + h_diag, hd.w + h_off.x);
    state_buf[6u * n + i] = vec4<f32>(ho.x + h_off.y, ho.y + h_off.z, ho.z, ho.w);
}

@compute @workgroup_size(64)
fn eval_constraints_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i >= ccfg.n_verts) { return; }
    eval_vertex_constraints(i);
}

// ---------- Spatial-Hash Clear & Insert (cloth triangles for VT self-contact) ----------

@compute @workgroup_size(64)
fn hash_clear(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i <= ccfg.hash_mask) {
        atomicStore(&hash_buf[i], 0u);
    }
    if (i == 0u) {
        atomicStore(&hash_buf[hlay.off_pairs], 0u);
        atomicStore(&hash_buf[hlay.off_pairs + 1u], 0u);
        if (hlay.max_ee_pairs > 0u) {
            atomicStore(&hash_buf[hlay.off_ee_pairs], 0u);
        }
    }
    if (i < ccfg.n_verts) {
        atomicStore(&hash_buf[hlay.off_dat + i], 0x3f800000u); // 1.0f
        if (ccfg.off_vert_vt != 0u) {
            atomicStore(&hash_buf[ccfg.off_vert_vt + i], 0u);
        }
        if (ccfg.off_vert_ee != 0u) {
            atomicStore(&hash_buf[ccfg.off_vert_ee + i], 0u);
        }
        let gbase = hlay.off_vt_grad + i * 3u;
        atomicStore(&hash_buf[gbase], 0u);
        atomicStore(&hash_buf[gbase + 1u], 0u);
        atomicStore(&hash_buf[gbase + 2u], 0u);
        let hbase = hlay.off_vt_hess + i * 6u;
        for (var k = 0u; k < 6u; k++) {
            atomicStore(&hash_buf[hbase + k], 0u);
        }
    }
}

fn push_vert_vt(u: u32, v: u32, ti: u32, role: u32) {
    let slot = atomicAdd(&hash_buf[ccfg.off_vert_vt + u], 1u);
    if (slot < MAX_VERT_VT) {
        let idx = ccfg.off_vert_vt + ccfg.n_verts + (u * MAX_VERT_VT + slot) * 2u;
        atomicStore(&hash_buf[idx], v);
        atomicStore(&hash_buf[idx + 1u], (ti << 2u) | role);
    }
}

fn push_vert_ee(u: u32, ea0: u32, ea1: u32, eb0: u32, eb1: u32, role: u32) {
    let slot = atomicAdd(&hash_buf[ccfg.off_vert_ee + u], 1u);
    if (slot < MAX_VERT_EE) {
        let idx = ccfg.off_vert_ee + ccfg.n_verts + (u * MAX_VERT_EE + slot) * 4u;
        atomicStore(&hash_buf[idx], ea0);
        atomicStore(&hash_buf[idx + 1u], ea1);
        atomicStore(&hash_buf[idx + 2u], eb0);
        atomicStore(&hash_buf[idx + 3u], (eb1 << 2u) | role);
    }
}

@compute @workgroup_size(64)
fn hash_insert_cloth_tris(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let local_i = lin_id(gid, nwg);
    if (local_i >= detect_slice.y) { return; }
    let ti = detect_slice.x + local_i;
    if (ti >= ccfg.n_tris || ccfg.self_contact == 0u) { return; }
    let t = cloth_tris[ti];
    let n = ccfg.n_verts;
    let a = state_buf[n + t.x].xyz; // xref
    let b = state_buf[n + t.y].xyz;
    let c = state_buf[n + t.z].xyz;
    let lo = min(a, min(b, c));
    let hi = max(a, max(b, c));
    let cmin = vec3<i32>(floor(lo * ccfg.inv_cell));
    let cmax = min(vec3<i32>(floor(hi * ccfg.inv_cell)), cmin + vec3<i32>(12));
    for (var cx = cmin.x; cx <= cmax.x; cx++) {
        for (var cy = cmin.y; cy <= cmax.y; cy++) {
            for (var cz = cmin.z; cz <= cmax.z; cz++) {
                let h = hash_cell(cx, cy, cz);
                let slot = atomicAdd(&hash_buf[h], 1u);
                if (slot < ccfg.bucket_cap) {
                    atomicStore(&hash_buf[hlay.off_buckets + h * ccfg.bucket_cap + slot], ti);
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn detect_vt_pairs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let local_v = lin_id(gid, nwg);
    if (local_v >= detect_slice.y) { return; }
    let v = detect_slice.x + local_v;
    let n = ccfg.n_verts;
    if (v >= n || ccfg.self_contact == 0u) { return; }
    let pv = state_buf[n + v].xyz; // xref
    let pad = vec3<f32>(ccfg.query_radius);
    let cmin = vec3<i32>(floor((pv - pad) * ccfg.inv_cell));
    let cmax = min(vec3<i32>(floor((pv + pad) * ccfg.inv_cell)), cmin + vec3<i32>(2));
    let rq2 = ccfg.query_radius * ccfg.query_radius;
    for (var cx = cmin.x; cx <= cmax.x; cx++) {
        for (var cy = cmin.y; cy <= cmax.y; cy++) {
            for (var cz = cmin.z; cz <= cmax.z; cz++) {
                let h = hash_cell(cx, cy, cz);
                let cnt = min(atomicLoad(&hash_buf[h]), ccfg.bucket_cap);
                let base = hlay.off_buckets + h * ccfg.bucket_cap;
                for (var s = 0u; s < cnt; s++) {
                    let ti = atomicLoad(&hash_buf[base + s]);
                    let t = cloth_tris[ti];
                    // Skip self, 2-ring mesh neighbors, and seam-linked partner triangles
                    if (is_excluded(v, t.x) || is_excluded(v, t.y) || is_excluded(v, t.z)) { continue; }
                    let a = state_buf[n + t.x].xyz;
                    let b = state_buf[n + t.y].xyz;
                    let c = state_buf[n + t.z].xyz;
                    let lo = min(a, min(b, c));
                    let hi = max(a, max(b, c));
                    let gap = max(max(lo - pv, pv - hi), vec3<f32>(0.0));
                    if (dot(gap, gap) > rq2) { continue; }
                    let ct = closest_on_tri(pv, a, b, c);
                    let d = pv - ct.p;
                    if (dot(d, d) > rq2) { continue; }
                    // Canonical cell deduplication: emit only from the unpadded cell containing ct.p.
                    let c_canon = vec3<i32>(floor(ct.p * ccfg.inv_cell));
                    if (c_canon.x != cx || c_canon.y != cy || c_canon.z != cz) { continue; }
                    let pid = atomicAdd(&hash_buf[hlay.off_pairs], 1u);
                    if (pid < ccfg.max_vt_pairs) {
                        atomicStore(&hash_buf[hlay.off_pairs + 2u + pid * 2u], v);
                        atomicStore(&hash_buf[hlay.off_pairs + 2u + pid * 2u + 1u], ti);
                    }
                    if (ccfg.off_vert_vt != 0u) {
                        push_vert_vt(v, v, ti, 0u);
                        push_vert_vt(t.x, v, ti, 1u);
                        push_vert_vt(t.y, v, ti, 2u);
                        push_vert_vt(t.z, v, ti, 3u);
                    }
                }
            }
        }
    }
}

// ---------- Spatial-Hash Clear (counts only) + Insert & Detect Cloth Edge-Edge (EE) ----------

@compute @workgroup_size(64)
fn hash_clear_counts(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i <= ccfg.hash_mask) {
        atomicStore(&hash_buf[i], 0u);
    }
}

@compute @workgroup_size(64)
fn hash_insert_cloth_edges(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let local_e = lin_id(gid, nwg);
    if (local_e >= detect_slice.y) { return; }
    let ei = detect_slice.x + local_e;
    if (ei >= hlay.n_edges || ccfg.self_contact == 0u || hlay.max_ee_pairs == 0u) { return; }
    let e = cloth_tris[hlay.off_edges + ei];
    let n = ccfg.n_verts;
    let a = state_buf[n + e.x].xyz; // xref
    let b = state_buf[n + e.y].xyz;
    let lo = min(a, b);
    let hi = max(a, b);
    let cmin = vec3<i32>(floor(lo * ccfg.inv_cell));
    let cmax = min(vec3<i32>(floor(hi * ccfg.inv_cell)), cmin + vec3<i32>(12));
    for (var cx = cmin.x; cx <= cmax.x; cx++) {
        for (var cy = cmin.y; cy <= cmax.y; cy++) {
            for (var cz = cmin.z; cz <= cmax.z; cz++) {
                let h = hash_cell(cx, cy, cz);
                let slot = atomicAdd(&hash_buf[h], 1u);
                if (slot < ccfg.bucket_cap) {
                    atomicStore(&hash_buf[hlay.off_buckets + h * ccfg.bucket_cap + slot], ei);
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn detect_ee_pairs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let local_e = lin_id(gid, nwg);
    if (local_e >= detect_slice.y) { return; }
    let e0 = detect_slice.x + local_e;
    if (e0 >= hlay.n_edges || ccfg.self_contact == 0u || hlay.max_ee_pairs == 0u) { return; }
    let n = ccfg.n_verts;
    let ed0 = cloth_tris[hlay.off_edges + e0];
    let p0 = state_buf[n + ed0.x].xyz;
    let q0 = state_buf[n + ed0.y].xyz;
    let lo0 = min(p0, q0);
    let hi0 = max(p0, q0);
    let pad = vec3<f32>(ccfg.query_radius);
    let cmin = vec3<i32>(floor((lo0 - pad) * ccfg.inv_cell));
    let cmax = min(vec3<i32>(floor((hi0 + pad) * ccfg.inv_cell)), cmin + vec3<i32>(14));
    let rq2 = ccfg.query_radius * ccfg.query_radius;

    for (var cx = cmin.x; cx <= cmax.x; cx++) {
        for (var cy = cmin.y; cy <= cmax.y; cy++) {
            for (var cz = cmin.z; cz <= cmax.z; cz++) {
                let h = hash_cell(cx, cy, cz);
                let cnt = min(atomicLoad(&hash_buf[h]), ccfg.bucket_cap);
                let base = hlay.off_buckets + h * ccfg.bucket_cap;
                for (var s = 0u; s < cnt; s++) {
                    let e1 = atomicLoad(&hash_buf[base + s]);
                    if (e1 <= e0) { continue; }
                    let ed1 = cloth_tris[hlay.off_edges + e1];
                    if (is_excluded(ed0.x, ed1.x) || is_excluded(ed0.x, ed1.y) || is_excluded(ed0.y, ed1.x) || is_excluded(ed0.y, ed1.y)) { continue; }
                    let p1 = state_buf[n + ed1.x].xyz;
                    let q1 = state_buf[n + ed1.y].xyz;
                    let lo1 = min(p1, q1);
                    let hi1 = max(p1, q1);
                    let gap = max(max(lo1 - hi0, lo0 - hi1), vec3<f32>(0.0));
                    if (dot(gap, gap) > rq2) { continue; }
                    let cs = closest_seg_seg(p0, q0, p1, q1);
                    // Only strict interior edge-edge crossings (endpoints are handled by VT).
                    if (cs.s <= 0.01 || cs.s >= 0.99 || cs.t <= 0.01 || cs.t >= 0.99) { continue; }
                    let dv = cs.c1 - cs.c2;
                    if (dot(dv, dv) > rq2) { continue; }
                    // Canonical cell deduplication: emit only from the unpadded cell of e1 containing cs.c2.
                    let c_canon = vec3<i32>(floor(cs.c2 * ccfg.inv_cell));
                    if (c_canon.x != cx || c_canon.y != cy || c_canon.z != cz) { continue; }
                    let pid = atomicAdd(&hash_buf[hlay.off_ee_pairs], 1u);
                    if (pid < hlay.max_ee_pairs) {
                        atomicStore(&hash_buf[hlay.off_ee_pairs + 1u + pid * 2u], e0);
                        atomicStore(&hash_buf[hlay.off_ee_pairs + 1u + pid * 2u + 1u], e1);
                    }
                    if (ccfg.off_vert_ee != 0u) {
                        push_vert_ee(ed0.x, ed0.x, ed0.y, ed1.x, ed1.y, 0u);
                        push_vert_ee(ed0.y, ed0.x, ed0.y, ed1.x, ed1.y, 1u);
                        push_vert_ee(ed1.x, ed0.x, ed0.y, ed1.x, ed1.y, 2u);
                        push_vert_ee(ed1.y, ed0.x, ed0.y, ed1.x, ed1.y, 3u);
                    }
                }
            }
        }
    }
}

// Returns (lam = -dE/dd, d2e = d^2E/dd^2) for C^2 piecewise quadratic+log barrier normal law.
fn normal_law(d: f32, r: f32, k: f32) -> vec2<f32> {
    if (r <= 0.0) {
        if (d >= r) { return vec2<f32>(0.0); }
        return vec2<f32>(k * (r - d), k);
    }
    if (d >= r) { return vec2<f32>(0.0); }
    let tau = 0.5 * r;
    if (d >= tau) {
        return vec2<f32>(k * (r - d), k);
    }
    let dmin = min(1.0e-5, 0.5 * tau);
    let kt2 = k * tau * tau;
    if (d > dmin) {
        return vec2<f32>(kt2 / d, kt2 / (d * d));
    }
    return vec2<f32>(-kt2 * (d - 2.0 * dmin) / (dmin * dmin), kt2 / (dmin * dmin));
}

fn atomic_add_f32(idx: u32, val: f32) {
    if (val == 0.0) { return; }
    var old_u = atomicLoad(&hash_buf[idx]);
    loop {
        let new_f = bitcast<f32>(old_u) + val;
        let new_u = bitcast<u32>(new_f);
        let res = atomicCompareExchangeWeak(&hash_buf[idx], old_u, new_u);
        if (res.exchanged) { break; }
        old_u = res.old_value;
    }
}

fn scatter_vt_contact(v: u32, g: vec3<f32>, hd: vec3<f32>, ho: vec3<f32>) {
    if (pos[v].w <= 0.0) { return; }
    let gbase = hlay.off_vt_grad + v * 3u;
    atomic_add_f32(gbase, g.x);
    atomic_add_f32(gbase + 1u, g.y);
    atomic_add_f32(gbase + 2u, g.z);
    let hbase = hlay.off_vt_hess + v * 6u;
    atomic_add_f32(hbase, hd.x);
    atomic_add_f32(hbase + 1u, hd.y);
    atomic_add_f32(hbase + 2u, hd.z);
    atomic_add_f32(hbase + 3u, ho.x);
    atomic_add_f32(hbase + 4u, ho.y);
    atomic_add_f32(hbase + 5u, ho.z);
}

@compute @workgroup_size(64)
fn eval_ee_contact_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let pid = lin_id(gid, nwg);
    if (ccfg.self_contact == 0u || ccfg.cloth_k <= 0.0 || hlay.max_ee_pairs == 0u) { return; }
    let total = min(atomicLoad(&hash_buf[hlay.off_ee_pairs]), hlay.max_ee_pairs);
    if (pid >= total) { return; }

    let e0 = atomicLoad(&hash_buf[hlay.off_ee_pairs + 1u + pid * 2u]);
    let e1 = atomicLoad(&hash_buf[hlay.off_ee_pairs + 1u + pid * 2u + 1u]);
    let ed0 = cloth_tris[hlay.off_edges + e0];
    let ed1 = cloth_tris[hlay.off_edges + e1];

    let xp0 = pos[ed0.x].xyz;
    let xq0 = pos[ed0.y].xyz;
    let xp1 = pos[ed1.x].xyz;
    let xq1 = pos[ed1.y].xyz;
    let cs = closest_seg_seg(xp0, xq0, xp1, xq1);
    let dv = cs.c1 - cs.c2;
    let d = length(dv);
    let la = (layer_of_vert(ed0.x) + layer_of_vert(ed0.y)) / 2;
    let lb = (layer_of_vert(ed1.x) + layer_of_vert(ed1.y)) / 2;
    let r = 2.0 * ccfg.cloth_radius + layer_diff_offset(la, lb);
    if (d >= r || d <= 1.0e-7) { return; }

    let nrm = dv / d;
    let law = normal_law(d, r, ccfg.cloth_k);
    let lam = law.x;
    let d2e = law.y;
    let p0_prev = (1.0 - cs.s) * state_buf[ed0.x].xyz + cs.s * state_buf[ed0.y].xyz;
    let p1_prev = (1.0 - cs.t) * state_buf[ed1.x].xyz + cs.t * state_buf[ed1.y].xyz;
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
            let s = ccfg.cloth_mu * lam * phi;
            gv = gv + s * ut;
            hd = hd + s * (vec3<f32>(1.0) - nrm * nrm);
            ho = ho - s * vec3<f32>(nrm.x * nrm.y, nrm.x * nrm.z, nrm.y * nrm.z);
        }
    }

    let w0 = 1.0 - cs.s;
    let w1 = cs.s;
    let w2 = -(1.0 - cs.t);
    let w3 = -cs.t;
    scatter_vt_contact(ed0.x, w0 * gv, (w0 * w0) * hd, (w0 * w0) * ho);
    scatter_vt_contact(ed0.y, w1 * gv, (w1 * w1) * hd, (w1 * w1) * ho);
    scatter_vt_contact(ed1.x, w2 * gv, (w2 * w2) * hd, (w2 * w2) * ho);
    scatter_vt_contact(ed1.y, w3 * gv, (w3 * w3) * hd, (w3 * w3) * ho);
}

// ---------- VT Cloth Self-Contact Repulsion + Friction Gradient ----------

@compute @workgroup_size(64)
fn eval_vt_contact_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let pid = lin_id(gid, nwg);
    let total = min(atomicLoad(&hash_buf[hlay.off_pairs]), ccfg.max_vt_pairs);
    if (pid >= total || ccfg.self_contact == 0u || ccfg.cloth_k <= 0.0) { return; }

    let v = atomicLoad(&hash_buf[hlay.off_pairs + 2u + pid * 2u]);
    let ti = atomicLoad(&hash_buf[hlay.off_pairs + 2u + pid * 2u + 1u]);
    let tri = cloth_tris[ti];

    let xv = pos[v].xyz;
    let xa = pos[tri.x].xyz;
    let xb = pos[tri.y].xyz;
    let xc = pos[tri.z].xyz;
    let ct = closest_on_tri(xv, xa, xb, xc);
    let dv = xv - ct.p;
    let d = length(dv);
    let lv = layer_of_vert(v);
    let l_tri = (layer_of_vert(tri.x) + layer_of_vert(tri.y) + layer_of_vert(tri.z)) / 3;
    let r = 2.0 * ccfg.cloth_radius + layer_diff_offset(lv, l_tri);

    var pol_handled = false;
    if (ccfg.polarity_k > 0.0 && lv != l_tri) {
        let f_raw = cross(xb - xa, xc - xa);
        let fl = length(f_raw);
        if (fl > 1.0e-12) {
            let tri_n = f_raw / fl;
            if (lv > l_tri) {
                let s_pq = dot(xv - ct.p, tri_n);
                if (s_pq >= -3.0 * r && s_pq < r) {
                    let gv_pol = -ccfg.polarity_k * (r - s_pq) * tri_n;
                    let h_pol = ccfg.polarity_k * (tri_n * tri_n);
                    let ho_pol = ccfg.polarity_k * vec3<f32>(tri_n.x * tri_n.y, tri_n.x * tri_n.z, tri_n.y * tri_n.z);
                    scatter_vt_contact(v, gv_pol, h_pol, ho_pol);
                    let ba = -ct.bary.x;
                    let bb = -ct.bary.y;
                    let bc = -ct.bary.z;
                    scatter_vt_contact(tri.x, ba * gv_pol, (ba * ba) * h_pol, (ba * ba) * ho_pol);
                    scatter_vt_contact(tri.y, bb * gv_pol, (bb * bb) * h_pol, (bb * bb) * ho_pol);
                    scatter_vt_contact(tri.z, bc * gv_pol, (bc * bc) * h_pol, (bc * bc) * ho_pol);
                    if (s_pq < 0.0) { pol_handled = true; }
                }
            } else {
                let s_qp = dot(ct.p - xv, tri_n);
                if (s_qp >= -3.0 * r && s_qp < r) {
                    let gv_pol = ccfg.polarity_k * (r - s_qp) * tri_n;
                    let h_pol = ccfg.polarity_k * (tri_n * tri_n);
                    let ho_pol = ccfg.polarity_k * vec3<f32>(tri_n.x * tri_n.y, tri_n.x * tri_n.z, tri_n.y * tri_n.z);
                    scatter_vt_contact(v, gv_pol, h_pol, ho_pol);
                    let ba = -ct.bary.x;
                    let bb = -ct.bary.y;
                    let bc = -ct.bary.z;
                    scatter_vt_contact(tri.x, ba * gv_pol, (ba * ba) * h_pol, (ba * ba) * ho_pol);
                    scatter_vt_contact(tri.y, bb * gv_pol, (bb * bb) * h_pol, (bb * bb) * ho_pol);
                    scatter_vt_contact(tri.z, bc * gv_pol, (bc * bc) * h_pol, (bc * bc) * ho_pol);
                    if (s_qp < 0.0) { pol_handled = true; }
                }
            }
        }
    }
    if (pol_handled || d >= r) { return; }

    var nrm = vec3<f32>(0.0, 1.0, 0.0);
    if (d > 1.0e-7) {
        nrm = dv / d;
    } else {
        let f = cross(xb - xa, xc - xa);
        let fl = length(f);
        if (fl > 1.0e-12) { nrm = f / fl; }
    }
    let law = normal_law(d, r, ccfg.cloth_k);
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
            let s = ccfg.cloth_mu * lam * phi;
            gv = gv + s * ut;
            hd = hd + s * (vec3<f32>(1.0) - nrm * nrm);
            ho = ho - s * vec3<f32>(nrm.x * nrm.y, nrm.x * nrm.z, nrm.y * nrm.z);
        }
    }

    scatter_vt_contact(v, gv, hd, ho);
    let ba = -ct.bary.x;
    let bb = -ct.bary.y;
    let bc = -ct.bary.z;
    scatter_vt_contact(tri.x, ba * gv, (ba * ba) * hd, (ba * ba) * ho);
    scatter_vt_contact(tri.y, bb * gv, (bb * bb) * hd, (bb * bb) * ho);
    scatter_vt_contact(tri.z, bc * gv, (bc * bc) * hd, (bc * bc) * ho);
}

fn apply_vertex_vt_contact(i: u32) {
    let n = ccfg.n_verts;
    let gbase = hlay.off_vt_grad + i * 3u;
    let gx = bitcast<f32>(atomicExchange(&hash_buf[gbase], 0u));
    let gy = bitcast<f32>(atomicExchange(&hash_buf[gbase + 1u], 0u));
    let gz = bitcast<f32>(atomicExchange(&hash_buf[gbase + 2u], 0u));
    let hbase = hlay.off_vt_hess + i * 6u;
    let hxx = bitcast<f32>(atomicExchange(&hash_buf[hbase], 0u));
    let hyy = bitcast<f32>(atomicExchange(&hash_buf[hbase + 1u], 0u));
    let hzz = bitcast<f32>(atomicExchange(&hash_buf[hbase + 2u], 0u));
    let hxy = bitcast<f32>(atomicExchange(&hash_buf[hbase + 3u], 0u));
    let hxz = bitcast<f32>(atomicExchange(&hash_buf[hbase + 4u], 0u));
    let hyz = bitcast<f32>(atomicExchange(&hash_buf[hbase + 5u], 0u));
    if (pos[i].w <= 0.0) { return; }
    let g = vec3<f32>(gx, gy, gz);
    if (dot(g, g) == 0.0 && hxx == 0.0 && hyy == 0.0 && hzz == 0.0) { return; }
    vecs[i] = vec4<f32>(vecs[i].xyz + g, vecs[i].w);
    let hd = state_buf[5u * n + i];
    let ho = state_buf[6u * n + i];
    state_buf[5u * n + i] = vec4<f32>(hd.xyz + vec3<f32>(hxx, hyy, hzz), hd.w + hxy);
    state_buf[6u * n + i] = vec4<f32>(ho.x + hxz, ho.y + hyz, ho.z, ho.w);
}

@compute @workgroup_size(64)
fn apply_vt_contact_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i >= ccfg.n_verts) { return; }
    apply_vertex_vt_contact(i);
}

// ---------- Body Collider CSR Spatial Hash + Contact Gradient (per cloth vertex) ----------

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

fn update_col_slot(
    slot: ColSlot,
    cid: u32,
    d2: f32,
    dv: vec3<f32>,
    face: vec3<f32>,
    p: vec3<f32>,
    pt: vec3<f32>,
) -> ColSlot {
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
        // Shared edge/vertex tie: Baerentzen-Aanaes pseudonormal sum.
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

fn eval_vertex_body_contact(i: u32) {
    let n = ccfg.n_verts;
    if (ccfg.n_col_tris == 0u || pos[i].w <= 0.0) { return; }
    let x = pos[i].xyz;
    let xt = state_buf[i].xyz;
    let r = ccfg.body_radius;
    // Search slightly beyond r (matches col_hash_insert pad = r + 0.008) so vertices swept
    // inside a moving collider recover without false cross-limb interior hits.
    let search_r = r + 0.008;
    let search_r2 = search_r * search_r;

    // Track up to 3 distinct overlapping collider solids independently so CSG union
    // (e.g. mannequin torso + neck + arm) uses exact Baerentzen-Aanaes SDF per solid.
    var slots = array<ColSlot, 3>(empty_col_slot(), empty_col_slot(), empty_col_slot());

    let xr = state_buf[n + i].xyz;
    let dx_xr = x - xr;
    let use_cands_bce = (ccfg.off_col_cands != 0u) && (dot(dx_xr, dx_xr) <= 0.017 * 0.017);
    let use_bvh_bce = !use_cands_bce && (hlay.col_hash_mask == 0u) && (hlay.col_bucket_cap != 0u);

    if (use_bvh_bce) {
        let off_bvh = hlay.col_bucket_cap;
        let single_col = (off_bvh == hlay.off_col_params + 1u);
        let r0 = col_data[off_bvh];
        let r1 = col_data[off_bvh + 1u];
        if (d2_aabb(x, r0.xyz, r1.xyz) < search_r2) {
            var stack: array<u32, 48>;
            var sp = 1u;
            stack[0] = 0u;
            while (sp > 0u) {
                sp -= 1u;
                let node = stack[sp];
                let v0 = col_data[off_bvh + node * 2u];
                let v1 = col_data[off_bvh + node * 2u + 1u];
                let eff_r2 = select(search_r2, min(search_r2, slots[0].best_d2 * (1.0 + 2.0e-5) + 1.0e-9), single_col && slots[0].hit != 0u);
                if (d2_aabb(x, v0.xyz, v1.xyz) >= eff_r2) { continue; }
                let w0 = bitcast<u32>(v0.w);
                let w1 = bitcast<u32>(v1.w);
                if ((w1 & 0x80000000u) != 0u) {
                    let cnt = w1 & 0x7fffffffu;
                    for (var k_t = 0u; k_t < cnt; k_t++) {
                        let ti = w0 + k_t;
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
                } else {
                    let l0 = col_data[off_bvh + w0 * 2u];
                    let l1 = col_data[off_bvh + w0 * 2u + 1u];
                    let r0c = col_data[off_bvh + w1 * 2u];
                    let r1c = col_data[off_bvh + w1 * 2u + 1u];
                    let dl = d2_aabb(x, l0.xyz, l1.xyz);
                    let dr = d2_aabb(x, r0c.xyz, r1c.xyz);
                    if (dl < eff_r2 && dr < eff_r2) {
                        if (dl < dr) {
                            if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                            if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                        } else {
                            if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                            if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                        }
                    } else if (dl < eff_r2) {
                        if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                    } else if (dr < eff_r2) {
                        if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                    }
                }
            }
        }
    } else {
        let use_hash = !use_cands_bce && hlay.col_hash_mask != 0u;
        var count = ccfg.n_col_tris;
        var bucket_base = 0u;
        if (use_cands_bce) {
            let cand_base = ccfg.off_col_cands + i * 13u;
            count = min(atomicLoad(&hash_buf[cand_base]), MAX_COL_CANDS);
            bucket_base = cand_base + 1u;
        } else if (use_hash) {
            let inv_c = bitcast<f32>(hlay.col_inv_cell_bits);
            let cell = vec3<i32>(floor(x * inv_c));
            let h = hash_col_cell(cell.x, cell.y, cell.z);
            let start = atomicLoad(&hash_buf[hlay.off_col_hash + h]);
            let end = atomicLoad(&hash_buf[hlay.off_col_hash + h + 1u]);
            count = end - start;
            bucket_base = hlay.off_col_buckets + start;
        }
        for (var s = 0u; s < count; s++) {
            let ti = select(s, atomicLoad(&hash_buf[bucket_base + s]), use_cands_bce || use_hash);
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
    }

    // Exact CSG union across solids: pick deepest penetration (sd - r_c) across active slots.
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
        var h_diag = h_n * (best_n * best_n);
        var h_off = h_n * vec3<f32>(best_n.x * best_n.y, best_n.x * best_n.z, best_n.y * best_n.z);
        if (mu_c > 0.0 && lam > 0.0) {
            let ut = rel_disp - dn * best_n;
            let un = length(ut);
            if (un > 1.0e-12) {
                let eps_h = max(ccfg.friction_eps_h, 1.0e-9);
                let phi = select((2.0 - un / eps_h) / eps_h, 1.0 / un, un > eps_h);
                let s = mu_c * lam * phi;
                g = g + s * ut;
                h_diag = h_diag + s * (vec3<f32>(1.0) - best_n * best_n);
                h_off = h_off - s * vec3<f32>(best_n.x * best_n.y, best_n.x * best_n.z, best_n.y * best_n.z);
            }
        }
        vecs[i] = vec4<f32>(vecs[i].xyz + g, vecs[i].w);
        let hd = state_buf[5u * n + i];
        let ho = state_buf[6u * n + i];
        state_buf[5u * n + i] = vec4<f32>(hd.xyz + h_diag, hd.w + h_off.x);
        state_buf[6u * n + i] = vec4<f32>(ho.x + h_off.y, ho.y + h_off.z, ho.z, ho.w);
    }
}

fn d2_aabb(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let q = clamp(p, lo, hi) - p;
    return dot(q, q);
}

@compute @workgroup_size(64)
fn detect_body_cands(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let local_i = lin_id(gid, nwg);
    if (local_i >= detect_slice.y) { return; }
    let i = detect_slice.x + local_i;
    let n = ccfg.n_verts;
    if (i >= n || ccfg.off_col_cands == 0u) { return; }
    let base = ccfg.off_col_cands + i * 13u;
    if (ccfg.n_col_tris == 0u || pos[i].w <= 0.0) {
        atomicStore(&hash_buf[base], 0u);
        return;
    }
    let xr = state_buf[n + i].xyz;
    let cand_r = ccfg.body_radius + 0.026;
    let cand_r2 = cand_r * cand_r;
    var best_d2 = array<f32, 12>(
        1.0e30, 1.0e30, 1.0e30, 1.0e30, 1.0e30, 1.0e30,
        1.0e30, 1.0e30, 1.0e30, 1.0e30, 1.0e30, 1.0e30,
    );
    var best_ti = array<u32, 12>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var found = 0u;

    let use_bvh = hlay.col_hash_mask == 0u && hlay.col_bucket_cap != 0u;
    if (use_bvh) {
        let off_bvh = hlay.col_bucket_cap;
        let r0 = col_data[off_bvh];
        let r1 = col_data[off_bvh + 1u];
        if (d2_aabb(xr, r0.xyz, r1.xyz) < cand_r2) {
            var stack: array<u32, 48>;
            var sp = 0u;
            stack[0] = 0u;
            sp = 1u;
            while (sp > 0u) {
                sp -= 1u;
                let node = stack[sp];
                let v0 = col_data[off_bvh + node * 2u];
                let v1 = col_data[off_bvh + node * 2u + 1u];
                let eff_r2 = select(cand_r2, min(cand_r2, best_d2[MAX_COL_CANDS - 1u]), found == MAX_COL_CANDS);
                if (d2_aabb(xr, v0.xyz, v1.xyz) >= eff_r2) { continue; }
                let w0 = bitcast<u32>(v0.w);
                let w1 = bitcast<u32>(v1.w);
                if ((w1 & 0x80000000u) != 0u) {
                    let cnt = w1 & 0x7fffffffu;
                    for (var k_t = 0u; k_t < cnt; k_t++) {
                        let ti = w0 + k_t;
                        let tri = col_data[hlay.off_col_tris + ti];
                        let a = col_data[bitcast<u32>(tri.x)].xyz;
                        let b = col_data[bitcast<u32>(tri.y)].xyz;
                        let c = col_data[bitcast<u32>(tri.z)].xyz;
                        let lo = min(a, min(b, c)) - vec3<f32>(cand_r);
                        let hi = max(a, max(b, c)) + vec3<f32>(cand_r);
                        if (any(xr < lo) || any(xr > hi)) { continue; }
                        let ct = closest_on_tri(xr, a, b, c);
                        let dv = xr - ct.p;
                        let d2 = dot(dv, dv);
                        let cur_cut = select(cand_r2, min(cand_r2, best_d2[MAX_COL_CANDS - 1u]), found == MAX_COL_CANDS);
                        if (d2 >= cur_cut) { continue; }
                        if (found < MAX_COL_CANDS || d2 < best_d2[MAX_COL_CANDS - 1u]) {
                            var k = min(found, MAX_COL_CANDS - 1u);
                            while (k > 0u && d2 < best_d2[k - 1u]) {
                                best_d2[k] = best_d2[k - 1u];
                                best_ti[k] = best_ti[k - 1u];
                                k -= 1u;
                            }
                            best_d2[k] = d2;
                            best_ti[k] = ti;
                            if (found < MAX_COL_CANDS) { found += 1u; }
                        }
                    }
                } else {
                    let l0 = col_data[off_bvh + w0 * 2u];
                    let l1 = col_data[off_bvh + w0 * 2u + 1u];
                    let r0c = col_data[off_bvh + w1 * 2u];
                    let r1c = col_data[off_bvh + w1 * 2u + 1u];
                    let dl = d2_aabb(xr, l0.xyz, l1.xyz);
                    let dr = d2_aabb(xr, r0c.xyz, r1c.xyz);
                    if (dl < eff_r2 && dr < eff_r2) {
                        if (dl < dr) {
                            if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                            if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                        } else {
                            if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                            if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                        }
                    } else if (dl < eff_r2) {
                        if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                    } else if (dr < eff_r2) {
                        if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                    }
                }
            }
        }
    } else {
        let use_hash = hlay.col_hash_mask != 0u;
        var count = ccfg.n_col_tris;
        var bucket_base = 0u;
        if (use_hash) {
            let inv_c = bitcast<f32>(hlay.col_inv_cell_bits);
            let cell = vec3<i32>(floor(xr * inv_c));
            let h = hash_col_cell(cell.x, cell.y, cell.z);
            let start = atomicLoad(&hash_buf[hlay.off_col_hash + h]);
            let end = atomicLoad(&hash_buf[hlay.off_col_hash + h + 1u]);
            count = end - start;
            bucket_base = hlay.off_col_buckets + start;
        }
        for (var s = 0u; s < count; s++) {
            let ti = select(s, atomicLoad(&hash_buf[bucket_base + s]), use_hash);
            let tri = col_data[hlay.off_col_tris + ti];
            let a = col_data[bitcast<u32>(tri.x)].xyz;
            let b = col_data[bitcast<u32>(tri.y)].xyz;
            let c = col_data[bitcast<u32>(tri.z)].xyz;
            let lo = min(a, min(b, c)) - vec3<f32>(cand_r);
            let hi = max(a, max(b, c)) + vec3<f32>(cand_r);
            if (any(xr < lo) || any(xr > hi)) { continue; }
            let ct = closest_on_tri(xr, a, b, c);
            let dv = xr - ct.p;
            let d2 = dot(dv, dv);
            if (d2 >= cand_r2) { continue; }
            if (found < MAX_COL_CANDS || d2 < best_d2[MAX_COL_CANDS - 1u]) {
                var k = min(found, MAX_COL_CANDS - 1u);
                while (k > 0u && d2 < best_d2[k - 1u]) {
                    best_d2[k] = best_d2[k - 1u];
                    best_ti[k] = best_ti[k - 1u];
                    k -= 1u;
                }
                best_d2[k] = d2;
                best_ti[k] = ti;
                if (found < MAX_COL_CANDS) { found += 1u; }
            }
        }
    }

    atomicStore(&hash_buf[base], found);
    for (var k = 0u; k < found; k++) {
        atomicStore(&hash_buf[base + 1u + k], best_ti[k]);
    }
}

@compute @workgroup_size(64)
fn eval_body_contact_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i >= ccfg.n_verts) { return; }
    eval_vertex_body_contact(i);
}

// ---------- Divide and Truncate (DAT) Separating-Plane Projection ----------

fn push_dat_t(v: u32, t: f32) {
    atomicMin(&hash_buf[hlay.off_dat + v], bitcast<u32>(clamp(t, 0.0, 1.0)));
}

fn sep_epsilon(smax: f32) -> f32 {
    return max(1.0e-6, 4.0 * 1.1920929e-7 * max(smax, 1.0));
}

fn max_abs3(v: vec3<f32>) -> f32 {
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

struct DivPlane {
    n: vec3<f32>,
    p: vec3<f32>,
    ok: bool,
}

fn division_plane(c: vec3<f32>, n: vec3<f32>, d: f32, dv: f32, dt: f32, eps: f32) -> DivPlane {
    if (d <= eps) {
        return DivPlane(n, c, false);
    }
    var lam = 0.5;
    if (d >= 2.0 * eps) {
        let s = dv + dt;
        if (s > 0.0) {
            lam = dt / s;
        }
        let keep = max(0.05 * d, eps) / d;
        lam = clamp(lam, keep, 1.0 - keep);
    }
    return DivPlane(n, c + (lam * d) * n, true);
}

fn truncation_scalar(s0: f32, s1: f32, gamma: f32) -> f32 {
    if (s0 >= 0.0) {
        if (s1 >= 0.0) {
            return 1.0;
        }
        return min(1.0, gamma * s0 / (s0 - s1));
    }
    if (s1 >= s0) {
        return 1.0;
    }
    return 0.0;
}

fn side_scalar(pl: DivPlane, sigma: f32, xref: vec3<f32>, dx: vec3<f32>, gamma: f32) -> f32 {
    let s0 = sigma * dot(pl.n, xref - pl.p);
    let s1 = s0 + sigma * dot(pl.n, dx);
    return truncation_scalar(s0, s1, gamma);
}

fn side_distance(pl: DivPlane, sigma: f32, x: vec3<f32>) -> f32 {
    return sigma * dot(pl.n, x - pl.p);
}

@compute @workgroup_size(64)
fn dat_vt_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let pid = lin_id(gid, nwg);
    let total = min(atomicLoad(&hash_buf[hlay.off_pairs]), ccfg.max_vt_pairs);
    if (pid >= total || ccfg.enable_dat == 0u) { return; }
    let n = ccfg.n_verts;
    let v = atomicLoad(&hash_buf[hlay.off_pairs + 2u + pid * 2u]);
    let ti = atomicLoad(&hash_buf[hlay.off_pairs + 2u + pid * 2u + 1u]);
    let tri = cloth_tris[ti];

    let xv = state_buf[n + v].xyz;
    let xa = state_buf[n + tri.x].xyz;
    let xb = state_buf[n + tri.y].xyz;
    let xc = state_buf[n + tri.z].xyz;
    let ct = closest_on_tri(xv, xa, xb, xc);
    let dv = xv - ct.p;
    let d = length(dv);
    let eps = sep_epsilon(max(max_abs3(xv), max(max_abs3(xa), max(max_abs3(xb), max_abs3(xc)))));
    if (d <= eps) { return; }
    let nrm = dv / d;

    let dxv = state_buf[4u * n + v].xyz;
    let dxa = state_buf[4u * n + tri.x].xyz;
    let dxb = state_buf[4u * n + tri.y].xyz;
    let dxc = state_buf[4u * n + tri.z].xyz;

    let move_v = max(0.0, -dot(nrm, dxv));
    let move_t = max(0.0, max(dot(nrm, dxa), max(dot(nrm, dxb), dot(nrm, dxc))));
    let pl = division_plane(ct.p, nrm, d, move_v, move_t, eps);
    if (!pl.ok
        || side_distance(pl, 1.0, xv) < -eps
        || side_distance(pl, -1.0, xa) < -eps
        || side_distance(pl, -1.0, xb) < -eps
        || side_distance(pl, -1.0, xc) < -eps) {
        return;
    }

    let r_layer = layer_diff_offset(
        layer_of_vert(v),
        (layer_of_vert(tri.x) + layer_of_vert(tri.y) + layer_of_vert(tri.z)) / 3,
    );
    let g = ccfg.dat_gamma * select(1.0, clamp((d - r_layer) / max(d, 1.0e-6), 0.15, 1.0), r_layer > 0.0);
    push_dat_t(v, side_scalar(pl, 1.0, xv, dxv, g));
    push_dat_t(tri.x, side_scalar(pl, -1.0, xa, dxa, g));
    push_dat_t(tri.y, side_scalar(pl, -1.0, xb, dxb, g));
    push_dat_t(tri.z, side_scalar(pl, -1.0, xc, dxc, g));
}

@compute @workgroup_size(64)
fn dat_ee_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let pid = lin_id(gid, nwg);
    if (ccfg.enable_dat == 0u || hlay.max_ee_pairs == 0u) { return; }
    let total = min(atomicLoad(&hash_buf[hlay.off_ee_pairs]), hlay.max_ee_pairs);
    if (pid >= total) { return; }
    let n = ccfg.n_verts;
    let e0 = atomicLoad(&hash_buf[hlay.off_ee_pairs + 1u + pid * 2u]);
    let e1 = atomicLoad(&hash_buf[hlay.off_ee_pairs + 1u + pid * 2u + 1u]);
    let ed0 = cloth_tris[hlay.off_edges + e0];
    let ed1 = cloth_tris[hlay.off_edges + e1];

    let p0 = state_buf[n + ed0.x].xyz;
    let q0 = state_buf[n + ed0.y].xyz;
    let p1 = state_buf[n + ed1.x].xyz;
    let q1 = state_buf[n + ed1.y].xyz;
    let cs = closest_seg_seg(p0, q0, p1, q1);
    let dv = cs.c1 - cs.c2;
    let d = length(dv);
    let eps = sep_epsilon(max(max(max_abs3(p0), max_abs3(q0)), max(max_abs3(p1), max_abs3(q1))));
    if (d <= eps) { return; }
    let nrm = dv / d;

    let dx_p0 = state_buf[4u * n + ed0.x].xyz;
    let dx_q0 = state_buf[4u * n + ed0.y].xyz;
    let dx_p1 = state_buf[4u * n + ed1.x].xyz;
    let dx_q1 = state_buf[4u * n + ed1.y].xyz;

    let move_0 = max(0.0, max(-dot(nrm, dx_p0), -dot(nrm, dx_q0)));
    let move_1 = max(0.0, max(dot(nrm, dx_p1), dot(nrm, dx_q1)));
    let pl = division_plane(cs.c2, nrm, d, move_0, move_1, eps);
    if (!pl.ok
        || side_distance(pl, 1.0, p0) < -eps
        || side_distance(pl, 1.0, q0) < -eps
        || side_distance(pl, -1.0, p1) < -eps
        || side_distance(pl, -1.0, q1) < -eps) {
        return;
    }

    let r_layer = layer_diff_offset(
        (layer_of_vert(ed0.x) + layer_of_vert(ed0.y)) / 2,
        (layer_of_vert(ed1.x) + layer_of_vert(ed1.y)) / 2,
    );
    let g = ccfg.dat_gamma * select(1.0, clamp((d - r_layer) / max(d, 1.0e-6), 0.15, 1.0), r_layer > 0.0);
    push_dat_t(ed0.x, side_scalar(pl, 1.0, p0, dx_p0, g));
    push_dat_t(ed0.y, side_scalar(pl, 1.0, q0, dx_q0, g));
    push_dat_t(ed1.x, side_scalar(pl, -1.0, p1, dx_p1, g));
    push_dat_t(ed1.y, side_scalar(pl, -1.0, q1, dx_q1, g));
}

struct DatColAcc {
    s0: ColSlot,
    s1: ColSlot,
    s2: ColSlot,
}

fn empty_dat_acc() -> DatColAcc {
    return DatColAcc(empty_col_slot(), empty_col_slot(), empty_col_slot());
}

fn test_dat_col_tri(
    ti: u32,
    xr: vec3<f32>,
    rq: f32,
    acc_in: DatColAcc,
) -> DatColAcc {
    var acc = acc_in;
    let tri = col_data[hlay.off_col_tris + ti];
    let cid = bitcast<u32>(tri.w);
    let a = col_data[bitcast<u32>(tri.x)].xyz;
    let b = col_data[bitcast<u32>(tri.y)].xyz;
    let c = col_data[bitcast<u32>(tri.z)].xyz;
    let lo = min(a, min(b, c)) - vec3<f32>(rq);
    let hi = max(a, max(b, c)) + vec3<f32>(rq);
    if (any(xr < lo) || any(xr > hi)) { return acc; }
    let ct = closest_on_tri(xr, a, b, c);
    let dv = xr - ct.p;
    let d2 = dot(dv, dv);
    if (d2 >= rq * rq) { return acc; }
    let face_raw = cross(b - a, c - a);
    let flen = length(face_raw);
    if (flen <= 1.0e-12) { return acc; }
    let face = face_raw / flen;

    if (acc.s0.hit == 0u || acc.s0.cid == cid) {
        acc.s0 = update_col_slot(acc.s0, cid, d2, dv, face, ct.p, vec3<f32>(0.0));
    } else if (acc.s1.hit == 0u || acc.s1.cid == cid) {
        acc.s1 = update_col_slot(acc.s1, cid, d2, dv, face, ct.p, vec3<f32>(0.0));
    } else if (acc.s2.hit == 0u || acc.s2.cid == cid) {
        acc.s2 = update_col_slot(acc.s2, cid, d2, dv, face, ct.p, vec3<f32>(0.0));
    } else {
        var far_k = 0u;
        if (acc.s1.best_d2 > acc.s0.best_d2) { far_k = 1u; }
        if (acc.s2.best_d2 > select(acc.s0.best_d2, acc.s1.best_d2, far_k == 1u)) { far_k = 2u; }
        let far_d2 = select(acc.s0.best_d2, select(acc.s1.best_d2, acc.s2.best_d2, far_k == 2u), far_k != 0u);
        if (d2 < far_d2) {
            let fresh = update_col_slot(empty_col_slot(), cid, d2, dv, face, ct.p, vec3<f32>(0.0));
            if (far_k == 0u) { acc.s0 = fresh; }
            else if (far_k == 1u) { acc.s1 = fresh; }
            else { acc.s2 = fresh; }
        }
    }
    return acc;
}

// Project out only the excessive inward normal component per collider solid while preserving
// tangential sliding along curved collider surfaces; skip uncertified interior points.
fn dat_project_col_slot(sl: ColSlot, dx_in: vec3<f32>) -> vec3<f32> {
    if (sl.hit == 0u) { return dx_in; }
    let plen = length(sl.best_face_sum);
    if (plen <= 1.0e-12) { return dx_in; }
    let pseudo_n = sl.best_face_sum / plen;
    let d = sqrt(sl.best_d2);
    if (d <= 1.0e-6 || dot(sl.best_dv, pseudo_n) <= 0.0) { return dx_in; }
    let nrm = sl.best_dv / d;
    let approach = -dot(nrm, dx_in);
    if (approach <= 0.0) { return dx_in; }
    let r_c = col_data[hlay.off_col_params + sl.cid].x;
    let clearance = max(d - r_c, 0.0);
    let allow = ccfg.dat_gamma * clearance;
    if (approach > allow) {
        return dx_in + (approach - allow) * nrm;
    }
    return dx_in;
}

@compute @workgroup_size(64)
fn dat_col_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = ccfg.n_verts;
    let pos_w = pos[i].w;
    if (i >= n || ccfg.n_col_tris == 0u || ccfg.enable_dat == 0u || pos_w <= 0.0) { return; }
    let xr = state_buf[n + i].xyz;
    let dx0 = state_buf[4u * n + i].xyz;
    let dx_len = length(dx0);
    if (dx_len <= 1.0e-12) { return; }
    let rq = ccfg.body_radius + dx_len + 0.005;

    var acc = empty_dat_acc();

    if (ccfg.off_col_cands != 0u && rq <= ccfg.body_radius + 0.025) {
        let cand_base = ccfg.off_col_cands + i * 13u;
        let cnt = min(atomicLoad(&hash_buf[cand_base]), MAX_COL_CANDS);
        for (var s = 0u; s < cnt; s++) {
            let ti = atomicLoad(&hash_buf[cand_base + 1u + s]);
            acc = test_dat_col_tri(ti, xr, rq, acc);
        }
    } else if (hlay.col_hash_mask == 0u && hlay.col_bucket_cap != 0u) {
        let off_bvh = hlay.col_bucket_cap;
        let single_col = (off_bvh == hlay.off_col_params + 1u);
        let rq2 = rq * rq;
        let r0 = col_data[off_bvh];
        let r1 = col_data[off_bvh + 1u];
        if (d2_aabb(xr, r0.xyz, r1.xyz) < rq2) {
            var stack: array<u32, 48>;
            var sp = 1u;
            stack[0] = 0u;
            while (sp > 0u) {
                sp -= 1u;
                let node = stack[sp];
                let v0 = col_data[off_bvh + node * 2u];
                let v1 = col_data[off_bvh + node * 2u + 1u];
                let eff_r2 = select(rq2, min(rq2, acc.s0.best_d2 * (1.0 + 2.0e-5) + 1.0e-9), single_col && acc.s0.hit != 0u);
                if (d2_aabb(xr, v0.xyz, v1.xyz) >= eff_r2) { continue; }
                let w0 = bitcast<u32>(v0.w);
                let w1 = bitcast<u32>(v1.w);
                if ((w1 & 0x80000000u) != 0u) {
                    let cnt = w1 & 0x7fffffffu;
                    for (var k_t = 0u; k_t < cnt; k_t++) {
                        acc = test_dat_col_tri(w0 + k_t, xr, rq, acc);
                    }
                } else {
                    let l0 = col_data[off_bvh + w0 * 2u];
                    let l1 = col_data[off_bvh + w0 * 2u + 1u];
                    let r0c = col_data[off_bvh + w1 * 2u];
                    let r1c = col_data[off_bvh + w1 * 2u + 1u];
                    let dl = d2_aabb(xr, l0.xyz, l1.xyz);
                    let dr = d2_aabb(xr, r0c.xyz, r1c.xyz);
                    if (dl < eff_r2 && dr < eff_r2) {
                        if (dl < dr) {
                            if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                            if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                        } else {
                            if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                            if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                        }
                    } else if (dl < eff_r2) {
                        if (sp < 48u) { stack[sp] = w0; sp += 1u; }
                    } else if (dr < eff_r2) {
                        if (sp < 48u) { stack[sp] = w1; sp += 1u; }
                    }
                }
            }
        }
    } else if (hlay.col_hash_mask == 0u) {
        for (var ti = 0u; ti < ccfg.n_col_tris; ti++) {
            acc = test_dat_col_tri(ti, xr, rq, acc);
        }
    } else {
        let inv_c = bitcast<f32>(hlay.col_inv_cell_bits);
        let base_pad = select(ccfg.body_radius + 0.008, ccfg.body_radius + 0.016, ccfg.off_col_cands != 0u);
        if (rq <= base_pad) {
            let cell = vec3<i32>(floor(xr * inv_c));
            let h = hash_col_cell(cell.x, cell.y, cell.z);
            let start = atomicLoad(&hash_buf[hlay.off_col_hash + h]);
            let end = atomicLoad(&hash_buf[hlay.off_col_hash + h + 1u]);
            for (var s = start; s < end; s++) {
                let ti = atomicLoad(&hash_buf[hlay.off_col_buckets + s]);
                acc = test_dat_col_tri(ti, xr, rq, acc);
            }
        } else {
            let extra = vec3<f32>(rq - base_pad);
            let c0 = vec3<i32>(floor(xr * inv_c));
            let cmin = max(vec3<i32>(floor((xr - extra) * inv_c)), c0 - vec3<i32>(1));
            let cmax = min(vec3<i32>(floor((xr + extra) * inv_c)), c0 + vec3<i32>(1));
            for (var cx = cmin.x; cx <= cmax.x; cx++) {
                for (var cy = cmin.y; cy <= cmax.y; cy++) {
                    for (var cz = cmin.z; cz <= cmax.z; cz++) {
                        let h = hash_col_cell(cx, cy, cz);
                        let start = atomicLoad(&hash_buf[hlay.off_col_hash + h]);
                        let end = atomicLoad(&hash_buf[hlay.off_col_hash + h + 1u]);
                        for (var s = start; s < end; s++) {
                            let ti = atomicLoad(&hash_buf[hlay.off_col_buckets + s]);
                            acc = test_dat_col_tri(ti, xr, rq, acc);
                        }
                    }
                }
            }
        }
    }

    var dx = dat_project_col_slot(acc.s0, dx0);
    dx = dat_project_col_slot(acc.s1, dx);
    dx = dat_project_col_slot(acc.s2, dx);
    let diff = dx - dx0;
    if (dot(diff, diff) > 0.0) {
        state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
        pos[i] = vec4<f32>(xr + dx, pos_w);
    }
}

@compute @workgroup_size(64)
fn dat_apply(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = ccfg.n_verts;
    if (i >= n) { return; }
    let t = bitcast<f32>(atomicExchange(&hash_buf[hlay.off_dat + i], 0x3f800000u));
    let x = pos[i];
    if (x.w <= 0.0) { return; }
    var dx = state_buf[4u * n + i].xyz * t;
    let l = length(dx);
    if (l > ccfg.iso_bound) {
        dx = dx * (ccfg.iso_bound / l);
    }
    state_buf[4u * n + i] = vec4<f32>(dx, 0.0);
    pos[i] = vec4<f32>(state_buf[n + i].xyz + dx, x.w);
}
