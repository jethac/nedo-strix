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
}

// Binding layout (8 storage buffers <= WebGPU baseline):
//   0: ccfg (uniform)
//   1: hlay (uniform)
//   2: pos (rw, vec4: xyz, inv_mass)
//   3: state_buf (rw, 5*N: xt, xref, vel, y_pred, dx)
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
    _pad0: u32,
    _pad1: u32,
}

const VT_GRAD_SCALE: f32 = 65536.0;
const VT_GRAD_INV_SCALE: f32 = 1.0 / 65536.0;
const VT_GRAD_CLAMP: f32 = 4096.0;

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

fn lin_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 64u;
}

fn hash_cell(cx: i32, cy: i32, cz: i32) -> u32 {
    let hx = bitcast<u32>(cx) * 73856093u;
    let hy = bitcast<u32>(cy) * 19349663u;
    let hz = bitcast<u32>(cz) * 83492791u;
    return (hx ^ hy ^ hz) & ccfg.hash_mask;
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

@compute @workgroup_size(64)
fn eval_constraints_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = ccfg.n_verts;
    if (i >= n || pos[i].w <= 0.0) { return; }

    let c0 = topo[hlay.off_vc_off + i];
    let c1 = topo[hlay.off_vc_off + i + 1u];
    if (c0 == c1) { return; }

    var g_acc = vec3<f32>(0.0);
    for (var k = c0; k < c1; k++) {
        let item = topo[hlay.off_vc_items + k];
        let kind = item >> 30u;
        let slot = (item >> 27u) & 7u;
        let idx = item & 0x07ffffffu;

        if (kind == 0u) {
            // Spring: 2 vec4s at idx * 2
            // s0 = (a_bits, b_bits, rest_len, stiffness), s1 = (damping, 0, 0, 0)
            let base = idx * 2u;
            let s0 = cons_buf[base];
            let s1 = cons_buf[base + 1u];
            let ia = bitcast<u32>(s0.x);
            let ib = bitcast<u32>(s0.y);
            let pa = pos[ia].xyz;
            let pb = pos[ib].xyz;
            let d = pa - pb;
            let vrel = ((pa - state_buf[ia].xyz) - (pb - state_buf[ib].xyz)) * ccfg.inv_h;
            let rest_len = s0.z;
            let stiff = s0.w;
            let damp = s1.x;
            var g_a = vec3<f32>(0.0);
            if (rest_len <= 1.0e-9) {
                g_a = stiff * d + damp * vrel;
            } else {
                let len = length(d);
                if (len > 1.0e-8) {
                    let dir = d / len;
                    g_a = (stiff * (len - rest_len) + damp * dot(vrel, dir)) * dir;
                }
            }
            if (slot == 0u) {
                g_acc = g_acc + g_a;
            } else {
                g_acc = g_acc - g_a;
            }
        } else if (kind == 1u) {
            // Barycentric seam: 5 vec4s at hlay.off_seams + idx * 5
            // s0 = (a0, a1, a2, b0) [u32 bits]
            // s1 = (b1, b2, rest_len, stiffness)
            // s2 = (wa0, wa1, wa2, damping)
            // s3 = (wb0, wb1, wb2, ramp_start)
            // s4 = (ramp_duration, 0, 0, 0)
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

            let pa = wa.x * pos[a0].xyz + wa.y * pos[a1].xyz + wa.z * pos[a2].xyz;
            let pb = wb.x * pos[b0].xyz + wb.y * pos[b1].xyz + wb.z * pos[b2].xyz;
            let pta = wa.x * state_buf[a0].xyz + wa.y * state_buf[a1].xyz + wa.z * state_buf[a2].xyz;
            let ptb = wb.x * state_buf[b0].xyz + wb.y * state_buf[b1].xyz + wb.z * state_buf[b2].xyz;
            let d = pa - pb;
            let vrel = ((pa - pta) - (pb - ptb)) * ccfg.inv_h;
            let rest_len = s1.z;
            var g_pa = vec3<f32>(0.0);
            if (rest_len <= 1.0e-9) {
                g_pa = stiff * d + damp * vrel;
            } else {
                let len = length(d);
                if (len > 1.0e-8) {
                    let dir = d / len;
                    g_pa = (stiff * (len - rest_len) + damp * dot(vrel, dir)) * dir;
                }
            }
            var w = 0.0;
            if (slot == 0u) { w = wa.x; }
            else if (slot == 1u) { w = wa.y; }
            else if (slot == 2u) { w = wa.z; }
            else if (slot == 3u) { w = -wb.x; }
            else if (slot == 4u) { w = -wb.y; }
            else { w = -wb.z; }
            g_acc = g_acc + w * g_pa;
        } else {
            // Compliant attachment: 2 vec4s at hlay.off_attach + idx * 2
            let base = hlay.off_attach + idx * 2u;
            let a0 = cons_buf[base];
            let a1 = cons_buf[base + 1u];
            let rf = ramp_factor(ccfg.time_s, a1.y, a1.z);
            let stiff = a1.x * rf;
            if (stiff > 0.0) {
                g_acc = g_acc + stiff * (pos[i].xyz - a0.xyz);
            }
        }
    }

    vecs[i] = vec4<f32>(vecs[i].xyz + g_acc, vecs[i].w);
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
    }
    if (i < ccfg.n_verts) {
        atomicStore(&hash_buf[hlay.off_dat + i], 0x3f800000u); // 1.0f
        let gbase = hlay.off_vt_grad + i * 3u;
        atomicStore(&hash_buf[gbase], 0u);
        atomicStore(&hash_buf[gbase + 1u], 0u);
        atomicStore(&hash_buf[gbase + 2u], 0u);
    }
}

@compute @workgroup_size(64)
fn hash_insert_cloth_tris(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let ti = lin_id(gid, nwg);
    if (ti >= ccfg.n_tris || ccfg.self_contact == 0u) { return; }
    let t = cloth_tris[ti];
    let n = ccfg.n_verts;
    let a = state_buf[n + t.x].xyz; // xref
    let b = state_buf[n + t.y].xyz;
    let c = state_buf[n + t.z].xyz;
    let pad = vec3<f32>(ccfg.query_radius);
    let lo = min(a, min(b, c)) - pad;
    let hi = max(a, max(b, c)) + pad;
    let cmin = vec3<i32>(floor(lo * ccfg.inv_cell));
    let cmax = min(vec3<i32>(floor(hi * ccfg.inv_cell)), cmin + vec3<i32>(3));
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
    let v = lin_id(gid, nwg);
    let n = ccfg.n_verts;
    if (v >= n || ccfg.self_contact == 0u) { return; }
    let pv = state_buf[n + v].xyz; // xref
    let cell = vec3<i32>(floor(pv * ccfg.inv_cell));
    let h = hash_cell(cell.x, cell.y, cell.z);
    let cnt = min(atomicLoad(&hash_buf[h]), ccfg.bucket_cap);
    let rq2 = ccfg.query_radius * ccfg.query_radius;
    for (var s = 0u; s < cnt; s++) {
        let ti = atomicLoad(&hash_buf[hlay.off_buckets + h * ccfg.bucket_cap + s]);
        let t = cloth_tris[ti];
        // Skip self-incident triangles
        if (t.x == v || t.y == v || t.z == v) { continue; }
        let a = state_buf[n + t.x].xyz;
        let b = state_buf[n + t.y].xyz;
        let c = state_buf[n + t.z].xyz;
        let lo = min(a, min(b, c));
        let hi = max(a, max(b, c));
        let gap = max(max(lo - pv, pv - hi), vec3<f32>(0.0));
        if (dot(gap, gap) > rq2) { continue; }
        let ct = closest_on_tri(pv, a, b, c);
        let d = pv - ct.p;
        if (dot(d, d) <= rq2) {
            let pid = atomicAdd(&hash_buf[hlay.off_pairs], 1u);
            if (pid < ccfg.max_vt_pairs) {
                atomicStore(&hash_buf[hlay.off_pairs + 2u + pid * 2u], v);
                atomicStore(&hash_buf[hlay.off_pairs + 2u + pid * 2u + 1u], ti);
            }
        }
    }
}

// ---------- VT Cloth Self-Contact Repulsion + Friction Gradient ----------

fn scatter_vt_grad(v: u32, g: vec3<f32>) {
    if (pos[v].w <= 0.0) { return; }
    let gc = clamp(g, vec3<f32>(-VT_GRAD_CLAMP), vec3<f32>(VT_GRAD_CLAMP));
    let qx = bitcast<u32>(i32(round(gc.x * VT_GRAD_SCALE)));
    let qy = bitcast<u32>(i32(round(gc.y * VT_GRAD_SCALE)));
    let qz = bitcast<u32>(i32(round(gc.z * VT_GRAD_SCALE)));
    let base = hlay.off_vt_grad + v * 3u;
    atomicAdd(&hash_buf[base], qx);
    atomicAdd(&hash_buf[base + 1u], qy);
    atomicAdd(&hash_buf[base + 2u], qz);
}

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
    let r = 2.0 * ccfg.cloth_radius;
    if (d >= r) { return; }

    var nrm = vec3<f32>(0.0, 1.0, 0.0);
    if (d > 1.0e-7) {
        nrm = dv / d;
    } else {
        let f = cross(xb - xa, xc - xa);
        let fl = length(f);
        if (fl > 1.0e-12) { nrm = f / fl; }
    }
    let pen = r - d;
    let load = ccfg.cloth_k * (pen / max(r, 1.0e-6)) * pen;
    var gv = -load * nrm;
    if (ccfg.cloth_mu > 0.0) {
        let p_prev = ct.bary.x * state_buf[tri.x].xyz
            + ct.bary.y * state_buf[tri.y].xyz
            + ct.bary.z * state_buf[tri.z].xyz;
        let slip = (xv - state_buf[v].xyz) - (ct.p - p_prev);
        gv = gv + c_friction_grad(slip, nrm, ccfg.cloth_mu * load, ccfg.friction_eps_h);
    }

    scatter_vt_grad(v, gv);
    scatter_vt_grad(tri.x, -ct.bary.x * gv);
    scatter_vt_grad(tri.y, -ct.bary.y * gv);
    scatter_vt_grad(tri.z, -ct.bary.z * gv);
}

@compute @workgroup_size(64)
fn apply_vt_contact_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    if (i >= ccfg.n_verts) { return; }
    let base = hlay.off_vt_grad + i * 3u;
    let qx = bitcast<i32>(atomicExchange(&hash_buf[base], 0u));
    let qy = bitcast<i32>(atomicExchange(&hash_buf[base + 1u], 0u));
    let qz = bitcast<i32>(atomicExchange(&hash_buf[base + 2u], 0u));
    if (pos[i].w <= 0.0 || (qx == 0 && qy == 0 && qz == 0)) { return; }
    let g = vec3<f32>(f32(qx), f32(qy), f32(qz)) * VT_GRAD_INV_SCALE;
    vecs[i] = vec4<f32>(vecs[i].xyz + g, vecs[i].w);
}

// ---------- Body Collider Contact Gradient (per cloth vertex) ----------

@compute @workgroup_size(64)
fn eval_body_contact_grad(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = ccfg.n_verts;
    if (i >= n || ccfg.n_col_tris == 0u || pos[i].w <= 0.0) { return; }
    let x = pos[i].xyz;
    let xt = state_buf[i].xyz;
    let r = ccfg.body_radius;
    let r2 = r * r;

    var best_d = 1.0e30;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_p = vec3<f32>(0.0);
    var best_pt = vec3<f32>(0.0);
    var hit = false;

    for (var ti = 0u; ti < ccfg.n_col_tris; ti++) {
        let tri = col_data[hlay.off_col_tris + ti];
        let ia = bitcast<u32>(tri.x);
        let ib = bitcast<u32>(tri.y);
        let ic = bitcast<u32>(tri.z);
        let a = col_data[ia].xyz;
        let b = col_data[ib].xyz;
        let c = col_data[ic].xyz;
        let lo = min(a, min(b, c)) - vec3<f32>(r);
        let hi = max(a, max(b, c)) + vec3<f32>(r);
        if (any(x < lo) || any(x > hi)) { continue; }
        let ct = closest_on_tri(x, a, b, c);
        let dv = x - ct.p;
        let d2 = dot(dv, dv);
        if (d2 >= r2) { continue; }
        let d = sqrt(d2);
        let face = normalize(cross(b - a, c - a));
        var nrm = face;
        if (d > 1.0e-9) {
            nrm = dv / d;
            if (dot(nrm, face) < 0.0) { nrm = -nrm; }
        }
        let sd = dot(nrm, dv);
        if (sd < best_d) {
            best_d = sd;
            best_n = nrm;
            best_p = ct.p;
            let pa = col_data[hlay.off_col_prev + ia].xyz;
            let pb = col_data[hlay.off_col_prev + ib].xyz;
            let pc = col_data[hlay.off_col_prev + ic].xyz;
            best_pt = pa * ct.bary.x + pb * ct.bary.y + pc * ct.bary.z;
            hit = true;
        }
    }

    if (hit && best_d < r) {
        let pen = r - best_d;
        // C^1 contact barrier + linear floor so thin body shells resist fast approach
        let load = ccfg.body_k * pen * (0.5 + pen / max(r, 1.0e-6));
        let rel_disp = (x - xt) - (best_p - best_pt);
        let vn = dot(rel_disp, best_n) * ccfg.inv_h;
        // Normal contact damping opposing inward velocity (prevents contact bounce)
        let damp_n = select(0.0, -0.02 * ccfg.body_k * vn * (pen / max(r, 1.0e-6)), vn < 0.0);
        var g = -(load + damp_n) * best_n;
        if (ccfg.body_mu > 0.0) {
            g = g + c_friction_grad(rel_disp, best_n, ccfg.body_mu * load, ccfg.friction_eps_h);
        }
        vecs[i] = vec4<f32>(vecs[i].xyz + g, vecs[i].w);
    }
}

// ---------- Divide and Truncate (DAT) Separating-Plane Projection ----------

fn push_dat_t(v: u32, t: f32) {
    atomicMin(&hash_buf[hlay.off_dat + v], bitcast<u32>(clamp(t, 0.0, 1.0)));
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
    let eps = 1.0e-6;
    if (d <= eps) { return; }
    let nrm = dv / d;

    let dxv = state_buf[4u * n + v].xyz;
    let dxa = state_buf[4u * n + tri.x].xyz;
    let dxb = state_buf[4u * n + tri.y].xyz;
    let dxc = state_buf[4u * n + tri.z].xyz;

    let move_v = max(0.0, -dot(nrm, dxv));
    let move_t = max(0.0, max(dot(nrm, dxa), max(dot(nrm, dxb), dot(nrm, dxc))));
    let denom = move_v + move_t;
    if (denom <= 1.0e-12) { return; }

    let ratio = clamp(move_v / denom, 0.05, 0.95);
    let allow_v = ccfg.dat_gamma * d * ratio;
    let allow_t = ccfg.dat_gamma * d * (1.0 - ratio);

    if (move_v > allow_v) {
        push_dat_t(v, allow_v / move_v);
    }
    let ma = dot(nrm, dxa);
    if (ma > allow_t) { push_dat_t(tri.x, allow_t / ma); }
    let mb = dot(nrm, dxb);
    if (mb > allow_t) { push_dat_t(tri.y, allow_t / mb); }
    let mc = dot(nrm, dxc);
    if (mc > allow_t) { push_dat_t(tri.z, allow_t / mc); }
}

@compute @workgroup_size(64)
fn dat_col_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = lin_id(gid, nwg);
    let n = ccfg.n_verts;
    if (i >= n || ccfg.n_col_tris == 0u || ccfg.enable_dat == 0u || pos[i].w <= 0.0) { return; }
    let xr = state_buf[n + i].xyz;
    let dx = state_buf[4u * n + i].xyz;
    let dx_len = length(dx);
    if (dx_len <= 1.0e-12) { return; }
    let rq = ccfg.body_radius + dx_len + 0.005;

    for (var ti = 0u; ti < ccfg.n_col_tris; ti++) {
        let tri = col_data[hlay.off_col_tris + ti];
        let a = col_data[bitcast<u32>(tri.x)].xyz;
        let b = col_data[bitcast<u32>(tri.y)].xyz;
        let c = col_data[bitcast<u32>(tri.z)].xyz;
        let lo = min(a, min(b, c)) - vec3<f32>(rq);
        let hi = max(a, max(b, c)) + vec3<f32>(rq);
        if (any(xr < lo) || any(xr > hi)) { continue; }
        let ct = closest_on_tri(xr, a, b, c);
        let dv = xr - ct.p;
        let d = length(dv);
        if (d <= 1.0e-6) { continue; }
        let face = normalize(cross(b - a, c - a));
        var nrm = dv / d;
        if (dot(nrm, face) < 0.0) {
            // Already on interior side: block any further inward motion along -face
            let inward = -dot(face, dx);
            if (inward > 0.0) {
                push_dat_t(i, 0.0);
            }
            continue;
        }
        let approach = -dot(nrm, dx);
        let clearance = max(d - 0.5 * ccfg.body_radius, 0.0);
        let allow = ccfg.dat_gamma * clearance;
        if (approach > allow) {
            push_dat_t(i, allow / approach);
        }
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
