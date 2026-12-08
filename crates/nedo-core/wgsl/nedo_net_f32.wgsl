// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
// Portable FP32 fallback NeDO network pipeline (B = 16 vertices per workgroup,
// works on any WebGPU / Vulkan / DX12 / Metal adapter without SHADER_F16 or SUBGROUP).

struct NedoParams {
    n_verts: u32,
    n_parts: u32,
    v_off_f16: u32,
    graph_nbr_off: u32,
    pool_scale: f32,
    initial_log_scale: f32,
    max_log_scale: f32,
    _pad: u32,
}

const NEDO_W: u32 = 96u;
const NEDO_B: u32 = 16u;
const NEDO_G: u32 = 4u;
const NEDO_POOL_BUCKETS: u32 = 16u;
const NEDO_TINY: f32 = 1.1754944e-38;
const NEDO_LN_EPS: f32 = 1.0e-5;
const NEDO_MIN_LOG_SCALE: f32 = -20.0;

const OFF_W1: u32 = 0u;
const OFF_W2: u32 = 1536u;
const OFF_WP: u32 = 10752u;
const OFF_W3: u32 = 19968u;
const OFF_W4: u32 = 56832u;
const OFF_WD1: u32 = 93696u;
const OFF_WD2: u32 = 102912u;
const OFF_WS1: u32 = 104448u;
const OFF_WS2: u32 = 113664u;

const OFF_B1: u32 = 0u;
const OFF_B2: u32 = 96u;
const OFF_N1_G: u32 = 192u;
const OFF_N1_B: u32 = 288u;
const OFF_BP: u32 = 384u;
const OFF_N2_G: u32 = 480u;
const OFF_N2_B: u32 = 576u;
const OFF_B3: u32 = 672u;
const OFF_B4: u32 = 1056u;
const OFF_OUT_G: u32 = 1152u;
const OFF_OUT_B: u32 = 1248u;
const OFF_BD1: u32 = 1344u;
const OFF_BD2: u32 = 1440u;
const OFF_BS1: u32 = 1456u;
const OFF_BS2: u32 = 1552u;

const META_PEAK: u32 = 0u;
const META_SUMSQ: u32 = 64u;
const META_FREE: u32 = 128u;
const META_LOG_SCALE: u32 = 192u;

@group(0) @binding(0) var<uniform> params: NedoParams;
@group(0) @binding(1) var<storage, read> w_f32: array<f32>;
@group(0) @binding(2) var<storage, read> w_vec: array<f32>;
@group(0) @binding(3) var<storage, read> graph: array<u32>;
@group(0) @binding(4) var<storage, read_write> vecs: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> hv_f32: array<f32>;
@group(0) @binding(6) var<storage, read_write> nedo_meta: array<f32>;
@group(0) @binding(7) var<storage, read_write> pool: array<atomic<i32>>;

fn safe_tanh(x: f32) -> f32 { return tanh(clamp(x, -20.0, 20.0)); }
fn soft_clip(v: f32) -> f32 { return 10.0 * safe_tanh(v * 0.1); }
fn silu4(x: vec4<f32>) -> vec4<f32> {
    return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0))));
}
fn erf_f32(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}
fn gelu4(x: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        0.5 * x.x * (1.0 + erf_f32(x.x * 0.70710678)),
        0.5 * x.y * (1.0 + erf_f32(x.y * 0.70710678)),
        0.5 * x.z * (1.0 + erf_f32(x.z * 0.70710678)),
        0.5 * x.w * (1.0 + erf_f32(x.w * 0.70710678)),
    );
}

var<workgroup> r_pk: array<f32, 64>;
var<workgroup> r_sq: array<f32, 64>;
var<workgroup> r_fr: array<f32, 64>;

@compute @workgroup_size(64)
fn nedo_reduce(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let pid = wid.x;
    let n = params.n_verts;
    let stride = params.n_parts * 64u;
    if (pid == 0u) {
        let plen = NEDO_POOL_BUCKETS * NEDO_W;
        for (var idx = li; idx < plen; idx += 64u) { atomicStore(&pool[idx], 0i); }
    }
    var peak = 0.0;
    var free_cnt = 0.0;
    for (var i = pid * 64u + li; i < n; i += stride) {
        let g = vecs[i];
        let is_free = g.w > 0.5;
        let raw = select(vec3<f32>(0.0), clamp(g.xyz, vec3<f32>(-1.0e18), vec3<f32>(1.0e18)), is_free);
        vecs[n + i] = vec4<f32>(raw, select(0.0, 1.0, is_free));
        if (is_free) {
            let a = abs(raw);
            peak = max(peak, max(a.x, max(a.y, a.z)));
            free_cnt = free_cnt + 1.0;
        }
    }
    r_pk[li] = peak;
    r_fr[li] = free_cnt;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) {
            r_pk[li] = max(r_pk[li], r_pk[li + s]);
            r_fr[li] = r_fr[li] + r_fr[li + s];
        }
        workgroupBarrier();
    }
    let wg_peak = r_pk[0];
    let inv_peak = select(1.0, 1.0 / wg_peak, wg_peak > 0.0);
    var sq = 0.0;
    for (var i = pid * 64u + li; i < n; i += stride) {
        let r = vecs[n + i];
        if (r.w > 0.5) {
            let s = r.xyz * inv_peak;
            sq = sq + dot(s, s);
        }
    }
    r_sq[li] = sq;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) { r_sq[li] = r_sq[li] + r_sq[li + s]; }
        workgroupBarrier();
    }
    if (li == 0u) {
        nedo_meta[META_PEAK + pid] = wg_peak;
        nedo_meta[META_SUMSQ + pid] = r_sq[0];
        nedo_meta[META_FREE + pid] = r_fr[0];
    }
}

var<workgroup> smem_in: array<vec4<f32>, 36>;
var<workgroup> smem_a: array<vec4<f32>, 384>;
var<workgroup> smem_mid: array<vec4<f32>, 384>;
var<workgroup> smem_r0: array<vec4<f32>, 96>;
var<workgroup> smem_s1: array<f32, 96>;
var<workgroup> smem_s2: array<f32, 96>;
var<workgroup> smem_rms: f32;
var<workgroup> smem_step: vec3<f32>;

fn layer_norm4(x: vec4<f32>, g: f32, beta: f32, tid: u32) -> vec4<f32> {
    smem_r0[tid] = x;
    workgroupBarrier();
    if (tid < 32u) { smem_r0[tid] = smem_r0[tid] + smem_r0[tid + 32u] + smem_r0[tid + 64u]; }
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) { smem_r0[tid] = smem_r0[tid] + smem_r0[tid + s]; }
        workgroupBarrier();
    }
    let mean = smem_r0[0] * (1.0 / 96.0);
    workgroupBarrier();
    let d = x - mean;
    smem_r0[tid] = d * d;
    workgroupBarrier();
    if (tid < 32u) { smem_r0[tid] = smem_r0[tid] + smem_r0[tid + 32u] + smem_r0[tid + 64u]; }
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) { smem_r0[tid] = smem_r0[tid] + smem_r0[tid + s]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem_r0[0] * (1.0 / 96.0) + vec4<f32>(NEDO_LN_EPS));
    workgroupBarrier();
    return d * inv_std * g + vec4<f32>(beta);
}

@compute @workgroup_size(96)
fn nedo_encode(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let v0 = wg_linear * NEDO_B;
    let n = params.n_verts;
    var p_peak = 0.0; var p_sq = 0.0; var p_free = 0.0;
    if (tid < params.n_parts) {
        p_peak = nedo_meta[META_PEAK + tid];
        p_sq = nedo_meta[META_SUMSQ + tid];
        p_free = nedo_meta[META_FREE + tid];
    }
    smem_s1[tid] = p_peak;
    workgroupBarrier();
    if (tid < 32u) { smem_s1[tid] = max(smem_s1[tid], smem_s1[tid + 32u]); }
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) { smem_s1[tid] = max(smem_s1[tid], smem_s1[tid + s]); }
        workgroupBarrier();
    }
    let g_peak = smem_s1[0];
    workgroupBarrier();
    let ratio = select(0.0, p_peak / g_peak, g_peak > 0.0);
    smem_s1[tid] = p_sq * ratio * ratio;
    smem_s2[tid] = p_free;
    workgroupBarrier();
    if (tid < 32u) {
        smem_s1[tid] = smem_s1[tid] + smem_s1[tid + 32u];
        smem_s2[tid] = smem_s2[tid] + smem_s2[tid + 32u];
    }
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem_s1[tid] = smem_s1[tid] + smem_s1[tid + s];
            smem_s2[tid] = smem_s2[tid] + smem_s2[tid + s];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let denom = max(3.0 * smem_s2[0], 1.0);
        smem_rms = max(g_peak * sqrt(max(smem_s1[0] / denom, NEDO_TINY)), NEDO_TINY);
        let ls = vec3<f32>(nedo_meta[META_LOG_SCALE], nedo_meta[META_LOG_SCALE + 1u], nedo_meta[META_LOG_SCALE + 2u]);
        smem_step = max(exp(ls), vec3<f32>(NEDO_TINY));
    }
    workgroupBarrier();

    if (tid < NEDO_G) {
        let g = tid; let rms = smem_rms; let stp = smem_step;
        var sgn = vec3<f32>(1.0);
        if (params._pad != 0u) {
            let oct = params._pad - 1u;
            sgn = vec3<f32>(
                select(1.0, -1.0, (oct & 1u) != 0u),
                select(1.0, -1.0, (oct & 2u) != 0u),
                select(1.0, -1.0, (oct & 4u) != 0u),
            );
        }
        var f = array<vec4<f32>, 9>(
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
        );
        for (var l = 0u; l < 4u; l++) {
            let v = v0 + g * 4u + l;
            if (v < n) {
                let raw4 = vecs[n + v];
                let is_free = raw4.w > 0.5;
                let raw = raw4.xyz * sgn;
                let lg = select(vec3<f32>(0.0), vecs[2u * n + v].xyz * sgn, is_free);
                let lu = select(vec3<f32>(0.0), vecs[3u * n + v].xyz * sgn, is_free);
                f[0][l] = soft_clip(raw.x / rms); f[1][l] = soft_clip(raw.y / rms); f[2][l] = soft_clip(raw.z / rms);
                f[3][l] = soft_clip(lg.x / rms);  f[4][l] = soft_clip(lg.y / rms);  f[5][l] = soft_clip(lg.z / rms);
                f[6][l] = soft_clip(lu.x / stp.x); f[7][l] = soft_clip(lu.y / stp.y); f[8][l] = soft_clip(lu.z / stp.z);
            }
        }
        for (var k = 0u; k < 9u; k++) { smem_in[k * NEDO_G + g] = f[k]; }
    }
    workgroupBarrier();

    let b1 = vec4<f32>(w_vec[OFF_B1 + tid]);
    var z0 = b1; var z1 = b1; var z2 = b1; var z3 = b1;
    for (var k = 0u; k < 9u; k++) {
        let w = vec4<f32>(w_f32[OFF_W1 + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        z0 = fma(smem_in[bk + 0u], w, z0); z1 = fma(smem_in[bk + 1u], w, z1);
        z2 = fma(smem_in[bk + 2u], w, z2); z3 = fma(smem_in[bk + 3u], w, z3);
    }
    let bt = tid * NEDO_G;
    smem_a[bt + 0u] = silu4(z0); smem_a[bt + 1u] = silu4(z1);
    smem_a[bt + 2u] = silu4(z2); smem_a[bt + 3u] = silu4(z3);
    workgroupBarrier();

    let b2 = vec4<f32>(w_vec[OFF_B2 + tid]);
    var h0 = b2; var h1 = b2; var h2 = b2; var h3 = b2;
    for (var k = 0u; k < NEDO_W; k++) {
        let w = vec4<f32>(w_f32[OFF_W2 + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        h0 = fma(smem_a[bk + 0u], w, h0); h1 = fma(smem_a[bk + 1u], w, h1);
        h2 = fma(smem_a[bk + 2u], w, h2); h3 = fma(smem_a[bk + 3u], w, h3);
    }
    var h_arr = array<vec4<f32>, 4>(h0, h1, h2, h3);
    let v_off = params.v_off_f16;
    let g1 = w_vec[OFF_N1_G + tid]; let beta1 = w_vec[OFF_N1_B + tid];
    for (var g = 0u; g < NEDO_G; g++) {
        let vg = v0 + g * 4u;
        let hv = h_arr[g];
        if (vg + 0u < n) { hv_f32[(vg + 0u) * NEDO_W + tid] = hv.x; }
        if (vg + 1u < n) { hv_f32[(vg + 1u) * NEDO_W + tid] = hv.y; }
        if (vg + 2u < n) { hv_f32[(vg + 2u) * NEDO_W + tid] = hv.z; }
        if (vg + 3u < n) { hv_f32[(vg + 3u) * NEDO_W + tid] = hv.w; }
        let vn = layer_norm4(hv, g1, beta1, tid);
        if (vg + 0u < n) { hv_f32[v_off + (vg + 0u) * NEDO_W + tid] = vn.x; }
        if (vg + 1u < n) { hv_f32[v_off + (vg + 1u) * NEDO_W + tid] = vn.y; }
        if (vg + 2u < n) { hv_f32[v_off + (vg + 2u) * NEDO_W + tid] = vn.z; }
        if (vg + 3u < n) { hv_f32[v_off + (vg + 3u) * NEDO_W + tid] = vn.w; }
    }
}

@compute @workgroup_size(96)
fn nedo_update(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let v0 = wg_linear * NEDO_B;
    let n = params.n_verts;
    let v_off = params.v_off_f16;
    let nbr_off = params.graph_nbr_off;
    let bt = tid * NEDO_G;

    var h0_arr = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var g = 0u; g < NEDO_G; g++) {
        var mv = vec4<f32>(0.0); var hv = vec4<f32>(0.0);
        for (var l = 0u; l < 4u; l++) {
            let v = v0 + g * 4u + l;
            if (v < n) {
                hv[l] = hv_f32[v * NEDO_W + tid];
                let s0 = graph[v]; let s1 = graph[v + 1u];
                let deg = max(s1 - s0, 1u);
                var acc = 0.0;
                for (var e = s0; e < s1; e++) { acc = acc + hv_f32[v_off + graph[nbr_off + e] * NEDO_W + tid]; }
                mv[l] = acc / f32(deg);
            }
        }
        h0_arr[g] = hv; smem_a[bt + g] = mv;
    }
    workgroupBarrier();

    let bp = vec4<f32>(w_vec[OFF_BP + tid]);
    var h0 = h0_arr[0] + bp; var h1 = h0_arr[1] + bp;
    var h2 = h0_arr[2] + bp; var h3 = h0_arr[3] + bp;
    for (var k = 0u; k < NEDO_W; k++) {
        let w = vec4<f32>(w_f32[OFF_WP + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        h0 = fma(smem_a[bk + 0u], w, h0); h1 = fma(smem_a[bk + 1u], w, h1);
        h2 = fma(smem_a[bk + 2u], w, h2); h3 = fma(smem_a[bk + 3u], w, h3);
    }
    workgroupBarrier();

    let g2 = w_vec[OFF_N2_G + tid]; let beta2 = w_vec[OFF_N2_B + tid];
    smem_a[bt + 0u] = layer_norm4(h0, g2, beta2, tid);
    smem_a[bt + 1u] = layer_norm4(h1, g2, beta2, tid);
    smem_a[bt + 2u] = layer_norm4(h2, g2, beta2, tid);
    smem_a[bt + 3u] = layer_norm4(h3, g2, beta2, tid);
    workgroupBarrier();

    let b4 = vec4<f32>(w_vec[OFF_B4 + tid]);
    h0 = h0 + b4; h1 = h1 + b4; h2 = h2 + b4; h3 = h3 + b4;
    for (var q = 0u; q < 4u; q++) {
        let out_ch = q * NEDO_W + tid;
        let b3 = vec4<f32>(w_vec[OFF_B3 + out_ch]);
        var m0 = b3; var m1 = b3; var m2 = b3; var m3 = b3;
        for (var k = 0u; k < NEDO_W; k++) {
            let w = vec4<f32>(w_f32[OFF_W3 + k * 384u + out_ch]);
            let bk = k * NEDO_G;
            m0 = fma(smem_a[bk + 0u], w, m0); m1 = fma(smem_a[bk + 1u], w, m1);
            m2 = fma(smem_a[bk + 2u], w, m2); m3 = fma(smem_a[bk + 3u], w, m3);
        }
        smem_mid[bt + 0u] = gelu4(m0); smem_mid[bt + 1u] = gelu4(m1);
        smem_mid[bt + 2u] = gelu4(m2); smem_mid[bt + 3u] = gelu4(m3);
        workgroupBarrier();
        let w4_q = OFF_W4 + q * NEDO_W * NEDO_W;
        for (var k = 0u; k < NEDO_W; k++) {
            let w = vec4<f32>(w_f32[w4_q + k * NEDO_W + tid]);
            let bk = k * NEDO_G;
            h0 = fma(smem_mid[bk + 0u], w, h0); h1 = fma(smem_mid[bk + 1u], w, h1);
            h2 = fma(smem_mid[bk + 2u], w, h2); h3 = fma(smem_mid[bk + 3u], w, h3);
        }
        workgroupBarrier();
    }

    let g_out = w_vec[OFF_OUT_G + tid]; let b_out = w_vec[OFF_OUT_B + tid];
    var o_arr = array<vec4<f32>, 4>(
        layer_norm4(h0, g_out, b_out, tid), layer_norm4(h1, g_out, b_out, tid),
        layer_norm4(h2, g_out, b_out, tid), layer_norm4(h3, g_out, b_out, tid),
    );
    var pool_sum = 0.0;
    for (var g = 0u; g < NEDO_G; g++) {
        let ov = o_arr[g]; smem_a[bt + g] = ov;
        let vg = v0 + g * 4u;
        if (vg + 0u < n) { pool_sum = pool_sum + ov.x; }
        if (vg + 1u < n) { pool_sum = pool_sum + ov.y; }
        if (vg + 2u < n) { pool_sum = pool_sum + ov.z; }
        if (vg + 3u < n) { pool_sum = pool_sum + ov.w; }
    }
    let bucket = wg_linear & (NEDO_POOL_BUCKETS - 1u);
    atomicAdd(&pool[bucket * NEDO_W + tid], i32(round(clamp(pool_sum, -256.0, 256.0) * params.pool_scale)));
    workgroupBarrier();

    let bd1 = vec4<f32>(w_vec[OFF_BD1 + tid]);
    var d0 = bd1; var d1 = bd1; var d2 = bd1; var d3 = bd1;
    for (var k = 0u; k < NEDO_W; k++) {
        let w = vec4<f32>(w_f32[OFF_WD1 + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        d0 = fma(smem_a[bk + 0u], w, d0); d1 = fma(smem_a[bk + 1u], w, d1);
        d2 = fma(smem_a[bk + 2u], w, d2); d3 = fma(smem_a[bk + 3u], w, d3);
    }
    workgroupBarrier();
    smem_a[bt + 0u] = silu4(d0); smem_a[bt + 1u] = silu4(d1);
    smem_a[bt + 2u] = silu4(d2); smem_a[bt + 3u] = silu4(d3);
    workgroupBarrier();

    if (tid < 12u) {
        let g = tid / 3u; let axis = tid % 3u;
        var out = vec4<f32>(w_vec[OFF_BD2 + axis]);
        for (var k = 0u; k < NEDO_W; k++) {
            out = fma(smem_a[k * NEDO_G + g], vec4<f32>(w_f32[OFF_WD2 + k * 16u + axis]), out);
        }
        smem_r0[tid] = tanh(clamp(out, vec4<f32>(-20.0), vec4<f32>(20.0)));
    }
    workgroupBarrier();
    if (tid < NEDO_B) {
        let v = v0 + tid;
        if (v < n) {
            let g = tid >> 2u; let l = tid & 3u;
            var d = vec3<f32>(smem_r0[g * 3u][l], smem_r0[g * 3u + 1u][l], smem_r0[g * 3u + 2u][l]);
            if (params._pad == 0u) {
                vecs[4u * n + v] = vec4<f32>(d, 0.0);
            } else {
                let oct = params._pad - 1u;
                let sgn = vec3<f32>(
                    select(1.0, -1.0, (oct & 1u) != 0u),
                    select(1.0, -1.0, (oct & 2u) != 0u),
                    select(1.0, -1.0, (oct & 4u) != 0u),
                );
                d = d * sgn * 0.125;
                if (oct == 0u) {
                    vecs[4u * n + v] = vec4<f32>(d, 0.0);
                } else {
                    vecs[4u * n + v] = vec4<f32>(vecs[4u * n + v].xyz + d, 0.0);
                }
            }
        }
    }
}

@compute @workgroup_size(96)
fn nedo_scale_step(@builtin(local_invocation_index) tid: u32) {
    var acc = 0.0;
    for (var b = 0u; b < NEDO_POOL_BUCKETS; b++) {
        acc = acc + f32(atomicLoad(&pool[b * NEDO_W + tid]));
        if (params._pad != 0u) {
            atomicStore(&pool[b * NEDO_W + tid], 0i);
        }
    }
    let denom = max(f32(params.n_verts), 1.0) * params.pool_scale;
    smem_s1[tid] = acc / denom;
    workgroupBarrier();
    var h = w_vec[OFF_BS1 + tid];
    for (var k = 0u; k < NEDO_W; k++) { h = fma(smem_s1[k], w_f32[OFF_WS1 + k * NEDO_W + tid], h); }
    smem_s2[tid] = h / (1.0 + exp(-clamp(h, -80.0, 80.0)));
    workgroupBarrier();
    if (tid < 3u) {
        var s = w_vec[OFF_BS2 + tid];
        for (var k = 0u; k < NEDO_W; k++) { s = fma(smem_s2[k], w_f32[OFF_WS2 + k * 16u + tid], s); }
        let ctrl = 2.0 * safe_tanh(s * 0.5) - 1.0;
        if (params._pad == 0u) {
            nedo_meta[META_LOG_SCALE + tid] = clamp(nedo_meta[META_LOG_SCALE + tid] + ctrl, NEDO_MIN_LOG_SCALE, params.max_log_scale);
        } else {
            smem_s1[tid] = ctrl;
        }
    }
    workgroupBarrier();
    if (params._pad != 0u && tid == 0u) {
        let c_iso = (smem_s1[0] + smem_s1[1] + smem_s1[2]) * (1.0 / 3.0) * 0.125;
        let oct = params._pad - 1u;
        let acc_c = select(nedo_meta[195u] + c_iso, c_iso, oct == 0u);
        if (oct == 7u) {
            let final_ls = clamp(nedo_meta[META_LOG_SCALE] + acc_c, NEDO_MIN_LOG_SCALE, params.max_log_scale);
            nedo_meta[META_LOG_SCALE] = final_ls;
            nedo_meta[META_LOG_SCALE + 1u] = final_ls;
            nedo_meta[META_LOG_SCALE + 2u] = final_ls;
            nedo_meta[195u] = 0.0;
        } else {
            nedo_meta[195u] = acc_c;
        }
    }
}
