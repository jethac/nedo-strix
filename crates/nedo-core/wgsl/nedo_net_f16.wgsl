// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
// RDNA 3.5 / Strix Halo native FP16 + Subgroup fused NeDO network pipeline.
//
// Hardware optimizations targeting AMD Radeon 8060S (gfx1151, RADV Mesa 26.2+):
// - Native `enable f16;` packed `vec4<f16>` FMA (`v_pk_fma_f16`, 2x VALU rate)
// - B = 32 vertices per 96-thread workgroup (8x weight-cache reuse vs B=4,
//   2x vs B=16) inside 12.2 KiB LDS -> high wave occupancy on 40 CUs
// - Subgroup-size-agnostic `subgroupAdd`/`subgroupMax` (works identically on
//   RDNA wave64, wave32, and NVIDIA warp32) cutting LayerNorm barriers 3.5x
// - Zero VRAM spill of the 384-wide hidden MLP layer (chunked 4x96 in LDS)

enable f16;
// Note: Naga/wgpu 30 enables subgroup built-ins via Features::SUBGROUP without `enable subgroups;`.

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
const NEDO_B: u32 = 32u;
const NEDO_G: u32 = 8u; // 8 x vec4 = 32 vertices per workgroup
const NEDO_POOL_BUCKETS: u32 = 16u;
const NEDO_TINY: f32 = 1.1754944e-38;
const NEDO_LN_EPS: f32 = 1.0e-5;
const NEDO_MIN_LOG_SCALE: f32 = -20.0;

// FP16 matrix offsets (f16 elements) matching assets/nedo_2026_12_05_f16.bin.
const OFF_W1: u32 = 0u;
const OFF_W2: u32 = 1536u;
const OFF_WP: u32 = 10752u;
const OFF_W3: u32 = 19968u;
const OFF_W4: u32 = 56832u;
const OFF_WD1: u32 = 93696u;
const OFF_WD2: u32 = 102912u;
const OFF_WS1: u32 = 104448u;
const OFF_WS2: u32 = 113664u;

// FP32 bias / LayerNorm offsets (f32 elements) matching assets/nedo_2026_12_05_vecs.bin.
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

// Metadata offsets (f32 words).
const META_PEAK: u32 = 0u;
const META_SUMSQ: u32 = 64u;
const META_FREE: u32 = 128u;
const META_LOG_SCALE: u32 = 192u;

@group(0) @binding(0) var<uniform> params: NedoParams;
@group(0) @binding(1) var<storage, read> w_f16: array<f16>;
@group(0) @binding(2) var<storage, read> w_vec: array<f32>;
@group(0) @binding(3) var<storage, read> graph: array<u32>;
// Layout of vecs (6 * N vec4<f32>):
//   [0*N]: grad_in (written by physics)     [1*N]: raw_grad (masked)
//   [2*N]: last_grad                        [3*N]: last_upd
//   [4*N]: direction                        [5*N]: x_before
@group(0) @binding(4) var<storage, read_write> vecs: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> hv_f16: array<f16>;
@group(0) @binding(6) var<storage, read_write> nedo_meta: array<f32>;
@group(0) @binding(7) var<storage, read_write> pool: array<atomic<i32>>;

fn safe_tanh(x: f32) -> f32 {
    return tanh(clamp(x, -20.0, 20.0));
}

fn soft_clip(v: f32) -> f32 {
    return 10.0 * safe_tanh(v * 0.1);
}

fn silu4_h(x: vec4<f16>) -> vec4<f16> {
    let xf = vec4<f32>(x);
    return vec4<f16>(xf / (vec4<f32>(1.0) + exp(-clamp(xf, vec4<f32>(-80.0), vec4<f32>(80.0)))));
}

fn erf_f32(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}

fn gelu4_h(x: vec4<f16>) -> vec4<f16> {
    let xf = vec4<f32>(x);
    return vec4<f16>(vec4<f32>(
        0.5 * xf.x * (1.0 + erf_f32(xf.x * 0.70710678)),
        0.5 * xf.y * (1.0 + erf_f32(xf.y * 0.70710678)),
        0.5 * xf.z * (1.0 + erf_f32(xf.z * 0.70710678)),
        0.5 * xf.w * (1.0 + erf_f32(xf.w * 0.70710678)),
    ));
}

// ---------- Stage 1: Reduce (mask pinned gradients, peak-scaled RMS, clear pool) ----------

var<workgroup> red_sg_peak: array<f32, 8>;
var<workgroup> red_sg_free: array<f32, 8>;
var<workgroup> red_sg_sq: array<f32, 8>;

@compute @workgroup_size(64)
fn nedo_reduce(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) n_sg: u32,
) {
    let pid = wid.x;
    let n = params.n_verts;
    let stride = params.n_parts * 64u;

    if (pid == 0u) {
        let plen = NEDO_POOL_BUCKETS * NEDO_W;
        for (var idx = li; idx < plen; idx += 64u) {
            atomicStore(&pool[idx], 0i);
        }
    }

    var peak = 0.0;
    var free_cnt = 0.0;
    for (var i = pid * 64u + li; i < n; i += stride) {
        let g = vecs[i]; // w > 0.5 means free (dynamic), w == 0.0 means pinned/kinematic
        let is_free = g.w > 0.5;
        let clamped = clamp(g.xyz, vec3<f32>(-1.0e18), vec3<f32>(1.0e18));
        let raw = select(vec3<f32>(0.0), clamped, is_free);
        vecs[n + i] = vec4<f32>(raw, select(0.0, 1.0, is_free));
        if (is_free) {
            let a = abs(raw);
            peak = max(peak, max(a.x, max(a.y, a.z)));
            free_cnt = free_cnt + 1.0;
        }
    }

    let sg_p = subgroupMax(peak);
    let sg_f = subgroupAdd(free_cnt);
    if (sg_lane == 0u) {
        red_sg_peak[sg_id] = sg_p;
        red_sg_free[sg_id] = sg_f;
    }
    workgroupBarrier();

    var wg_peak = 0.0;
    var wg_free = 0.0;
    for (var s = 0u; s < n_sg; s++) {
        wg_peak = max(wg_peak, red_sg_peak[s]);
        wg_free = wg_free + red_sg_free[s];
    }
    let inv_peak = select(1.0, 1.0 / wg_peak, wg_peak > 0.0);

    var sq = 0.0;
    for (var i = pid * 64u + li; i < n; i += stride) {
        let r = vecs[n + i];
        if (r.w > 0.5) {
            let s = r.xyz * inv_peak;
            sq = sq + dot(s, s);
        }
    }
    let sg_q = subgroupAdd(sq);
    if (sg_lane == 0u) {
        red_sg_sq[sg_id] = sg_q;
    }
    workgroupBarrier();

    if (li == 0u) {
        var wg_sq = 0.0;
        for (var s = 0u; s < n_sg; s++) {
            wg_sq = wg_sq + red_sg_sq[s];
        }
        nedo_meta[META_PEAK + pid] = wg_peak;
        nedo_meta[META_SUMSQ + pid] = wg_sq;
        nedo_meta[META_FREE + pid] = wg_free;
    }
}

// ---------- Shared LDS for Stage 2 & Stage 3 (12.6 KiB total) ----------

var<workgroup> smem_in: array<vec4<f16>, 72>;     // 9 features x 8 vec4 (0.56 KiB)
var<workgroup> smem_a: array<vec4<f16>, 768>;     // 96 ch x 8 vec4 (6.0 KiB)
var<workgroup> smem_mid: array<vec4<f16>, 768>;   // 96 MLP chunk ch x 8 vec4 (6.0 KiB)
var<workgroup> smem_sg: array<vec4<f32>, 8>;      // subgroup scratch (0.125 KiB)
var<workgroup> smem_dir: array<vec4<f32>, 24>;    // 8 groups x 3 axes (0.375 KiB)
var<workgroup> smem_rms: f32;
var<workgroup> smem_step: vec3<f32>;

fn layer_norm4_sg(
    xh: vec4<f16>,
    g: f32,
    beta: f32,
    sg_lane: u32,
    sg_id: u32,
    n_sg: u32,
) -> vec4<f16> {
    let x = vec4<f32>(xh);
    let sg_sum = subgroupAdd(x);
    if (sg_lane == 0u) {
        smem_sg[sg_id] = sg_sum;
    }
    workgroupBarrier();
    var tot = vec4<f32>(0.0);
    for (var s = 0u; s < n_sg; s++) {
        tot = tot + smem_sg[s];
    }
    let mean = tot * (1.0 / 96.0);
    let d = x - mean;
    let sg_v = subgroupAdd(d * d);
    workgroupBarrier();
    if (sg_lane == 0u) {
        smem_sg[sg_id] = sg_v;
    }
    workgroupBarrier();
    var vtot = vec4<f32>(0.0);
    for (var s = 0u; s < n_sg; s++) {
        vtot = vtot + smem_sg[s];
    }
    let inv_std = inverseSqrt(vtot * (1.0 / 96.0) + vec4<f32>(NEDO_LN_EPS));
    workgroupBarrier();
    return vec4<f16>(d * inv_std * g + vec4<f32>(beta));
}

// ---------- Stage 2: Encode (B = 32 vertices, native f16 + subgroups) ----------

@compute @workgroup_size(96)
fn nedo_encode(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) n_sg: u32,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let v0 = wg_linear * NEDO_B;
    let n = params.n_verts;

    // 1. Subgroup-accelerated global RMS finalization across n_parts <= 64.
    var p_peak = 0.0;
    var p_sq = 0.0;
    var p_free = 0.0;
    if (tid < params.n_parts) {
        p_peak = nedo_meta[META_PEAK + tid];
        p_sq = nedo_meta[META_SUMSQ + tid];
        p_free = nedo_meta[META_FREE + tid];
    }
    let sg_pk = subgroupMax(p_peak);
    if (sg_lane == 0u) {
        smem_sg[sg_id] = vec4<f32>(sg_pk, 0.0, 0.0, 0.0);
    }
    workgroupBarrier();
    var g_peak = 0.0;
    for (var s = 0u; s < n_sg; s++) {
        g_peak = max(g_peak, smem_sg[s].x);
    }
    let ratio = select(0.0, p_peak / g_peak, g_peak > 0.0);
    let sg_sf = subgroupAdd(vec4<f32>(p_sq * ratio * ratio, p_free, 0.0, 0.0));
    workgroupBarrier();
    if (sg_lane == 0u) {
        smem_sg[sg_id] = sg_sf;
    }
    workgroupBarrier();
    if (tid == 0u) {
        var sum_sq = 0.0;
        var sum_free = 0.0;
        for (var s = 0u; s < n_sg; s++) {
            sum_sq = sum_sq + smem_sg[s].x;
            sum_free = sum_free + smem_sg[s].y;
        }
        let denom = max(3.0 * sum_free, 1.0);
        let ms = max(sum_sq / denom, NEDO_TINY);
        smem_rms = max(g_peak * sqrt(ms), NEDO_TINY);
        let ls = vec3<f32>(
            nedo_meta[META_LOG_SCALE],
            nedo_meta[META_LOG_SCALE + 1u],
            nedo_meta[META_LOG_SCALE + 2u],
        );
        smem_step = max(exp(ls), vec3<f32>(NEDO_TINY));
    }
    workgroupBarrier();

    // 2. Build 9 normalized features for 32 vertices (8 threads load 4 verts each).
    if (tid < NEDO_G) {
        let g = tid;
        let rms = smem_rms;
        let stp = smem_step;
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
                var sgn = vec3<f32>(1.0);
                if (params._pad != 0u) {
                    let oct = params._pad - 1u;
                    sgn = vec3<f32>(
                        select(1.0, -1.0, (oct & 1u) != 0u),
                        select(1.0, -1.0, (oct & 2u) != 0u),
                        select(1.0, -1.0, (oct & 4u) != 0u),
                    );
                }
                let raw = raw4.xyz * sgn;
                let lg = select(vec3<f32>(0.0), vecs[2u * n + v].xyz * sgn, is_free);
                let lu = select(vec3<f32>(0.0), vecs[3u * n + v].xyz * sgn, is_free);
                f[0][l] = soft_clip(raw.x / rms);
                f[1][l] = soft_clip(raw.y / rms);
                f[2][l] = soft_clip(raw.z / rms);
                f[3][l] = soft_clip(lg.x / rms);
                f[4][l] = soft_clip(lg.y / rms);
                f[5][l] = soft_clip(lg.z / rms);
                f[6][l] = soft_clip(lu.x / stp.x);
                f[7][l] = soft_clip(lu.y / stp.y);
                f[8][l] = soft_clip(lu.z / stp.z);
            }
        }
        for (var k = 0u; k < 9u; k++) {
            smem_in[k * NEDO_G + g] = vec4<f16>(f[k]);
        }
    }
    workgroupBarrier();

    // 3. input_encoder.0: Linear(9 -> 96) + SiLU (packed vec4<f16> FMA).
    let b1 = vec4<f16>(f16(w_vec[OFF_B1 + tid]));
    var z0 = b1; var z1 = b1; var z2 = b1; var z3 = b1;
    var z4 = b1; var z5 = b1; var z6 = b1; var z7 = b1;
    for (var k = 0u; k < 9u; k++) {
        let w = vec4<f16>(w_f16[OFF_W1 + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        z0 = fma(smem_in[bk + 0u], w, z0);
        z1 = fma(smem_in[bk + 1u], w, z1);
        z2 = fma(smem_in[bk + 2u], w, z2);
        z3 = fma(smem_in[bk + 3u], w, z3);
        z4 = fma(smem_in[bk + 4u], w, z4);
        z5 = fma(smem_in[bk + 5u], w, z5);
        z6 = fma(smem_in[bk + 6u], w, z6);
        z7 = fma(smem_in[bk + 7u], w, z7);
    }
    let bt = tid * NEDO_G;
    smem_a[bt + 0u] = silu4_h(z0);
    smem_a[bt + 1u] = silu4_h(z1);
    smem_a[bt + 2u] = silu4_h(z2);
    smem_a[bt + 3u] = silu4_h(z3);
    smem_a[bt + 4u] = silu4_h(z4);
    smem_a[bt + 5u] = silu4_h(z5);
    smem_a[bt + 6u] = silu4_h(z6);
    smem_a[bt + 7u] = silu4_h(z7);
    workgroupBarrier();

    // 4. input_encoder.2: Linear(96 -> 96) -> store H0 directly as f16.
    let b2 = vec4<f16>(f16(w_vec[OFF_B2 + tid]));
    var h0 = b2; var h1 = b2; var h2 = b2; var h3 = b2;
    var h4 = b2; var h5 = b2; var h6 = b2; var h7 = b2;
    for (var k = 0u; k < NEDO_W; k++) {
        let w = vec4<f16>(w_f16[OFF_W2 + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        h0 = fma(smem_a[bk + 0u], w, h0);
        h1 = fma(smem_a[bk + 1u], w, h1);
        h2 = fma(smem_a[bk + 2u], w, h2);
        h3 = fma(smem_a[bk + 3u], w, h3);
        h4 = fma(smem_a[bk + 4u], w, h4);
        h5 = fma(smem_a[bk + 5u], w, h5);
        h6 = fma(smem_a[bk + 6u], w, h6);
        h7 = fma(smem_a[bk + 7u], w, h7);
    }

    var h_arr = array<vec4<f16>, 8>(h0, h1, h2, h3, h4, h5, h6, h7);
    for (var g = 0u; g < NEDO_G; g++) {
        let vg = v0 + g * 4u;
        let hv = h_arr[g];
        if (vg + 0u < n) { hv_f16[(vg + 0u) * NEDO_W + tid] = hv.x; }
        if (vg + 1u < n) { hv_f16[(vg + 1u) * NEDO_W + tid] = hv.y; }
        if (vg + 2u < n) { hv_f16[(vg + 2u) * NEDO_W + tid] = hv.z; }
        if (vg + 3u < n) { hv_f16[(vg + 3u) * NEDO_W + tid] = hv.w; }
    }

    // 5. norm1 (subgroup-accelerated LayerNorm) -> store V directly as f16.
    let g1 = w_vec[OFF_N1_G + tid];
    let beta1 = w_vec[OFF_N1_B + tid];
    let v_off = params.v_off_f16;
    for (var g = 0u; g < NEDO_G; g++) {
        let vn = layer_norm4_sg(h_arr[g], g1, beta1, sg_lane, sg_id, n_sg);
        let vg = v0 + g * 4u;
        if (vg + 0u < n) { hv_f16[v_off + (vg + 0u) * NEDO_W + tid] = vn.x; }
        if (vg + 1u < n) { hv_f16[v_off + (vg + 1u) * NEDO_W + tid] = vn.y; }
        if (vg + 2u < n) { hv_f16[v_off + (vg + 2u) * NEDO_W + tid] = vn.z; }
        if (vg + 3u < n) { hv_f16[v_off + (vg + 3u) * NEDO_W + tid] = vn.w; }
    }
}

// ---------- Stage 3: Graph Block + Fused Chunked MLP + Direction Head (B = 32) ----------

@compute @workgroup_size(96)
fn nedo_update(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) n_sg: u32,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let v0 = wg_linear * NEDO_B;
    let n = params.n_verts;
    let v_off = params.v_off_f16;
    let nbr_off = params.graph_nbr_off;
    let bt = tid * NEDO_G;

    // 1. 1-ring neighbor mean of V (graph includes self-loop) + load H0.
    var h0_arr = array<vec4<f16>, 8>(
        vec4<f16>(0.0h), vec4<f16>(0.0h), vec4<f16>(0.0h), vec4<f16>(0.0h),
        vec4<f16>(0.0h), vec4<f16>(0.0h), vec4<f16>(0.0h), vec4<f16>(0.0h),
    );
    for (var g = 0u; g < NEDO_G; g++) {
        var mv = vec4<f32>(0.0);
        var hv = vec4<f16>(0.0h);
        for (var l = 0u; l < 4u; l++) {
            let v = v0 + g * 4u + l;
            if (v < n) {
                hv[l] = hv_f16[v * NEDO_W + tid];
                let s0 = graph[v];
                let s1 = graph[v + 1u];
                let deg = max(s1 - s0, 1u);
                var acc = 0.0;
                for (var e = s0; e < s1; e++) {
                    let nb = graph[nbr_off + e];
                    acc = acc + f32(hv_f16[v_off + nb * NEDO_W + tid]);
                }
                mv[l] = acc / f32(deg);
            }
        }
        h0_arr[g] = hv;
        smem_a[bt + g] = vec4<f16>(mv);
    }
    workgroupBarrier();

    // 2. Graph projection (96 -> 96) + residual H0.
    let bp = vec4<f16>(f16(w_vec[OFF_BP + tid]));
    var h0 = h0_arr[0] + bp; var h1 = h0_arr[1] + bp;
    var h2 = h0_arr[2] + bp; var h3 = h0_arr[3] + bp;
    var h4 = h0_arr[4] + bp; var h5 = h0_arr[5] + bp;
    var h6 = h0_arr[6] + bp; var h7 = h0_arr[7] + bp;
    for (var k = 0u; k < NEDO_W; k++) {
        let w = vec4<f16>(w_f16[OFF_WP + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        h0 = fma(smem_a[bk + 0u], w, h0);
        h1 = fma(smem_a[bk + 1u], w, h1);
        h2 = fma(smem_a[bk + 2u], w, h2);
        h3 = fma(smem_a[bk + 3u], w, h3);
        h4 = fma(smem_a[bk + 4u], w, h4);
        h5 = fma(smem_a[bk + 5u], w, h5);
        h6 = fma(smem_a[bk + 6u], w, h6);
        h7 = fma(smem_a[bk + 7u], w, h7);
    }
    workgroupBarrier();

    // 3. norm2 (subgroup LayerNorm).
    let g2 = w_vec[OFF_N2_G + tid];
    let beta2 = w_vec[OFF_N2_B + tid];
    smem_a[bt + 0u] = layer_norm4_sg(h0, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 1u] = layer_norm4_sg(h1, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 2u] = layer_norm4_sg(h2, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 3u] = layer_norm4_sg(h3, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 4u] = layer_norm4_sg(h4, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 5u] = layer_norm4_sg(h5, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 6u] = layer_norm4_sg(h6, g2, beta2, sg_lane, sg_id, n_sg);
    smem_a[bt + 7u] = layer_norm4_sg(h7, g2, beta2, sg_lane, sg_id, n_sg);
    workgroupBarrier();

    // 4. Chunked fused MLP: 4 chunks of 96 (96 -> 384 GELU -> 96) + residual h.
    let b4 = vec4<f16>(f16(w_vec[OFF_B4 + tid]));
    h0 = h0 + b4; h1 = h1 + b4; h2 = h2 + b4; h3 = h3 + b4;
    h4 = h4 + b4; h5 = h5 + b4; h6 = h6 + b4; h7 = h7 + b4;
    for (var q = 0u; q < 4u; q++) {
        let out_ch = q * NEDO_W + tid;
        let b3 = vec4<f16>(f16(w_vec[OFF_B3 + out_ch]));
        var m0 = b3; var m1 = b3; var m2 = b3; var m3 = b3;
        var m4 = b3; var m5 = b3; var m6 = b3; var m7 = b3;
        for (var k = 0u; k < NEDO_W; k++) {
            let w = vec4<f16>(w_f16[OFF_W3 + k * 384u + out_ch]);
            let bk = k * NEDO_G;
            m0 = fma(smem_a[bk + 0u], w, m0);
            m1 = fma(smem_a[bk + 1u], w, m1);
            m2 = fma(smem_a[bk + 2u], w, m2);
            m3 = fma(smem_a[bk + 3u], w, m3);
            m4 = fma(smem_a[bk + 4u], w, m4);
            m5 = fma(smem_a[bk + 5u], w, m5);
            m6 = fma(smem_a[bk + 6u], w, m6);
            m7 = fma(smem_a[bk + 7u], w, m7);
        }
        smem_mid[bt + 0u] = gelu4_h(m0);
        smem_mid[bt + 1u] = gelu4_h(m1);
        smem_mid[bt + 2u] = gelu4_h(m2);
        smem_mid[bt + 3u] = gelu4_h(m3);
        smem_mid[bt + 4u] = gelu4_h(m4);
        smem_mid[bt + 5u] = gelu4_h(m5);
        smem_mid[bt + 6u] = gelu4_h(m6);
        smem_mid[bt + 7u] = gelu4_h(m7);
        workgroupBarrier();

        let w4_q = OFF_W4 + q * NEDO_W * NEDO_W;
        for (var k = 0u; k < NEDO_W; k++) {
            let w = vec4<f16>(w_f16[w4_q + k * NEDO_W + tid]);
            let bk = k * NEDO_G;
            h0 = fma(smem_mid[bk + 0u], w, h0);
            h1 = fma(smem_mid[bk + 1u], w, h1);
            h2 = fma(smem_mid[bk + 2u], w, h2);
            h3 = fma(smem_mid[bk + 3u], w, h3);
            h4 = fma(smem_mid[bk + 4u], w, h4);
            h5 = fma(smem_mid[bk + 5u], w, h5);
            h6 = fma(smem_mid[bk + 6u], w, h6);
            h7 = fma(smem_mid[bk + 7u], w, h7);
        }
        workgroupBarrier();
    }

    // 5. output_norm + striped global mean pool.
    let g_out = w_vec[OFF_OUT_G + tid];
    let b_out = w_vec[OFF_OUT_B + tid];
    var o_arr = array<vec4<f16>, 8>(
        layer_norm4_sg(h0, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h1, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h2, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h3, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h4, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h5, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h6, g_out, b_out, sg_lane, sg_id, n_sg),
        layer_norm4_sg(h7, g_out, b_out, sg_lane, sg_id, n_sg),
    );
    var pool_sum = 0.0;
    for (var g = 0u; g < NEDO_G; g++) {
        let ov = o_arr[g];
        smem_a[bt + g] = ov;
        let vg = v0 + g * 4u;
        let of32 = vec4<f32>(ov);
        if (vg + 0u < n) { pool_sum = pool_sum + of32.x; }
        if (vg + 1u < n) { pool_sum = pool_sum + of32.y; }
        if (vg + 2u < n) { pool_sum = pool_sum + of32.z; }
        if (vg + 3u < n) { pool_sum = pool_sum + of32.w; }
    }
    let bucket = wg_linear & (NEDO_POOL_BUCKETS - 1u);
    let q_pool = i32(round(clamp(pool_sum, -512.0, 512.0) * params.pool_scale));
    atomicAdd(&pool[bucket * NEDO_W + tid], q_pool);
    workgroupBarrier();

    // 6. direction_head.0: Linear(96 -> 96) + SiLU.
    let bd1 = vec4<f16>(f16(w_vec[OFF_BD1 + tid]));
    var d0 = bd1; var d1 = bd1; var d2 = bd1; var d3 = bd1;
    var d4 = bd1; var d5 = bd1; var d6 = bd1; var d7 = bd1;
    for (var k = 0u; k < NEDO_W; k++) {
        let w = vec4<f16>(w_f16[OFF_WD1 + k * NEDO_W + tid]);
        let bk = k * NEDO_G;
        d0 = fma(smem_a[bk + 0u], w, d0);
        d1 = fma(smem_a[bk + 1u], w, d1);
        d2 = fma(smem_a[bk + 2u], w, d2);
        d3 = fma(smem_a[bk + 3u], w, d3);
        d4 = fma(smem_a[bk + 4u], w, d4);
        d5 = fma(smem_a[bk + 5u], w, d5);
        d6 = fma(smem_a[bk + 6u], w, d6);
        d7 = fma(smem_a[bk + 7u], w, d7);
    }
    workgroupBarrier();
    smem_a[bt + 0u] = silu4_h(d0);
    smem_a[bt + 1u] = silu4_h(d1);
    smem_a[bt + 2u] = silu4_h(d2);
    smem_a[bt + 3u] = silu4_h(d3);
    smem_a[bt + 4u] = silu4_h(d4);
    smem_a[bt + 5u] = silu4_h(d5);
    smem_a[bt + 6u] = silu4_h(d6);
    smem_a[bt + 7u] = silu4_h(d7);
    workgroupBarrier();

    // 7. direction_head.2: Linear(96 -> 3) + tanh for all 32 vertices (24 vec4 outputs).
    if (tid < 24u) {
        let g = tid / 3u;
        let axis = tid % 3u;
        var out = vec4<f32>(w_vec[OFF_BD2 + axis]);
        for (var k = 0u; k < NEDO_W; k++) {
            out = fma(vec4<f32>(smem_a[k * NEDO_G + g]), vec4<f32>(f32(w_f16[OFF_WD2 + k * 16u + axis])), out);
        }
        smem_dir[tid] = tanh(clamp(out, vec4<f32>(-20.0), vec4<f32>(20.0)));
    }
    workgroupBarrier();

    if (tid < NEDO_B) {
        let v = v0 + tid;
        if (v < n) {
            let g = tid >> 2u;
            let l = tid & 3u;
            var d = vec3<f32>(
                smem_dir[g * 3u + 0u][l],
                smem_dir[g * 3u + 1u][l],
                smem_dir[g * 3u + 2u][l],
            );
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

// ---------- Stage 4a: Global Scale Controller (1 workgroup) ----------

var<workgroup> smem_sc_pool: array<f32, 96>;
var<workgroup> smem_sc_hid: array<f32, 96>;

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
    smem_sc_pool[tid] = acc / denom;
    workgroupBarrier();

    var h = w_vec[OFF_BS1 + tid];
    for (var k = 0u; k < NEDO_W; k++) {
        h = fma(smem_sc_pool[k], f32(w_f16[OFF_WS1 + k * NEDO_W + tid]), h);
    }
    smem_sc_hid[tid] = h / (1.0 + exp(-clamp(h, -80.0, 80.0)));
    workgroupBarrier();

    if (tid < 3u) {
        var s = w_vec[OFF_BS2 + tid];
        for (var k = 0u; k < NEDO_W; k++) {
            s = fma(smem_sc_hid[k], f32(w_f16[OFF_WS2 + k * 16u + tid]), s);
        }
        let ctrl = 2.0 * safe_tanh(s * 0.5) - 1.0;
        if (params._pad == 0u) {
            let old_ls = nedo_meta[META_LOG_SCALE + tid];
            nedo_meta[META_LOG_SCALE + tid] = clamp(old_ls + ctrl, NEDO_MIN_LOG_SCALE, params.max_log_scale);
        } else {
            smem_sc_pool[tid] = ctrl;
        }
    }
    workgroupBarrier();
    if (params._pad != 0u && tid == 0u) {
        let c_iso = (smem_sc_pool[0] + smem_sc_pool[1] + smem_sc_pool[2]) * (1.0 / 3.0) * 0.125;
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
