// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
// Chebyshev semi-iterative acceleration for local Newton sweeps.

struct ChebParams {
    omega: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

struct PhysConfig {
    n_verts: u32,
}

@group(0) @binding(0) var<uniform> cp: ChebParams;
@group(0) @binding(1) var<uniform> pcfg: PhysConfig;
@group(0) @binding(2) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cheb_apply(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let n = pcfg.n_verts;
    if (i >= n) { return; }
    let dx_k = state_buf[7u * n + i].xyz;
    let x = pos[i];
    if (x.w > 0.0 && cp.omega > 1.0) {
        let dx_gs = state_buf[4u * n + i].xyz;
        let dx_km1 = state_buf[8u * n + i].xyz;
        let dx_next = dx_km1 + cp.omega * (dx_gs - dx_km1);
        state_buf[4u * n + i] = vec4<f32>(dx_next, 0.0);
        pos[i] = vec4<f32>(state_buf[n + i].xyz + dx_next, x.w);
    }
    state_buf[8u * n + i] = vec4<f32>(dx_k, 0.0);
}
