// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! GPU physics, constraint, contact, and weight-integrity tests for `nedo-core`.

use nedo_core::{
    ClothMaterial, ColliderMesh, CompliantAttachment, NedoGpu, NedoSolver, Problem, SeamSample,
    SimConfig, Spring, TetMaterial, lumped_cloth_masses, weights,
};

fn build_grid(nx: usize, ny: usize, width: f64, height: f64, y_off: f64, z_off: f64) -> Problem {
    let mut positions = Vec::with_capacity(nx * ny);
    let mut uv = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let u = i as f64 / (nx - 1) as f64 * width;
            let v = j as f64 / (ny - 1) as f64 * height;
            positions.push([u - 0.5 * width, y_off - v, z_off]);
            uv.push([u, v]);
        }
    }
    let mut tris = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let a = (j * nx + i) as u32;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            tris.push([a, c, b]);
            tris.push([b, c, d]);
        }
    }
    let n = positions.len();
    let masses = lumped_cloth_masses(n, &tris, &uv, 0.2);
    let tri_material = vec![0; tris.len()];
    Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses,
        pinned: vec![false; n],
        uv,
        tris,
        tri_material,
        materials: vec![ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.2)],
        ..Default::default()
    }
}

fn build_sphere(radius: f64, n_lat: usize, n_lon: usize) -> ColliderMesh {
    let mut pos = Vec::new();
    for il in 0..=n_lat {
        let phi = std::f64::consts::PI * il as f64 / n_lat as f64;
        for jl in 0..n_lon {
            let theta = 2.0 * std::f64::consts::PI * jl as f64 / n_lon as f64;
            pos.push([
                radius * phi.sin() * theta.cos(),
                radius * phi.cos(),
                radius * phi.sin() * theta.sin(),
            ]);
        }
    }
    let mut tris = Vec::new();
    for il in 0..n_lat {
        for jl in 0..n_lon {
            let jn = (jl + 1) % n_lon;
            let a = (il * n_lon + jl) as u32;
            let b = (il * n_lon + jn) as u32;
            let c = ((il + 1) * n_lon + jl) as u32;
            let d = ((il + 1) * n_lon + jn) as u32;
            tris.push([a, b, c]);
            tris.push([b, d, c]);
        }
    }
    ColliderMesh {
        prev_positions: pos.clone(),
        positions: pos,
        tris,
        radius: 0.004,
        stiffness: 2000.0,
        friction: 0.4,
    }
}

#[test]
fn embedded_weights_are_aligned_and_finite() {
    let wf32 = weights::weights_as_f32();
    assert_eq!(weights::WEIGHTS_F16_BYTES.len(), 230_400);
    assert_eq!(weights::VECS_F32_BYTES.len(), 6_272);
    assert_eq!(wf32.len(), 115_200);
    assert!(wf32.iter().all(|v| v.is_finite()));
}

#[test]
fn orthotropic_c2d_anisotropy_ratio() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");

    let run_strip = |c11: f64, c22: f64| -> (f64, f64) {
        let mut prob = build_grid(5, 11, 0.2, 0.5, 0.5, 0.0);
        for i in 0..5 {
            prob.pinned[i] = true;
        }
        let mut mat = ClothMaterial::orthotropic(c11, c22, 6.0, 10.0);
        mat.bend_warp = 1e-4;
        mat.bend_weft = 1e-4;
        mat.bend_bias = 1e-4;
        mat.kappa = 0.0;
        prob.materials = vec![mat];
        let cfg = SimConfig {
            dt: 1.0 / 300.0,
            iterations: 30,
            damping_rate: 6.0,
            self_contact: false,
            enable_dat: false,
            ..Default::default()
        };
        let mut solver = NedoSolver::new(gpu.clone(), &prob, cfg).expect("solver");
        solver.step_many(450);
        let st = solver.read_stats().expect("stats");
        assert_eq!(st.nonfinite, 0);
        let pos = solver.read_positions().expect("pos");
        let bot_y: f64 = (50..55).map(|i| pos[i][1] as f64).sum::<f64>() / 5.0;
        (0.0 - bot_y, st.residual_rms)
    };

    // Strip hangs along v-axis (c22): c22=30 stretches ~2x more than c22=60.
    // Analytic extensions: dH = 0.5 * rho * g * H^2 / (c22 - c12^2 / c11)
    //   stiff (c11=30, c22=60, c12=6): 0.00417m
    //   soft  (c11=60, c22=30, c12=6): 0.00834m
    let (ext_stiff, r_stiff) = run_strip(30.0, 60.0);
    let (ext_soft, r_soft) = run_strip(60.0, 30.0);
    let ratio = ext_soft / ext_stiff;
    assert!(
        ext_stiff > 0.003 && ext_stiff < 0.0055 && (ratio - 2.0).abs() < 0.2,
        "unexpected orthotropic extension: stiff={ext_stiff:.5}m (res={r_stiff:.2e}), soft={ext_soft:.5}m (res={r_soft:.2e}), ratio={ratio:.3}"
    );
}

#[test]
fn barycentric_seams_close_two_panels() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let nx = 6usize;
    let ny = 6usize;
    let mut prob = build_grid(nx, ny, 0.25, 0.25, 0.5, 0.0);
    // Shift panel A left by -0.05m and append panel B shifted right by +0.05m.
    for p in &mut prob.positions {
        p[0] -= 0.175;
    }
    let panel_b = build_grid(nx, ny, 0.25, 0.25, 0.5, 0.0);
    let base = prob.positions.len() as u32;
    for mut p in panel_b.positions {
        p[0] += 0.175;
        prob.positions.push(p);
    }
    prob.velocities.extend(panel_b.velocities);
    prob.masses.extend(panel_b.masses);
    prob.pinned.extend(panel_b.pinned);
    prob.uv.extend(panel_b.uv);
    for t in &panel_b.tris {
        prob.tris.push([t[0] + base, t[1] + base, t[2] + base]);
        prob.tri_material.push(0);
    }

    // Pin top corners far apart horizontally? No, pin only top-center of panel A so panel B slides in.
    prob.pinned[0] = true;
    prob.pinned[nx - 1] = true;

    // Sew right edge of panel A (i = nx-1) to left edge of panel B (i = 0) with a 0.05s ramp.
    for j in 0..ny - 1 {
        let va0 = (j * nx + (nx - 1)) as u32;
        let va1 = ((j + 1) * nx + (nx - 1)) as u32;
        let va_in = (j * nx + (nx - 2)) as u32;
        let vb0 = base + (j * nx) as u32;
        let vb1 = base + ((j + 1) * nx) as u32;
        let vb_in = base + (j * nx + 1) as u32;
        prob.seams.push(SeamSample {
            tri_a: [va0, va1, va_in],
            bary_a: [0.5, 0.5, 0.0],
            tri_b: [vb0, vb1, vb_in],
            bary_b: [0.5, 0.5, 0.0],
            rest_len: 0.0,
            stiffness: 120.0,
            damping: 1.5,
            ramp_start: 0.0,
            ramp_duration: 0.05,
        });
    }

    let init_gap = (prob.positions[base as usize][0] - prob.positions[nx - 1][0]).abs();
    assert!(init_gap > 0.08);

    let cfg = SimConfig {
        dt: 1.0 / 200.0,
        iterations: 15,
        damping_rate: 3.0,
        self_contact: false,
        enable_dat: false,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(120);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let mid_a = pos[2 * nx + (nx - 1)];
    let mid_b = pos[base as usize + 2 * nx];
    let final_gap = ((mid_a[0] - mid_b[0]).powi(2)
        + (mid_a[1] - mid_b[1]).powi(2)
        + (mid_a[2] - mid_b[2]).powi(2))
    .sqrt() as f64;
    assert!(
        final_gap < init_gap * 0.25,
        "seam did not pull panels together: init={init_gap:.4}m, final={final_gap:.4}m"
    );
}

#[test]
fn springs_and_compliant_attachments_hold_load() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let mut prob = build_grid(5, 5, 0.2, 0.2, 0.4, 0.0);
    // Attach top corners compliantly instead of hard pinning, plus add a diagonal spring.
    prob.compliant_attachments.push(CompliantAttachment {
        vertex: 0,
        target: prob.positions[0],
        stiffness: 400.0,
        ramp_start: 0.0,
        ramp_duration: 0.0,
    });
    prob.compliant_attachments.push(CompliantAttachment {
        vertex: 4,
        target: prob.positions[4],
        stiffness: 400.0,
        ramp_start: 0.0,
        ramp_duration: 0.0,
    });
    prob.springs.push(Spring {
        a: 0,
        b: 24,
        rest_len: 0.25,
        stiffness: 50.0,
        damping: 0.5,
    });
    let cfg = SimConfig {
        dt: 1.0 / 200.0,
        iterations: 12,
        damping_rate: 2.0,
        self_contact: false,
        enable_dat: false,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(60);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    // Compliant top corner must remain near y = 0.4 (not free-falling)
    assert!(pos[0][1] > 0.35 && pos[4][1] > 0.35, "attachments failed: y0={}, y4={}", pos[0][1], pos[4][1]);
}

#[test]
fn volumetric_neo_hookean_tets_land_on_ground() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let (nx, ny, nz) = (4usize, 4usize, 4usize);
    let mut positions = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                positions.push([
                    i as f64 * 0.05 - 0.075,
                    0.12 + j as f64 * 0.05,
                    k as f64 * 0.05 - 0.075,
                ]);
            }
        }
    }
    let idx = |i: usize, j: usize, k: usize| (k * ny * nx + j * nx + i) as u32;
    let mut tets = Vec::new();
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let v = [
                    idx(i, j, k),
                    idx(i + 1, j, k),
                    idx(i, j + 1, k),
                    idx(i + 1, j + 1, k),
                    idx(i, j, k + 1),
                    idx(i + 1, j, k + 1),
                    idx(i, j + 1, k + 1),
                    idx(i + 1, j + 1, k + 1),
                ];
                tets.push([v[0], v[1], v[3], v[7]]);
                tets.push([v[0], v[3], v[2], v[7]]);
                tets.push([v[0], v[2], v[6], v[7]]);
                tets.push([v[0], v[6], v[4], v[7]]);
                tets.push([v[0], v[4], v[5], v[7]]);
                tets.push([v[0], v[5], v[1], v[7]]);
            }
        }
    }
    let n = positions.len();
    let prob = Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses: vec![0.02; n],
        pinned: vec![false; n],
        tets: tets.clone(),
        tet_material: vec![0; tets.len()],
        tet_materials: vec![TetMaterial::from_young_poisson(5e4, 0.38, 1000.0)],
        ground_y: Some(0.0),
        ground_stiffness: 5000.0,
        ground_friction: 0.5,
        ..Default::default()
    };
    let cfg = SimConfig {
        dt: 1.0 / 200.0,
        iterations: 15,
        damping_rate: 1.0,
        self_contact: false,
        enable_dat: false,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(100);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let min_y = pos.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    assert!(min_y > -0.02 && min_y < 0.05, "unexpected tet landing min_y={min_y}");
}

#[test]
fn two_layer_cloth_sphere_contact_and_dat() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let mut prob = Problem::default();
    let n_side = 15usize;
    let size = 0.45;
    for layer in 0..2 {
        let base = prob.positions.len() as u32;
        let y = 0.225 + layer as f64 * 0.014;
        for j in 0..n_side {
            for i in 0..n_side {
                let u = i as f64 / (n_side - 1) as f64 * size;
                let v = j as f64 / (n_side - 1) as f64 * size;
                prob.positions.push([u - 0.5 * size, y, v - 0.5 * size]);
                prob.uv.push([u, v]);
                prob.velocities.push([0.0; 3]);
                prob.pinned.push(false);
            }
        }
        for j in 0..n_side - 1 {
            for i in 0..n_side - 1 {
                let a = base + (j * n_side + i) as u32;
                let b = a + 1;
                let c = a + n_side as u32;
                let d = c + 1;
                prob.tris.push([a, c, b]);
                prob.tris.push([b, c, d]);
                prob.tri_material.push(0);
                prob.tri_material.push(0);
            }
        }
    }
    prob.masses = lumped_cloth_masses(prob.positions.len(), &prob.tris, &prob.uv, 0.2);
    prob.materials = vec![ClothMaterial::isotropic(40.0, 20.0, 5e-4, 0.2)];
    prob.colliders.push(build_sphere(0.20, 14, 24));

    let cfg = SimConfig {
        dt: 1.0 / 250.0,
        iterations: 10,
        self_contact: true,
        enable_dat: true,
        query_radius: 0.018,
        cloth_contact_radius: 0.003,
        cloth_contact_stiffness: 1500.0,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(60);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    assert!(st.vt_pairs > 0, "expected active VT self-contact pairs between 2 cloth layers");
    let pos = solver.read_positions().expect("pos");
    let min_r = pos
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
        .fold(f32::INFINITY, f32::min);
    assert!(min_r > 0.195, "cloth penetrated 0.20m sphere: min_r={min_r}");
}
