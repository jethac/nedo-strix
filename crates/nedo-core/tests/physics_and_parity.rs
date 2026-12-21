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
            ..Default::default()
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
        ..Default::default()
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

#[test]
fn pressure_inflates_pinned_membrane() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let (nx, ny) = (9usize, 9usize);
    let mut prob = build_grid(nx, ny, 0.30, 0.30, 0.20, 0.0);
    // Pin the entire perimeter and turn gravity off so only normal pressure inflates the sheet.
    for j in 0..ny {
        for i in 0..nx {
            if i == 0 || j == 0 || i + 1 == nx || j + 1 == ny {
                prob.pinned[j * nx + i] = true;
            }
        }
    }
    // Triangles in build_grid lie in the XY plane with normal +Z: positive pressure inflates +Z.
    prob.pressure = vec![80.0; prob.tris.len()];
    let cfg = SimConfig {
        dt: 1.0 / 240.0,
        iterations: 12,
        gravity: [0.0, 0.0, 0.0],
        damping_rate: 4.0,
        self_contact: false,
        enable_dat: false,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(100);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let center = pos[(ny / 2) * nx + (nx / 2)];
    assert!(
        center[2] > 0.015,
        "pressure failed to inflate membrane center along +Z: z={:.4}m",
        center[2]
    );
}

#[test]
fn dynamic_hashed_sphere_pushes_cloth() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let (nx, ny) = (13usize, 13usize);
    // Vertical sheet centered at (0, 0, 0) in the XY plane
    let mut prob = build_grid(nx, ny, 0.40, 0.40, 0.20, 0.0);
    prob.pinned[0] = true;
    prob.pinned[nx - 1] = true;
    prob.pinned[(ny - 1) * nx] = true;
    prob.pinned[(ny - 1) * nx + (nx - 1)] = true;
    let base_sphere = build_sphere(0.10, 12, 20); // 480 tris -> exercises GPU collider spatial hash
    let mut sphere = base_sphere.clone();
    let mut cz = -0.13f64; // front of sphere starts at z = -0.03 < cloth z = 0.0
    for p in &mut sphere.positions {
        p[2] += cz;
    }
    sphere.prev_positions = sphere.positions.clone();
    prob.colliders.push(sphere);

    let cfg = SimConfig {
        dt: 1.0 / 240.0,
        iterations: 10,
        gravity: [0.0, 0.0, 0.0],
        damping_rate: 3.0,
        self_contact: false,
        enable_dat: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    for _ in 0..80 {
        cz += 0.0012; // advance +0.096 m -> front reaches z = +0.066 m
        let moved: Vec<[f64; 3]> = base_sphere
            .positions
            .iter()
            .map(|p| [p[0], p[1], p[2] + cz])
            .collect();
        solver.update_collider_positions(&moved).expect("update collider");
        solver.step_many(1);
    }
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let center = pos[(ny / 2) * nx + (nx / 2)];
    let expected_front = cz + 0.10;
    assert!(
        (center[2] as f64) > expected_front - 0.010,
        "moving sphere penetrated cloth: center_z={:.4}m, sphere_front={:.4}m",
        center[2],
        expected_front
    );
}

#[test]
fn edge_edge_crossing_ribbons_do_not_pass_through() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Two orthogonal 8cm x 1cm single-quad ribbons crossing at (0, y, 0):
    // Ribbon A pinned at y = 0.10 along X; Ribbon B free at y = 0.115 along Z.
    // Every vertex of B is 4 cm away from A (> query_radius = 1.6 cm), so ONLY EE contact can catch them!
    let mut prob = Problem::default();
    // Ribbon A (pinned, along X): verts 0..4
    let ha = 0.04;
    let wa = 0.005;
    prob.positions.extend([
        [-ha, 0.10, -wa],
        [ha, 0.10, -wa],
        [-ha, 0.10, wa],
        [ha, 0.10, wa],
    ]);
    prob.uv.extend([[0.0, 0.0], [2.0 * ha, 0.0], [0.0, 2.0 * wa], [2.0 * ha, 2.0 * wa]]);
    prob.pinned.extend([true, true, true, true]);
    prob.tris.extend([[0, 2, 1], [1, 2, 3]]);
    prob.tri_material.extend([0, 0]);

    // Ribbon B (free, along Z, starts 1.5 cm above Ribbon A): verts 4..8
    prob.positions.extend([
        [-wa, 0.115, -ha],
        [wa, 0.115, -ha],
        [-wa, 0.115, ha],
        [wa, 0.115, ha],
    ]);
    prob.uv.extend([[0.0, 0.0], [2.0 * wa, 0.0], [0.0, 2.0 * ha], [2.0 * wa, 2.0 * ha]]);
    prob.pinned.extend([false, false, false, false]);
    prob.tris.extend([[4, 6, 5], [5, 6, 7]]);
    prob.tri_material.extend([0, 0]);

    let n = prob.positions.len();
    prob.velocities = vec![[0.0; 3]; n];
    prob.masses = lumped_cloth_masses(n, &prob.tris, &prob.uv, 0.2);
    prob.materials = vec![ClothMaterial::isotropic(80.0, 40.0, 5e-3, 0.2)];

    let cfg = SimConfig {
        dt: 1.0 / 300.0,
        iterations: 12,
        damping_rate: 4.0,
        self_contact: true,
        enable_dat: true,
        query_radius: 0.016,
        cloth_contact_radius: 0.003,
        cloth_contact_stiffness: 2000.0,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(120); // 0.4s freefall would drop 0.78m without EE contact!
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    assert!(st.ee_pairs > 0, "expected active EE crossing pairs (vt={}, ee={})", st.vt_pairs, st.ee_pairs);
    let pos = solver.read_positions().expect("pos");
    let mean_b_y: f32 = pos[4..8].iter().map(|p| p[1]).sum::<f32>() / 4.0;
    assert!(
        mean_b_y > 0.098,
        "free crossing ribbon passed through pinned ribbon: mean_b_y={mean_b_y:.4}m (ee_pairs={})",
        st.ee_pairs
    );
}

#[test]
fn dat_preserves_tangential_sliding_on_curved_collider() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Frictionless sphere at origin (r = 0.15 m) with a small cloth patch resting on top (y = 0.153 m)
    // pulled sideways (+X) by compliant attachments; DAT must block inward penetration without
    // locking tangential sliding around the sphere curvature.
    let mut sphere = build_sphere(0.15, 14, 24);
    sphere.radius = 0.004;
    sphere.stiffness = 3000.0;
    sphere.friction = 0.0;

    let mut prob = build_grid(5, 5, 0.08, 0.08, 0.153, 0.0);
    for p in &mut prob.positions {
        // build_grid sets y = y_off - v, z = z_off; lift onto horizontal XZ cap above sphere
        let u = p[0];
        let v = 0.153 - p[1] - 0.04;
        *p = [u, 0.153, v];
    }
    prob.materials = vec![ClothMaterial {
        friction: 0.0,
        ..ClothMaterial::isotropic(100.0, 40.0, 1e-4, 0.2)
    }];
    prob.colliders.push(sphere);
    // Pull right-edge vertices tangentially toward x = +0.10, y = 0.14
    for j in 0..5 {
        let idx = (j * 5 + 4) as u32;
        let z = prob.positions[idx as usize][2];
        prob.compliant_attachments.push(CompliantAttachment {
            vertex: idx,
            target: [0.10, 0.14, z],
            stiffness: 80.0,
            ramp_start: 0.0,
            ramp_duration: 0.0,
        });
    }

    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 15,
        gravity: [0.0, -9.80665, 0.0],
        damping_rate: 2.0,
        self_contact: false,
        enable_dat: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(60);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let mean_x: f64 = pos.iter().map(|p| p[0] as f64).sum::<f64>() / pos.len() as f64;
    let min_r = pos
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
        .fold(f32::INFINITY, f32::min);
    assert!(
        mean_x > 0.03,
        "DAT locked tangential sliding on curved collider: mean_x={mean_x:.4}m"
    );
    assert!(
        min_r > 0.146,
        "cloth penetrated 0.15m sphere during tangential slide: min_r={min_r:.4}m"
    );
}

#[test]
fn seam_exclusion_closes_gathered_seam_with_self_contact() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Two facing panels joined by a seam along x=0 with self_contact=true and enable_dat=true.
    // Seam-linked exclusion must let the sewn edges close to < 2 mm instead of fighting VT/EE repulsion.
    let (nx, ny) = (6usize, 6usize);
    let mut prob = build_grid(nx, ny, 0.20, 0.20, 0.4, 0.0);
    for p in &mut prob.positions {
        p[0] -= 0.13;
    }
    let panel_b = build_grid(nx, ny, 0.20, 0.20, 0.4, 0.0);
    let base = prob.positions.len() as u32;
    for mut p in panel_b.positions {
        p[0] += 0.13;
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
    prob.pinned[0] = true;
    prob.pinned[nx - 1] = true;

    for j in 0..ny - 1 {
        let va0 = (j * nx + (nx - 1)) as u32;
        let va1 = ((j + 1) * nx + (nx - 1)) as u32;
        let va_in = (j * nx + (nx - 2)) as u32;
        let vb0 = base + (j * nx) as u32;
        let vb1 = base + ((j + 1) * nx) as u32;
        let vb_in = base + (j * nx + 1) as u32;
        for &w in &[0.0f64, 0.5, 1.0] {
            prob.seams.push(SeamSample {
                tri_a: [va0, va1, va_in],
                bary_a: [1.0 - w, w, 0.0],
                tri_b: [vb0, vb1, vb_in],
                bary_b: [1.0 - w, w, 0.0],
                rest_len: 0.0,
                stiffness: 1500.0,
                damping: 0.5,
                ramp_start: 0.0,
                ramp_duration: 0.05,
                ..Default::default()
            });
        }
    }

    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 20,
        gravity: [0.0, 0.0, 0.0],
        damping_rate: 2.5,
        self_contact: true,
        enable_dat: true,
        cloth_contact_radius: 0.003,
        cloth_contact_stiffness: 1000.0,
        query_radius: 0.012,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(90);
    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let mut max_gap = 0.0f64;
    for j in 0..ny {
        let pa = pos[j * nx + (nx - 1)];
        let pb = pos[base as usize + j * nx];
        let d = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
            .sqrt() as f64;
        max_gap = max_gap.max(d);
    }
    assert!(
        max_gap < 0.002,
        "seam-linked self-contact blocked seam closure: max_gap={max_gap:.4}m"
    );
}

#[test]
fn ramped_constraints_step_many_matches_single_step_trajectory() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let (nx, ny) = (4usize, 4usize);
    let mut prob = build_grid(nx, ny, 0.15, 0.15, 0.3, 0.0);
    prob.pinned[0] = true;
    prob.compliant_attachments.push(CompliantAttachment {
        vertex: (nx - 1) as u32,
        target: [0.2, 0.3, 0.0],
        stiffness: 100.0,
        ramp_start: 0.0,
        ramp_duration: 0.2,
    });
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 10,
        damping_rate: 1.0,
        self_contact: false,
        enable_dat: false,
        ..Default::default()
    };

    let mut s_batched = NedoSolver::new(gpu.clone(), &prob, cfg.clone()).expect("batched");
    s_batched.step_many(12);
    let p_batched = s_batched.read_positions().expect("pos batched");

    let mut s_single = NedoSolver::new(gpu, &prob, cfg).expect("single");
    for _ in 0..12 {
        s_single.step_many(1);
    }
    let p_single = s_single.read_positions().expect("pos single");

    let mut max_diff = 0.0f32;
    for (a, b) in p_batched.iter().zip(&p_single) {
        for k in 0..3 {
            max_diff = max_diff.max((a[k] - b[k]).abs());
        }
    }
    assert!(
        max_diff < 1e-6,
        "ramped chunking diverged from per-step trajectory: max_diff={max_diff:.3e}m"
    );
}

#[test]
fn symmetric_seams_and_collider_preserve_lateral_symmetry() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let (nx, ny) = (12usize, 20usize);
    let (w, h, gap) = (0.20, 0.40, 0.08);
    let mut positions = Vec::with_capacity(2 * nx * ny);
    let mut uv = Vec::with_capacity(2 * nx * ny);
    let mut tris = Vec::new();

    for side in 0..2 {
        let base = (side * nx * ny) as u32;
        for j in 0..ny {
            for i in 0..nx {
                let u = i as f64 / (nx - 1) as f64 * w;
                let v = j as f64 / (ny - 1) as f64 * h;
                let x = if side == 0 {
                    -0.5 * gap - w + u
                } else {
                    0.5 * gap + w - u
                };
                positions.push([x, 0.20 - v, 0.25]);
                uv.push([u, v]);
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let a = base + (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                if side == 0 {
                    tris.push([a, c, b]);
                    tris.push([b, c, d]);
                } else {
                    tris.push([a, b, c]);
                    tris.push([b, d, c]);
                }
            }
        }
    }

    let half = nx * ny;
    let mut seams = Vec::new();
    for j in 0..ny - 1 {
        let la0 = (j * nx + (nx - 1)) as u32;
        let la1 = ((j + 1) * nx + (nx - 1)) as u32;
        let la_in = (j * nx + (nx - 2)) as u32;
        let rb0 = half as u32 + la0;
        let rb1 = half as u32 + la1;
        let rb_in = half as u32 + la_in;
        for &w_b in &[0.25, 0.75] {
            seams.push(SeamSample {
                tri_a: [la0, la1, la_in],
                bary_a: [1.0 - w_b, w_b, 0.0],
                tri_b: [rb0, rb1, rb_in],
                bary_b: [1.0 - w_b, w_b, 0.0],
                rest_len: 0.0,
                stiffness: 5000.0,
                damping: 1.5,
                ramp_start: 0.0,
                ramp_duration: 0.25,
                ..Default::default()
            });
        }
    }

    let n = positions.len();
    let masses = lumped_cloth_masses(n, &tris, &uv, 0.2);
    let mut mat = ClothMaterial::orthotropic(3000.0, 3000.0, 600.0, 3000.0);
    mat.bend_warp = 1e-3;
    mat.bend_weft = 1e-3;
    mat.bend_bias = 1e-3;

    let mut sphere = build_sphere(0.12, 12, 24);
    for p in &mut sphere.positions {
        p[2] += 0.12;
    }
    sphere.prev_positions = sphere.positions.clone();
    sphere.radius = 0.004;
    sphere.stiffness = 2000.0;
    sphere.friction = 0.4;

    let prob = Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses,
        pinned: vec![false; n],
        uv,
        tri_material: vec![0; tris.len()],
        tris,
        materials: vec![mat],
        seams,
        colliders: vec![sphere],
        ..Default::default()
    };

    let cfg = SimConfig {
        dt: 1.0 / 240.0,
        iterations: 16,
        gravity: [0.0, -9.81, 0.0],
        damping_rate: 2.0,
        self_contact: true,
        enable_dat: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(60);

    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");
    let vel = solver.read_velocities().expect("vel");

    let mean_x: f64 = pos.iter().map(|p| p[0] as f64).sum::<f64>() / n as f64;
    let mut pos_asym = 0.0f64;
    for i in 0..half {
        let a = pos[i];
        let b = pos[half + i];
        pos_asym = pos_asym
            .max(((a[0] + b[0]) as f64).abs())
            .max(((a[1] - b[1]) as f64).abs())
            .max(((a[2] - b[2]) as f64).abs());
    }
    let max_speed = vel
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0f32, f32::max);

    assert!(
        mean_x.abs() < 5e-4,
        "lateral centroid drifted on symmetric setup: mean_x={mean_x:.3e}m"
    );
    assert!(
        pos_asym < 1e-3,
        "left-right mirror symmetry broken: pos_asym={pos_asym:.3e}m"
    );
    assert!(
        max_speed < 6.0,
        "unexpected velocity spike on stiff symmetric seams: max_speed={max_speed:.2}m/s"
    );
}

#[test]
fn dense_hashed_collider_preserves_lateral_symmetry() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Symmetric square sheet (odd nx so center column lies on x = 0) falling
    // onto the dense north pole of a tightly tessellated sphere (4096 tris,
    // >256 tris in the polar spatial-hash cell).
    let (nx, ny) = (17usize, 17usize);
    let span = 0.24;
    let mut positions = Vec::with_capacity(nx * ny);
    let mut uv = Vec::with_capacity(nx * ny);
    let mut tris = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let u = i as f64 / (nx - 1) as f64 * span;
            let v = j as f64 / (ny - 1) as f64 * span;
            positions.push([u - 0.5 * span, 0.095, v - 0.5 * span]);
            uv.push([u, v]);
        }
    }
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let a = (j * nx + i) as u32;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            // Mirror triangulation across x = 0 so left and right halves are exact reflections.
            if i < (nx - 1) / 2 {
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            } else {
                tris.push([a, c, d]);
                tris.push([a, d, b]);
            }
        }
    }

    let n = positions.len();
    let masses = lumped_cloth_masses(n, &tris, &uv, 0.2);
    let mut mat = ClothMaterial::orthotropic(3000.0, 3000.0, 600.0, 3000.0);
    mat.bend_warp = 5e-3;
    mat.bend_weft = 5e-3;
    mat.bend_bias = 5e-3;

    let mut sphere = build_sphere(0.08, 32, 64);
    sphere.radius = 0.005;
    sphere.stiffness = 2000.0;
    sphere.friction = 0.4;

    let prob = Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses,
        pinned: vec![false; n],
        uv,
        tri_material: vec![0; tris.len()],
        tris,
        materials: vec![mat],
        seams: Vec::new(),
        colliders: vec![sphere],
        ..Default::default()
    };

    let cfg = SimConfig {
        dt: 1.0 / 240.0,
        iterations: 16,
        gravity: [0.0, -9.81, 0.0],
        damping_rate: 2.0,
        self_contact: true,
        enable_dat: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(45);

    let st = solver.read_stats().expect("stats");
    assert_eq!(st.nonfinite, 0);
    let pos = solver.read_positions().expect("pos");

    let mean_x: f64 = pos.iter().map(|p| p[0] as f64).sum::<f64>() / n as f64;
    let mut pos_asym = 0.0f64;
    for j in 0..ny {
        for i in 0..nx / 2 {
            let a = pos[j * nx + i];
            let b = pos[j * nx + (nx - 1 - i)];
            pos_asym = pos_asym
                .max(((a[0] + b[0]) as f64).abs())
                .max(((a[1] - b[1]) as f64).abs())
                .max(((a[2] - b[2]) as f64).abs());
        }
    }

    assert!(
        mean_x.abs() < 5e-4,
        "dense hashed collider broke lateral symmetry: mean_x={mean_x:.3e}m (pos_asym={pos_asym:.3e}m)"
    );
    assert!(
        pos_asym < 1e-3,
        "dense hashed collider mirror asymmetry: pos_asym={pos_asym:.3e}m (mean_x={mean_x:.3e}m)"
    );
}

#[test]
fn stiff_seamed_waistband_holds_on_tapered_cone() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Closed 2-panel cylinder with stiff k=40000 seams clamped around a tapered
    // waist-to-hip cone (mirrors tight garment waistband / bodice under body contact + friction).
    let (nx, ny) = (25usize, 5usize);
    let (w, h_cyl) = (0.37, 0.03);
    let r_init = 0.145; // matches initial placement radius larger than waist (0.91m vs 0.74m rest)
    let mut positions = Vec::with_capacity(2 * nx * ny);
    let mut uv = Vec::with_capacity(2 * nx * ny);
    let mut tris = Vec::new();
    for side in 0..2 {
        let base = (side * nx * ny) as u32;
        for j in 0..ny {
            for i in 0..nx {
                let u = i as f64 / (nx - 1) as f64 * w;
                let v = j as f64 / (ny - 1) as f64 * h_cyl;
                let theta = if side == 0 {
                    -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (i as f64 / (nx - 1) as f64)
                } else {
                    std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (i as f64 / (nx - 1) as f64)
                };
                positions.push([r_init * theta.sin(), 1.00 - v, r_init * theta.cos()]);
                uv.push([u, v]);
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let a = base + (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
    }
    let half = nx * ny;
    let mut seams = Vec::new();
    for j in 0..ny - 1 {
        let a0 = (j * nx + (nx - 1)) as u32;
        let a1 = ((j + 1) * nx + (nx - 1)) as u32;
        let a_in = (j * nx + (nx - 2)) as u32;
        let b0 = half as u32 + (j * nx) as u32;
        let b1 = half as u32 + ((j + 1) * nx) as u32;
        let b_in = half as u32 + (j * nx + 1) as u32;
        for &wb in &[0.25, 0.75] {
            seams.push(SeamSample {
                tri_a: [a0, a1, a_in],
                bary_a: [1.0 - wb, wb, 0.0],
                tri_b: [b0, b1, b_in],
                bary_b: [1.0 - wb, wb, 0.0],
                rest_len: 0.0,
                stiffness: 40_000.0,
                damping: 2.5,
                ramp_start: 0.0,
                ramp_duration: 0.0,
                ..Default::default()
            });
            let la0 = (j * nx) as u32;
            let la1 = ((j + 1) * nx) as u32;
            let la_in = (j * nx + 1) as u32;
            let rb0 = half as u32 + (j * nx + (nx - 1)) as u32;
            let rb1 = half as u32 + ((j + 1) * nx + (nx - 1)) as u32;
            let rb_in = half as u32 + (j * nx + (nx - 2)) as u32;
            seams.push(SeamSample {
                tri_a: [la0, la1, la_in],
                bary_a: [1.0 - wb, wb, 0.0],
                tri_b: [rb0, rb1, rb_in],
                bary_b: [1.0 - wb, wb, 0.0],
                rest_len: 0.0,
                stiffness: 40_000.0,
                damping: 2.5,
                ramp_start: 0.0,
                ramp_duration: 0.0,
                ..Default::default()
            });
        }
    }
    let n = positions.len();
    // Hang extra skirt weight on the bottom edge (2.5 N total ~ heavy pleated skirt).
    let mut masses = lumped_cloth_masses(n, &tris, &uv, 0.042);
    for side in 0..2 {
        for i in 0..nx {
            masses[side * half + (ny - 1) * nx + i] += 0.25 / (2 * nx) as f64;
        }
    }
    let mut mat = ClothMaterial::orthotropic(950.0, 520.0, 100.0, 120.0);
    mat.bend_warp = 1e-4;
    mat.bend_weft = 1e-4;
    mat.bend_bias = 1e-4;

    // Tapered waist-to-hip cone: r=0.12m at y=1.02 flaring to r=0.16m at y=0.84.
    let (n_lat, n_lon) = (16usize, 48usize);
    let mut cpos = Vec::new();
    for il in 0..=n_lat {
        let t = il as f64 / n_lat as f64;
        let y = 1.05 - 0.30 * t;
        let r = if y > 1.00 {
            0.121
        } else if y > 0.85 {
            0.121 + 0.040 * ((1.00 - y) / 0.15)
        } else {
            0.161
        };
        for jl in 0..n_lon {
            let th = 2.0 * std::f64::consts::PI * jl as f64 / n_lon as f64;
            cpos.push([r * th.sin(), y, r * th.cos()]);
        }
    }
    let mut ctris = Vec::new();
    for il in 0..n_lat {
        for jl in 0..n_lon {
            let jn = (jl + 1) % n_lon;
            let a = (il * n_lon + jl) as u32;
            let b = (il * n_lon + jn) as u32;
            let c = ((il + 1) * n_lon + jl) as u32;
            let d = ((il + 1) * n_lon + jn) as u32;
            ctris.push([a, c, b]);
            ctris.push([b, c, d]);
        }
    }
    let col = ColliderMesh {
        prev_positions: cpos.clone(),
        positions: cpos,
        tris: ctris,
        radius: 0.0058,
        stiffness: 5000.0,
        friction: 0.22,
    };

    let prob = Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses,
        pinned: vec![false; n],
        uv,
        tri_material: vec![0; tris.len()],
        tris,
        materials: vec![mat],
        seams,
        colliders: vec![col],
        ..Default::default()
    };

    let cfg = SimConfig {
        dt: 1.0 / 720.0,
        iterations: 20,
        gravity: [0.0, 0.0, 0.0],
        damping_rate: 2.0,
        self_contact: true,
        cloth_contact_radius: 0.002,
        cloth_contact_stiffness: 1000.0,
        cloth_friction: 0.1,
        enable_dat: false,
        detect_every_iters: 8,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu.clone(), &prob, cfg).expect("solver");
    solver.step_many(144); // 0.2s zero-g assembly
    let pos_asm = solver.read_positions().expect("pos_asm");
    let r_asm: f64 = pos_asm
        .iter()
        .map(|p| ((p[0] * p[0] + p[2] * p[2]) as f64).sqrt())
        .sum::<f64>()
        / n as f64;
    eprintln!("waist_cone after asm: r_mean={r_asm:.4}m (perim~{:.4}m)", 2.0 * std::f64::consts::PI * r_asm);

    let mut prob_drape = prob;
    prob_drape.positions = pos_asm.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
    let cfg_drape = SimConfig {
        dt: 1.0 / 360.0,
        iterations: 36,
        gravity: [0.0, -9.81, 0.0],
        damping_rate: 5.0,
        self_contact: true,
        cloth_contact_radius: 0.002,
        cloth_contact_stiffness: 1000.0,
        cloth_friction: 0.22,
        enable_dat: true,
        detect_every_iters: 5,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob_drape, cfg_drape).expect("solver drape");
    solver.step_many(180); // 0.5s under gravity
    let st = solver.read_stats().expect("stats");
    let pos = solver.read_positions().expect("pos");
    let pos_ref = &pos;
    let mean_top_y: f64 = (0..2)
        .flat_map(|s| (0..nx).map(move |i| pos_ref[s * half + i][1] as f64))
        .sum::<f64>()
        / (2 * nx) as f64;
    let r_mean: f64 = pos
        .iter()
        .map(|p| ((p[0] * p[0] + p[2] * p[2]) as f64).sqrt())
        .sum::<f64>()
        / n as f64;
    eprintln!(
        "waist_cone: top_y={:.4} r_mean={:.4} (perim~{:.4}) res_rms={:.3e} max_v={:.3} nf={}",
        mean_top_y, r_mean, 2.0 * std::f64::consts::PI * r_mean, st.residual_rms, st.velocity_max, st.nonfinite
    );
    assert_eq!(st.nonfinite, 0);
    assert!(
        mean_top_y > 0.94,
        "stiff waistband slipped down waist-hip cone: top_y={mean_top_y:.4}m (r_mean={r_mean:.4}m, max_v={:.3}m/s)",
        st.velocity_max
    );
}

#[test]
fn colored_gs_speed_and_colors() {
    let gpu = NedoGpu::new_headless().expect("gpu");
    let cloth = ClothMaterial::isotropic(1200.0, 400.0, 1e-5, 0.25);
    let nx = 152usize;
    let ny = 152usize;
    let n = nx * ny;
    let mut pos = Vec::with_capacity(n);
    let mut uv = Vec::with_capacity(n);
    let mut pinned = vec![false; n];
    for j in 0..ny {
        for i in 0..nx {
            let u = i as f64 * 0.01;
            let v = j as f64 * 0.01;
            pos.push([u, 2.0 - v, 0.0]);
            uv.push([u, v]);
            if j == 0 && (i == 0 || i + 1 == nx) {
                pinned[j * nx + i] = true;
            }
        }
    }
    let mut tris = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let a = (j * nx + i) as u32;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    let prob = Problem {
        positions: pos,
        velocities: vec![[0.0; 3]; n],
        masses: lumped_cloth_masses(n, &tris, &uv, 0.12),
        pinned,
        tris,
        uv,
        materials: vec![cloth],
        ..Default::default()
    };
    let topo = nedo_core::Topology::build_with_depth(&prob, 2).unwrap();
    let cfg = SimConfig {
        dt: 1.0 / 360.0,
        iterations: 36,
        self_contact: true,
        enable_dat: true,
        enable_ee_self_contact: false,
        detect_every_iters: 0,
        chebyshev_rho: Some(0.92),
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(2);
    solver.gpu.sync();
    let t0 = std::time::Instant::now();
    solver.step_many(10);
    solver.gpu.sync();
    let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
    let st = solver.read_stats().expect("stats");
    eprintln!(
        "23K verts 36-it GS: colors={} ms/step={:.2} vt={} nf={}",
        topo.color_offsets.len() - 1,
        ms,
        st.vt_pairs,
        st.nonfinite
    );
    assert_eq!(st.nonfinite, 0);
}

#[test]
fn crease_rule_folds_flat_hinge_to_target_angle() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // 2 triangles sharing edge (1, 2): o0 = 0, o1 = 3, p = 1, q = 2.
    let mut prob = Problem {
        positions: vec![
            [-0.1, 0.0, 0.0],
            [0.0, 0.0, -0.05],
            [0.0, 0.0, 0.05],
            [0.1, 0.0, 0.0],
        ],
        velocities: vec![[0.0; 3]; 4],
        masses: vec![0.01; 4],
        pinned: vec![false, true, true, false],
        uv: vec![
            [-0.1, -0.05],
            [0.0, -0.05],
            [0.0, 0.05],
            [0.1, 0.05],
        ],
        tris: vec![[0, 1, 2], [3, 2, 1]],
        tri_material: vec![0, 0],
        materials: vec![ClothMaterial::isotropic(200.0, 100.0, 5e-3, 0.2)],
        ..Default::default()
    };
    let target_angle = std::f64::consts::FRAC_PI_3; // +60 deg mountain fold
    prob.creases.insert(
        (1, 2),
        nedo_core::CreaseRule {
            rest_angle_rad: target_angle,
            stiffness_scale: 4.0,
            ramp_start: 0.0,
            ramp_duration: 0.0,
        },
    );
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 30,
        gravity: [0.0, 0.0, 0.0],
        damping_rate: 12.0,
        self_contact: false,
        enable_dat: false,
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(120);
    let pos = solver.read_positions().expect("pos");
    // Mountain fold moves o0 and o1 downward (-y) when normals point +y
    let p = glam::DVec3::from_array([pos[1][0] as f64, pos[1][1] as f64, pos[1][2] as f64]);
    let q = glam::DVec3::from_array([pos[2][0] as f64, pos[2][1] as f64, pos[2][2] as f64]);
    let o0 = glam::DVec3::from_array([pos[0][0] as f64, pos[0][1] as f64, pos[0][2] as f64]);
    let o1 = glam::DVec3::from_array([pos[3][0] as f64, pos[3][1] as f64, pos[3][2] as f64]);
    let e = (q - p).normalize();
    let u1 = (p - o0).cross(q - o0).normalize();
    let u2 = (q - o1).cross(p - o1).normalize();
    let theta = u1.cross(u2).dot(e).atan2(u1.dot(u2));
    assert!(
        (theta - target_angle).abs() < 0.08,
        "crease dihedral {theta:.4} did not reach target {target_angle:.4}"
    );
}

#[test]
fn tension_only_spring_exerts_zero_push_under_compression() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Two free vertices initially closer than rest_len (compressed)
    let prob = Problem {
        positions: vec![[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]],
        velocities: vec![[0.0; 3]; 2],
        masses: vec![0.05; 2],
        pinned: vec![false, false],
        springs: vec![Spring {
            a: 0,
            b: 1,
            rest_len: 0.20,
            stiffness: 5000.0,
            damping: 0.0,
            response: nedo_core::SpringResponse::TensionOnly,
            ramp_start: 0.0,
            ramp_duration: 0.0,
        }],
        ..Default::default()
    };
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 16,
        gravity: [0.0, 0.0, 0.0],
        self_contact: false,
        enable_dat: false,
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(30);
    let pos = solver.read_positions().expect("pos");
    let d = (pos[1][0] - pos[0][0]) as f64;
    assert!(
        (d - 0.05).abs() < 1e-6,
        "TensionOnly compressed spring pushed vertices apart: d={d:.6}"
    );
}

#[test]
fn sliding_cord_equalizes_tension_across_segments() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // 2 triangles, 3-segment cord: seg 0 (v0-v1), seg 1 (v1-v2), seg 2 (v2-v3)
    // Pin outer ends (0 and 3) at x=0 and x=0.21 (total=0.21, rest=0.24 initially, or rest=0.15 stretched!)
    // Actually: pin 0 at x=0, 3 at x=0.24; v1 and v2 are free! Equal tension places v1 at 0.08, v2 at 0.16 regardless of starting point!
    let mut prob = build_grid(4, 2, 0.24, 0.05, 0.0, 0.0);
    prob.pinned[0] = true;
    prob.pinned[4] = true;
    prob.pinned[3] = true;
    prob.pinned[7] = true;
    // Perturb interior vertex 1 close to 0 so segments start unequal: [0.02, 0.14, 0.08]
    prob.positions[1][0] -= 0.06;
    prob.positions[5][0] -= 0.06;
    prob.sliding_cords.push(nedo_core::SlidingCord {
        segments: vec![
            nedo_core::CordSegment {
                tri_a: [0, 1, 4],
                bary_a: [1.0, 0.0, 0.0],
                tri_b: [0, 1, 4],
                bary_b: [0.0, 1.0, 0.0],
            },
            nedo_core::CordSegment {
                tri_a: [1, 2, 5],
                bary_a: [1.0, 0.0, 0.0],
                tri_b: [1, 2, 5],
                bary_b: [0.0, 1.0, 0.0],
            },
            nedo_core::CordSegment {
                tri_a: [2, 3, 6],
                bary_a: [1.0, 0.0, 0.0],
                tri_b: [2, 3, 6],
                bary_b: [0.0, 1.0, 0.0],
            },
        ],
        initial_total_length_m: 0.24,
        rest_total_length_m: 0.15,
        axial_modulus_n: 800.0,
        max_segment_length_m: None,
        ramp_start: 0.0,
        ramp_duration: 0.0,
    });
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 30,
        gravity: [0.0, 0.0, 0.0],
        damping_rate: 10.0,
        self_contact: false,
        enable_dat: false,
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(120);
    let pos = solver.read_positions().expect("pos");
    let l0 = (pos[1][0] - pos[0][0]).abs();
    let l1 = (pos[2][0] - pos[1][0]).abs();
    let l2 = (pos[3][0] - pos[2][0]).abs();
    assert!(
        (l0 - l1).abs() < 0.01 && (l1 - l2).abs() < 0.01,
        "sliding cord did not equalize segment lengths: l0={l0:.4}, l1={l1:.4}, l2={l2:.4}"
    );
}

#[test]
fn rod_bend_resists_transverse_bending() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // 3 vertices on a straight horizontal strip: v0=(0,0,0) pinned, v1=(0.05,0,0) pinned, v2=(0.10,0,0) free under gravity
    let make_cantilever = |ei: f32| -> f32 {
        let g = gpu.clone();
        let mut prob = build_grid(3, 2, 0.10, 0.04, 0.0, 0.0);
        // Lay flat in XZ so gravity (-Y) bends transverse to the sheet
        for idx in 0..prob.positions.len() {
            let u = prob.uv[idx][0];
            let v = prob.uv[idx][1];
            prob.positions[idx] = [u, 0.0, v];
        }
        prob.materials[0] = ClothMaterial::isotropic(1000.0, 500.0, 1e-6, 0.5);
        prob.masses = lumped_cloth_masses(prob.positions.len(), &prob.tris, &prob.uv, 0.5);
        prob.pinned[0] = true;
        prob.pinned[1] = true;
        prob.pinned[3] = true;
        prob.pinned[4] = true;
        if ei > 0.0 {
            prob.rod_bends.push(nedo_core::RodBend {
                verts: [0, 1, 2],
                l_bar: 0.05,
                ei,
                phi0: 0.0,
                ramp: [0.0, 0.0],
            });
            prob.rod_bends.push(nedo_core::RodBend {
                verts: [3, 4, 5],
                l_bar: 0.05,
                ei,
                phi0: 0.0,
                ramp: [0.0, 0.0],
            });
        }
        let cfg = SimConfig {
            dt: 1.0 / 120.0,
            iterations: 30,
            damping_rate: 8.0,
            self_contact: false,
            enable_dat: false,
            colored_gauss_seidel: true,
            ..Default::default()
        };
        let mut solver = NedoSolver::new(g, &prob, cfg).expect("solver");
        solver.step_many(100);
        let pos = solver.read_positions().expect("pos");
        pos[2][1]
    };
    let y_limp = make_cantilever(0.0);
    let y_boned = make_cantilever(5.0e-3);
    assert!(
        y_boned > y_limp + 0.005,
        "rod bend did not resist cantilever sag: y_boned={y_boned:.5}, y_limp={y_limp:.5}"
    );
}

#[test]
fn al_seam_with_normal_offset_holds_lapped_stack_offset() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Panel B pinned flat in XZ (normal +Y), Panel A sits above it and is pulled to normal_offset_m = 0.005
    let mut prob_a = build_grid(3, 3, 0.1, 0.1, 0.02, 0.0);
    // Rotate panel A into XZ plane at y = 0.02
    for (j, row) in (0..3).enumerate() {
        let _ = j;
        for i in 0..3 {
            let idx = row * 3 + i;
            let u = prob_a.uv[idx][0];
            let v = prob_a.uv[idx][1];
            prob_a.positions[idx] = [u - 0.05, 0.02, v - 0.05];
        }
    }
    let mut prob_b = build_grid(3, 3, 0.1, 0.1, 0.0, 0.0);
    for row in 0..3 {
        for i in 0..3 {
            let idx = row * 3 + i;
            let u = prob_b.uv[idx][0];
            let v = prob_b.uv[idx][1];
            prob_b.positions[idx] = [u - 0.05, 0.0, v - 0.05];
            prob_b.pinned[idx] = true;
        }
    }
    let base_b = prob_a.positions.len() as u32;
    prob_a.positions.extend_from_slice(&prob_b.positions);
    prob_a.velocities.extend_from_slice(&prob_b.velocities);
    prob_a.masses.extend_from_slice(&prob_b.masses);
    prob_a.pinned.extend_from_slice(&prob_b.pinned);
    prob_a.uv.extend_from_slice(&prob_b.uv);
    for t in &prob_b.tris {
        prob_a.tris.push([t[0] + base_b, t[1] + base_b, t[2] + base_b]);
        prob_a.tri_material.push(0);
    }
    // Pin corners of A? No, attach center of A to center of B with normal_offset_m = 0.005
    // Pin A edges in XZ? Actually just pin all 9 vertices of B and attach center vertex 4 of A to center vertex 4 of B
    prob_a.seams.push(SeamSample {
        tri_a: [4, 5, 7],
        bary_a: [1.0, 0.0, 0.0],
        tri_b: [base_b + 4, base_b + 5, base_b + 7],
        bary_b: [1.0, 0.0, 0.0],
        rest_len: 0.0,
        stiffness: 2000.0,
        damping: 2.0,
        ramp_start: 0.0,
        ramp_duration: 0.0,
        response: nedo_core::SpringResponse::Bilateral,
        normal_offset_m: 0.005,
        al_enabled: true,
        exclude_self_contact: true,
    });
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 24,
        gravity: [0.0, -9.80665, 0.0],
        damping_rate: 8.0,
        self_contact: false,
        enable_dat: false,
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob_a, cfg).expect("solver");
    solver.step_many(120);
    let pos = solver.read_positions().expect("pos");
    // Normal of tri_b (base+4, base+5, base+7): note grid winding in build_grid
    let pb0 = glam::DVec3::from_array([pos[(base_b + 4) as usize][0] as f64, pos[(base_b + 4) as usize][1] as f64, pos[(base_b + 4) as usize][2] as f64]);
    let pb1 = glam::DVec3::from_array([pos[(base_b + 5) as usize][0] as f64, pos[(base_b + 5) as usize][1] as f64, pos[(base_b + 5) as usize][2] as f64]);
    let pb2 = glam::DVec3::from_array([pos[(base_b + 7) as usize][0] as f64, pos[(base_b + 7) as usize][1] as f64, pos[(base_b + 7) as usize][2] as f64]);
    let n_b = (pb1 - pb0).cross(pb2 - pb0).normalize();
    let target = pb0 + 0.005 * n_b;
    let pa = glam::DVec3::from_array([pos[4][0] as f64, pos[4][1] as f64, pos[4][2] as f64]);
    let err = (pa - target).length();
    assert!(
        err < 0.0008,
        "AL seam normal_offset error {err:.5}m exceeds 0.8mm"
    );
}

#[test]
fn layer_order_contact_increases_clearance() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Two horizontal squares: bottom B pinned at y=0 (layer 0), top A resting on B (layer 16 -> +4mm clearance)
    let make_gap = |layer_a: i32| -> f32 {
        let g = gpu.clone();
        let mut a = build_grid(4, 4, 0.12, 0.12, 0.0, 0.0);
        for row in 0..4 {
            for i in 0..4 {
                let idx = row * 4 + i;
                a.positions[idx] = [a.uv[idx][0] - 0.06, 0.006, a.uv[idx][1] - 0.06];
            }
        }
        let mut b = build_grid(4, 4, 0.12, 0.12, 0.0, 0.0);
        for row in 0..4 {
            for i in 0..4 {
                let idx = row * 4 + i;
                b.positions[idx] = [b.uv[idx][0] - 0.06, 0.0, b.uv[idx][1] - 0.06];
                b.pinned[idx] = true;
            }
        }
        let n_a = a.positions.len();
        let base_b = n_a as u32;
        a.positions.extend_from_slice(&b.positions);
        a.velocities.extend_from_slice(&b.velocities);
        a.masses.extend_from_slice(&b.masses);
        a.pinned.extend_from_slice(&b.pinned);
        a.uv.extend_from_slice(&b.uv);
        for t in &b.tris {
            a.tris.push([t[0] + base_b, t[1] + base_b, t[2] + base_b]);
            a.tri_material.push(0);
        }
        a.vert_layers = vec![layer_a; n_a];
        a.vert_layers.extend(std::iter::repeat_n(0, b.positions.len()));
        let cfg = SimConfig {
            dt: 1.0 / 120.0,
            iterations: 24,
            damping_rate: 8.0,
            self_contact: true,
            cloth_contact_radius: 0.001,
            cloth_contact_stiffness: 5.0e3,
            enable_dat: true,
            colored_gauss_seidel: true,
            ..Default::default()
        };
        let mut solver = NedoSolver::new(g, &a, cfg).expect("solver");
        solver.step_many(60);
        let pos = solver.read_positions().expect("pos");
        pos[5][1]
    };
    let y_same = make_gap(0);
    let y_outer = make_gap(16);
    assert!(
        y_outer > y_same + 0.002,
        "layer_order did not increase clearance: y_outer={y_outer:.5}, y_same={y_same:.5}"
    );
}

#[test]
fn resumable_chunking_matches_step_many_bit_exactly() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let mut prob = build_grid(8, 8, 0.3, 0.3, 0.5, 0.0);
    prob.pinned[0] = true;
    prob.pinned[7] = true;
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 12,
        self_contact: true,
        enable_dat: true,
        chebyshev_rho: Some(0.92),
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut s_whole = NedoSolver::new(gpu.clone(), &prob, cfg.clone()).expect("whole");
    s_whole.step_many(5);
    s_whole.gpu.sync();
    let p_whole = s_whole.read_positions().expect("p_whole");

    let mut s_chunk = NedoSolver::new(gpu, &prob, cfg).expect("chunk");
    for _ in 0..5 {
        s_chunk.begin_resumable_step_time();
        for ch in s_chunk.step_chunks(2) {
            s_chunk.encode_ops(&ch.ops);
            s_chunk.gpu.sync();
        }
    }
    let p_chunk = s_chunk.read_positions().expect("p_chunk");
    let mut max_diff = 0.0f32;
    for (a, b) in p_whole.iter().zip(&p_chunk) {
        for k in 0..3 {
            max_diff = max_diff.max((a[k] - b[k]).abs());
        }
    }
    assert!(
        max_diff <= 1e-6,
        "resumable level-2 chunking diverged from step_many: max_diff={max_diff}"
    );
}

#[test]
fn live_material_update_changes_extension() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    let mut prob = build_grid(5, 5, 0.2, 0.2, 0.4, 0.0);
    prob.pinned[0] = true;
    prob.pinned[4] = true;
    prob.materials = vec![ClothMaterial::isotropic(1000.0, 500.0, 5e-4, 0.5)];
    prob.masses = lumped_cloth_masses(prob.positions.len(), &prob.tris, &prob.uv, 0.5);
    let cfg = SimConfig {
        dt: 1.0 / 120.0,
        iterations: 24,
        damping_rate: 8.0,
        self_contact: false,
        enable_dat: false,
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu, &prob, cfg).expect("solver");
    solver.step_many(60);
    let y_stiff = solver.read_positions().expect("y_stiff")[22][1];

    // Live soften the membrane by 500x
    let soft = vec![ClothMaterial::isotropic(2.0, 1.0, 5e-4, 0.5)];
    solver.update_materials(&soft).expect("update_materials");
    solver.step_many(120);
    let y_soft = solver.read_positions().expect("y_soft")[22][1];
    assert!(
        y_soft < y_stiff - 0.01,
        "LiveMaterialUpdate did not soften cloth: y_stiff={y_stiff:.4}, y_soft={y_soft:.4}"
    );
}


#[test]
fn coiled_band_on_dense_collider_matches_resumable_contact_schedule() {
    let gpu = NedoGpu::new_headless().expect("GPU adapter");
    // Two close turns, edge/edge contact and a body large enough to require
    // BVH candidates, as in the cravat export. Compare the complete batch with
    // individually submitted sweeps so missed intermediate DAT passes show up.
    let mut p = build_grid(129, 17, 1.36, 0.08, 0.04, 0.0);
    for (point, uv) in p.positions.iter_mut().zip(&p.uv) {
        let theta = uv[0] / 1.36 * 2.0 * std::f64::consts::TAU;
        let radius = 0.104 + 0.006 * uv[0];
        *point = [radius * theta.cos(), point[1], radius * theta.sin()];
    }
    p.colliders.push(build_sphere(0.1, 108, 220));
    let cfg = SimConfig {
        dt: 1.0 / 1200.0,
        iterations: 12,
        self_contact: true,
        enable_ee_self_contact: true,
        enable_dat: true,
        colored_gauss_seidel: true,
        ..Default::default()
    };
    let mut solver = NedoSolver::new(gpu.clone(), &p, cfg.clone()).unwrap();
    solver.step_many(8);
    let positions = solver.read_positions().unwrap();
    assert_eq!(solver.read_stats().unwrap().nonfinite, 0);
    let mut reference = NedoSolver::new(gpu, &p, cfg).unwrap();
    for _ in 0..8 {
        reference.begin_resumable_step_time();
        for chunk in reference.step_chunks(1) {
            reference.encode_ops(&chunk.ops);
        }
    }
    for (a, b) in positions.iter().zip(reference.read_positions().unwrap()) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-5, "{a:?} vs {b:?}");
        }
    }
}
