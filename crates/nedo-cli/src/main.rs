// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! `nedo-cli`: Standalone Strix Halo NeDO runner, PyTorch parity verifier, and benchmark suite.

use std::time::Instant;

use clap::{Parser, Subcommand};
use nedo_core::{
    ClothMaterial, ColliderMesh, NedoGpu, NedoSolver, Problem, SimConfig, TetMaterial,
    lumped_cloth_masses,
};

#[derive(Parser)]
#[command(name = "nedo-cli", about = "Standalone Neural Deformable Optimizer (NeDO) for Strix Halo / Vulkan")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print GPU adapter, Vulkan/wgpu features, and selected compute tier.
    Info,
    /// Verify 3-step numerical parity against upstream PyTorch checkpoints/2026-12-05.pt.
    Parity,
    /// Run full benchmark suite (45.4K-tri two-layers scale, 150K couture, 100:1 stiffness, volumetric tet, DAT sphere).
    Bench {
        /// Number of timed steps per benchmark.
        #[arg(long, default_value_t = 30)]
        steps: u32,
        /// Include the 150K-vertex couture stress test.
        #[arg(long, default_value_t = true)]
        couture: bool,
    },
    /// Profile per-kernel GPU hardware timestamps on 45.4K tris and 150K verts.
    Profile,
}

#[allow(clippy::too_many_arguments)]
fn grid_sheet(
    nx: usize,
    ny: usize,
    size_x: f64,
    size_y: f64,
    y0: f64,
    pin_top_corners: bool,
    pin_top_edge: bool,
    mat: ClothMaterial,
) -> Problem {
    let n = nx * ny;
    let mut positions = Vec::with_capacity(n);
    let mut uv = Vec::with_capacity(n);
    let mut pinned = vec![false; n];
    for j in 0..ny {
        let v = j as f64 / (ny - 1) as f64;
        for i in 0..nx {
            let u = i as f64 / (nx - 1) as f64;
            positions.push([(u - 0.5) * size_x, y0, (v - 0.5) * size_y]);
            uv.push([u * size_x, v * size_y]);
            let idx = j * nx + i;
            if (pin_top_edge && j == 0) || (pin_top_corners && j == 0 && (i == 0 || i + 1 == nx)) {
                pinned[idx] = true;
            }
        }
    }
    let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let a = (j * nx + i) as u32;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    let masses = lumped_cloth_masses(n, &tris, &uv, mat.density);
    Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses,
        pinned,
        uv,
        tri_material: vec![0; tris.len()],
        tris,
        materials: vec![mat],
        ..Default::default()
    }
}

fn tet_cube(nx: usize, ny: usize, nz: usize, size: f64, y_offset: f64, tm: TetMaterial) -> Problem {
    let n = nx * ny * nz;
    let mut positions = Vec::with_capacity(n);
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 / (nx - 1) as f64 - 0.5) * size;
                let y = (j as f64 / (ny - 1) as f64) * size + y_offset;
                let z = (k as f64 / (nz - 1) as f64 - 0.5) * size;
                positions.push([x, y, z]);
            }
        }
    }
    let mut tets = Vec::new();
    let mut masses = vec![0.0; n];
    let cell_vol = (size / (nx - 1) as f64) * (size / (ny - 1) as f64) * (size / (nz - 1) as f64);
    let tet_mass = tm.density * (cell_vol / 6.0);
    for k in 0..(nz - 1) {
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let v000 = idx(i, j, k) as u32;
                let v100 = idx(i + 1, j, k) as u32;
                let v010 = idx(i, j + 1, k) as u32;
                let v110 = idx(i + 1, j + 1, k) as u32;
                let v001 = idx(i, j, k + 1) as u32;
                let v101 = idx(i + 1, j, k + 1) as u32;
                let v011 = idx(i, j + 1, k + 1) as u32;
                let v111 = idx(i + 1, j + 1, k + 1) as u32;
                // 6-tet Kuhn triangulation with positive orientation
                let cube_tets = [
                    [v000, v100, v110, v111],
                    [v000, v110, v010, v111],
                    [v000, v010, v011, v111],
                    [v000, v011, v001, v111],
                    [v000, v001, v101, v111],
                    [v000, v101, v100, v111],
                ];
                for t in cube_tets {
                    tets.push(t);
                    for &v in &t {
                        masses[v as usize] += tet_mass / 4.0;
                    }
                }
            }
        }
    }
    Problem {
        positions,
        velocities: vec![[0.0; 3]; n],
        masses,
        pinned: vec![false; n],
        tet_material: vec![0; tets.len()],
        tets,
        tet_materials: vec![tm],
        ground_y: Some(0.0),
        ground_stiffness: 5.0e4,
        ground_friction: 0.5,
        ..Default::default()
    }
}

#[allow(clippy::excessive_precision)]
fn run_parity(gpu: NedoGpu) {
    const GRAD_0: [[f32; 3]; 9] = [
        [9.634576440e-01, 7.436420321e-01, 4.503585994e-01],
        [-1.052760482e+00, 3.392091990e-01, -6.172724366e-01],
        [-2.153373882e-02, -8.023334742e-01, -3.760676384e-01],
        [8.243615031e-01, -1.962393224e-01, 1.207438931e-01],
        [-5.554519296e-01, 4.577282816e-02, -1.158461332e+00],
        [-1.084023640e-01, -6.923368573e-01, -4.356180727e-01],
        [-1.116829589e-01, -3.107976913e-01, -2.960003018e-01],
        [-3.153719008e-02, -4.142771363e-01, 1.654492170e-01],
        [-7.787862420e-01, 4.978180528e-01, -4.398929179e-01],
    ];
    const EXP_DIR_0: [[f32; 3]; 9] = [
        [1.723254919e-01, -2.442015894e-02, 3.134640455e-01],
        [9.791411161e-01, -1.381100416e-01, 9.651944041e-01],
        [4.700675011e-01, 1.722164601e-01, 3.722813427e-01],
        [-8.568167090e-01, 6.445224285e-01, 6.542854011e-02],
        [9.005367756e-01, -6.604955345e-02, 9.969386458e-01],
        [7.989077568e-01, 9.705157876e-01, 9.593329430e-01],
        [6.152346358e-02, 9.785402417e-01, 6.555683017e-01],
        [2.211860418e-01, 9.661035538e-01, -3.209124506e-01],
        [9.836282134e-01, -4.550049901e-01, 9.504119158e-01],
    ];
    const EXP_UPD_0: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [2.618273720e-04, -3.705495692e-05, 2.614371188e-04],
        [0.0, 0.0, 0.0],
        [-2.291171986e-04, 1.729255164e-04, 1.772228279e-05],
        [2.408081782e-04, -1.772111136e-05, 2.700354962e-04],
        [2.136320545e-04, 2.603896137e-04, 2.598494466e-04],
        [1.645169141e-05, 2.625425695e-04, 1.775703277e-04],
        [5.914628855e-05, 2.592058154e-04, -8.692386473e-05],
        [2.630272356e-04, -1.220779523e-04, 2.574330720e-04],
    ];
    const EXP_LS_0: [f32; 3] = [-8.226745605e+00, -8.223403931e+00, -8.213891029e+00];

    const GRAD_1: [[f32; 3]; 9] = [
        [-2.113668621e-01, 3.280768991e-01, 1.717898995e-01],
        [-2.722938359e-01, -8.882165700e-02, -2.284557521e-01],
        [-1.645343155e-01, 1.950596832e-02, 5.666794777e-01],
        [2.947377264e-01, -1.086136028e-01, -2.636472285e-01],
        [3.194988966e-01, 3.633441776e-02, 5.776284263e-02],
        [2.163497265e-03, -3.557242081e-02, 4.926759005e-02],
        [-2.860339880e-01, -5.515996218e-01, -1.877007633e-01],
        [7.035067677e-01, 8.994683623e-02, -2.245206945e-02],
        [1.146099642e-01, -1.411100030e-01, 2.640750408e-01],
    ];
    const EXP_DIR_1: [[f32; 3]; 9] = [
        [-4.715373740e-02, 6.774861831e-03, 5.517762154e-02],
        [1.892072260e-01, 1.610122919e-01, 3.202832937e-01],
        [-1.552174892e-02, 5.243964959e-03, 7.859721780e-03],
        [-4.363332987e-01, 5.008273125e-01, 3.851584494e-01],
        [-3.392527401e-01, -1.762514561e-02, -6.179633364e-02],
        [-1.048076078e-01, -1.166774239e-02, -1.584928036e-01],
        [-2.644473687e-02, 7.971330881e-01, 3.765593767e-01],
        [-3.690158725e-01, 1.359437555e-01, 8.141165972e-02],
        [-2.287798822e-01, 1.189126521e-01, -2.351707071e-01],
    ];
    const EXP_UPD_1: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [8.674619312e-05, 7.664335863e-05, 1.358234877e-04],
        [0.0, 0.0, 0.0],
        [-2.000465465e-04, 2.383984829e-04, 1.633352949e-04],
        [-1.555378403e-04, -8.389733921e-06, -2.620615669e-05],
        [-4.805134085e-05, -5.553954452e-06, -6.721251702e-05],
        [-1.212416828e-05, 3.794428194e-04, 1.596886577e-04],
        [-1.691834041e-04, 6.471049710e-05, 3.452448436e-05],
        [-1.048891427e-04, 5.660353418e-05, -9.972954285e-05],
    ];
    const EXP_LS_1: [f32; 3] = [-7.687611580e+00, -7.650073051e+00, -7.765604973e+00];

    const GRAD_2: [[f32; 3]; 9] = [
        [1.141201630e-01, 5.164359696e-03, 7.281095535e-02],
        [-7.106419653e-02, -6.020683050e-02, 9.604488313e-02],
        [4.048142955e-02, -1.354342997e-01, 1.334702969e-01],
        [4.835392907e-02, -1.975616813e-02, -1.023352426e-02],
        [-5.991530418e-02, 4.770564288e-02, 7.261772454e-02],
        [9.115186520e-03, -3.890652210e-02, 5.279165134e-02],
        [1.031091586e-01, 2.408363298e-02, 1.325353701e-02],
        [7.642406225e-02, 1.095009670e-01, 3.398909792e-02],
        [7.199674845e-02, 4.114076123e-02, -5.733190104e-02],
    ];
    const EXP_DIR_2: [[f32; 3]; 9] = [
        [-8.398512378e-03, 1.437925175e-02, -3.628404345e-03],
        [1.210834831e-01, 1.417585760e-01, -1.147174388e-01],
        [-2.720872639e-03, 5.750665814e-02, -6.266050786e-02],
        [-1.130441427e-01, 7.786988281e-03, 1.028053183e-02],
        [5.205810815e-02, -1.137201488e-01, -1.591439247e-01],
        [-5.501262099e-02, 9.794677049e-02, -1.393270195e-01],
        [-1.740460694e-01, -1.994999312e-02, 6.620082539e-03],
        [-1.366022527e-01, -2.039568424e-01, -2.531418018e-02],
        [-1.596827358e-01, -2.544195205e-02, -1.173890289e-02],
    ];
    const EXP_UPD_2: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [4.145770436e-05, 5.356485053e-05, -3.656565241e-05],
        [0.0, 0.0, 0.0],
        [-3.870511864e-05, 2.942388846e-06, 3.276872121e-06],
        [1.782414620e-05, -4.297025953e-05, -5.072639033e-05],
        [-1.883573896e-05, 3.701013702e-05, -4.440984412e-05],
        [-5.959153350e-05, -7.538298178e-06, 2.110120704e-06],
        [-4.677116522e-05, -7.706706674e-05, -8.068777788e-06],
        [-5.467368101e-05, -9.613488146e-06, -3.741721002e-06],
    ];
    const EXP_LS_2: [f32; 3] = [-7.979561806e+00, -7.880987644e+00, -8.051117897e+00];

    let mat = ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.2);
    let prob = grid_sheet(3, 3, 1.0, 1.0, 0.0, true, false, mat);
    let cfg = SimConfig {
        self_contact: false,
        enable_dat: false,
        ..SimConfig::default()
    };
    let solver = NedoSolver::new(gpu, &prob, cfg).expect("solver init failed");

    println!("=== 3-Step PyTorch Parity ({}) ===", solver.gpu.tier.name());
    let steps = [
        (&GRAD_0, &EXP_DIR_0, &EXP_UPD_0, EXP_LS_0),
        (&GRAD_1, &EXP_DIR_1, &EXP_UPD_1, EXP_LS_1),
        (&GRAD_2, &EXP_DIR_2, &EXP_UPD_2, EXP_LS_2),
    ];
    for (k, (g, ed, eu, els)) in steps.iter().enumerate() {
        let (ls, dirs, upds) = solver.run_network_only_step(*g, &prob.pinned).expect("parity step");
        let max_ls = (0..3).map(|c| (ls[c] - els[c]).abs()).fold(0.0f32, f32::max);
        let mut max_dir = 0.0f32;
        let mut max_upd = 0.0f32;
        for i in 0..9 {
            for c in 0..3 {
                max_dir = max_dir.max((dirs[i][c] - ed[i][c]).abs());
                max_upd = max_upd.max((upds[i][c] - eu[i][c]).abs());
            }
        }
        println!("  Step {k}: max_ls_err={max_ls:.3e}, max_dir_err={max_dir:.3e}, max_upd_err={max_upd:.3e}");
        assert!(max_ls < 2.5e-2, "log_scale mismatch on step {k}");
        assert!(max_dir < 2.5e-2, "direction mismatch on step {k}");
        assert!(max_upd < 2.5e-5, "update mismatch on step {k}");
    }
    println!("  PARITY PASS!");
}

fn run_bench(gpu: NedoGpu, steps: u32, include_couture: bool) {
    println!("=== nedo-strix Benchmark Suite ===");
    if let Some(info) = &gpu.adapter_info {
        println!("Adapter : {} ({:?}, {})", info.name, info.backend, info.driver);
    }
    println!("Tier    : {} (tile B={})", gpu.tier.name(), gpu.tier.tile_verts());
    println!();

    // 1. Upstream two-layers scale: 23.1K verts / 45.4K tris (152 x 152 sheet) @ h=1/300
    let cloth = ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.25);
    let prob_45k = grid_sheet(152, 152, 1.5, 1.5, 1.5, true, false, cloth);
    for &(label, iters, sc) in &[
        ("45.4K tris (no-SC, 5 it)", 5, false),
        ("45.4K tris (SC+DAT, 5 it)", 5, true),
        ("45.4K tris (SC+DAT, 10 it)", 10, true),
        ("45.4K tris (SC+DAT, 20 it)", 20, true),
    ] {
        let cfg = SimConfig {
            dt: 1.0 / 300.0,
            iterations: iters,
            self_contact: sc,
            enable_dat: sc,
            ..SimConfig::default()
        };
        let mut s = NedoSolver::new(gpu.clone(), &prob_45k, cfg).expect("init 45K");
        s.step_many(5);
        s.gpu.sync();
        let t0 = Instant::now();
        s.step_many(steps);
        s.gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let eff_fps = 1000.0 / (ms * 5.0); // 5 substeps per 60 Hz frame at h=1/300
        let st = s.read_stats().expect("stats");
        println!(
            "  {label:<28} | {:6.3} ms/step ({:6.2} eff. FPS @ 60Hz) | res_rms={:.3e} vt={} nf={}",
            ms, eff_fps, st.residual_rms, st.vt_pairs, st.nonfinite
        );
        assert_eq!(st.nonfinite, 0);
    }

    // 2. 100:1 Mixed stiffness ratio sheet
    let soft = ClothMaterial::isotropic(10.0, 5.0, 1e-4, 0.2);
    let stiff = ClothMaterial::isotropic(1000.0, 500.0, 1e-2, 0.2);
    let mut mixed = grid_sheet(33, 33, 1.0, 1.0, 1.0, false, true, soft);
    mixed.materials.push(stiff);
    for (ti, tri) in mixed.tris.iter().enumerate() {
        if ((tri[0] as usize) / 33 / 4) % 2 == 1 {
            mixed.tri_material[ti] = 1;
        }
    }
    {
        let cfg = SimConfig {
            dt: 1.0 / 120.0,
            iterations: 15,
            self_contact: false,
            enable_dat: false,
            ..SimConfig::default()
        };
        let mut s = NedoSolver::new(gpu.clone(), &mixed, cfg).expect("mixed");
        s.step_many(2);
        s.gpu.sync();
        let t0 = Instant::now();
        s.step_many(steps);
        s.gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let st = s.read_stats().expect("stats");
        println!(
            "  {:<28} | {:6.3} ms/step | res_rms={:.3e} nf={}",
            "100:1 mixed 1K verts (15 it)", ms, st.residual_rms, st.nonfinite
        );
        assert_eq!(st.nonfinite, 0);
    }

    // 3. Volumetric Stable Neo-Hookean squishy cube drop onto ground plane
    {
        let tm = TetMaterial::from_young_poisson(1.0e5, 0.4, 1000.0);
        let tet_prob = tet_cube(11, 11, 11, 0.3, 0.25, tm); // 1,331 verts, 6,000 tets
        let cfg = SimConfig {
            dt: 1.0 / 300.0,
            iterations: 15,
            self_contact: false,
            enable_dat: false,
            ..SimConfig::default()
        };
        let mut s = NedoSolver::new(gpu.clone(), &tet_prob, cfg).expect("tet");
        s.step_many(2);
        s.gpu.sync();
        let t0 = Instant::now();
        s.step_many(steps);
        s.gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let st = s.read_stats().expect("stats");
        let pos = s.read_positions().expect("pos");
        let min_y = pos.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        println!(
            "  {:<28} | {:6.3} ms/step | res_rms={:.3e} min_y={min_y:.4}m nf={}",
            "Volumetric 6K tets (15 it)", ms, st.residual_rms, st.nonfinite
        );
        assert_eq!(st.nonfinite, 0);
    }

    // 4. 2-Layer cloth sphere drop with Spatial-Hash VT + DAT
    {
        let mat = ClothMaterial::isotropic(40.0, 20.0, 2e-4, 0.2);
        let s0 = grid_sheet(31, 31, 1.0, 1.0, 0.25, false, false, mat);
        let s1 = grid_sheet(31, 31, 1.0, 1.0, 0.265, false, false, mat);
        let n0 = s0.positions.len() as u32;
        let mut prob = s0;
        prob.positions.extend(s1.positions);
        prob.velocities.extend(s1.velocities);
        prob.masses.extend(s1.masses);
        prob.pinned.extend(s1.pinned);
        prob.uv.extend(s1.uv);
        prob.tris.extend(s1.tris.into_iter().map(|t| [t[0] + n0, t[1] + n0, t[2] + n0]));
        prob.tri_material.extend(s1.tri_material);

        let (mut cpos, mut ctris) = (Vec::new(), Vec::new());
        let (rings, segs, r) = (10usize, 16usize, 0.2f64);
        for j in 0..=rings {
            let phi = std::f64::consts::PI * j as f64 / rings as f64;
            for i in 0..segs {
                let th = 2.0 * std::f64::consts::PI * i as f64 / segs as f64;
                cpos.push([r * phi.sin() * th.cos(), r * phi.cos(), r * phi.sin() * th.sin()]);
            }
        }
        for j in 0..rings {
            for i in 0..segs {
                let i1 = (i + 1) % segs;
                let a = (j * segs + i) as u32;
                let b = (j * segs + i1) as u32;
                let c = ((j + 1) * segs + i) as u32;
                let d = ((j + 1) * segs + i1) as u32;
                ctris.push([a, b, c]);
                ctris.push([b, d, c]);
            }
        }
        prob.colliders.push(ColliderMesh {
            prev_positions: cpos.clone(),
            positions: cpos,
            tris: ctris,
            radius: 0.005,
            stiffness: 2000.0,
            friction: 0.5,
        });
        let cfg = SimConfig {
            dt: 1.0 / 300.0,
            iterations: 10,
            self_contact: true,
            enable_dat: true,
            ..SimConfig::default()
        };
        let mut s = NedoSolver::new(gpu.clone(), &prob, cfg).expect("sphere");
        let t0 = Instant::now();
        s.step_many(100);
        s.gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 100.0;
        let st = s.read_stats().expect("stats");
        let pos = s.read_positions().expect("pos");
        let min_r = pos
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .fold(f32::INFINITY, f32::min);
        println!(
            "  {:<28} | {:6.3} ms/step | res_rms={:.3e} min_r={min_r:.4}m vt={} nf={}",
            "2-layer DAT sphere (10 it)", ms, st.residual_rms, st.vt_pairs, st.nonfinite
        );
        assert_eq!(st.nonfinite, 0);
        assert!(min_r >= 0.195, "sphere penetration: min_r={min_r}");
    }

    // 5. Couture 150K-vert stress test (388 x 388 = 150,544 verts, 299,538 tris)
    if include_couture {
        let prob_150k = grid_sheet(388, 388, 2.0, 2.0, 2.0, true, false, cloth);
        let cfg = SimConfig {
            dt: 1.0 / 300.0,
            iterations: 10,
            self_contact: false,
            enable_dat: false,
            ..SimConfig::default()
        };
        let mut s = NedoSolver::new(gpu.clone(), &prob_150k, cfg).expect("150K");
        s.step_many(1);
        s.gpu.sync();
        let bench_steps = steps.min(10);
        let t0 = Instant::now();
        s.step_many(bench_steps);
        s.gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / bench_steps as f64;
        let st = s.read_stats().expect("stats");
        println!(
            "  {:<28} | {:6.3} ms/step | res_rms={:.3e} nf={}",
            "Couture 150K verts (10 it)", ms, st.residual_rms, st.nonfinite
        );
        assert_eq!(st.nonfinite, 0);
    }
}

fn main() {
    let cli = Cli::parse();
    let gpu = NedoGpu::new_headless().expect("failed to initialize GPU");
    match cli.cmd {
        Cmd::Info => {
            println!("Adapter  : {:?}", gpu.adapter_info);
            println!("Tier     : {}", gpu.tier.name());
            println!("Features : {:?}", gpu.features);
            println!(
                "Limits   : max_workgroup_storage={} B, max_storage_binding={} MiB",
                gpu.limits.max_compute_workgroup_storage_size,
                gpu.limits.max_storage_buffer_binding_size / (1024 * 1024),
            );
            println!("CoopMat  : {} configs", gpu.coop_matrix_props.len());
            for c in &gpu.coop_matrix_props {
                println!(
                    "           {}x{}x{} ab={:?} cr={:?} sat={}",
                    c.m_size, c.n_size, c.k_size, c.ab_type, c.cr_type, c.saturating_accumulation
                );
            }
        }
        Cmd::Parity => run_parity(gpu),
        Cmd::Bench { steps, couture } => {
            run_parity(gpu.clone());
            println!();
            run_bench(gpu, steps, couture);
        }
        Cmd::Profile => {
            let cloth = ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.25);
            for &(label, nx, ny, iters, sc) in &[
                ("45.4K tris (SC+DAT, 5 it)", 152usize, 152usize, 5u32, true),
                ("45.4K tris (SC+DAT, 10 it)", 152, 152, 10, true),
                ("Couture 150K verts (10 it)", 388, 388, 10, false),
            ] {
                let prob = grid_sheet(nx, ny, 1.5, 1.5, 1.5, true, false, cloth);
                let cfg = SimConfig {
                    dt: 1.0 / 300.0,
                    iterations: iters,
                    self_contact: sc,
                    enable_dat: sc,
                    ..SimConfig::default()
                };
                let mut s = NedoSolver::new(gpu.clone(), &prob, cfg).expect("init");
                s.step_many(10);
                s.gpu.sync();
                let mut acc = nedo_core::StepProfile::default();
                let n_s = 5;
                for _ in 0..n_s {
                    let p = s.profile_step().expect("profile");
                    acc.detect_ms += p.detect_ms;
                    acc.eval_elem_ms += p.eval_elem_ms;
                    acc.extra_grad_ms += p.extra_grad_ms;
                    acc.reduce_ms += p.reduce_ms;
                    acc.encode_ms += p.encode_ms;
                    acc.update_ms += p.update_ms;
                    acc.scale_ms += p.scale_ms;
                    acc.propose_accept_ms += p.propose_accept_ms;
                    acc.dat_ms += p.dat_ms;
                    acc.total_ms += p.total_ms;
                }
                let d = n_s as f64;
                println!(
                    "=== GPU Profile: {label} (avg {n_s} steps, total={:.3} ms) ===",
                    acc.total_ms / d
                );
                for (k, v) in [
                    ("update (GNN+MLP+dir)", acc.update_ms / d),
                    ("encode (in+LN)", acc.encode_ms / d),
                    ("eval_elem (phys)", acc.eval_elem_ms / d),
                    ("extra_grad (VT/cons)", acc.extra_grad_ms / d),
                    ("dat (truncation)", acc.dat_ms / d),
                    ("detect (spatial hash)", acc.detect_ms / d),
                    ("reduce (RMS)", acc.reduce_ms / d),
                    ("propose+accept", acc.propose_accept_ms / d),
                    ("scale (controller)", acc.scale_ms / d),
                ] {
                    println!(
                        "  {:<22}: {:6.3} ms ({:5.1}%)",
                        k,
                        v,
                        100.0 * v / (acc.total_ms / d).max(1e-9)
                    );
                }
                println!();
            }
        }
    }
}
