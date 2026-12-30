// Copyright 2026 Splatterface Games / Jetha.
// SPDX-License-Identifier: Apache-2.0
//! 3-step PyTorch numerical parity check of the network kernels
//! (`checkpoints/2026-12-05.pt`), used by `nedo-cli parity` and as the start-up
//! self-test that decides whether an advertised compute tier is actually usable.

use crate::gpu::{ComputeTier, NedoError, NedoGpu};
use crate::mesh::{ClothMaterial, Problem, SimConfig, lumped_cloth_masses};
use crate::solver::NedoSolver;

/// Maximum absolute log-scale error per step.
pub const LOG_SCALE_TOL: f32 = 2.5e-2;
/// Maximum absolute direction error per step.
pub const DIRECTION_TOL: f32 = 2.5e-2;
/// Maximum absolute update error per step.
pub const UPDATE_TOL: f32 = 2.5e-5;

/// Maximum absolute errors of one network step against the PyTorch reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParityStep {
    pub max_ls_err: f32,
    pub max_dir_err: f32,
    pub max_upd_err: f32,
}

impl ParityStep {
    /// The quantity that is out of tolerance, if any. Non-finite errors fail.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn mismatch(&self) -> Option<&'static str> {
        // Negated comparisons so that NaN counts as a mismatch.
        if !(self.max_ls_err < LOG_SCALE_TOL) {
            Some("log_scale")
        } else if !(self.max_dir_err < DIRECTION_TOL) {
            Some("direction")
        } else if !(self.max_upd_err < UPDATE_TOL) {
            Some("update")
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParityReport {
    pub tier: ComputeTier,
    pub steps: Vec<ParityStep>,
    /// GPU validation or internal error raised while running the check.
    pub gpu_error: Option<String>,
}

impl ParityReport {
    /// `None` when every step is within tolerance, otherwise a description of
    /// the first failure.
    pub fn failure(&self) -> Option<String> {
        if let Some(e) = &self.gpu_error {
            return Some(format!("GPU error: {e}"));
        }
        self.steps.iter().enumerate().find_map(|(k, s)| {
            s.mismatch().map(|what| {
                format!(
                    "{what} mismatch on step {k} (max_ls_err={:.3e}, max_dir_err={:.3e}, \
                     max_upd_err={:.3e})",
                    s.max_ls_err, s.max_dir_err, s.max_upd_err
                )
            })
        })
    }

    pub fn passed(&self) -> bool {
        self.failure().is_none()
    }
}

/// Maximum absolute difference; any non-finite value yields NaN.
fn max_abs_err(got: impl Iterator<Item = f32>, want: impl Iterator<Item = f32>) -> f32 {
    got.zip(want).fold(0.0f32, |m, (g, w)| {
        let e = (g - w).abs();
        if m.is_nan() || e.is_nan() { f32::NAN } else { m.max(e) }
    })
}

/// 3x3 unit sheet with the two top corners pinned (the reference problem).
fn parity_problem() -> Problem {
    const N: usize = 3;
    let mat = ClothMaterial::isotropic(25.0, 15.0, 5e-4, 0.2);
    let mut positions = Vec::with_capacity(N * N);
    let mut uv = Vec::with_capacity(N * N);
    let mut pinned = vec![false; N * N];
    for j in 0..N {
        let v = j as f64 / (N - 1) as f64;
        for i in 0..N {
            let u = i as f64 / (N - 1) as f64;
            positions.push([u - 0.5, 0.0, v - 0.5]);
            uv.push([u, v]);
            pinned[j * N + i] = j == 0 && (i == 0 || i + 1 == N);
        }
    }
    let mut tris = Vec::with_capacity(2 * (N - 1) * (N - 1));
    for j in 0..(N - 1) {
        for i in 0..(N - 1) {
            let a = (j * N + i) as u32;
            let b = a + 1;
            let c = a + N as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    let masses = lumped_cloth_masses(N * N, &tris, &uv, mat.density);
    Problem {
        positions,
        velocities: vec![[0.0; 3]; N * N],
        masses,
        pinned,
        uv,
        tri_material: vec![0; tris.len()],
        tris,
        materials: vec![mat],
        ..Default::default()
    }
}

/// Runs the 3-step parity check on `gpu.tier`. GPU validation and internal
/// errors raised by the tier's pipelines are reported in the result instead of
/// reaching the device's uncaptured-error handler.
pub fn run_parity(gpu: &NedoGpu) -> Result<ParityReport, NedoError> {
    let validation = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = gpu.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let steps = run_steps(gpu);
    let internal = pollster::block_on(internal.pop());
    let validation = pollster::block_on(validation.pop());
    if let Some(e) = validation.or(internal) {
        return Ok(ParityReport {
            tier: gpu.tier,
            steps: Vec::new(),
            gpu_error: Some(e.to_string()),
        });
    }
    Ok(ParityReport {
        tier: gpu.tier,
        steps: steps?,
        gpu_error: None,
    })
}

#[allow(clippy::excessive_precision)]
fn run_steps(gpu: &NedoGpu) -> Result<Vec<ParityStep>, NedoError> {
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

    let prob = parity_problem();
    let cfg = SimConfig {
        self_contact: false,
        enable_dat: false,
        ..SimConfig::default()
    };
    let solver = NedoSolver::new(gpu.clone(), &prob, cfg)?;

    let steps = [
        (&GRAD_0, &EXP_DIR_0, &EXP_UPD_0, EXP_LS_0),
        (&GRAD_1, &EXP_DIR_1, &EXP_UPD_1, EXP_LS_1),
        (&GRAD_2, &EXP_DIR_2, &EXP_UPD_2, EXP_LS_2),
    ];
    let mut out = Vec::with_capacity(steps.len());
    for (g, ed, eu, els) in steps {
        let (ls, dirs, upds) = solver.run_network_only_step(g, &prob.pinned)?;
        out.push(ParityStep {
            max_ls_err: max_abs_err(ls.into_iter(), els.into_iter()),
            max_dir_err: max_abs_err(
                dirs.iter().flatten().copied(),
                ed.iter().flatten().copied(),
            ),
            max_upd_err: max_abs_err(
                upds.iter().flatten().copied(),
                eu.iter().flatten().copied(),
            ),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(ls: f32, dir: f32, upd: f32) -> ParityReport {
        ParityReport {
            tier: ComputeTier::PortableF32,
            steps: vec![
                ParityStep {
                    max_ls_err: 1e-3,
                    max_dir_err: 1e-3,
                    max_upd_err: 1e-7,
                },
                ParityStep {
                    max_ls_err: ls,
                    max_dir_err: dir,
                    max_upd_err: upd,
                },
            ],
            gpu_error: None,
        }
    }

    #[test]
    fn tolerances() {
        assert!(report(2.4e-2, 2.4e-2, 2.4e-5).passed());
        assert!(report(2.5e-2, 0.0, 0.0).failure().unwrap().starts_with("log_scale mismatch on step 1"));
        assert!(report(0.0, 2.761e-2, 0.0).failure().unwrap().starts_with("direction mismatch on step 1"));
        assert!(report(0.0, 0.0, 2.701e-4).failure().unwrap().starts_with("update mismatch on step 1"));
    }

    #[test]
    fn non_finite_output_fails() {
        assert!(!report(f32::NAN, 0.0, 0.0).passed());
        assert!(!report(0.0, f32::INFINITY, 0.0).passed());
        assert!(max_abs_err([1.0, f32::NAN, 1.0].into_iter(), [1.0; 3].into_iter()).is_nan());
        assert!(max_abs_err([f32::INFINITY].into_iter(), [1.0].into_iter()).is_infinite());
        assert_eq!(max_abs_err([1.0, 3.0].into_iter(), [1.5, 1.0].into_iter()), 2.0);
    }

    #[test]
    fn gpu_error_fails() {
        let mut r = report(0.0, 0.0, 0.0);
        assert!(r.passed());
        r.gpu_error = Some("shader compilation failed".into());
        assert_eq!(r.failure().unwrap(), "GPU error: shader compilation failed");
    }
}
