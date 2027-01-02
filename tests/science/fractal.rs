use std::f64::consts::PI;

use approx::assert_relative_eq;
use num_complex::Complex64;

use kappa::fractal::FractalConfig;
use kappa::fractal::mean_scattering;
use kappa::fractal::{FractalCutoff, FractalGeometry, FractalSolver};

#[test]
fn mmf_matches_reference_for_df_below_and_above_two() {
    let r_agg: f64 = 0.5;
    let rho = 3.0;
    let mass = 4.0 * PI / 3.0 * r_agg.powi(3) * rho;
    let to_kappa = 1e4 / mass;

    let cfg_18 = FractalConfig {
        solver: FractalSolver::ModifiedMeanField,
        cutoff: FractalCutoff::Gaussian,
        geometry: FractalGeometry::Tazaki,
        n_angles: 91,
        n_monomers: 125.0,
        monomer_radius: 0.1,
        fractal_dim: 1.8,
        prefactor: 1.3,
        wavelength: 10.0,
        refractive_index: Complex64::new(1.6, 0.01),
        ..Default::default()
    };
    let res_18 = mean_scattering(&cfg_18).unwrap();
    assert_relative_eq!(res_18.c_abs * to_kappa, 29.6922, max_relative = 1e-4);
    assert_relative_eq!(res_18.c_sca * to_kappa, 10.8906, max_relative = 1e-4);
    assert_relative_eq!(res_18.c_ext * to_kappa, 40.5828, max_relative = 1e-4);
    assert_relative_eq!(res_18.g, 0.146772, max_relative = 2e-3);

    let cfg_25 = FractalConfig {
        fractal_dim: 2.5,
        ..cfg_18
    };
    let res_25 = mean_scattering(&cfg_25).unwrap();
    assert_relative_eq!(res_25.c_abs * to_kappa, 30.2164, max_relative = 1e-4);
    assert_relative_eq!(res_25.c_sca * to_kappa, 14.3306, max_relative = 1e-4);
    assert_relative_eq!(res_25.c_ext * to_kappa, 44.5470, max_relative = 1e-4);
    assert_relative_eq!(res_25.g, 0.0406998, max_relative = 2e-3);
}

#[test]
fn mmf_single_monomer_limit_matches_mie_including_f34_sign() {
    let monomer_radius: f64 = 0.10001;
    let wavelength: f64 = 1.0;
    let k = 2.0 * PI / wavelength;
    let rho = 3.0;
    let mass = 4.0 * PI / 3.0 * monomer_radius.powi(3) * rho;
    let to_kappa = 1e4 / mass;

    let cfg = FractalConfig {
        solver: FractalSolver::ModifiedMeanField,
        cutoff: FractalCutoff::Gaussian,
        geometry: FractalGeometry::Tazaki,
        n_angles: 91,
        n_monomers: 1.0,
        monomer_radius,
        fractal_dim: 2.0,
        prefactor: 1.0,
        wavelength,
        refractive_index: Complex64::new(1.6, 0.01),
        ..Default::default()
    };
    let res = mean_scattering(&cfg).unwrap();
    assert_relative_eq!(res.c_abs * to_kappa, 363.379, max_relative = 1e-3);
    assert_relative_eq!(res.c_sca * to_kappa, 1260.10, max_relative = 1e-3);
    assert_relative_eq!(res.c_ext * to_kappa, 1623.48, max_relative = 1e-3);
    assert_relative_eq!(res.g, 0.0805527, max_relative = 2e-3);

    let factor = 4.0 * PI / (k * k * res.c_sca);
    let f11 = f64::midpoint(
        res.scattering_matrix[[45, 0]],
        res.scattering_matrix[[46, 0]],
    ) * factor;
    let f12 = f64::midpoint(
        res.scattering_matrix[[45, 1]],
        res.scattering_matrix[[46, 1]],
    ) * factor;
    let f33 = f64::midpoint(
        res.scattering_matrix[[45, 2]],
        res.scattering_matrix[[46, 2]],
    ) * factor;
    let f34 = f64::midpoint(
        res.scattering_matrix[[45, 3]],
        res.scattering_matrix[[46, 3]],
    ) * factor;
    assert_relative_eq!(f11, 1.28159, max_relative = 1e-3);
    assert_relative_eq!(f12, -0.417852, max_relative = 1e-3);
    assert_relative_eq!(f33, 1.21156, max_relative = 1e-3);
    assert_relative_eq!(f34, -5.68434e-4, max_relative = 2e-3);
}
