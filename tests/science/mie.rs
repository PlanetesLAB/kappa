use std::f64::consts::PI;

use approx::assert_relative_eq;
use num_complex::Complex64;

use kappa::mie::MieConfig;
use kappa::mie::de_rooij_1984;

fn make_cfg(
    radius: f64,
    wavelength: f64,
    refractive_index: Complex64,
    n_angles: usize,
) -> MieConfig {
    let nf = n_angles as f64;
    let theta_min = 180.0 * 0.5 / nf;
    let theta_max = 180.0 * (nf - 0.5) / nf;
    MieConfig {
        n_angles,
        delta: 1e-14,
        theta_min,
        theta_max,
        step: (theta_max - theta_min) / (nf - 1.0),
        wavelength,
        refractive_index,
        radius,
    }
}

#[test]
fn mie_mueller_identity_and_rayleigh_limit() {
    let cfg = make_cfg(1.0, 2.0 * PI / 3.0, Complex64::new(1.5, 0.1), 180);
    let res = de_rooij_1984(&cfg).unwrap();
    assert_relative_eq!(res.q_ext, 3.021_998_248, max_relative = 1e-7);
    assert_relative_eq!(res.q_sca, 2.126_748_708, max_relative = 1e-7);
    for j in 0..cfg.n_angles {
        let lhs = res.f11[j].powi(2);
        let rhs = res.f12[j].powi(2) + res.f33[j].powi(2) + res.f34[j].powi(2);
        assert_relative_eq!(lhs, rhs, max_relative = 1e-12);
    }

    // Deep Rayleigh limit (x = 2*pi*1e-4)
    let ray = make_cfg(1e-4, 1.0, Complex64::new(1.5, 0.01), 180);
    let rayleigh = de_rooij_1984(&ray).unwrap();
    let x = 2.0 * PI * 1e-4;
    let m = ray.refractive_index;
    let alpha_fac = (m * m - 1.0) / (m * m + 2.0);
    let q_sca_ray = 8.0 / 3.0 * x.powi(4) * alpha_fac.norm_sqr();
    let q_abs_ray = 4.0 * x * alpha_fac.im;
    assert_relative_eq!(rayleigh.q_sca, q_sca_ray, max_relative = 1e-4);
    assert_relative_eq!(
        rayleigh.q_ext - rayleigh.q_sca,
        q_abs_ray,
        max_relative = 1e-4
    );
}

#[test]
fn mie_asymmetry_parameter_matches_bohren_huffman() {
    // Reference values from the Bohren & Huffman (1983) BHMIE algorithm.
    for (x, m, g_ref) in [
        (3.0, Complex64::new(1.5, 0.1), 0.782_128_057),
        (0.5, Complex64::new(1.7, 0.1), 0.053_841_525),
    ] {
        let res = de_rooij_1984(&make_cfg(1.0, 2.0 * PI / x, m, 180)).unwrap();
        assert_relative_eq!(res.g_q_sca / res.q_sca, g_ref, max_relative = 1e-8);
    }
}

#[test]
fn mie_small_sphere_keeps_quadrupole_terms() {
    // x = 0.005: the dipole term alone is below an absolute threshold of 1e-12.
    let wavelength = 2.0 * PI / 0.005;
    let m = Complex64::new(1.7, 0.1);
    let mut cfg = make_cfg(1.0, wavelength, m, 180);
    cfg.delta = 1e-12;
    let res = de_rooij_1984(&cfg).unwrap();
    cfg.delta = 1e-30;
    let reference = de_rooij_1984(&cfg).unwrap();
    for j in [0, 45, 90, 135, 179] {
        assert_relative_eq!(res.f11[j], reference.f11[j], max_relative = 1e-8);
        assert_relative_eq!(res.f34[j], reference.f34[j], max_relative = 1e-8);
    }
}

#[test]
fn mie_sub_unity_refractive_index_large_x() {
    // Regression test for n_d < nmax when |m| < 1 (e.g. CO2 ice near 4.2 um).
    let x = 200.0;
    let cfg = make_cfg(1.0, 2.0 * PI / x, Complex64::new(0.5, 0.05), 180);
    let res = de_rooij_1984(&cfg).unwrap();
    assert_relative_eq!(res.q_ext, 2.043_146_32, max_relative = 1e-6);
    assert_relative_eq!(res.q_sca, 1.671_128_76, max_relative = 1e-6);
}
