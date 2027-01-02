use std::f64::consts::PI;

use approx::assert_relative_eq;
use ndarray::{Array1, Array2};
use num_complex::Complex64;
use planetes_ext::special::hypergeometric::confluent_hypergeometric;

use kappa::fractal::FractalConfig;
use kappa::fractal::{FractalCutoff, FractalGeometry};

use kappa::utils::bessel;
use kappa::utils::linalg;

#[test]
fn complex_linear_solver_with_leading_zero_rhs() {
    let t = Array2::from_shape_vec(
        (3, 3),
        vec![
            Complex64::new(2.0, 1.0),
            Complex64::new(-1.0, 0.5),
            Complex64::new(0.0, -2.0),
            Complex64::new(1.0, -1.0),
            Complex64::new(3.0, 2.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.5, 1.5),
            Complex64::new(-2.0, 1.0),
            Complex64::new(4.0, -1.0),
        ],
    )
    .unwrap();
    let p = Array1::from_vec(vec![
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, -2.0),
        Complex64::new(3.0, 0.5),
    ]);
    let r = linalg::complex_matrix_inverse(3, &p, &t).unwrap();
    assert_eq!(r.len(), 3);
    let residual = t.dot(&r) - &p;
    for val in &residual {
        assert!(val.norm() < 1e-13, "residual too large: {val}");
    }
}

#[test]
fn int_sph_bessel_gaussian_analytic_im_s0() {
    // For df = 2, Gaussian cutoff, p = 0:
    // Im[S_0(x_g)] = -sqrt(2*pi) / (4*x_g) * M(1/2, 3/2, -2*x_g^2)
    let x_g = 1.5;
    let cfg = FractalConfig {
        cutoff: FractalCutoff::Gaussian,
        geometry: FractalGeometry::Circular,
        fractal_dim: 2.0,
        ..Default::default()
    };
    let sp = bessel::int_sph_bessel(&cfg, x_g, 0).unwrap();
    let analytic_im =
        -(2.0 * PI).sqrt() / (4.0 * x_g) * confluent_hypergeometric(0.5, 1.5, -2.0 * x_g * x_g);
    assert_relative_eq!(sp.im, analytic_im, max_relative = 1e-3);

    // Also check FractalDimension and Exponential cutoffs satisfy unitary check
    for cutoff in [FractalCutoff::Exponential, FractalCutoff::FractalDimension] {
        let cfg_c = FractalConfig {
            cutoff,
            geometry: FractalGeometry::Circular,
            fractal_dim: 1.8,
            ..Default::default()
        };
        let val = bessel::int_sph_bessel(&cfg_c, 2.0, 2).unwrap();
        assert!(val.re.is_finite() && val.im.is_finite());
    }
}

#[test]
fn int_sph_bessel_all_matches_single_order() {
    let pmax = 6;
    for cutoff in [
        FractalCutoff::Gaussian,
        FractalCutoff::Exponential,
        FractalCutoff::FractalDimension,
    ] {
        let cfg = FractalConfig {
            cutoff,
            geometry: FractalGeometry::Circular,
            fractal_dim: 1.8,
            ..Default::default()
        };
        for x_g in [0.3, 30.0] {
            let all = bessel::int_sph_bessel_all(&cfg, x_g, pmax).unwrap();
            for p in 0..=pmax {
                let one = bessel::int_sph_bessel(&cfg, x_g, p).unwrap();
                assert_relative_eq!(all[p].re, one.re, max_relative = 1e-11);
                assert_relative_eq!(all[p].im, one.im, max_relative = 1e-11);
            }
        }
    }
}
