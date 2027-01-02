use std::f64::consts::PI;

use approx::assert_relative_eq;
use num_complex::Complex64;

use kappa::mie::MieConfig;
use kappa::mie::de_rooij_1984;
use kappa::spheroid::SpheroidConfig;
use kappa::spheroid::SpheroidRegime;
use kappa::spheroid::{random_orientation, spheroid_depolarization, spheroid_surface_area};

#[test]
fn depolarization_and_surface_area_limits() {
    for ba in [0.25, 0.5, 0.999, 1.0, 1.001, 1.4, 3.0] {
        let (la, lb) = spheroid_depolarization(ba);
        assert_relative_eq!(la + 2.0 * lb, 1.0, max_relative = 1e-12);
        assert!(la > 0.0 && lb > 0.0);
        let area = spheroid_surface_area(ba);
        assert!(area >= 1.0 - 1e-12);
    }
    let (la, lb) = spheroid_depolarization(1.0);
    assert_relative_eq!(la, 1.0 / 3.0, max_relative = 1e-12);
    assert_relative_eq!(lb, 1.0 / 3.0, max_relative = 1e-12);
    assert_relative_eq!(spheroid_surface_area(1.0), 1.0, max_relative = 1e-12);
}

#[test]
fn nearly_spherical_spheroid_matches_mie_across_regimes() {
    let n_angles = 60;
    let nf = n_angles as f64;
    let theta_min = 180.0 * 0.5 / nf;
    let theta_max = 180.0 * (nf - 0.5) / nf;
    let step = (theta_max - theta_min) / (nf - 1.0);
    let m = Complex64::new(1.6, 0.05);

    // Dipole (x ~ 0.003), T-matrix (x ~ 2.5), and large equivalent sphere (x ~ 15).
    let cases = [
        (0.005, 10.0, SpheroidRegime::Dipole, 2e-3),
        (0.4, 1.0, SpheroidRegime::TMatrix, 1e-3),
        (2.5, 1.0, SpheroidRegime::EquivalentSphere, 1e-3),
    ];

    for (radius, wavelength, expected_regime, tol) in cases {
        let sph = random_orientation(&SpheroidConfig {
            radius,
            wavelength,
            refractive_index: m,
            axis_ratio: 1.0001,
            size_limit: 10.0,
            n_angles,
        })
        .unwrap();
        assert_eq!(sph.regime, expected_regime);

        let mie = de_rooij_1984(&MieConfig {
            n_angles,
            delta: 1e-12,
            theta_min,
            theta_max,
            step,
            wavelength,
            refractive_index: m,
            radius,
        })
        .unwrap();

        assert_relative_eq!(sph.c_ext, mie.c_ext, max_relative = tol);
        assert_relative_eq!(sph.c_sca, mie.c_sca, max_relative = tol);
        for j in 1..(n_angles - 1) {
            assert_relative_eq!(sph.f11[j], mie.f11[j], max_relative = tol);
            assert_relative_eq!(sph.f22[j], mie.f11[j], max_relative = tol);
            assert_relative_eq!(sph.f12[j], mie.f12[j], epsilon = tol);
            assert_relative_eq!(sph.f33[j], mie.f33[j], epsilon = tol);
            assert_relative_eq!(sph.f44[j], mie.f33[j], epsilon = tol);
            assert_relative_eq!(sph.f34[j], mie.f34[j], epsilon = tol);
        }
    }
}

#[test]
fn oblate_and_prolate_tmatrix_physical_invariants() {
    let m = Complex64::new(1.5, 0.02);
    for ba in [0.5, 1.4, 2.0] {
        let res = random_orientation(&SpheroidConfig {
            radius: 0.5,
            wavelength: 1.0,
            refractive_index: m,
            axis_ratio: ba,
            size_limit: 10.0,
            n_angles: 90,
        })
        .unwrap();
        assert_eq!(res.regime, SpheroidRegime::TMatrix);
        assert!(res.c_ext > res.c_sca && res.c_sca > 0.0);
        assert!(res.g > 0.0 && res.g < 1.0);
        // Non-spherical depolarization: F22 <= F11 strictly away from 0/180 deg.
        assert!(res.f22[45] < res.f11[45]);
        for j in 0..90 {
            assert!(res.f11[j] > 0.0);
            assert!(res.f22[j] <= res.f11[j] * (1.0 + 1e-6));
            assert!(res.f12[j].abs() <= res.f11[j] * (1.0 + 1e-6));
        }
    }

    // Cross-check oblate (b/a = 1.4) and prolate (b/a = 0.5) T-matrix values.
    let mass = 2.0 * 4.0 * PI * 0.5_f64.powi(3) / 3.0;
    let oblate = random_orientation(&SpheroidConfig {
        radius: 0.5,
        wavelength: 1.0,
        refractive_index: m,
        axis_ratio: 1.4,
        size_limit: 10.0,
        n_angles: 10,
    })
    .unwrap();
    assert_relative_eq!(
        1e4 * (oblate.c_ext - oblate.c_sca) / mass,
        2.060_594e3,
        max_relative = 1e-5
    );
    assert_relative_eq!(1e4 * oblate.c_sca / mass, 2.344_849e4, max_relative = 1e-5);
    assert_relative_eq!(oblate.g, 0.752_920_6, max_relative = 1e-5);
    assert_relative_eq!(oblate.f11[1], 5.978_306, max_relative = 1e-5);
    assert_relative_eq!(oblate.f12[1], -0.170_448_3, max_relative = 1e-5);
    assert_relative_eq!(oblate.f22[1], 5.966_709, max_relative = 1e-5);
    assert_relative_eq!(oblate.f33[1], 5.948_122, max_relative = 1e-5);
    assert_relative_eq!(oblate.f34[1], 0.431_184_7, max_relative = 1e-5);
    assert_relative_eq!(oblate.f44[1], 5.943_716, max_relative = 1e-5);

    let prolate = random_orientation(&SpheroidConfig {
        radius: 0.5,
        wavelength: 1.0,
        refractive_index: m,
        axis_ratio: 0.5,
        size_limit: 10.0,
        n_angles: 10,
    })
    .unwrap();
    assert_relative_eq!(
        1e4 * (prolate.c_ext - prolate.c_sca) / mass,
        2.083_732e3,
        max_relative = 1e-5
    );
    assert_relative_eq!(1e4 * prolate.c_sca / mass, 2.319_762e4, max_relative = 1e-5);
    assert_relative_eq!(prolate.g, 0.763_131_3, max_relative = 1e-5);
    assert_relative_eq!(prolate.f11[4], 0.207_551_0, max_relative = 1e-5);
    assert_relative_eq!(prolate.f12[4], 0.026_852_88, max_relative = 1e-5);
    assert_relative_eq!(prolate.f22[4], 0.169_197_9, max_relative = 1e-5);
    assert_relative_eq!(prolate.f33[4], 0.120_949_2, max_relative = 1e-5);
    assert_relative_eq!(prolate.f34[4], -0.079_725_84, max_relative = 1e-5);
    assert_relative_eq!(prolate.f44[4], 0.153_651_7, max_relative = 1e-5);
}
