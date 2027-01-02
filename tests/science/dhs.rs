use std::f64::consts::PI;

use approx::assert_relative_eq;
use num_complex::Complex64;
use planetes_ext::types::RVector;

use kappa::dhs::DhsConfig;
use kappa::dhs::toon_ackerman_1981;
use kappa::mie::MieConfig;
use kappa::mie::de_rooij_1984;

#[test]
fn dhs_homogeneous_limit_matches_mie_exactly() {
    let r_shell = 1.0;
    let x = 3.0;
    let wavelength = 2.0 * PI / x;
    let wave_number = x / r_shell;
    let m_pos = Complex64::new(1.5, 0.1);
    let m_neg = m_pos.conj();
    let n_angles = 180;
    let half = n_angles / 2;

    let cos_theta =
        RVector::from_iter((0..half).map(|j| ((j as f64 + 0.5) / half as f64 * PI / 2.0).cos()));
    let dhs = toon_ackerman_1981(&DhsConfig {
        r_core: 0.5 * r_shell,
        r_shell,
        wave_number,
        m_shell: m_neg,
        m_core: m_neg,
        cos_theta: &cos_theta,
        n_angles: half,
        max_angle: n_angles,
    })
    .unwrap();

    let nf = n_angles as f64;
    let theta_min = 180.0 * 0.5 / nf;
    let theta_max = 180.0 * (nf - 0.5) / nf;
    let mie = de_rooij_1984(&MieConfig {
        n_angles,
        delta: 1e-14,
        theta_min,
        theta_max,
        step: (theta_max - theta_min) / (nf - 1.0),
        wavelength,
        refractive_index: m_pos,
        radius: r_shell,
    })
    .unwrap();

    assert_relative_eq!(dhs.q_ext, mie.q_ext, max_relative = 1e-10);
    assert_relative_eq!(dhs.q_sca, mie.q_sca, max_relative = 1e-10);

    let c_sca = dhs.q_sca * PI * r_shell * r_shell;
    let factor = 2.0 * PI / (c_sca * wave_number * wave_number);
    for j in 0..half {
        for (k, idx) in [(0, j), (1, n_angles - 1 - j)] {
            let f11 = (dhs.i2[[j, k]] + dhs.i1[[j, k]]) * factor;
            let f12 = (dhs.i2[[j, k]] - dhs.i1[[j, k]]) * factor;
            let f33 = 2.0 * dhs.s21[[j, k]] * factor;
            let f34 = 2.0 * dhs.d21[[j, k]] * factor;
            assert_relative_eq!(f11, mie.f11[idx], max_relative = 1e-9);
            assert_relative_eq!(f12, mie.f12[idx], max_relative = 1e-9);
            assert_relative_eq!(f33, mie.f33[idx], max_relative = 1e-9);
            assert_relative_eq!(f34, mie.f34[idx], max_relative = 1e-8);
        }
    }
}

#[test]
fn dhs_hollow_sphere_satisfies_mueller_identity_and_sub_unity_m() {
    let cos_theta = RVector::from_vec(vec![0.99, 0.5, 0.1]);
    let dhs = toon_ackerman_1981(&DhsConfig {
        r_core: 0.6,
        r_shell: 1.0,
        wave_number: 200.0,
        m_shell: Complex64::new(0.5, -0.05),
        m_core: Complex64::new(1.0, 0.0),
        cos_theta: &cos_theta,
        n_angles: 3,
        max_angle: 6,
    })
    .unwrap();
    assert!(dhs.q_ext > 0.0 && dhs.q_sca > 0.0 && dhs.q_ext >= dhs.q_sca);
    for j in 0..3 {
        for k in 0..2 {
            let s11 = f64::midpoint(dhs.i2[[j, k]], dhs.i1[[j, k]]);
            let s12 = 0.5 * (dhs.i2[[j, k]] - dhs.i1[[j, k]]);
            let s33 = dhs.s21[[j, k]];
            let s34 = dhs.d21[[j, k]];
            assert_relative_eq!(
                s11 * s11,
                s12 * s12 + s33 * s33 + s34 * s34,
                max_relative = 1e-12
            );
        }
    }
}
