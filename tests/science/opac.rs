use std::f64::consts::PI;

use approx::assert_relative_eq;

use kappa::opac::{
    AggregateStructure, KappaError, MaterialKind, ScatteringMethod, SizeDistribution,
    WavelengthGrid,
};
use kappa::opac::{KappaConfig, Material};

#[test]
fn small_grain_g_independent_of_angular_grid() {
    for method in [ScatteringMethod::mie(), ScatteringMethod::dhs(0.8)] {
        let mut cfg = KappaConfig::diana();
        cfg.size_distribution = SizeDistribution::Monodisperse { radius: 0.01 };
        cfg.wavelengths = WavelengthGrid::Single { wavelength: 1000.0 };
        cfg.method = method;
        cfg.n_angles = 90;
        let g_coarse = cfg.compute().unwrap().g[0];
        cfg.n_angles = 720;
        let g_fine = cfg.compute().unwrap().g[0];
        assert!(g_coarse > 0.0);
        assert_relative_eq!(g_coarse, g_fine, max_relative = 1e-12);
    }
}

#[test]
fn diana_dhs_and_mueller_consistency() {
    let mut cfg = KappaConfig::diana();
    cfg.size_distribution = SizeDistribution::Monodisperse { radius: 1.0 };
    cfg.wavelengths = WavelengthGrid::Single { wavelength: 1.0 };
    cfg.method = ScatteringMethod::dhs(0.8);
    let p = cfg.compute().unwrap();

    assert_relative_eq!(p.k_abs[0], 5403.01, max_relative = 1e-3);
    assert_relative_eq!(p.k_sca[0], 11232.9, max_relative = 1e-3);
    assert_relative_eq!(p.k_ext[0], 16635.9, max_relative = 1e-3);
    assert_relative_eq!(p.g[0], 0.878_882, max_relative = 2e-3);

    let m = &p.mueller[0];
    for j in 0..cfg.n_angles {
        assert_relative_eq!(m.f22[j], m.f11[j], max_relative = 1e-12);
        assert_relative_eq!(m.f44[j], m.f33[j], max_relative = 1e-12);
    }
    assert_relative_eq!(m.f33[0], m.f11[0], max_relative = 1e-6);

    // 0 < fmax <= 0.01 single hollow sphere
    cfg.method = ScatteringMethod::dhs(0.005);
    let p_tiny = cfg.compute().unwrap();
    assert!(p_tiny.k_ext[0].is_finite() && p_tiny.k_ext[0] > 0.0);

    // Capped DHS wvno_1 normalization
    cfg.size_distribution = SizeDistribution::Monodisperse { radius: 5.0 };
    cfg.method = ScatteringMethod::Dhs {
        fmax: 0.8,
        size_limit: 1e8,
        dhs_size_limit: 10.0,
    };
    let p_cap = cfg.compute().unwrap();
    let m_cap = &p_cap.mueller[0];
    assert_relative_eq!(m_cap.f22[0], m_cap.f11[0], max_relative = 1e-12);
    assert_relative_eq!(m_cap.f33[0], m_cap.f11[0], max_relative = 1e-6);
}

#[test]
fn dsharp_mie_and_large_grain_fallback() {
    let mut cfg = KappaConfig::dsharp();
    cfg.size_distribution = SizeDistribution::PowerLaw {
        min: 0.1,
        max: 100.0,
        slope: 3.5,
        bins: Some(15),
    };
    cfg.wavelengths = WavelengthGrid::Single { wavelength: 10.0 };
    cfg.method = ScatteringMethod::mie();
    let p = cfg.compute().unwrap();

    assert_relative_eq!(p.k_abs[0], 503.854, max_relative = 1e-3);
    assert_relative_eq!(p.k_sca[0], 325.118, max_relative = 1e-3);
    assert_relative_eq!(p.k_ext[0], 828.972, max_relative = 1e-3);
    assert_relative_eq!(p.g[0], 0.776_000, max_relative = 1e-3);

    // Large-grain Mie fallback (rad / lam = 10_000 >= 5000)
    let big = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 1e4 },
        wavelengths: WavelengthGrid::Single { wavelength: 1.0 },
        method: ScatteringMethod::Dhs {
            fmax: 0.8,
            size_limit: 1e4,
            dhs_size_limit: 1e4,
        },
        materials: vec![Material::builtin("pyr", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    let prepared = big.prepare().unwrap();
    let p_big = prepared.compute().unwrap();
    let expected_geo = 1.5e4 / (prepared.average_density() * 1e4);
    assert!(p_big.k_ext[0] > 0.5 * expected_geo && p_big.k_ext[0] < 3.0 * expected_geo);
}

#[test]
fn core_mantle_porosity_and_constant_material() {
    let cfg = KappaConfig {
        size_distribution: SizeDistribution::PowerLaw {
            min: 0.1,
            max: 10.0,
            slope: 3.5,
            bins: Some(10),
        },
        wavelengths: WavelengthGrid::Single { wavelength: 3.0 },
        method: ScatteringMethod::mie(),
        core_porosity: 0.25,
        mantle_porosity: 0.1,
        materials: vec![
            Material::builtin("pyr", MaterialKind::Core, 0.7),
            Material::builtin("c-z", MaterialKind::Core, 0.3),
            Material::builtin("h2o-w", MaterialKind::Mantle, 0.2),
        ],
        ..KappaConfig::default()
    };
    let p = cfg.compute().unwrap();
    assert_relative_eq!(p.k_abs[0], 3292.46, max_relative = 1e-3);
    assert_relative_eq!(p.k_sca[0], 2102.58, max_relative = 1e-3);
    assert_relative_eq!(p.g[0], 0.723_774, max_relative = 1e-3);

    // 1 core + 2 mantles (nmant > ncore)
    let cfg2 = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 1.0 },
        wavelengths: WavelengthGrid::Single { wavelength: 3.0 },
        method: ScatteringMethod::mie(),
        core_porosity: 0.2,
        mantle_porosity: 0.1,
        materials: vec![
            Material::builtin("pyr", MaterialKind::Core, 0.7),
            Material::builtin("h2o-w", MaterialKind::Mantle, 0.2),
            Material::builtin("c-z", MaterialKind::Mantle, 0.1),
        ],
        ..KappaConfig::default()
    };
    let p2 = cfg2.compute().unwrap();
    assert_relative_eq!(p2.k_abs[0], 4747.15, max_relative = 1e-3);
    assert_relative_eq!(p2.k_sca[0], 3297.32, max_relative = 1e-3);
    assert_relative_eq!(p2.g[0], 0.699_504, max_relative = 1e-3);

    // Constant optical constants with nlam = 5
    let cmd_cfg = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 0.5 },
        wavelengths: WavelengthGrid::LogSpaced {
            min: 1.0,
            max: 10.0,
            count: 5,
        },
        method: ScatteringMethod::mie(),
        materials: vec![Material::constant(1.6, 0.05, 2.5, MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    let p_cmd = cmd_cfg.compute().unwrap();
    assert_eq!(p_cmd.k_ext.len(), 5);
    assert_relative_eq!(p_cmd.rho, 2.5, max_relative = 1e-12);
}

#[test]
fn mmf_fractal_and_filling_factor() {
    let mut cfg = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 1.0 },
        wavelengths: WavelengthGrid::Single { wavelength: 10.0 },
        method: ScatteringMethod::mmf(0.1, AggregateStructure::FractalDimension(2.0)),
        materials: vec![Material::builtin("pyr", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    let p = cfg.compute().unwrap();
    assert_relative_eq!(p.k_abs[0], 2744.68, max_relative = 1e-3);
    assert_relative_eq!(p.k_sca[0], 180.933, max_relative = 1e-3);
    assert_relative_eq!(p.g[0], 0.399_211, max_relative = 2e-3);
    assert!(p.mueller[0].f11[0] > 1.0);

    cfg.method = ScatteringMethod::mmf(0.1, AggregateStructure::FillingFactor(0.2));
    let p_ff = cfg.compute().unwrap();
    assert_relative_eq!(p_ff.k_abs[0], 2850.34, max_relative = 1e-3);
    assert_relative_eq!(p_ff.k_sca[0], 331.925, max_relative = 1e-3);
    assert_relative_eq!(p_ff.g[0], 0.173_558, max_relative = 2e-3);
}

#[test]
fn cde_exact_rayleigh_and_chop() {
    let mut cde = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 0.1 },
        wavelengths: WavelengthGrid::Single { wavelength: 10.0 },
        method: ScatteringMethod::Cde,
        materials: vec![Material::builtin("astrosil", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    let p = cde.compute().unwrap();
    assert_relative_eq!(p.k_abs[0], 3071.49, max_relative = 1e-3);
    assert_relative_eq!(p.k_sca[0], 0.435_909, max_relative = 1e-3);
    assert!(p.g[0].abs() < 1e-13);

    // Exact [0.05, 0.1] endpoint retention
    cde.size_distribution = SizeDistribution::PowerLaw {
        min: 0.05,
        max: 0.1,
        slope: 3.5,
        bins: Some(5),
    };
    let p_grid = cde.compute().unwrap();
    assert_relative_eq!(p_grid.k_abs[0], 3071.49, max_relative = 1e-3);
    assert_relative_eq!(p_grid.k_sca[0], 0.199_600, max_relative = 1e-3);

    let m = &p.mueller[0];
    for j in 0..cde.n_angles {
        let theta = PI * (j as f64 + 0.5) / cde.n_angles as f64;
        assert_relative_eq!(
            m.f11[j],
            0.75 * (1.0 + theta.cos().powi(2)),
            max_relative = 1e-12
        );
        assert_relative_eq!(m.f12[j], -0.75 * theta.sin().powi(2), max_relative = 1e-12);
        assert_relative_eq!(m.f33[j], 1.5 * theta.cos(), max_relative = 1e-12);
        assert_relative_eq!(m.f34[j], 0.0, epsilon = 1e-15);
        assert_relative_eq!(
            m.f11[j].powi(2),
            m.f12[j].powi(2) + m.f33[j].powi(2),
            max_relative = 1e-12
        );
    }

    let chop = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 10.0 },
        wavelengths: WavelengthGrid::Single { wavelength: 1.0 },
        method: ScatteringMethod::mie(),
        chop_angle: Some(5.0),
        materials: vec![Material::builtin("pyr", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    let pc = chop.compute().unwrap();
    assert_relative_eq!(pc.k_abs[0], 117.230, max_relative = 1e-3);
    assert_relative_eq!(pc.k_sca[0], 191.453, max_relative = 1e-3);
    assert_relative_eq!(pc.g[0], 0.671_673, max_relative = 1e-3);
    for i in 0..5 {
        assert_relative_eq!(
            pc.mueller[0].f11[i],
            pc.mueller[0].f11[5],
            max_relative = 1e-12
        );
    }
}

#[test]
fn size_distribution_moments_match_analytic() {
    let norm_sd = SizeDistribution::Normal {
        min: 1.0,
        max: 100.0,
        mean: 10.0,
        sigma: 1.0,
        bins: None,
    };
    let norm_m = norm_sd.moments();
    assert_relative_eq!(norm_m[0], 10.0, max_relative = 1e-3);
    assert_relative_eq!(norm_m[1], 101.0_f64.sqrt(), max_relative = 1e-3);

    let lgnm_sd = SizeDistribution::LogNormal {
        min: 0.01,
        max: 1000.0,
        mean: 1.0,
        sigma: 0.5,
        bins: None,
    };
    let lgnm_m = lgnm_sd.moments();
    assert_relative_eq!(lgnm_m[0], (0.5 * 0.25_f64).exp(), max_relative = 1e-3);
    assert_relative_eq!(lgnm_m[1], 0.25_f64.exp(), max_relative = 1e-3);
    assert_relative_eq!(lgnm_m[2], (1.5 * 0.25_f64).exp(), max_relative = 1e-3);

    // Exact analytical power-law moments for f(a) ~ a^(-3.5) on [0.05, 3000]
    let pl_sd = SizeDistribution::PowerLaw {
        min: 0.05,
        max: 3000.0,
        slope: 3.5,
        bins: None,
    };
    let pl_m = pl_sd.moments();
    let (a0, a1): (f64, f64) = (0.05, 3000.0);
    let n_int = (a1.powf(-2.5) - a0.powf(-2.5)) / -2.5;
    let m1_exact = ((a1.powf(-1.5) - a0.powf(-1.5)) / -1.5) / n_int;
    let m2_exact = (((a1.powf(-0.5) - a0.powf(-0.5)) / -0.5) / n_int).sqrt();
    let m3_exact = (((a1.powf(0.5) - a0.powf(0.5)) / 0.5) / n_int).powf(1.0 / 3.0);
    assert_relative_eq!(pl_m[0], m1_exact, max_relative = 1e-4);
    assert_relative_eq!(pl_m[1], m2_exact, max_relative = 1e-4);
    assert_relative_eq!(pl_m[2], m3_exact, max_relative = 1e-4);
}

#[test]
fn weak_absorption_preserved_in_mie_and_clamped_in_dhs() {
    let mut cfg = KappaConfig {
        size_distribution: SizeDistribution::Monodisperse { radius: 0.1 },
        wavelengths: WavelengthGrid::Single { wavelength: 0.6 },
        method: ScatteringMethod::mie(),
        materials: vec![Material::constant(
            1.4873,
            4.7e-6,
            2.65,
            MaterialKind::Core,
            1.0,
        )],
        quiet: true,
        ..KappaConfig::default()
    };
    let p_mie = cfg.compute().unwrap();
    assert_relative_eq!(p_mie.k_abs[0], 0.412_247_2, max_relative = 1e-4);
    assert_relative_eq!(p_mie.k_sca[0], 6800.219, max_relative = 1e-4);
    assert_relative_eq!(p_mie.g[0], 0.218_516, max_relative = 1e-4);

    cfg.method = ScatteringMethod::dhs(0.8);
    let p_dhs = cfg.compute().unwrap();
    assert!(p_dhs.k_abs[0] / p_dhs.k_ext[0] >= 1e-4 - 1e-12);
}

#[test]
fn spheroid_pipeline_and_validation() {
    let mut cfg = KappaConfig::diana();
    cfg.size_distribution = SizeDistribution::PowerLaw {
        min: 0.05,
        max: 3.0,
        slope: 3.5,
        bins: Some(12),
    };
    cfg.wavelengths = WavelengthGrid::Single { wavelength: 1.0 };
    cfg.method = ScatteringMethod::spheroid(1.0001);
    cfg.quiet = true;
    let p_sph = cfg.compute().unwrap();

    cfg.method = ScatteringMethod::mie();
    let p_mie = cfg.compute().unwrap();
    assert_relative_eq!(p_sph.k_abs[0], p_mie.k_abs[0], max_relative = 1e-3);
    assert_relative_eq!(p_sph.k_sca[0], p_mie.k_sca[0], max_relative = 1e-3);
    assert_relative_eq!(p_sph.g[0], p_mie.g[0], max_relative = 1e-3);

    cfg.method = ScatteringMethod::spheroid(0.0);
    assert!(matches!(cfg.prepare(), Err(KappaError::InvalidConfig(_))));
}
