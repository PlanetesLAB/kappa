use std::fs;
use std::path::PathBuf;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use approx::assert_relative_eq;
use planetes_ext::types::RVector;

use kappa::opac::{KappaConfig, Material};
use kappa::opac::{KappaError, MaterialKind, ScatteringMethod, SizeDistribution, WavelengthGrid};
use kappa::opac::{compute_sparse_indices, extreme_extrapolation_slopes};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    PathBuf::from(format!("/tmp/kappa_opac_test_{label}_{nanos}"))
}

#[test]
fn size_distribution_radius_bounds() {
    let swapped = SizeDistribution::PowerLaw {
        min: 10.0,
        max: 0.1,
        slope: 3.5,
        bins: None,
    };
    assert_eq!((swapped.a_min(), swapped.a_max()), (0.1, 10.0));
    let single = SizeDistribution::Monodisperse { radius: 2.0 };
    assert_eq!((single.a_min(), single.a_max()), (2.0, 2.0));
    let table = SizeDistribution::Tabulated {
        radii: vec![3.0, 0.5, 7.0],
        weights: vec![1.0, 1.0, 1.0],
        source: None,
    };
    assert_eq!((table.a_min(), table.a_max()), (0.5, 7.0));
}

#[test]
fn config_validation_and_file_outputs() {
    // Structured validation errors
    assert!(matches!(
        KappaConfig::default().prepare(),
        Err(KappaError::InvalidConfig(_))
    ));
    let bad_mat = KappaConfig {
        materials: vec![Material::builtin("not-a-material", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    assert!(matches!(
        bad_mat.prepare(),
        Err(KappaError::UnknownMaterial(_))
    ));
    let mut dhs_angles = KappaConfig::diana();
    dhs_angles.method = ScatteringMethod::dhs(0.8);
    dhs_angles.n_angles = 2880;
    assert!(dhs_angles.prepare().is_ok());
    dhs_angles.n_angles = 2882;
    assert!(matches!(
        dhs_angles.prepare(),
        Err(KappaError::InvalidConfig(_))
    ));

    // Tabulated size distribution + RADMC-3D scattering matrix + blend_only + split
    let out = temp_dir("outputs");
    let file_cfg = KappaConfig {
        size_distribution: SizeDistribution::Tabulated {
            radii: vec![0.1, 1.0],
            weights: vec![100.0, 1.0],
            source: Some(PathBuf::from("synthetic.dat")),
        },
        wavelengths: WavelengthGrid::LogSpaced {
            min: 1.0,
            max: 10.0,
            count: 2,
        },
        method: ScatteringMethod::mie(),
        write_scatter: true,
        for_radmc: true,
        outdir: out.clone(),
        materials: vec![Material::builtin("pyr", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    file_cfg.run().unwrap();
    let radmc_text = fs::read_to_string(out.join("kappa_opacity.inp")).unwrap();
    assert!(radmc_text.contains("file=synthetic.dat"));
    assert!(radmc_text.contains("RADMC-3D"));

    let mut blend_cfg = KappaConfig::diana();
    blend_cfg.wavelengths = WavelengthGrid::LogSpaced {
        min: 1.0,
        max: 10.0,
        count: 3,
    };
    blend_cfg.blend_only = true;
    blend_cfg.outdir.clone_from(&out);
    blend_cfg.run().unwrap();
    let mix_text = fs::read_to_string(out.join("kappa_mix.lnk")).unwrap();
    assert_eq!(mix_text.lines().count(), 4);

    let split_cfg = KappaConfig {
        size_distribution: SizeDistribution::PowerLaw {
            min: 0.1,
            max: 1.0,
            slope: 3.5,
            bins: Some(3),
        },
        wavelengths: WavelengthGrid::Single { wavelength: 1.0 },
        method: ScatteringMethod::mie(),
        split_subgrains: Some(3),
        outdir: out.clone(),
        materials: vec![Material::builtin("pyr", MaterialKind::Core, 1.0)],
        ..KappaConfig::default()
    };
    split_cfg.run().unwrap();
    for idx in 1..=3 {
        assert!(out.join(format!("kappa_opacity_{idx:03}.dat")).exists());
    }

    let _ = fs::remove_dir_all(&out);
}

#[test]
fn sparse_indices_cover_irregular_grids_and_midpoints() {
    let grid = RVector::from_vec(vec![1.0, 2.0, 4.0, 4.01, 4.02]);
    // Single target inside the coarse [2, 4] interval when the last step is tiny.
    let idx = compute_sparse_indices(&grid, &[(2.2, 2.2)]);
    assert!(idx.contains(&1) && idx.contains(&2));

    // Exact geometric midpoint between 2.0 and 4.0 must match both endpoints.
    let mid = (2.0_f64 * 4.0).sqrt();
    let idx_mid = compute_sparse_indices(&grid, &[(mid, mid)]);
    assert!(idx_mid.contains(&1) && idx_mid.contains(&2));
}

#[test]
fn extreme_extrapolation_slopes_detected() {
    let l0 = [1.0, 10.0];
    let n_ok = [1.5, 1.6];
    let k_ok = [1e-2, 1e-3];
    // Mild slopes or small extrapolation beyond data do not trigger.
    assert!(extreme_extrapolation_slopes(&l0, &n_ok, &k_ok, 100.0).is_none());
    assert!(extreme_extrapolation_slopes(&l0, &[1.0, 20.0], &k_ok, 10.5).is_none());

    // Extreme n slope (> 1), positive k slope (> 1), and steep negative k slope (< -5).
    assert!(extreme_extrapolation_slopes(&l0, &[1.0, 20.0], &k_ok, 100.0).is_some());
    assert!(extreme_extrapolation_slopes(&l0, &n_ok, &[1e-3, 1e-1], 100.0).is_some());
    assert!(extreme_extrapolation_slopes(&l0, &n_ok, &[1e-1, 1e-7], 100.0).is_some());
}

#[test]
fn auto_wavelength_grid_adapts_to_features_and_bounds() {
    let cfg = KappaConfig {
        materials: vec![
            Material::builtin("pyr", MaterialKind::Core, 0.7),
            Material::builtin("c", MaterialKind::Core, 0.1),
            Material::builtin("h2o-w", MaterialKind::Mantle, 0.2),
        ],
        core_porosity: 0.25,
        mantle_porosity: 0.25,
        wavelengths: WavelengthGrid::Auto {
            min: 0.05,
            max: 1e4,
        },
        quiet: true,
        ..KappaConfig::default()
    };
    let prepared = cfg.prepare().unwrap();
    let lam = prepared.wavelengths();
    assert!(lam.len() > 100 && lam.len() <= 1000);
    assert_relative_eq!(lam[0], 0.05, max_relative = 1e-12);
    assert_relative_eq!(lam[lam.len() - 1], 1e4, max_relative = 1e-12);
    assert!(lam.windows(2).into_iter().all(|w| w[1] > w[0]));

    // Equal bounds collapse to a single wavelength.
    let mut single = cfg;
    single.wavelengths = WavelengthGrid::Auto { min: 5.0, max: 5.0 };
    let prepared_single = single.prepare().unwrap();
    assert_eq!(prepared_single.wavelengths().len(), 1);
    assert_relative_eq!(prepared_single.wavelengths()[0], 5.0, max_relative = 1e-12);
}
