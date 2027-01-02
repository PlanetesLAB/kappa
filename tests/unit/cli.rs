use approx::assert_relative_eq;
use clap::Parser;

use kappa::opac::{
    AggregateStructure, MaterialKind, MaterialSource, ScatteringMethod, SizeDistribution,
    WavelengthGrid,
};

use kappa::cli::Cli;
use kappa::cli::CliAction;

#[test]
fn default_cli_uses_diana_and_dhs() {
    let cli = Cli::try_parse_from(["kappa"]).unwrap();
    let cfg = cli.into_config().unwrap();
    assert_eq!(cfg.materials.len(), 2);
    assert_relative_eq!(cfg.core_porosity, 0.25);
    assert!(matches!(
        cfg.method,
        ScatteringMethod::Dhs { fmax, .. } if (fmax - 0.8).abs() < 1e-12
    ));
}

#[test]
fn preset_does_not_wipe_other_flags_and_supports_mantles() {
    let cli = Cli::try_parse_from([
        "kappa",
        "--lam",
        "10.0",
        "--method",
        "mie",
        "--preset",
        "diana",
        "-p",
        "0.1",
        "--mantle-porosity",
        "0.05",
        "-m",
        "h2o-w=0.2",
        "-s",
        "--radmc",
        "--label",
        "custom",
        "-q",
    ])
    .unwrap();
    let cfg = cli.into_config().unwrap();
    assert_eq!(cfg.wavelengths, WavelengthGrid::Single { wavelength: 10.0 });
    assert!(matches!(cfg.method, ScatteringMethod::Mie { .. }));
    assert_relative_eq!(cfg.core_porosity, 0.1);
    assert_relative_eq!(cfg.mantle_porosity, 0.05);
    assert_eq!(cfg.materials.len(), 3);
    assert_eq!(cfg.materials[2].kind, MaterialKind::Mantle);
    assert_relative_eq!(cfg.materials[2].mass_fraction, 0.2);
    assert!(cfg.write_scatter);
    assert!(cfg.for_radmc);
    assert_eq!(cfg.label, "custom");
    assert!(cfg.quiet);
}

#[test]
fn constant_optical_constants_and_distributions_and_mmf() {
    let cli = Cli::try_parse_from([
        "kappa",
        "-c",
        "1.5:0.01:2.5=0.7",
        "-c",
        "pyr=0.3",
        "--amin",
        "0.5",
        "--amax",
        "10.0",
        "--log-normal",
        "2.0:0.4",
        "--lmin",
        "1.0",
        "--lmax",
        "100.0",
        "--nlam",
        "12",
        "--method",
        "mmf",
        "--mmf-a0",
        "0.1",
        "--mmf-df",
        "2.2",
        "--sparse",
        "5.0",
        "--sparse",
        "20.0:40.0",
    ])
    .unwrap();
    let cfg = cli.into_config().unwrap();
    assert_eq!(
        cfg.materials[0].source,
        MaterialSource::Constant {
            n: 1.5,
            k: 0.01,
            density: 2.5
        }
    );
    assert!(matches!(
        cfg.size_distribution,
        SizeDistribution::LogNormal { .. }
    ));
    assert!(matches!(
        cfg.method,
        ScatteringMethod::Mmf {
            structure: AggregateStructure::FractalDimension(df),
            ..
        } if (df - 2.2).abs() < 1e-12
    ));
    assert_eq!(cfg.sparse_ranges.len(), 2);
    assert!(cfg.write_scatter);

    let prepared = cfg.prepare().unwrap();
    assert_eq!(prepared.wavelengths().len(), 12);
}

#[test]
fn split_optional_value_and_conflicts_and_subcommand() {
    let c1 = Cli::try_parse_from(["kappa", "--split"]).unwrap();
    let cfg1 = c1.into_config().unwrap();
    assert_eq!(cfg1.split_subgrains, Some(5));

    let c2 = Cli::try_parse_from(["kappa", "--split", "9"]).unwrap();
    let cfg2 = c2.into_config().unwrap();
    assert_eq!(cfg2.split_subgrains, Some(9));

    assert!(Cli::try_parse_from(["kappa", "--mmf-df", "2.0", "--mmf-fill", "0.2"]).is_err());
    assert!(Cli::try_parse_from(["kappa", "--log-normal", "1:0.2", "--normal", "1:0.2"]).is_err());
    assert!(Cli::try_parse_from(["kappa", "--unknown-flag"]).is_err());

    let sub = Cli::try_parse_from(["kappa", "materials", "pyr"]).unwrap();
    assert!(matches!(sub.into_action().unwrap(), CliAction::Done));

    let auto =
        Cli::try_parse_from(["kappa", "--lmin", "1.0", "--lmax", "15.3", "--nlam", "0"]).unwrap();
    let cfg_auto = auto.into_config().unwrap();
    assert_eq!(
        cfg_auto.wavelengths,
        WavelengthGrid::Auto {
            min: 1.0,
            max: 15.3
        }
    );

    let sph = Cli::try_parse_from([
        "kappa",
        "--method",
        "spheroid",
        "--axis-ratio",
        "3/2",
        "--xlim-spheroid",
        "12.0",
    ])
    .unwrap();
    let cfg_sph = sph.into_config().unwrap();
    assert!(matches!(
        cfg_sph.method,
        ScatteringMethod::Spheroid {
            axis_ratio,
            size_limit
        } if (axis_ratio - 1.5).abs() < 1e-12 && (size_limit - 12.0).abs() < 1e-12
    ));

    let sph_missing = Cli::try_parse_from(["kappa", "--method", "spheroid"]).unwrap();
    assert!(sph_missing.into_config().is_err());
}
