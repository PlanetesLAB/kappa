use std::fs;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use approx::assert_relative_eq;

use kappa::io::{read_lnk_file, read_sizedis_file, read_wavelength_grid};

fn temp_path(label: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("/tmp/kappa_io_test_{label}_{nanos}.dat")
}

#[test]
fn read_lnk_handles_comments_reversal_and_errors() {
    let path = temp_path("lnk");
    fs::write(
        &path,
        "# Name: TestMat\n# Class: Silicate\n# State: amorphous\n\n! comment\n3 2.5\n10.0 1.8 0.0\n* mid comment\n1.0 1.5 0.01\n0.1 1.4 -0.5\n",
    )
    .unwrap();

    let comp = read_lnk_file(&path, None).unwrap();
    assert_eq!(comp.name, "TestMat");
    assert_eq!(comp.class, "Silicate");
    assert_eq!(comp.state, "amorphous");
    assert_eq!(comp.size, 3);
    assert_relative_eq!(comp.rho, 2.5);
    assert_relative_eq!(comp.wavelengths[0], 0.1);
    assert_relative_eq!(comp.wavelengths[2], 10.0);
    // Clamped non-positive k values to 1e-10
    assert_relative_eq!(comp.k[0], 1e-10);
    assert_relative_eq!(comp.k[2], 1e-10);

    // Missing rho without fallback returns Err instead of panicking
    fs::write(&path, "2\n0.1 1.5 0.01\n1.0 1.6 0.02\n").unwrap();
    assert!(read_lnk_file(&path, None).is_err());
    let comp_fb = read_lnk_file(&path, Some(3.0)).unwrap();
    assert_relative_eq!(comp_fb.rho, 3.0);

    // Truncated file returns Err
    fs::write(&path, "5 2.0\n0.1 1.5 0.01\n").unwrap();
    assert!(read_lnk_file(&path, None).is_err());

    let _ = fs::remove_file(&path);
}

#[test]
fn read_sizedis_returns_radii_weights_and_moments() {
    let path = temp_path("sd");
    fs::write(
        &path,
        "# comment\n! comment\n\n2\n1.0 3.0\n* mid\n3.0 1.0\n",
    )
    .unwrap();

    let (r, nr, moments) = read_sizedis_file(&path).unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(nr.len(), 2);
    assert_relative_eq!(r[0], 1.0);
    assert_relative_eq!(r[1], 3.0);
    assert_relative_eq!(moments[0], 1.5, max_relative = 1e-12);
    assert_relative_eq!(moments[1], 3.0_f64.sqrt(), max_relative = 1e-12);
    assert_relative_eq!(moments[2], 7.5_f64.powf(1.0 / 3.0), max_relative = 1e-12);

    // Invalid header returns Err instead of panicking
    fs::write(&path, "not_a_number\n").unwrap();
    assert!(read_sizedis_file(&path).is_err());

    let _ = fs::remove_file(&path);
}

#[test]
fn read_wavelength_grid_handles_comments_and_multicolumn() {
    let path = temp_path("lam");
    // Multi-column .lnk-like file with blank lines and !/*/# comments
    fs::write(
        &path,
        "\n! leading comment\n* another\n3 2.71\n# inline\n0.1 1.5 0.01\n1.0 1.6 0.02\n10.0 1.7 0.03\n",
    )
    .unwrap();

    let (nlam, lam) = read_wavelength_grid(&path).unwrap();
    assert_eq!(nlam, 3);
    assert_eq!(lam.len(), 3);
    assert_relative_eq!(lam[0], 0.1);
    assert_relative_eq!(lam[1], 1.0);
    assert_relative_eq!(lam[2], 10.0);

    // Non-positive wavelength returns Err
    fs::write(&path, "1\n-1.0\n").unwrap();
    assert!(read_wavelength_grid(&path).is_err());

    let _ = fs::remove_file(&path);
}
