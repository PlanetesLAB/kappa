use approx::assert_relative_eq;

use kappa::fractal::FractalCutoff;
use kappa::geofractal::get_geometric_cross_section_tazaki;
use kappa::geofractal::{AFactor, IntegrationMethod};

#[test]
fn tazaki_cross_section_single_monomer_is_unity() {
    let g = get_geometric_cross_section_tazaki(
        &IntegrationMethod::AnAn,
        &AFactor::Unity,
        &FractalCutoff::Gaussian,
        1.0,
        1.0,
        2.0,
    )
    .unwrap();
    assert_relative_eq!(g, 1.0, epsilon = 1e-14);
}

#[test]
fn tazaki_cross_section_continuous_across_df_two() {
    // AnAn switches from numerical radial (df <= 2) to analytical Gamma (df > 2)
    let g_below = get_geometric_cross_section_tazaki(
        &IntegrationMethod::AnAn,
        &AFactor::Unity,
        &FractalCutoff::Gaussian,
        125.0,
        1.3,
        1.999,
    )
    .unwrap();
    let g_above = get_geometric_cross_section_tazaki(
        &IntegrationMethod::AnAn,
        &AFactor::Unity,
        &FractalCutoff::Gaussian,
        125.0,
        1.3,
        2.001,
    )
    .unwrap();
    assert!(g_below > 0.0 && g_below < 1.0);
    assert_relative_eq!(g_below, g_above, max_relative = 1e-2);
}

#[test]
fn tazaki_num_and_an_methods_agree_for_large_aggregates() {
    let g_num = get_geometric_cross_section_tazaki(
        &IntegrationMethod::NumNum,
        &AFactor::Unity,
        &FractalCutoff::Gaussian,
        125.0,
        1.3,
        1.8,
    )
    .unwrap();
    let g_an = get_geometric_cross_section_tazaki(
        &IntegrationMethod::AnAn,
        &AFactor::Unity,
        &FractalCutoff::Gaussian,
        125.0,
        1.3,
        1.8,
    )
    .unwrap();
    assert_relative_eq!(g_num, g_an, max_relative = 0.05);
}
