use kappa::components::MATERIAL_KEYS;
use kappa::components::{get_lnk_data, try_get_lnk_data};

#[test]
fn all_material_keys_resolve_and_tables_are_valid() {
    for &key in MATERIAL_KEYS {
        let comp = try_get_lnk_data(key)
            .unwrap_or_else(|| panic!("MATERIAL_KEYS entry `{key}` missing from lookup"));
        assert_eq!(
            comp.size,
            comp.wavelengths.len(),
            "{key}: size != wavelengths.len()"
        );
        assert_eq!(comp.size, comp.n.len(), "{key}: size != n.len()");
        assert_eq!(comp.size, comp.k.len(), "{key}: size != k.len()");
        assert!(comp.rho > 0.0 && comp.rho.is_finite(), "{key}: invalid rho");
        assert!(comp.size >= 2, "{key}: too few wavelengths");

        for i in 0..comp.size {
            assert!(
                comp.wavelengths[i] > 0.0 && comp.wavelengths[i].is_finite(),
                "{key}: invalid wavelengths[{i}] = {}",
                comp.wavelengths[i]
            );
            assert!(
                comp.n[i] > 0.0 && comp.n[i].is_finite(),
                "{key}: invalid n[{i}] = {}",
                comp.n[i]
            );
            assert!(
                comp.k[i] > 0.0 && comp.k[i].is_finite(),
                "{key}: invalid k[{i}] = {}",
                comp.k[i]
            );
            if i > 0 {
                assert!(
                    comp.wavelengths[i] >= comp.wavelengths[i - 1],
                    "{key}: decreasing wavelengths at index {i}: {} < {}",
                    comp.wavelengths[i],
                    comp.wavelengths[i - 1]
                );
            }
        }
        assert!(
            comp.wavelengths[comp.size - 1] > comp.wavelengths[comp.size - 2],
            "{key}: trailing duplicate wavelength breaks long-wavelength extrapolation"
        );
    }
    assert!(try_get_lnk_data("nonexistent-material").is_none());
    let _ = get_lnk_data("ch4");
    let _ = get_lnk_data("ch3oh");
}
