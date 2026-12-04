# Changelog

All notable changes to `kappa` are documented in this file.

## [1.5.0] - 2026-12-04

### Added

- **Progress label (`opac`):** `KappaConfig::progress_label` is shown after `kappa:` in the progress lines, e.g. `kappa: component 2/2: 30/300 wavelengths (10%), eta 26m 02s`, so that callers computing several dust components can tell their lines apart. Defaults to none.

### Changed

- **Progress lines (`opac`):** The loops over wavelengths and sizes print a line at every 10% and at the end, with `Progress::every_percent` from `planetes-ext`, instead of a heartbeat every 60 s. Opacities are byte-identical.
- Update `planetes-ext` to `v1.13.0`.

## [1.4.0] - 2026-12-01

### Added

- **Radius bounds (`opac`):** `SizeDistribution::a_min()` and `a_max()` return the smallest and largest grain radius $a_{\min}$, $a_{\max}$ in $\mu\mathrm{m}$ for every distribution (bounds ordered; `Monodisperse` gives its radius, `Tabulated` the extremes of its radii).

### Changed

- `SizeDistribution::bounds_and_count()` is private again; use `a_min()` and `a_max()`.

## [1.3.0] - 2026-12-01

### Added

- **Size-distribution bounds (`opac`):** `SizeDistribution::bounds_and_count()` is now public. It returns $(a_{\min}, a_{\max}, n_\mathrm{bins})$ in $\mu\mathrm{m}$ for every distribution, so callers such as scorpia can read $a_{\max}$ without matching the variants.

## [1.2.0] - 2026-11-29

### Changed

- **Gamma functions from `statrs` (`utils`):** Replaced the hand-rolled Lanczos gamma, incomplete gamma, and digamma functions (adapted from `statrs`) with `statrs` `0.19.1` itself, and removed `utils::gamma`, `utils::constants`, and `utils::special::almost_eq`. Opacities are byte-identical.
- **Special functions from `planetes-ext` (`utils`):** Moved the Legendre functions (`lpn`, `lpmns`) and Kummer's confluent hypergeometric function $M(a, b, x)$ to `planetes-ext` `v1.11.0` (`special::legendre`, `special::hypergeometric` with the `special` feature), and removed `utils::legendre` and `utils::special::confluent_hypergeometric`. Opacities are byte-identical.
- Moved `approx` to `[dev-dependencies]`.

### Documentation

- Added an mdBook and a docs CI workflow publishing the API docs at <https://docs.planeteslab.org/kappa/>, and set the crate `documentation` URL.
- Removed the old Python benchmark scripts.

## [1.1.0] - 2026-11-26

### Changed

- **Ergonomic `serde` configuration format (`opac`):** Switched `SizeDistribution`, `WavelengthGrid`, and `ScatteringMethod` to internally tagged `snake_case` (`tag = "type"`), switched `MaterialKind`, `MaterialSource`, and `AggregateStructure` to `snake_case`, enabled `deny_unknown_fields` across configuration types, derived `Default` (`Core`) for `MaterialKind`, and added serde defaults for `slope` (`3.5`), `count` (`300`), `fmax` (`0.8`), `size_limit` (`1e8`), `dhs_size_limit` (`1e4`), `keep_approximate_scattering` (`false`), `Material::kind`, and `KappaConfig`.

## [1.0.0] - 2026-11-26

First stable release of `kappa` as both a Rust library and a standalone command-line tool.

### Breaking Changes

- **Idiomatic library API (`opac`):** Replaced flat configuration fields with algebraic types (`SizeDistribution`, `WavelengthGrid`, `ScatteringMethod`, `AggregateStructure`, `MaterialSource`), a two-stage validated `KappaConfig::prepare() -> PreparedModel` pipeline (with one-line `compute()` and `run()` helpers), and structured `KappaError` variants.
- **Feature-gated CLI:** Moved the executable and `cli` module behind the default `cli` Cargo feature (`clap` + `colored`), allowing library consumers to pass `default-features = false`.
- **Modern `clap`-based CLI:** Migrated from ad-hoc argument parsing to `clap` with explicit conflict checking, repeatable `--core`/`--mantle` material specs (`<key|file.lnk|n:k:rho>[=mfrac]`), `--preset`, `--method`, `--radmc`, `--sparse`, `--split`, `--label`, `--quiet`, and a `materials` subcommand.
- **Scientific naming & cleanup:** Standardized public struct and field names across `mie`, `dhs`, `fractal`, `geofractal`, `components`, and `opac`, removed dead `config` and unimplemented `utils::special::optic_limit` stubs, and adopted `planetes-ext` `v1.10.1` `progress::Progress`.

### Fixes

- **Special functions & linear algebra (`utils`):** Repaired Legendre endpoint handling (`lpmns`/`lpn`), confluent hypergeometric negative-integer and recurrence branches, spherical Bessel integration bounds and unitarity checks, and replaced real-expanded inversion with a direct complex LU solver on $\mathbb{C}^{n \times n}$.
- **Mie & DHS solvers (`mie`, `dhs`):** Safeguarded downward logarithmic-derivative truncation when $|m| < 1$, fixed angle-grid rounding and parity handling, and repaired core-shell DHS weighting and fallback behavior.
- **Fractal aggregate scattering (`fractal`, `geofractal`):** Fixed out-of-bounds indexing and overflow guards in Modified Mean Field (MMF) and Tazaki (2021) geometric cross-section calculations, and aligned the MMF $F_{34}$ sign with the Hovenier et al. (2004) convention across all solvers.
- **Opacity orchestration & quadrature (`opac`):** Replaced the Mie workaround in Continuous Distribution of Ellipsoids (CDE) with the exact Rayleigh scattering matrix, adopted composite trapezoidal endpoint weights ($1/2$ at $a_{\min}$ and $a_{\max}$) on analytic logarithmic size grids to eliminate $O(\Delta \ln a)$ endpoint bias, fixed forward-chopping index handling, and completed standard `.dat`, RADMC-3D `.inp`, `--sparse`, `--blend-only`, `--write-grid`, and `--split` writers.
- **Materials & I/O (`components`, `io`):** Fixed Warren (1986) `co2-w` optical constant typo, `pyr-mg80` density (`2.09 -> 2.90`), `ch4-a` and `co2-w` names, missing `"ch4"`/`"ch3oh"` aliases, non-panicking `try_get_lnk_data`, and robust `.lnk`/size-distribution/wavelength-grid readers.

### Performance & Memory

- Streaming zero-allocation spherical Bessel quadrature and direct $\mathbb{C}^{n \times n}$ complex LU cut MMF peak memory by ~10x and achieve 2.0x–4.5x multithreaded speedups over OpenMP `optool` across CDE, DHS, Mie, and MMF on 10 cores.

### Documentation

- Rewrote crate-level and per-module API documentation (`lib`, `utils`, `mie`, `dhs`, `geofractal`, `fractal`, `io`, `opac`, `cli`, `main`) with KaTeX-verified LaTeX equations, verified ADS/DOI literature links, expanded abbreviations, and compiling library quickstart doctests.
