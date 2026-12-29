# Changelog

All notable changes to `kappa` are documented in this file.

## [1.6.4] - 2026-12-29

### Fixed

- **Sparse scattering matrix selection (`opac`):** `compute_sparse_indices` now uses the local grid step overlapping each requested wavelength range rather than assuming a uniform logarithmic grid, and applies the $1.0001$ boundary margin in the widening direction so wavelengths at grid midpoints are not missed.
- **Weak absorption in Mie (`opac`):** Lowered the $Q_{\mathrm{abs}} / Q_{\mathrm{ext}}$ floor to $10^{-12}$ for Lorenz-Mie and DHS fallback-to-Mie paths so nearly transparent grains are no longer artificially inflated to $10^{-4}$ of extinction. DHS keeps the $10^{-4}$ floor and prints a single one-line warning per run when it triggers (unless `quiet` is set).

### Added

- **Extrapolation warning (`opac`):** `PreparedModel::from_config` prints a one-line warning per material (unless `quiet` is set) when long-wavelength optical-constant extrapolation extends beyond $1.1\,\lambda_{\mathrm{data,max}}$ with an extreme power-law slope ($|\mathrm{slope}_{n}| > 1$, $\mathrm{slope}_{k} > 1$, or $\mathrm{slope}_{k} < -5$).

## [1.6.3] - 2026-12-18

### Changed

- Pin `planetes-ext` to `v1.15.2`.
- Added `cargo-deny` supply-chain configuration (`deny.toml`), a 28-day Cargo dependency cooldown (`.cargo/config.toml`), weekly scheduled audit workflow, `license = "MIT"`, and `publish = false`.

## [1.6.2] - 2026-12-11

### Changed

- Pin `planetes-ext` to `v1.15.1`.

## [1.6.1] - 2026-12-08

### Changed

- Pin `planetes-ext` to `v1.14.0`.

## [1.6.0] - 2026-12-06

### Added

- **Mie asymmetry parameter (`mie`):** `MieResult::g_q_sca` holds $g\,Q_\mathrm{sca}$ from the series (Bohren & Huffman 1983, Eq. 4.62).
- **All-order structure integral (`utils::bessel`):** `int_sph_bessel_all` evaluates the MMF structure integral $S_p(kR_g)$ for every order $p \le p_\mathrm{max}$ in one pass.

### Changed

- **Sign of $F_{34}$ (`mie`, `dhs`, `fractal`):** $F_{34}$ now follows the Bohren & Huffman (1983) convention for all three methods, the same as the IAU (1974) Stokes convention used by RADMC-3D. Earlier releases had the opposite sign. The normalization still follows Hovenier et al. (2004).
- **Asymmetry parameter (`opac`):** $g$ is the $C_\mathrm{sca}$-weighted mean of the per-grain values instead of the integral of the binned $F_{11}$, which removes a bias of $\approx -6\times10^{-6}$ at 180 angles for small grains and the unconverged forward peak for MMF aggregates. With `chop_angle` set, $g$ is still the integral of the chopped $F_{11}$.
- **Forward-peak correction (`opac`):** The correction applied to $F_{11}$ and $F_{22}$ in the first angle bin is now also applied to $F_{33}$ and $F_{44}$, so that $F_{22}(0) = F_{33}(0)$ as required for randomly oriented, mirror-symmetric particles.
- **DHS angle limit (`opac`):** DHS with more than 2880 scattering angles is rejected with `InvalidConfig` instead of silently falling back to Mie.

### Fixes

- **Mie series truncation (`mie`):** The series stops when a term falls below `delta` relative to the partial scattering sum, not in absolute terms, so very small spheres ($x \lesssim 0.01$) keep their quadrupole terms ($F_{34}$ near 90° was 6% too small).

### Performance

- **DHS (`dhs`):** The angular functions and amplitudes are stored as contiguous per-order buffers, and the forward and backward amplitude sums share their four products. Opacities are byte-identical.
- **Mie (`mie`):** The angle-independent factors $w_n(a_n \pm b_n)$ are computed once per grain, and the $\pi_n$, $\tau_n$ recurrence takes its order factors from tables. Opacities are byte-identical.
- **MMF (`fractal`, `utils::bessel`):** The structure integral is evaluated for all orders at once. The power series for $j_p(u)$ stops once a term is below half an ulp of the partial sum and the terms decrease, which leaves every result bit-identical, and the correlation prefactor is computed once per integral.
- **Scheduling (`opac`):** Wavelengths are handed out costliest (shortest) first, and grain sizes are evaluated in parallel within each wavelength and summed in size order, so results do not depend on the thread count. A single-wavelength DHS run now uses every core.
- Apple M4 Max, 14 cores, median of 7 runs (one thread in parentheses), kappa 1.5.0 → 1.6.0 (optool 2.0.2): DHS 4.31 s → 2.03 s (34.4 s → 19.9 s; optool 2.18 s, 21.6 s), Mie 0.262 s → 0.221 s (2.26 s → 2.11 s; optool 0.271 s, 2.20 s), MMF 3.30 s → 0.287 s (27.1 s → 2.60 s; optool 0.536 s, 4.92 s), CDE 0.017 s (optool 0.036 s).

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
