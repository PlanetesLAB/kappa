//! High-level dust opacity and Mueller scattering matrix pipeline.
//!
//! This module provides the two-stage library interface of `kappa`:
//!
//! 1. Describe the dust population, composition, wavelength grid, and
//!    scattering theory declaratively in [`KappaConfig`] (or start from a
//!    built-in preset such as [`KappaConfig::diana`] or
//!    [`KappaConfig::dsharp`]).
//! 2. Validate inputs, load and regrid optical constants, and blend core and
//!    mantle refractive indices via [`KappaConfig::prepare`], yielding a
//!    [`PreparedModel`].
//! 3. Evaluate mass opacities and Mueller matrices in memory with
//!    [`PreparedModel::compute`] (returning a [`Particle`]) or execute the full
//!    file-output workflow with [`PreparedModel::run`].
//!
//! Multi-component cores and mantles (including vacuum porosity) are mixed with
//! the [Bruggeman (1935)](https://ui.adsabs.harvard.edu/abs/1935AnP...416..636B/abstract)
//! effective medium rule, and mantles are coated onto cores with the
//! [Maxwell Garnett (1904)](https://ui.adsabs.harvard.edu/abs/1904RSPTA.203..385G/abstract)
//! rule. Four scattering theories are supported via [`ScatteringMethod`]:
//! Lorenz-Mie theory, the Distribution of Hollow Spheres (DHS;
//! [Min et al. 2005](https://ui.adsabs.harvard.edu/abs/2005A%26A...432..909M/abstract)),
//! Modified Mean Field (MMF) aggregate theory
//! ([Tazaki & Tanaka 2018](https://ui.adsabs.harvard.edu/abs/2018ApJ...860...79T/abstract)),
//! and the Continuous Distribution of Ellipsoids (CDE;
//! [Bohren & Huffman 1983](https://ui.adsabs.harvard.edu/abs/1983asls.book.....B/abstract),
//! Ch. 12).

use std::cmp::Ordering;
use std::collections::HashSet;
use std::error::Error;
use std::f64::consts::PI;
use std::fmt;
use std::fs;
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering as AtomicOrdering;

use num_complex::ComplexFloat;
use num_complex::{Complex, Complex64};
use planetes_ext::progress::Progress;
use planetes_ext::quadrature::gauss_legendre;
use planetes_ext::types::{BVector, RVector};
use rayon::iter::{IntoParallelIterator, ParallelBridge, ParallelIterator};

use crate::components::StaticComponent;
use crate::components::try_get_lnk_data;
use crate::dhs::DhsConfig;
use crate::dhs::toon_ackerman_1981;
use crate::fractal::FractalConfig;
use crate::fractal::mean_scattering;
use crate::fractal::{FractalCutoff, FractalGeometry, FractalSolver};
use crate::io::read_lnk_file;
use crate::mie::MieConfig;
use crate::mie::de_rooij_1984;
use crate::spheroid::SpheroidConfig;
use crate::spheroid::SpheroidRegime;
use crate::spheroid::random_orientation;
use crate::utils::regrid_lnk_data;

/// Maximum number of material components permitted in a single grain mixture.
const MAX_MATERIALS: usize = 20;

/// Lower $Q_{\mathrm{abs}}/Q_{\mathrm{ext}}$ floor for DHS, where numerical
/// cancellation in the concentric-sphere solver can yield negative absorption.
const QABS_QEXT_MIN_DHS: f64 = 1e-4;

/// Lower $Q_{\mathrm{abs}}/Q_{\mathrm{ext}}$ floor for Lorenz-Mie spheres.
const QABS_QEXT_MIN_MIE: f64 = 1e-12;

#[cfg(feature = "serde")]
const fn default_slope() -> f64 {
    3.5
}

#[cfg(feature = "serde")]
const fn default_nlam() -> usize {
    300
}

#[cfg(feature = "serde")]
const fn default_fmax() -> f64 {
    0.8
}

#[cfg(feature = "serde")]
const fn default_size_limit() -> f64 {
    1e8
}

#[cfg(feature = "serde")]
const fn default_dhs_size_limit() -> f64 {
    1e4
}

#[cfg(feature = "serde")]
const fn default_spheroid_size_limit() -> f64 {
    10.0
}

/// Structured error type for `kappa` configuration, material lookup, I/O, and scattering solvers.
#[derive(Debug)]
pub enum KappaError {
    /// Invalid or inconsistent model configuration.
    InvalidConfig(String),
    /// Unknown built-in material key.
    UnknownMaterial(String),
    /// Filesystem or file-writing I/O error.
    Io(std::io::Error),
    /// Numerical failure inside effective medium mixing or scattering solvers.
    Numerical(String),
}

impl fmt::Display for KappaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::UnknownMaterial(key) => write!(f, "unknown material key: `{key}`"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Numerical(msg) => write!(f, "numerical error: {msg}"),
        }
    }
}

impl Error for KappaError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidConfig(_) | Self::UnknownMaterial(_) | Self::Numerical(_) => None,
        }
    }
}

impl From<std::io::Error> for KappaError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<anyhow::Error> for KappaError {
    fn from(err: anyhow::Error) -> Self {
        Self::Numerical(err.to_string())
    }
}

/// Placement of a material component inside a core-mantle grain.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaterialKind {
    /// Refractory core component (blended with other core components and
    /// `core_porosity` via the Bruggeman rule).
    #[default]
    Core,
    /// Coating mantle component (blended with other mantle components and
    /// `mantle_porosity` via the Bruggeman rule, then coated onto the core via
    /// the Maxwell Garnett rule).
    Mantle,
}

/// Optical constants source for a single dust component.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialSource {
    /// Key of a built-in optical constant table (for example, `"pyr-mg70"` or
    /// `"c-z"`), resolved via [`crate::components::try_get_lnk_data`].
    Builtin(String),
    /// Path to an external `.lnk` optical constants file, read via
    /// [`crate::io::read_lnk_file`].
    LnkFile(PathBuf),
    /// Wavelength-independent complex refractive index $m = n + i k$ and bulk
    /// density $\rho$ ($\mathrm{g\thinspace cm^{-3}}$).
    Constant {
        /// Real part of the refractive index $n$.
        n: f64,
        /// Imaginary part (extinction coefficient) $k$.
        k: f64,
        /// Bulk material mass density $\rho$ in $\mathrm{g\thinspace cm^{-3}}$.
        density: f64,
    },
}

impl MaterialSource {
    /// Returns a human-readable identifier for headers and diagnostic output.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Builtin(key) => key.clone(),
            Self::LnkFile(path) => path.display().to_string(),
            Self::Constant { n, k, density } => format!("{n}:{k}:{density}"),
        }
    }
}

/// A single material component in a dust grain mixture.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// Source of optical constants and bulk density.
    pub source: MaterialSource,
    /// Placement in the grain core or mantle.
    #[cfg_attr(feature = "serde", serde(default))]
    pub kind: MaterialKind,
    /// Relative mass weight (automatically normalized across all components in
    /// [`KappaConfig::prepare`]).
    pub mass_fraction: f64,
}

impl Material {
    /// Constructs a component backed by a built-in optical constant key.
    #[must_use]
    pub fn builtin(key: impl Into<String>, kind: MaterialKind, mass_fraction: f64) -> Self {
        Self {
            source: MaterialSource::Builtin(key.into()),
            kind,
            mass_fraction,
        }
    }

    /// Constructs a component read from an external `.lnk` file.
    #[must_use]
    pub fn lnk_file(path: impl Into<PathBuf>, kind: MaterialKind, mass_fraction: f64) -> Self {
        Self {
            source: MaterialSource::LnkFile(path.into()),
            kind,
            mass_fraction,
        }
    }

    /// Constructs a component with wavelength-independent optical constants
    /// $m = n + i k$ and bulk density `density` ($\mathrm{g\thinspace cm^{-3}}$).
    #[must_use]
    pub fn constant(n: f64, k: f64, density: f64, kind: MaterialKind, mass_fraction: f64) -> Self {
        Self {
            source: MaterialSource::Constant { n, k, density },
            kind,
            mass_fraction,
        }
    }
}

/// Grain size distribution $f(a)$ specification (radii in $\mu\mathrm{m}$).
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Debug, PartialEq)]
pub enum SizeDistribution {
    /// Power-law number distribution $f(a) \propto a^{-p}$ over
    /// $[a_{\min}, a_{\max}]$ (sampled on a logarithmic grid with weights
    /// $n(a) \propto a^{1 - p}$).
    PowerLaw {
        /// Minimum grain radius $a_{\min}$ ($\mu\mathrm{m}$).
        min: f64,
        /// Maximum grain radius $a_{\max}$ ($\mu\mathrm{m}$).
        max: f64,
        /// Positive power-law slope $p \ge 0$ in $f(a) \propto a^{-p}$.
        #[cfg_attr(feature = "serde", serde(default = "default_slope"))]
        slope: f64,
        /// Optional number of size bins; defaults to
        /// $\max(\lfloor 15 \log_{10}(a_{\max}/a_{\min}) + 1 \rfloor, 5)$
        /// (or $1$ when $a_{\min} = a_{\max}$).
        bins: Option<usize>,
    },
    /// Log-normal number distribution in $\ln a$,
    /// $n(a) \propto \exp\left(-\frac{[\ln(a / \bar{a})]^{2}}{2\sigma^{2}}\right)$
    /// per logarithmic bin over $[a_{\min}, a_{\max}]$.
    LogNormal {
        /// Minimum grain radius $a_{\min}$ ($\mu\mathrm{m}$).
        min: f64,
        /// Maximum grain radius $a_{\max}$ ($\mu\mathrm{m}$).
        max: f64,
        /// Characteristic peak radius $\bar{a}$ ($\mu\mathrm{m}$).
        mean: f64,
        /// Logarithmic width $\sigma > 0$ (dimensionless).
        sigma: f64,
        /// Optional number of logarithmically spaced size bins.
        bins: Option<usize>,
    },
    /// Normal (Gaussian) number distribution in linear radius $a$,
    /// $f(a) \propto \exp\left(-\frac{(a - \bar{a})^{2}}{2\sigma^{2}}\right)$
    /// over $[a_{\min}, a_{\max}]$.
    Normal {
        /// Minimum grain radius $a_{\min}$ ($\mu\mathrm{m}$).
        min: f64,
        /// Maximum grain radius $a_{\max}$ ($\mu\mathrm{m}$).
        max: f64,
        /// Mean grain radius $\bar{a}$ ($\mu\mathrm{m}$).
        mean: f64,
        /// Standard deviation $\sigma > 0$ ($\mu\mathrm{m}$).
        sigma: f64,
        /// Optional number of logarithmically spaced size bins.
        bins: Option<usize>,
    },
    /// Single grain radius $a$ ($\mu\mathrm{m}$).
    Monodisperse {
        /// Grain radius $a > 0$ ($\mu\mathrm{m}$).
        radius: f64,
    },
    /// Arbitrary user-supplied discrete size bins and number weights.
    Tabulated {
        /// Bin radii $a_{i} > 0$ ($\mu\mathrm{m}$).
        radii: Vec<f64>,
        /// Non-negative number weights $w_{i} \ge 0$ matching `radii`.
        weights: Vec<f64>,
        /// Optional source file path recorded in output headers.
        source: Option<PathBuf>,
    },
}

impl Default for SizeDistribution {
    fn default() -> Self {
        Self::PowerLaw {
            min: 0.05,
            max: 3000.0,
            slope: 3.5,
            bins: None,
        }
    }
}

impl SizeDistribution {
    /// The smallest grain radius $a_{\min}$ of this distribution ($\mu\mathrm{m}$).
    #[must_use]
    pub fn a_min(&self) -> f64 {
        self.bounds_and_count().0
    }

    /// The largest grain radius $a_{\max}$ of this distribution ($\mu\mathrm{m}$).
    #[must_use]
    pub fn a_max(&self) -> f64 {
        self.bounds_and_count().1
    }

    /// Returns `(a_min, a_max, n_bins)` for this distribution, radii in
    /// $\mu\mathrm{m}$, ordering bounds ascending and applying the default
    /// 15-bins-per-decade heuristic when `bins` is `None`.
    fn bounds_and_count(&self) -> (f64, f64, usize) {
        match self {
            Self::PowerLaw { min, max, bins, .. }
            | Self::LogNormal { min, max, bins, .. }
            | Self::Normal { min, max, bins, .. } => {
                let (lo, hi) = if min <= max {
                    (*min, *max)
                } else {
                    (*max, *min)
                };
                if (hi - lo).abs() < f64::EPSILON {
                    (lo, hi, 1)
                } else {
                    let count = bins.unwrap_or_else(|| {
                        (((hi.log10() - lo.log10()) * 15.0 + 1.0) as usize).max(5)
                    });
                    (lo, hi, count)
                }
            }
            Self::Monodisperse { radius } => (*radius, *radius, 1),
            Self::Tabulated { radii, .. } => {
                let lo = radii.iter().copied().reduce(f64::min).unwrap_or(0.0);
                let hi = radii.iter().copied().reduce(f64::max).unwrap_or(0.0);
                (lo, hi, radii.len())
            }
        }
    }

    /// Computes the first three number-weighted root moments
    /// $[\langle a \rangle, \langle a^{2} \rangle^{1/2}, \langle a^{3} \rangle^{1/3}]$
    /// in $\mu\mathrm{m}$.
    #[must_use]
    pub fn moments(&self) -> [f64; 3] {
        let (min, max, _) = self.bounds_and_count();
        self.moments_in_range(min, max)
    }

    /// Evaluates $[\langle a \rangle, \langle a^{2} \rangle^{1/2}, \langle a^{3} \rangle^{1/3}]$
    /// over a sub-interval `[amin, amax]` using composite trapezoidal
    /// quadrature on $1000$ logarithmically spaced points for analytic
    /// distributions (or exact sums for monodisperse and tabulated
    /// distributions).
    fn moments_in_range(&self, amin: f64, amax: f64) -> [f64; 3] {
        match self {
            Self::Monodisperse { radius } => [*radius, *radius, *radius],
            Self::Tabulated { radii, weights, .. } => {
                let mut tot = [0.0; 3];
                let mut totn = 0.0;
                for (&r, &nr) in radii.iter().zip(weights.iter()) {
                    totn += nr;
                    tot[0] += nr * r;
                    tot[1] += nr * r.powi(2);
                    tot[2] += nr * r.powi(3);
                }
                if totn <= 0.0 {
                    return [0.0; 3];
                }
                [
                    tot[0] / totn,
                    (tot[1] / totn).sqrt(),
                    (tot[2] / totn).powf(1.0 / 3.0),
                ]
            }
            Self::PowerLaw { .. } | Self::LogNormal { .. } | Self::Normal { .. } => {
                if ((amax - amin) / amin).abs() < 1e-6 {
                    return [amin, amin, amin];
                }
                let ns: usize = 1000;
                let aminlog = amin.log10();
                let amaxlog = amax.log10();
                let nsf = (ns - 1) as f64;
                let mut tot = [0.0; 3];
                let mut totn = 0.0;
                for is in 0..ns {
                    let r = if is == 0 {
                        amin
                    } else if is == ns - 1 {
                        amax
                    } else {
                        10.0_f64.powf(aminlog + (amaxlog - aminlog) * (is as f64) / nsf)
                    };
                    let trap = if is == 0 || is == ns - 1 { 0.5 } else { 1.0 };
                    // On a logarithmic grid (d ln a = const), composite trapezoidal weight
                    // is trap * f(a) * a * d ln a.
                    let nr = trap
                        * match self {
                            Self::Normal { mean, sigma, .. } => {
                                let expo = 0.5 * ((r - mean) / sigma).powi(2);
                                if expo > 99.0 { 0.0 } else { r * (-expo).exp() }
                            }
                            Self::LogNormal { mean, sigma, .. } => {
                                let expo = 0.5 * ((r / mean).ln() / sigma).powi(2);
                                if expo > 99.0 { 0.0 } else { (-expo).exp() }
                            }
                            Self::PowerLaw { slope, .. } => r.powf(1.0 - slope),
                            Self::Monodisperse { .. } | Self::Tabulated { .. } => unreachable!(),
                        };
                    totn += nr;
                    tot[0] += nr * r;
                    tot[1] += nr * r.powi(2);
                    tot[2] += nr * r.powi(3);
                }
                if totn == 0.0 {
                    return [0.0; 3];
                }
                [
                    tot[0] / totn,
                    (tot[1] / totn).sqrt(),
                    (tot[2] / totn).powf(1.0 / 3.0),
                ]
            }
        }
    }
}

/// Wavelength grid specification in $\mu\mathrm{m}$.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Debug, PartialEq)]
pub enum WavelengthGrid {
    /// Logarithmically spaced grid of `count` points from `min` to `max`
    /// ($\mu\mathrm{m}$).
    LogSpaced {
        /// Minimum wavelength $\lambda_{\min} > 0$ ($\mu\mathrm{m}$).
        min: f64,
        /// Maximum wavelength $\lambda_{\max} > 0$ ($\mu\mathrm{m}$).
        max: f64,
        /// Number of wavelength points $N_{\lambda}$.
        #[cfg_attr(feature = "serde", serde(default = "default_nlam"))]
        count: usize,
    },
    /// Single monochromatic wavelength $\lambda > 0$ ($\mu\mathrm{m}$).
    Single {
        /// Wavelength $\lambda > 0$ ($\mu\mathrm{m}$).
        wavelength: f64,
    },
    /// Arbitrary user-supplied wavelength table ($\mu\mathrm{m}$).
    Tabulated {
        /// Non-empty list of positive wavelengths ($\mu\mathrm{m}$).
        wavelengths: Vec<f64>,
    },
    /// Automatic adaptive wavelength grid over `[min, max]` ($\mu\mathrm{m}$),
    /// selected from a fine grid so that log-linear interpolation of the
    /// blended refractive index $n$ and small-grain absorption and scattering
    /// stays within $5\%$ (with a maximum step of $0.12$ in $\ln\lambda$).
    Auto {
        /// Minimum wavelength $\lambda_{\min} > 0$ ($\mu\mathrm{m}$).
        min: f64,
        /// Maximum wavelength $\lambda_{\max} > 0$ ($\mu\mathrm{m}$).
        max: f64,
    },
}

impl Default for WavelengthGrid {
    fn default() -> Self {
        Self::LogSpaced {
            min: 0.05,
            max: 1e4,
            count: 300,
        }
    }
}

/// Structural parameterization for Modified Mean Field (MMF) fractal aggregates.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AggregateStructure {
    /// Fixed fractal dimension $d_{f} \in (1, 3]$.
    FractalDimension(f64),
    /// Fixed volume filling factor $f \in (0, 1]$, converted per grain size to
    /// $d_{f} = 3 \ln N / \ln(N / f)$.
    FillingFactor(f64),
}

/// Scattering theory and solver parameters.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScatteringMethod {
    /// Lorenz-Mie theory for compact homogeneous spheres
    /// ([De Rooij & Van der Stap 1984](https://ui.adsabs.harvard.edu/abs/1984A%26A...131..237D/abstract)).
    Mie {
        /// Upper size-parameter cutoff $x_{\max}$ (default $10^{8}$).
        #[cfg_attr(feature = "serde", serde(default = "default_size_limit"))]
        size_limit: f64,
    },
    /// Distribution of Hollow Spheres (DHS;
    /// [Min, Hovenier & de Koter 2005](https://ui.adsabs.harvard.edu/abs/2005A%26A...432..909M/abstract)),
    /// averaging over inner cavity volume fractions $f \in [0, f_{\max}]$ via
    /// 20-point Gauss-Legendre quadrature (or compact Mie when $f_{\max} \le 0.01$).
    Dhs {
        /// Maximum cavity volume fraction $f_{\max} \in [0, 1)$.
        #[cfg_attr(feature = "serde", serde(default = "default_fmax"))]
        fmax: f64,
        /// Size parameter above which DHS falls back directly to compact Mie
        /// (default $10^{8}$).
        #[cfg_attr(feature = "serde", serde(default = "default_size_limit"))]
        size_limit: f64,
        /// Effective outer-shell size-parameter cap passed to the core-shell
        /// solver (default $10^{4}$).
        #[cfg_attr(feature = "serde", serde(default = "default_dhs_size_limit"))]
        dhs_size_limit: f64,
    },
    /// Modified Mean Field (MMF) theory for porous fractal aggregates
    /// ([Tazaki & Tanaka 2018](https://ui.adsabs.harvard.edu/abs/2018ApJ...860...79T/abstract)).
    Mmf {
        /// Monomer radius $a_{0} > 0$ ($\mu\mathrm{m}$); must be strictly
        /// smaller than the minimum aggregate radius.
        monomer_radius: f64,
        /// Aggregate structure specified by fractal dimension or filling factor.
        structure: AggregateStructure,
        /// Optional fractal prefactor $k_{0} > 0$; defaults to
        /// $(5/3)^{d_{f}/2}$ when `None`.
        prefactor: Option<f64>,
        /// If `true`, retain Mueller elements and $g$ even at wavelengths where
        /// the aggregate phase shift exceeds unity ($\Delta\phi > 1$); if
        /// `false`, zero them out at untrusted wavelengths.
        #[cfg_attr(feature = "serde", serde(default))]
        keep_approximate_scattering: bool,
    },
    /// Continuous Distribution of Ellipsoids (CDE) in the Rayleigh limit
    /// ([Bohren & Huffman 1983](https://ui.adsabs.harvard.edu/abs/1983asls.book.....B/abstract),
    /// Ch. 12) paired with the exact Rayleigh scattering matrix.
    Cde,
    /// Randomly oriented homogeneous spheroids with axis ratio $b / a$
    /// ($> 1$ oblate, $< 1$ prolate) computed with the T-matrix method
    /// ([Mishchenko & Travis 1998](https://ui.adsabs.harvard.edu/abs/1998JQSRT..60..309M/abstract)),
    /// using the dipole limit for $x |m| < 0.01$ and a surface-area-scaled
    /// equivalent Mie sphere above `size_limit`.
    Spheroid {
        /// Spheroid axis ratio $b / a > 0$, where $a$ is the symmetry axis.
        axis_ratio: f64,
        /// Maximum size parameter $x$ attempted with the T-matrix solver
        /// (default $10$).
        #[cfg_attr(feature = "serde", serde(default = "default_spheroid_size_limit"))]
        size_limit: f64,
    },
}

impl Default for ScatteringMethod {
    fn default() -> Self {
        Self::dhs(0.8)
    }
}

impl ScatteringMethod {
    /// Returns [`ScatteringMethod::Mie`] with default `size_limit = 1e8`.
    #[must_use]
    pub const fn mie() -> Self {
        Self::Mie { size_limit: 1e8 }
    }

    /// Returns [`ScatteringMethod::Dhs`] with cavity fraction `fmax` and
    /// default limits (`size_limit = 1e8`, `dhs_size_limit = 1e4`).
    #[must_use]
    pub const fn dhs(fmax: f64) -> Self {
        Self::Dhs {
            fmax,
            size_limit: 1e8,
            dhs_size_limit: 1e4,
        }
    }

    /// Returns [`ScatteringMethod::Mmf`] with `monomer_radius`, `structure`,
    /// automatic prefactor, and `keep_approximate_scattering = false`.
    #[must_use]
    pub const fn mmf(monomer_radius: f64, structure: AggregateStructure) -> Self {
        Self::Mmf {
            monomer_radius,
            structure,
            prefactor: None,
            keep_approximate_scattering: false,
        }
    }

    /// Returns [`ScatteringMethod::Spheroid`] with axis ratio `axis_ratio`
    /// ($b / a$) and default T-matrix `size_limit = 10.0`.
    #[must_use]
    pub const fn spheroid(axis_ratio: f64) -> Self {
        Self::Spheroid {
            axis_ratio,
            size_limit: 10.0,
        }
    }
}

/// Declarative configuration for a dust opacity calculation.
#[allow(clippy::struct_excessive_bools)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
#[derive(Clone, Debug)]
pub struct KappaConfig {
    /// Core and mantle material components (at least one core component, at
    /// most $20$ total).
    pub materials: Vec<Material>,
    /// Vacuum volume fraction $p_{\mathrm{core}} \in [0, 1)$ mixed into the
    /// grain core via the Bruggeman rule.
    pub core_porosity: f64,
    /// Vacuum volume fraction $p_{\mathrm{mantle}} \in [0, 1)$ mixed into the
    /// grain mantle via the Bruggeman rule.
    pub mantle_porosity: f64,
    /// Grain size distribution specification.
    pub size_distribution: SizeDistribution,
    /// Wavelength grid specification ($\mu\mathrm{m}$).
    pub wavelengths: WavelengthGrid,
    /// Scattering theory and solver parameters.
    pub method: ScatteringMethod,
    /// Number of scattering angles (must be even and $\ge 2$; default $180$).
    pub n_angles: usize,
    /// Optional forward-scattering truncation angle $\theta_{\mathrm{chop}} \in [0, 180)$
    /// in degrees: flattens $F_{ij}(\theta < \theta_{\mathrm{chop}})$ to
    /// $F_{ij}(\theta_{\mathrm{chop}})$ and rescales $\kappa_{\mathrm{sca}}$
    /// and $F_{ij}$ consistently.
    pub chop_angle: Option<f64>,
    /// If `true`, include the six Mueller scattering matrix elements in written
    /// opacity files.
    pub write_scatter: bool,
    /// If `true`, write RADMC-3D-formatted `.inp` files ($Z_{ij}$ on $N_{\theta} + 1$
    /// edge angles including $0^{\circ}$ and $180^{\circ}$); otherwise write
    /// standard `.dat` files ($F_{ij}$ on $N_{\theta}$ midpoint angles).
    pub for_radmc: bool,
    /// Optional wavelength intervals $(\lambda_{\mathrm{lo}}, \lambda_{\mathrm{hi}})$
    /// in $\mu\mathrm{m}$ for sparse scattering-matrix output (only matrices in
    /// or adjacent to these ranges are written).
    pub sparse_ranges: Vec<(f64, f64)>,
    /// When `Some(n_sub)`, split a power-law size distribution into `na`
    /// separate output files, each averaged over `n_sub` sub-grains.
    pub split_subgrains: Option<usize>,
    /// If `true`, write `kappa_lam.dat` and `kappa_sd.dat` and exit without
    /// running the scattering solvers.
    pub write_grid: bool,
    /// If `true`, write the blended refractive index table `kappa_mix.lnk` and
    /// exit without running the scattering solvers.
    pub blend_only: bool,
    /// Destination directory for all written files (default `"output"`).
    pub outdir: PathBuf,
    /// Base filename stem for opacity output files (default `"kappa_opacity"`).
    pub label: String,
    /// If `true`, suppress progress bars and non-fatal warnings on `stderr`.
    pub quiet: bool,
    /// Shown after `kappa:` in progress lines, e.g. `component 2/2` (default none).
    pub progress_label: Option<String>,
}

impl Default for KappaConfig {
    fn default() -> Self {
        Self {
            materials: Vec::new(),
            core_porosity: 0.0,
            mantle_porosity: 0.0,
            size_distribution: SizeDistribution::default(),
            wavelengths: WavelengthGrid::default(),
            method: ScatteringMethod::default(),
            n_angles: 180,
            chop_angle: None,
            write_scatter: false,
            for_radmc: false,
            sparse_ranges: Vec::new(),
            split_subgrains: None,
            write_grid: false,
            blend_only: false,
            outdir: PathBuf::from("output"),
            label: String::from("kappa_opacity"),
            quiet: false,
            progress_label: None,
        }
    }
}

impl KappaConfig {
    /// DiscAnalysis (DIANA) standard dust mixture
    /// ([Woitke et al. 2016](https://ui.adsabs.harvard.edu/abs/2016A%26A...586A.103W/abstract)):
    /// 87% amorphous pyroxene (`pyr-mg70`), 13% amorphous carbon (`c-z`), and
    /// 25% core porosity.
    #[must_use]
    pub fn diana() -> Self {
        Self {
            core_porosity: 0.25,
            materials: vec![
                Material::builtin("pyr-mg70", MaterialKind::Core, 0.87),
                Material::builtin("c-z", MaterialKind::Core, 0.13),
            ],
            ..Self::default()
        }
    }

    /// Ice-free Disk Substructures at High Angular Resolution Project (DSHARP)
    /// dust mixture
    /// ([Birnstiel et al. 2018](https://ui.adsabs.harvard.edu/abs/2018ApJ...869L..45B/abstract)):
    /// astrosilicate (`astrosil`), refractory organics (`c-org`), and troilite
    /// (`fes`).
    #[must_use]
    pub fn dsharp_no_ice() -> Self {
        Self {
            materials: vec![
                Material::builtin("astrosil", MaterialKind::Core, 0.3291),
                Material::builtin("c-org", MaterialKind::Core, 0.3966),
                Material::builtin("fes", MaterialKind::Core, 0.0743),
            ],
            ..Self::default()
        }
    }

    /// Full Disk Substructures at High Angular Resolution Project (DSHARP)
    /// dust mixture
    /// ([Birnstiel et al. 2018](https://ui.adsabs.harvard.edu/abs/2018ApJ...869L..45B/abstract)):
    /// [`Self::dsharp_no_ice`] plus 20% crystalline water ice (`h2o-w`).
    #[must_use]
    pub fn dsharp() -> Self {
        let mut cfg = Self::dsharp_no_ice();
        cfg.materials
            .push(Material::builtin("h2o-w", MaterialKind::Core, 0.2000));
        cfg
    }

    /// Validates this configuration, loads and regrids optical constants, and computes the
    /// effective-medium blended refractive index.
    ///
    /// # Errors
    /// Returns [`KappaError`] if validation, material loading, or effective-medium mixing fails.
    pub fn prepare(&self) -> Result<PreparedModel, KappaError> {
        PreparedModel::from_config(self)
    }

    /// Validates, blends, and computes opacities and Mueller matrices in memory (no disk output).
    ///
    /// # Errors
    /// Returns [`KappaError`] if validation, loading, mixing, or scattering fails.
    pub fn compute(&self) -> Result<Particle, KappaError> {
        self.prepare()?.compute()
    }

    /// Validates, blends, computes, and writes requested output files to `self.outdir`.
    ///
    /// # Errors
    /// Returns [`KappaError`] if validation, computation, or writing fails.
    pub fn run(&self) -> Result<(), KappaError> {
        self.prepare()?.run()
    }
}

/// Normalized material metadata retained inside [`PreparedModel`] for output
/// file headers.
#[derive(Clone, Debug)]
struct ResolvedMaterial {
    /// Display label from [`MaterialSource::label`].
    label: String,
    /// Core or mantle placement.
    kind: MaterialKind,
    /// Bulk density $\rho$ ($\mathrm{g\thinspace cm^{-3}}$).
    density: f64,
    /// Normalized mass fraction (sums to $1$ across all components).
    mass_fraction: f64,
}

/// Validated, effective-medium-mixed dust model ready for opacity calculation
/// and file output.
#[derive(Debug)]
pub struct PreparedModel {
    /// Validated copy of the input configuration.
    config: KappaConfig,
    /// Wavelength grid ($\mu\mathrm{m}$).
    wavelengths: RVector,
    /// Minimum wavelength $\lambda_{\min}$ ($\mu\mathrm{m}$).
    lmin: f64,
    /// Maximum wavelength $\lambda_{\max}$ ($\mu\mathrm{m}$).
    lmax: f64,
    /// Minimum grain radius $a_{\min}$ ($\mu\mathrm{m}$).
    amin: f64,
    /// Maximum grain radius $a_{\max}$ ($\mu\mathrm{m}$).
    amax: f64,
    /// Number of grain size bins.
    na: usize,
    /// Normalized material list (cores sorted before mantles).
    materials: Vec<ResolvedMaterial>,
    /// Porosity-included average grain density $\rho_{\mathrm{av}}$
    /// ($\mathrm{g\thinspace cm^{-3}}$).
    rho_av: f64,
    /// Effective real refractive index $n(\lambda)$ on `wavelengths`.
    n_blend: RVector,
    /// Effective imaginary refractive index $k(\lambda)$ on `wavelengths`.
    k_blend: RVector,
    /// Wavelength indices selected for sparse scattering-matrix output.
    sparse_indices: HashSet<usize>,
}

impl PreparedModel {
    /// Validates `input`, builds the wavelength grid, loads and regrids each
    /// component's optical constants, derives core/mantle volume fractions and
    /// average density, and computes the Bruggeman/Maxwell Garnett blended
    /// refractive index across all wavelengths.
    ///
    /// # Errors
    /// Returns [`KappaError`] if any parameter is out of range, a built-in key
    /// is unknown, an `.lnk` file fails to load, or effective-medium mixing
    /// encounters invalid volume fractions.
    fn from_config(input: &KappaConfig) -> Result<Self, KappaError> {
        let mut config = input.clone();

        // Materials
        if config.materials.is_empty() {
            return Err(KappaError::InvalidConfig(
                "at least one core material is required".into(),
            ));
        }
        if config.materials.len() > MAX_MATERIALS {
            return Err(KappaError::InvalidConfig(format!(
                "at most {MAX_MATERIALS} materials are supported"
            )));
        }
        let n_core = config
            .materials
            .iter()
            .filter(|m| m.kind == MaterialKind::Core)
            .count();
        if n_core == 0 {
            return Err(KappaError::InvalidConfig(
                "at least one core material is required".into(),
            ));
        }
        if config
            .materials
            .iter()
            .any(|m| m.mass_fraction < 0.0 || !m.mass_fraction.is_finite())
        {
            return Err(KappaError::InvalidConfig(
                "material mass fractions must be finite and non-negative".into(),
            ));
        }

        // Porosity
        if config.core_porosity < 0.0
            || config.core_porosity >= 1.0
            || config.mantle_porosity < 0.0
            || config.mantle_porosity >= 1.0
        {
            return Err(KappaError::InvalidConfig(
                "core and mantle porosities must lie in [0, 1)".into(),
            ));
        }

        // Size distribution validation
        match &mut config.size_distribution {
            SizeDistribution::PowerLaw {
                min,
                max,
                slope,
                bins,
            } => {
                if *min <= 0.0 || *max <= 0.0 || !min.is_finite() || !max.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "grain size bounds must be finite and positive".into(),
                    ));
                }
                if *min > *max {
                    std::mem::swap(min, max);
                }
                if *slope < 0.0 || !slope.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "power-law slope must be non-negative".into(),
                    ));
                }
                if let Some(0) = *bins {
                    return Err(KappaError::InvalidConfig(
                        "grain size bin count must be positive".into(),
                    ));
                }
            }
            SizeDistribution::LogNormal {
                min,
                max,
                mean,
                sigma,
                bins,
            }
            | SizeDistribution::Normal {
                min,
                max,
                mean,
                sigma,
                bins,
            } => {
                if *min <= 0.0 || *max <= 0.0 || !min.is_finite() || !max.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "grain size bounds must be finite and positive".into(),
                    ));
                }
                if *min > *max {
                    std::mem::swap(min, max);
                }
                if *mean <= 0.0 || !mean.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "size distribution mean must be finite and positive".into(),
                    ));
                }
                if *sigma <= 0.0 || !sigma.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "size distribution sigma must be finite and positive".into(),
                    ));
                }
                if let Some(0) = *bins {
                    return Err(KappaError::InvalidConfig(
                        "grain size bin count must be positive".into(),
                    ));
                }
            }
            SizeDistribution::Monodisperse { radius } => {
                if *radius <= 0.0 || !radius.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "monodisperse grain radius must be finite and positive".into(),
                    ));
                }
            }
            SizeDistribution::Tabulated { radii, weights, .. } => {
                if radii.is_empty() || radii.len() != weights.len() {
                    return Err(KappaError::InvalidConfig(
                        "tabulated size distribution must have matching non-empty radii and weights"
                            .into(),
                    ));
                }
                if radii.iter().any(|&r| r <= 0.0 || !r.is_finite())
                    || weights.iter().any(|&w| w < 0.0 || !w.is_finite())
                {
                    return Err(KappaError::InvalidConfig(
                        "tabulated radii must be positive and weights non-negative".into(),
                    ));
                }
            }
        }
        let (amin, amax, na) = config.size_distribution.bounds_and_count();

        // Wavelength grid construction
        let (mut wavelengths, lmin, lmax, auto_grid) = match &config.wavelengths {
            WavelengthGrid::Single { wavelength } => {
                if *wavelength <= 0.0 || !wavelength.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "wavelength must be finite and positive".into(),
                    ));
                }
                (
                    RVector::from_elem(1, *wavelength),
                    *wavelength,
                    *wavelength,
                    false,
                )
            }
            WavelengthGrid::LogSpaced { min, max, count } => {
                if *min <= 0.0 || *max <= 0.0 || !min.is_finite() || !max.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "wavelength bounds must be finite and positive".into(),
                    ));
                }
                let (lo, hi) = if min <= max {
                    (*min, *max)
                } else {
                    (*max, *min)
                };
                if *count == 0 || (*count == 1 && (hi - lo).abs() > f64::EPSILON) {
                    return Err(KappaError::InvalidConfig(
                        "multiple wavelength samples required when lmin != lmax".into(),
                    ));
                }
                let grid = if *count == 1 || (hi - lo).abs() < f64::EPSILON {
                    RVector::from_elem(1, lo)
                } else {
                    let mut g = RVector::logspace(10.0, lo.log10(), hi.log10(), *count);
                    g[0] = lo;
                    g[*count - 1] = hi;
                    g
                };
                (grid, lo, hi, false)
            }
            WavelengthGrid::Tabulated { wavelengths } => {
                if wavelengths.is_empty() || wavelengths.iter().any(|&l| l <= 0.0 || !l.is_finite())
                {
                    return Err(KappaError::InvalidConfig(
                        "tabulated wavelengths must be non-empty, finite, and positive".into(),
                    ));
                }
                let lo = wavelengths.iter().copied().reduce(f64::min).unwrap_or(0.0);
                let hi = wavelengths.iter().copied().reduce(f64::max).unwrap_or(0.0);
                (RVector::from_vec(wavelengths.clone()), lo, hi, false)
            }
            WavelengthGrid::Auto { min, max } => {
                if *min <= 0.0 || *max <= 0.0 || !min.is_finite() || !max.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "wavelength bounds must be finite and positive".into(),
                    ));
                }
                let (lo, hi) = if min <= max {
                    (*min, *max)
                } else {
                    (*max, *min)
                };
                if (hi - lo).abs() < f64::EPSILON {
                    (RVector::from_elem(1, lo), lo, hi, false)
                } else {
                    // Start from a fine grid (~0.1% steps) and thin after blending.
                    let n_fine = (((hi / lo).ln() / 1e-3).round() as usize).clamp(1000, 20_000) + 1;
                    let mut g = RVector::logspace(10.0, lo.log10(), hi.log10(), n_fine);
                    g[0] = lo;
                    g[n_fine - 1] = hi;
                    (g, lo, hi, true)
                }
            }
        };
        let nlam = wavelengths.len();

        // Scattering method validation
        match config.method {
            ScatteringMethod::Mie { size_limit } => {
                if size_limit <= 0.0 || !size_limit.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "Mie size_limit must be finite and positive".into(),
                    ));
                }
            }
            ScatteringMethod::Dhs {
                fmax,
                size_limit,
                dhs_size_limit,
            } => {
                if !(0.0..1.0).contains(&fmax) {
                    return Err(KappaError::InvalidConfig(
                        "DHS fmax must lie in [0, 1)".into(),
                    ));
                }
                if size_limit <= 0.0 || dhs_size_limit <= 0.0 {
                    return Err(KappaError::InvalidConfig(
                        "DHS size limits must be positive".into(),
                    ));
                }
                if config.n_angles > 2880 {
                    return Err(KappaError::InvalidConfig(
                        "DHS supports at most 2880 scattering angles".into(),
                    ));
                }
            }
            ScatteringMethod::Mmf {
                monomer_radius,
                structure,
                prefactor,
                ..
            } => {
                if monomer_radius <= 0.0 || !monomer_radius.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "MMF monomer_radius must be finite and positive".into(),
                    ));
                }
                if monomer_radius >= amin {
                    return Err(KappaError::InvalidConfig(
                        "MMF monomer_radius must be smaller than minimum grain radius".into(),
                    ));
                }
                match structure {
                    AggregateStructure::FractalDimension(df) if !(df > 1.0 && df <= 3.0) => {
                        return Err(KappaError::InvalidConfig(
                            "MMF fractal dimension must lie in (1, 3]".into(),
                        ));
                    }
                    AggregateStructure::FillingFactor(fill) if !(fill > 0.0 && fill <= 1.0) => {
                        return Err(KappaError::InvalidConfig(
                            "MMF filling factor must lie in (0, 1]".into(),
                        ));
                    }
                    _ => {}
                }
                if let Some(k0) = prefactor
                    && (k0 <= 0.0 || !k0.is_finite())
                {
                    return Err(KappaError::InvalidConfig(
                        "MMF fractal prefactor must be finite and positive".into(),
                    ));
                }
            }
            ScatteringMethod::Cde => {
                if lmin <= 2.0 * PI * amax && !config.quiet {
                    eprintln!("Warning: CDE requires Rayleigh limit!");
                }
            }
            ScatteringMethod::Spheroid {
                axis_ratio,
                size_limit,
            } => {
                if axis_ratio <= 0.0 || !axis_ratio.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "spheroid axis_ratio must be finite and positive".into(),
                    ));
                }
                if size_limit <= 0.0 || !size_limit.is_finite() {
                    return Err(KappaError::InvalidConfig(
                        "spheroid size_limit must be finite and positive".into(),
                    ));
                }
            }
        }

        // Angular grid & chop
        if config.n_angles < 2 || config.n_angles % 2 == 1 {
            return Err(KappaError::InvalidConfig(
                "n_angles must be even and at least 2".into(),
            ));
        }
        if let Some(angle) = config.chop_angle
            && (!(0.0..180.0).contains(&angle) || !angle.is_finite())
        {
            return Err(KappaError::InvalidConfig(
                "chop_angle must lie in [0, 180)".into(),
            ));
        }

        // Split validation
        if config.split_subgrains.is_some() && config.blend_only {
            if !config.quiet {
                eprintln!("Warning: turning off split mode for blend-only output");
            }
            config.split_subgrains = None;
        }
        if let Some(nsub) = config.split_subgrains {
            if nsub == 0 {
                return Err(KappaError::InvalidConfig(
                    "split_subgrains must be at least 1".into(),
                ));
            }
            if !matches!(config.size_distribution, SizeDistribution::PowerLaw { .. }) {
                return Err(KappaError::InvalidConfig(
                    "split mode is only supported for power-law size distributions".into(),
                ));
            }
        }

        // Sort cores before mantles (stable)
        config.materials.sort_by(|a, b| match (a.kind, b.kind) {
            (MaterialKind::Core, MaterialKind::Mantle) => Ordering::Less,
            (MaterialKind::Mantle, MaterialKind::Core) => Ordering::Greater,
            _ => Ordering::Equal,
        });

        // Load optical constants on the wavelength grid
        let mut mat_re = Vec::with_capacity(config.materials.len());
        let mut mat_im = Vec::with_capacity(config.materials.len());
        let mut mat_rho = Vec::with_capacity(config.materials.len());

        for material in &config.materials {
            let (re, im, rho) = match &material.source {
                MaterialSource::Builtin(key) => {
                    let comp = try_get_lnk_data(key)
                        .ok_or_else(|| KappaError::UnknownMaterial(key.clone()))?;
                    if !config.quiet
                        && let Some((last_l, slope_n, slope_k)) =
                            extreme_extrapolation_slopes(comp.wavelengths, comp.n, comp.k, lmax)
                    {
                        eprintln!(
                            "Warning: `{}` extrapolated beyond {last_l:.4e} um with extreme power-law slopes ({slope_n:.3} for n, {slope_k:.3} for k)",
                            material.source.label()
                        );
                    }
                    let (re, im) =
                        regrid_lnk_data(comp.wavelengths, comp.n, comp.k, &wavelengths, true);
                    (re, im, comp.rho)
                }
                MaterialSource::LnkFile(path) => {
                    let path_str = path.to_string_lossy();
                    let comp = read_lnk_file(&path_str, None)?;
                    let l0 = comp.wavelengths.to_vec();
                    let n0 = comp.n.to_vec();
                    let k0 = comp.k.to_vec();
                    if !config.quiet
                        && let Some((last_l, slope_n, slope_k)) =
                            extreme_extrapolation_slopes(&l0, &n0, &k0, lmax)
                    {
                        eprintln!(
                            "Warning: `{}` extrapolated beyond {last_l:.4e} um with extreme power-law slopes ({slope_n:.3} for n, {slope_k:.3} for k)",
                            material.source.label()
                        );
                    }
                    let (re, im) = regrid_lnk_data(&l0, &n0, &k0, &wavelengths, true);
                    (re, im, comp.rho)
                }
                MaterialSource::Constant { n, k, density } => {
                    if *density <= 0.0 || !density.is_finite() {
                        return Err(KappaError::InvalidConfig(
                            "material density must be finite and positive".into(),
                        ));
                    }
                    (
                        RVector::from_elem(nlam, *n),
                        RVector::from_elem(nlam, *k),
                        *density,
                    )
                }
            };
            if rho <= 0.0 || !rho.is_finite() {
                return Err(KappaError::InvalidConfig(
                    "material density must be finite and positive".into(),
                ));
            }
            mat_re.push(re);
            mat_im.push(im);
            mat_rho.push(rho);
        }

        // Normalize mass fractions and derive volume fractions & densities
        let (total_mfrac, raw_core_mfrac, raw_mantle_mfrac) =
            config
                .materials
                .iter()
                .fold((0.0, 0.0, 0.0), |(tot, c, m), mat| match mat.kind {
                    MaterialKind::Core => (tot + mat.mass_fraction, c + mat.mass_fraction, m),
                    MaterialKind::Mantle => (tot + mat.mass_fraction, c, m + mat.mass_fraction),
                });
        if total_mfrac <= 0.0 || raw_core_mfrac <= 0.0 {
            return Err(KappaError::InvalidConfig(
                "total core mass fraction must be positive".into(),
            ));
        }

        let tot_mfrac_core = raw_core_mfrac / total_mfrac;
        let tot_mfrac_mantle = raw_mantle_mfrac / total_mfrac;
        let mut resolved = Vec::with_capacity(config.materials.len());
        let mut raw_vfracs = Vec::with_capacity(config.materials.len());
        let mut core_vol_sum = 0.0;
        let mut mantle_vol_sum = 0.0;

        for (mat, &rho) in config.materials.iter().zip(&mat_rho) {
            let mfrac = mat.mass_fraction / total_mfrac;
            let vf = mfrac / rho;
            match mat.kind {
                MaterialKind::Core => core_vol_sum += vf,
                MaterialKind::Mantle => mantle_vol_sum += vf,
            }
            raw_vfracs.push(vf);
            resolved.push(ResolvedMaterial {
                label: mat.source.label(),
                kind: mat.kind,
                density: rho,
                mass_fraction: mfrac,
            });
        }

        let mut rho_core = tot_mfrac_core / core_vol_sum;
        let has_mantle = mantle_vol_sum > 0.0;
        let mut rho_mantle = if has_mantle {
            tot_mfrac_mantle / mantle_vol_sum
        } else {
            0.0
        };

        let mut core_vfracs = Vec::with_capacity(n_core);
        let mut mantle_vfracs = Vec::with_capacity(config.materials.len() - n_core);
        for (mat, &vf) in resolved.iter().zip(&raw_vfracs) {
            match mat.kind {
                MaterialKind::Core => {
                    core_vfracs.push((vf / core_vol_sum) * (1.0 - config.core_porosity));
                }
                MaterialKind::Mantle if has_mantle => {
                    mantle_vfracs.push((vf / mantle_vol_sum) * (1.0 - config.mantle_porosity));
                }
                MaterialKind::Mantle => {}
            }
        }
        rho_core *= 1.0 - config.core_porosity;
        if has_mantle {
            rho_mantle *= 1.0 - config.mantle_porosity;
        }

        let (rho_av, mantle_vol_frac) = if has_mantle {
            let rho = rho_core / (1.0 + tot_mfrac_mantle * (rho_core / rho_mantle - 1.0));
            (rho, tot_mfrac_mantle * rho / rho_mantle)
        } else {
            (rho_core, 0.0)
        };

        // Effective medium mixing (Bruggeman within core/mantle, Maxwell-Garnett core+mantle)
        let n_mantle = mantle_vfracs.len();
        let bruggeman_warned = AtomicBool::new(false);
        let blended: Vec<(f64, f64)> = (0..nlam)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![Complex64::new(0.0, 0.0); n_core],
                        vec![Complex64::new(0.0, 0.0); n_mantle],
                    )
                },
                |(core_buf, mantle_buf), il| {
                    let mut m_eff = if n_core == 1 && config.core_porosity == 0.0 {
                        Complex::new(mat_re[0][il], mat_im[0][il])
                    } else {
                        for im in 0..n_core {
                            core_buf[im] = Complex::new(mat_re[im][il], mat_im[im][il]);
                        }
                        let (m_out, converged) = bruggeman_blend(&core_vfracs, core_buf)?;
                        if !converged
                            && !config.quiet
                            && !bruggeman_warned.swap(true, AtomicOrdering::Relaxed)
                        {
                            eprintln!(
                                "Warning: bruggeman: blend not converged (further occurrences not reported)"
                            );
                        }
                        m_out
                    };

                    if has_mantle {
                        let m_mantle = if n_mantle == 1 && config.mantle_porosity == 0.0 {
                            Complex::new(mat_re[n_core][il], mat_im[n_core][il])
                        } else {
                            for im in 0..n_mantle {
                                mantle_buf[im] =
                                    Complex::new(mat_re[im + n_core][il], mat_im[im + n_core][il]);
                            }
                            let (m_out, converged) = bruggeman_blend(&mantle_vfracs, mantle_buf)?;
                            if !converged
                                && !config.quiet
                                && !bruggeman_warned.swap(true, AtomicOrdering::Relaxed)
                            {
                                eprintln!(
                                    "Warning: bruggeman: blend not converged (further occurrences not reported)"
                                );
                            }
                            m_out
                        };
                        let (re_mg, im_mg) = maxwell_garnet_blend(m_eff, m_mantle, mantle_vol_frac);
                        m_eff = Complex::new(re_mg, im_mg);
                    }

                    Ok::<(f64, f64), KappaError>((m_eff.re, m_eff.im))
                },
            )
            .collect::<Result<Vec<(f64, f64)>, KappaError>>()?;

        let mut n_blend = RVector::from_iter(blended.iter().map(|&(n, _)| n));
        let mut k_blend = RVector::from_iter(blended.iter().map(|&(_, k)| k));

        if auto_grid {
            let keep = select_auto_wavelengths(&wavelengths, &n_blend, &k_blend, config.quiet);
            let mut lam_kept = Vec::with_capacity(keep.len());
            let mut n_kept = Vec::with_capacity(keep.len());
            let mut k_kept = Vec::with_capacity(keep.len());
            for il in keep {
                lam_kept.push(wavelengths[il]);
                n_kept.push(n_blend[il]);
                k_kept.push(k_blend[il]);
            }
            wavelengths = RVector::from_vec(lam_kept);
            n_blend = RVector::from_vec(n_kept);
            k_blend = RVector::from_vec(k_kept);
        }

        // Sparse wavelength indices
        let sparse_indices = compute_sparse_indices(&wavelengths, &config.sparse_ranges);

        Ok(Self {
            config,
            wavelengths,
            lmin,
            lmax,
            amin,
            amax,
            na,
            materials: resolved,
            rho_av,
            n_blend,
            k_blend,
            sparse_indices,
        })
    }

    /// Validated configuration used to build this model.
    #[must_use]
    pub fn config(&self) -> &KappaConfig {
        &self.config
    }

    /// A progress reporter over `total` items of `unit`, printing every 10%.
    fn progress(&self, unit: &'static str, total: usize) -> Progress {
        let label = match &self.config.progress_label {
            Some(label) => format!("kappa: {label}"),
            None => String::from("kappa"),
        };
        Progress::new(label, unit, total).every_percent(10)
    }

    /// Wavelength grid in $\mu\mathrm{m}$.
    #[must_use]
    pub fn wavelengths(&self) -> &RVector {
        &self.wavelengths
    }

    /// Effective-medium blended refractive index `(n, k)` on
    /// [`Self::wavelengths`].
    #[must_use]
    pub fn blended_refractive_index(&self) -> (&RVector, &RVector) {
        (&self.n_blend, &self.k_blend)
    }

    /// Average grain mass density $\rho_{\mathrm{av}}$ in
    /// $\mathrm{g\thinspace cm^{-3}}$, including core and mantle porosity.
    #[must_use]
    pub fn average_density(&self) -> f64 {
        self.rho_av
    }

    /// Number-weighted root moments
    /// $[\langle a \rangle, \langle a^{2} \rangle^{1/2}, \langle a^{3} \rangle^{1/3}]$
    /// in $\mu\mathrm{m}$.
    #[must_use]
    pub fn size_moments(&self) -> [f64; 3] {
        self.config.size_distribution.moments()
    }

    /// Computes opacities and Mueller matrices in memory (no filesystem writes).
    ///
    /// # Errors
    /// Returns [`KappaError`] if size-grid construction or any scattering solver fails.
    pub fn compute(&self) -> Result<Particle, KappaError> {
        let weak_abs_warned = AtomicBool::new(false);
        self.compute_range(self.amin, self.amax, self.na, false, &weak_abs_warned)
    }

    /// Executes the configured workflow and writes requested files to `config.outdir`.
    ///
    /// # Errors
    /// Returns [`KappaError`] if computation or file I/O fails.
    pub fn run(&self) -> Result<(), KappaError> {
        if self.config.write_grid {
            self.write_wavelength_grid()?;
        }
        if self.config.blend_only {
            self.write_blended_lnk()?;
        }

        if let Some(raw_nsub) = self.config.split_subgrains {
            let nsub = if raw_nsub > 1 && raw_nsub.is_multiple_of(2) {
                raw_nsub + 1
            } else {
                raw_nsub
            };
            let afact = (self.amax / self.amin).powf(1.0 / self.na as f64);
            let afsub = if nsub > 1 {
                afact.powf(1.0 / (nsub - 1) as f64)
            } else {
                1.0
            };
            let half = (nsub / 2) as i32;

            if self.config.write_grid {
                let asplit = self.amin * afact.powf(0.5);
                let (r, nr) = self.build_size_grid(
                    asplit * afsub.powi(-half),
                    asplit * afsub.powi(half),
                    nsub,
                )?;
                self.write_sizedis_file(&r, &nr)?;
                return Ok(());
            }
            if self.config.blend_only {
                return Ok(());
            }

            let progress = self.progress("sizes", self.na);
            let weak_abs_warned = AtomicBool::new(false);
            (0..self.na).into_par_iter().try_for_each(|ia| {
                let asplit = self.amin * afact.powf(ia as f64 + 0.5);
                let aminsplit = asplit * afsub.powi(-half);
                let amaxsplit = asplit * afsub.powi(half);
                let p =
                    self.compute_range(aminsplit, amaxsplit, nsub, true, &weak_abs_warned)?;
                if !p.is_ok && !self.config.quiet {
                    let keep_approx = matches!(
                        self.config.method,
                        ScatteringMethod::Mmf {
                            keep_approximate_scattering: true,
                            ..
                        }
                    );
                    if keep_approx {
                        eprintln!(
                            "Warning: opacities OK, but some F_nn,g_asym may not be accurate (particle {}, a={:.3}, lam<={:.3})",
                            ia + 1,
                            asplit,
                            p.untrusted_lmax
                        );
                    } else {
                        eprintln!(
                            "Warning: opacities OK, but some F_nn,g_asym are set to zero (particle {}, a={:.3}, lam<={:.3})",
                            ia + 1,
                            asplit,
                            p.untrusted_lmax
                        );
                    }
                }
                let fname = format!("{}_{:03}", self.config.label, ia + 1);
                self.write_opacities_with_bounds(&fname, &p, aminsplit, amaxsplit, nsub)?;
                if !self.config.quiet {
                    progress.inc(1);
                }
                Ok::<(), KappaError>(())
            })?;
            return Ok(());
        }

        if self.config.write_grid {
            let (r, nr) = self.build_size_grid(self.amin, self.amax, self.na)?;
            self.write_sizedis_file(&r, &nr)?;
            return Ok(());
        }
        if self.config.blend_only {
            return Ok(());
        }

        let p = self.compute()?;
        if !p.is_ok && !self.config.quiet {
            let keep_approx = matches!(
                self.config.method,
                ScatteringMethod::Mmf {
                    keep_approximate_scattering: true,
                    ..
                }
            );
            if keep_approx {
                eprintln!("Warning: opacities OK, but some F_nn,g_asym may not be accurate");
            } else {
                eprintln!("Warning: opacities OK, but some F_nn,g_asym are set to zero");
            }
        }

        self.write_opacities(&self.config.label, &p)
    }

    /// Constructs the discrete grain-size grid `(radii, weights)` over
    /// `[amin, amax]` with `ns` bins, using composite trapezoidal endpoint
    /// weights ($1/2$ at $a_{\min}$ and $a_{\max}$) on the logarithmic grid for
    /// analytic distributions, normalized so that the total grain volume
    /// $\sum w_{i} a_{i}^{3} = 1$.
    ///
    /// # Errors
    /// Returns [`KappaError::InvalidConfig`] if the total grain volume is
    /// non-positive.
    fn build_size_grid(
        &self,
        amin: f64,
        amax: f64,
        ns: usize,
    ) -> Result<(RVector, RVector), KappaError> {
        match &self.config.size_distribution {
            SizeDistribution::Tabulated { radii, weights, .. } => {
                let r = RVector::from_vec(radii.clone());
                let mut nr = RVector::from_vec(weights.clone());
                let tot: f64 = r
                    .iter()
                    .zip(nr.iter())
                    .map(|(&rv, &nrv)| nrv * rv.powi(3))
                    .sum();
                if tot <= 0.0 {
                    return Err(KappaError::InvalidConfig(
                        "tabulated size distribution has zero total volume".into(),
                    ));
                }
                nr /= tot;
                Ok((r, nr))
            }
            SizeDistribution::Monodisperse { radius } => {
                let r = RVector::from_elem(1, *radius);
                let nr = RVector::from_elem(1, 1.0 / radius.powi(3));
                Ok((r, nr))
            }
            SizeDistribution::PowerLaw { .. }
            | SizeDistribution::LogNormal { .. }
            | SizeDistribution::Normal { .. } => {
                if ns == 1 {
                    let r0 = (amin * amax).sqrt();
                    return Ok((
                        RVector::from_elem(1, r0),
                        RVector::from_elem(1, 1.0 / r0.powi(3)),
                    ));
                }
                let mut r = RVector::zeros(ns);
                let mut nr = RVector::zeros(ns);
                let aminlog = amin.log10();
                let amaxlog = amax.log10();
                let nsf = (ns - 1) as f64;
                let mut tot = 0.0;
                for (is, (r_val, nr_val)) in r.iter_mut().zip(nr.iter_mut()).enumerate() {
                    *r_val = if is == 0 {
                        amin
                    } else if is == ns - 1 {
                        amax
                    } else {
                        10.0_f64.powf(aminlog + (amaxlog - aminlog) * (is as f64) / nsf)
                    };
                    let trap = if is == 0 || is == ns - 1 { 0.5 } else { 1.0 };
                    // On a logarithmic grid (d ln a = const), composite trapezoidal weight
                    // is trap * f(a) * a * d ln a.
                    *nr_val = trap
                        * match &self.config.size_distribution {
                            SizeDistribution::Normal { mean, sigma, .. } => {
                                let expo = 0.5 * ((*r_val - mean) / sigma).powi(2);
                                if expo > 99.0 {
                                    0.0
                                } else {
                                    *r_val * (-expo).exp()
                                }
                            }
                            SizeDistribution::LogNormal { mean, sigma, .. } => {
                                let expo = 0.5 * ((*r_val / mean).ln() / sigma).powi(2);
                                if expo > 99.0 { 0.0 } else { (-expo).exp() }
                            }
                            SizeDistribution::PowerLaw { slope, .. } => r_val.powf(1.0 - slope),
                            SizeDistribution::Monodisperse { .. }
                            | SizeDistribution::Tabulated { .. } => unreachable!(),
                        };
                    tot += *nr_val * r_val.powi(3);
                }
                if tot <= 0.0 {
                    return Err(KappaError::InvalidConfig(
                        "size distribution has zero total volume".into(),
                    ));
                }
                nr /= tot;
                Ok((r, nr))
            }
        }
    }

    /// Evaluates mass opacities, asymmetry parameter $g$, and Mueller matrices
    /// across all wavelengths for the size sub-interval `[amin, amax]` with
    /// `ns` bins.
    ///
    /// Builds the 20-point Gauss-Legendre DHS cavity quadrature nodes on
    /// $[0.01, f_{\max}]$ (when $f_{\max} > 0.01$) and forward-hemisphere
    /// angle cosines, then dispatches [`Self::over_wavelengths`] either
    /// sequentially (when outer sub-grain parallelism is active) or in parallel
    /// via `rayon`.
    fn compute_range(
        &self,
        amin: f64,
        amax: f64,
        ns: usize,
        serial_wavelengths: bool,
        weak_abs_warned: &AtomicBool,
    ) -> Result<Particle, KappaError> {
        let (r, nr) = self.build_size_grid(amin, amax, ns)?;
        let ns_actual = r.len();

        let (nf, ifmn, f, wf) = match self.config.method {
            ScatteringMethod::Dhs { fmax, .. } if fmax > 0.01 => {
                let (nodes, weights) = gauss_legendre(0.01_f64, fmax, 20);
                (20, 11, nodes, weights)
            }
            ScatteringMethod::Dhs { fmax, .. } => {
                (1, 0, RVector::from_elem(1, fmax), RVector::ones(1))
            }
            _ => (1, 0, RVector::zeros(1), RVector::ones(1)),
        };

        let nang = self.config.n_angles;
        let mut mu = RVector::zeros(nang);
        let half_f = (nang / 2) as f64;
        for (j, val) in mu.iter_mut().take(nang / 2).enumerate() {
            let theta = (j as f64 + 0.5) / half_f * PI / 2.0;
            *val = theta.cos();
        }

        let kps = KappaState {
            ns: ns_actual,
            nf,
            ifmn,
            r: &r,
            nr: &nr,
            f: &f,
            wf: &wf,
            mu: &mu,
            weak_abs_warned,
        };

        let nlam = self.wavelengths.len();
        let results: Result<Vec<KappaResult>, KappaError> = if serial_wavelengths {
            (0..nlam)
                .map(|ilam| self.over_wavelengths(ilam, &kps))
                .collect()
        } else {
            let progress = self.progress("wavelengths", nlam);
            // The shortest wavelengths cost the most, so they are handed out first,
            // one at a time, to keep the last cores from waiting on them.
            let mut order: Vec<usize> = (0..nlam).collect();
            order.sort_by(|&a, &b| self.wavelengths[a].total_cmp(&self.wavelengths[b]));
            let mut done: Vec<(usize, Result<KappaResult, KappaError>)> = order
                .into_iter()
                .par_bridge()
                .map(|ilam| {
                    let res = self.over_wavelengths(ilam, &kps);
                    if !self.config.quiet {
                        progress.inc(1);
                    }
                    (ilam, res)
                })
                .collect();
            done.sort_by_key(|&(ilam, _)| ilam);
            done.into_iter().map(|(_, res)| res).collect()
        };

        let lamrs = results?;
        let rho = lamrs[0].mass / lamrs[0].vol;
        let k_ext = lamrs.iter().map(|r| r.k_ext).collect::<RVector>();
        let k_sca = lamrs.iter().map(|r| r.k_sca).collect::<RVector>();
        let k_abs = lamrs.iter().map(|r| r.k_abs).collect::<RVector>();
        let g = lamrs.iter().map(|r| r.g).collect::<RVector>();
        let trust = lamrs.iter().map(|r| r.trust).collect::<BVector>();
        let mueller = lamrs
            .into_iter()
            .map(|r| r.mueller)
            .collect::<Vec<Mueller>>();

        let mut is_ok = true;
        let mut untrusted_lmax = 0.0;
        for ilam in 0..nlam {
            if !trust[ilam] {
                is_ok = false;
                untrusted_lmax = self.wavelengths[ilam];
            }
        }

        Ok(Particle {
            radius_mean: (amin * amax).sqrt(),
            radius_min: amin,
            radius_max: amax,
            rho,
            k_abs,
            k_ext,
            k_sca,
            g,
            mueller,
            trust,
            is_ok,
            untrusted_lmax,
        })
    }

    /// Integrates cross sections and Mueller scattering matrix elements over
    /// the grain sizes `sizes` at a single wavelength index `ilam`.
    ///
    /// Dispatches to the configured [`ScatteringMethod`] (Lorenz-Mie, DHS with
    /// automatic Mie fallback, MMF, or analytical Rayleigh-limit CDE).
    fn sum_over_sizes(
        &self,
        ilam: usize,
        kps: &KappaState,
        sizes: std::ops::Range<usize>,
    ) -> Result<GrainSums, KappaError> {
        let wavelength = self.wavelengths[ilam];
        let wvno = 2.0 * PI / wavelength;
        let nang = self.config.n_angles;
        let nangf = nang as f64;
        let mut clamped_dhs = false;

        let mut f11 = RVector::zeros(nang);
        let mut f12 = RVector::zeros(nang);
        let mut f22 = RVector::zeros(nang);
        let mut f33 = RVector::zeros(nang);
        let mut f34 = RVector::zeros(nang);
        let mut f44 = RVector::zeros(nang);
        let mut csca = 0.0;
        let mut g_csca = 0.0;
        let mut cabs = 0.0;
        let mut cext = 0.0;
        let mut smat_nbad = 0;
        let mut mass = 0.0;
        let mut vol = 0.0;

        let mut mie_f11 = RVector::zeros(nang);
        let mut mie_f12 = RVector::zeros(nang);
        let mut mie_f22 = RVector::zeros(nang);
        let mut mie_f33 = RVector::zeros(nang);
        let mut mie_f34 = RVector::zeros(nang);
        let mut mie_f44 = RVector::zeros(nang);
        let thmin = 180.0 * 0.5 / nangf;
        let thmax = 180.0 * (nangf - 0.5) / nangf;
        let step = (thmax - thmin) / (nangf - 1.0);
        let sin_th0 = (PI * 0.5 / nangf).sin();

        let eval_mie = |rad: f64,
                        mie_f11: &mut RVector,
                        mie_f12: &mut RVector,
                        mie_f22: &mut RVector,
                        mie_f33: &mut RVector,
                        mie_f34: &mut RVector,
                        mie_f44: &mut RVector|
         -> Result<(f64, f64, f64), KappaError> {
            let lmie = if rad / wavelength < 5000.0 {
                wavelength
            } else {
                rad / 5000.0
            };
            let miec = MieConfig {
                n_angles: nang,
                delta: 1e-12,
                theta_min: thmin,
                theta_max: thmax,
                step,
                wavelength: lmie,
                refractive_index: Complex::new(self.n_blend[ilam], self.k_blend[ilam]),
                radius: rad,
            };
            let mie_result = de_rooij_1984(&miec)?;
            for j in 0..nang {
                mie_f11[j] = mie_result.f11[j];
                mie_f12[j] = mie_result.f12[j];
                mie_f22[j] = mie_result.f11[j];
                mie_f33[j] = mie_result.f33[j];
                mie_f34[j] = mie_result.f34[j];
                mie_f44[j] = mie_result.f33[j];
            }
            let g_mie = if mie_result.q_sca > 0.0 {
                mie_result.g_q_sca / mie_result.q_sca
            } else {
                0.0
            };
            Ok((mie_result.c_sca, mie_result.c_ext, g_mie))
        };

        let normalize_forward_peak = |mie_f11: &mut RVector,
                                      mie_f22: &mut RVector,
                                      mie_f33: &mut RVector,
                                      mie_f44: &mut RVector| {
            let mut tot = 0.0;
            let mut tot2 = 0.0;
            for j in 0..nang {
                let sin_th = (PI * (j as f64 + 0.5) / nangf).sin();
                tot += mie_f11[j] * sin_th;
                tot2 += sin_th;
            }
            // The correction is forward-scattered light, where F11 = F22 = F33 = F44.
            let correction = (tot2 - tot) / sin_th0;
            if mie_f11[0] + correction > 0.0 {
                mie_f11[0] += correction;
                mie_f22[0] += correction;
                mie_f33[0] += correction;
                mie_f44[0] += correction;
            } else {
                mie_f11[0] = 0.0;
                mie_f22[0] = 0.0;
                mie_f33[0] = 0.0;
                mie_f44[0] = 0.0;
            }
        };

        for is in sizes {
            let r1 = kps.r[is];
            match self.config.method {
                ScatteringMethod::Mie { .. } => {
                    let (scat_mie, mut ext_mie, g_mie) = eval_mie(
                        r1,
                        &mut mie_f11,
                        &mut mie_f12,
                        &mut mie_f22,
                        &mut mie_f33,
                        &mut mie_f34,
                        &mut mie_f44,
                    )?;
                    normalize_forward_peak(&mut mie_f11, &mut mie_f22, &mut mie_f33, &mut mie_f44);
                    let weight = kps.nr[is];
                    for j in 0..nang {
                        f11[j] += weight * mie_f11[j] * scat_mie;
                        f12[j] += weight * mie_f12[j] * scat_mie;
                        f22[j] += weight * mie_f22[j] * scat_mie;
                        f33[j] += weight * mie_f33[j] * scat_mie;
                        f34[j] += weight * mie_f34[j] * scat_mie;
                        f44[j] += weight * mie_f44[j] * scat_mie;
                    }
                    let mut camie = ext_mie - scat_mie;
                    if camie < ext_mie * QABS_QEXT_MIN_MIE {
                        camie = ext_mie * QABS_QEXT_MIN_MIE;
                        ext_mie = camie + scat_mie;
                    }
                    cext += weight * ext_mie;
                    csca += weight * scat_mie;
                    g_csca += weight * scat_mie * g_mie;
                    cabs += weight * camie;
                    let v_grain = 4.0 * PI * r1.powi(3) / 3.0;
                    mass += weight * self.rho_av * v_grain;
                    vol += weight * v_grain;
                }
                ScatteringMethod::Dhs {
                    size_limit,
                    dhs_size_limit,
                    ..
                } => {
                    let m_in = Complex::new(1.0, 0.0);
                    let too_large = kps.f[0] > 0.0 && r1 * wvno > size_limit;
                    if too_large {
                        let rad = r1 / (1.0 - kps.f[kps.ifmn]).powf(1.0 / 3.0);
                        let (scat_mie, mut ext_mie, g_mie) = eval_mie(
                            rad,
                            &mut mie_f11,
                            &mut mie_f12,
                            &mut mie_f22,
                            &mut mie_f33,
                            &mut mie_f34,
                            &mut mie_f44,
                        )?;
                        normalize_forward_peak(
                            &mut mie_f11,
                            &mut mie_f22,
                            &mut mie_f33,
                            &mut mie_f44,
                        );
                        let weight = kps.wf.sum() * kps.nr[is];
                        for j in 0..nang {
                            f11[j] += weight * mie_f11[j] * scat_mie;
                            f12[j] += weight * mie_f12[j] * scat_mie;
                            f22[j] += weight * mie_f22[j] * scat_mie;
                            f33[j] += weight * mie_f33[j] * scat_mie;
                            f34[j] += weight * mie_f34[j] * scat_mie;
                            f44[j] += weight * mie_f44[j] * scat_mie;
                        }
                        let mut camie = ext_mie - scat_mie;
                        if camie < ext_mie * QABS_QEXT_MIN_MIE {
                            camie = ext_mie * QABS_QEXT_MIN_MIE;
                            ext_mie = camie + scat_mie;
                        }
                        cext += weight * ext_mie;
                        csca += weight * scat_mie;
                        g_csca += weight * scat_mie * g_mie;
                        cabs += weight * camie;
                        let v_grain = 4.0 * PI * r1.powi(3) / 3.0;
                        mass += weight * self.rho_av * v_grain;
                        vol += weight * v_grain;
                        continue;
                    }

                    for ifn in 0..kps.nf {
                        let mut spheres = kps.f[ifn] == 0.0;
                        let mut scat_mie: f64 = 0.0;
                        let mut g_grain: f64 = 0.0;
                        let mut ext_mie: f64 = 0.0;

                        if !spheres {
                            let rad = r1 / (1.0 - kps.f[ifn]).powf(1.0 / 3.0);
                            let rcore = rad * kps.f[ifn].powf(1.0 / 3.0);
                            let mconj = Complex::new(self.n_blend[ilam], -self.k_blend[ilam]);
                            let wvno_1 = wvno.min(dhs_size_limit / rad);
                            let dhs_cfg = DhsConfig {
                                r_core: rcore,
                                r_shell: rad,
                                wave_number: wvno_1,
                                m_shell: mconj,
                                m_core: m_in,
                                cos_theta: kps.mu,
                                n_angles: nang / 2,
                                max_angle: nang,
                            };

                            if let Ok(dhs_result) = toon_ackerman_1981(&dhs_cfg) {
                                let ext_mie_factor = dhs_result.q_ext * PI * rad.powi(2);
                                let scat_mie_factor = dhs_result.q_sca * PI * rad.powi(2);
                                // factor absorbs the 1/2 in F11, F12; s21 and d21 need 2*factor.
                                let factor = if scat_mie_factor > 0.0 {
                                    2.0 * PI / (scat_mie_factor * wvno_1.powi(2))
                                } else {
                                    0.0
                                };
                                let factor2 = 2.0 * factor;
                                for j in 0..(nang / 2) {
                                    let back = nang - j - 1;
                                    mie_f11[j] =
                                        (dhs_result.i2[[j, 0]] + dhs_result.i1[[j, 0]]) * factor;
                                    mie_f12[j] =
                                        (dhs_result.i2[[j, 0]] - dhs_result.i1[[j, 0]]) * factor;
                                    mie_f22[j] = mie_f11[j];
                                    mie_f33[j] = dhs_result.s21[[j, 0]] * factor2;
                                    mie_f34[j] = dhs_result.d21[[j, 0]] * factor2;
                                    mie_f44[j] = mie_f33[j];

                                    mie_f11[back] =
                                        (dhs_result.i2[[j, 1]] + dhs_result.i1[[j, 1]]) * factor;
                                    mie_f12[back] =
                                        (dhs_result.i2[[j, 1]] - dhs_result.i1[[j, 1]]) * factor;
                                    mie_f22[back] = mie_f11[back];
                                    mie_f33[back] = dhs_result.s21[[j, 1]] * factor2;
                                    mie_f34[back] = dhs_result.d21[[j, 1]] * factor2;
                                    mie_f44[back] = mie_f33[back];
                                }
                                scat_mie = scat_mie_factor;
                                if dhs_result.q_sca > 0.0 {
                                    g_grain = dhs_result.g_q_sca / dhs_result.q_sca;
                                }
                                ext_mie = ext_mie_factor;
                            } else {
                                spheres = true;
                            }
                        }

                        if spheres {
                            (scat_mie, ext_mie, g_grain) = eval_mie(
                                r1,
                                &mut mie_f11,
                                &mut mie_f12,
                                &mut mie_f22,
                                &mut mie_f33,
                                &mut mie_f34,
                                &mut mie_f44,
                            )?;
                        }

                        normalize_forward_peak(
                            &mut mie_f11,
                            &mut mie_f22,
                            &mut mie_f33,
                            &mut mie_f44,
                        );
                        let weight = kps.wf[ifn] * kps.nr[is];
                        for j in 0..nang {
                            f11[j] += weight * mie_f11[j] * scat_mie;
                            f12[j] += weight * mie_f12[j] * scat_mie;
                            f22[j] += weight * mie_f22[j] * scat_mie;
                            f33[j] += weight * mie_f33[j] * scat_mie;
                            f34[j] += weight * mie_f34[j] * scat_mie;
                            f44[j] += weight * mie_f44[j] * scat_mie;
                        }
                        let qmin = if spheres {
                            QABS_QEXT_MIN_MIE
                        } else {
                            QABS_QEXT_MIN_DHS
                        };
                        let mut camie = ext_mie - scat_mie;
                        if camie < ext_mie * qmin {
                            camie = ext_mie * qmin;
                            ext_mie = camie + scat_mie;
                            if !spheres {
                                clamped_dhs = true;
                            }
                        }
                        cext += weight * ext_mie;
                        csca += weight * scat_mie;
                        g_csca += weight * scat_mie * g_grain;
                        cabs += weight * camie;
                        let v_grain = 4.0 * PI * r1.powi(3) / 3.0;
                        mass += weight * self.rho_av * v_grain;
                        vol += weight * v_grain;
                    }
                }
                ScatteringMethod::Mmf {
                    monomer_radius,
                    structure,
                    prefactor,
                    ..
                } => {
                    let m_mono = 4.0 * PI / 3.0 * monomer_radius.powi(3) * self.rho_av;
                    let v_agg = 4.0 * PI / 3.0 * r1.powi(3);
                    let m_agg = v_agg * self.rho_av;
                    let nmono = m_agg / m_mono;
                    let dfrac = match structure {
                        AggregateStructure::FractalDimension(df) => df,
                        AggregateStructure::FillingFactor(fill) => {
                            3.0 * nmono.ln() / (nmono / fill).ln()
                        }
                    };
                    let kfrac = prefactor.unwrap_or_else(|| (5.0 / 3.0).powf(dfrac / 2.0));
                    let fracc = FractalConfig {
                        solver: FractalSolver::ModifiedMeanField,
                        cutoff: FractalCutoff::Gaussian,
                        geometry: FractalGeometry::Tazaki,
                        n_angles: nang / 2 + 1,
                        n_monomers: nmono,
                        monomer_radius,
                        fractal_dim: dfrac,
                        prefactor: kfrac,
                        wavelength,
                        refractive_index: Complex::new(self.n_blend[ilam], self.k_blend[ilam]),
                        ..Default::default()
                    };
                    let frac_result = mean_scattering(&fracc)?;
                    if frac_result.phase_shift > 1.0 {
                        smat_nbad += 1;
                    }
                    let factor = 4.0 * PI / wvno.powi(2);
                    for j in 0..nang {
                        let s11 = f64::midpoint(
                            frac_result.scattering_matrix[[j, 0]],
                            frac_result.scattering_matrix[[j + 1, 0]],
                        ) * factor;
                        let s12 = f64::midpoint(
                            frac_result.scattering_matrix[[j, 1]],
                            frac_result.scattering_matrix[[j + 1, 1]],
                        ) * factor;
                        let s33 = f64::midpoint(
                            frac_result.scattering_matrix[[j, 2]],
                            frac_result.scattering_matrix[[j + 1, 2]],
                        ) * factor;
                        let s34 = f64::midpoint(
                            frac_result.scattering_matrix[[j, 3]],
                            frac_result.scattering_matrix[[j + 1, 3]],
                        ) * factor;
                        f11[j] += kps.nr[is] * s11;
                        f12[j] += kps.nr[is] * s12;
                        f22[j] += kps.nr[is] * s11;
                        f33[j] += kps.nr[is] * s33;
                        f34[j] += kps.nr[is] * s34;
                        f44[j] += kps.nr[is] * s33;
                    }
                    cext += kps.nr[is] * frac_result.c_ext;
                    csca += kps.nr[is] * frac_result.c_sca;
                    g_csca += kps.nr[is] * frac_result.c_sca * frac_result.g;
                    cabs += kps.nr[is] * frac_result.c_abs;
                    mass += kps.nr[is] * m_agg;
                    vol += kps.nr[is] * v_agg;
                }
                ScatteringMethod::Cde => {
                    let v = 4.0 * PI * r1.powi(3) / 3.0;
                    vol += kps.nr[is] * v;
                    mass += kps.nr[is] * self.rho_av * v;
                    let m = Complex::new(self.n_blend[ilam], self.k_blend[ilam]);
                    let m2 = m.powi(2);
                    let dcabs = 2.0 * wvno * v * (m2 / (m2 - 1.0) * m2.ln()).im;
                    let dcsca = if (self.k_blend[ilam] / self.n_blend[ilam]).abs() < 1e-6 {
                        let mre2 = m.re.powi(2);
                        wvno.powi(4) * v.powi(2) / (3.0 * PI) * (mre2 - 1.0 - mre2.ln())
                    } else {
                        wvno.powi(4) * v.powi(2) * (m2 - 1.0).norm_sqr() / (3.0 * PI * m2.im)
                            * (m2 / (m2 - 1.0) * m2.ln()).im
                    };
                    cabs += kps.nr[is] * dcabs;
                    csca += kps.nr[is] * dcsca;
                    cext += kps.nr[is] * (dcabs + dcsca);
                    if is == kps.ns - 1 {
                        // Exact Rayleigh scattering matrix under Hovenier normalization
                        for j in 0..nang {
                            let theta = PI * (j as f64 + 0.5) / nangf;
                            let cos_t = theta.cos();
                            let sin_t = theta.sin();
                            let f11_r = 0.75 * (1.0 + cos_t * cos_t);
                            let f12_r = -0.75 * sin_t * sin_t;
                            let f33_r = 1.5 * cos_t;
                            f11[j] = f11_r * csca;
                            f12[j] = f12_r * csca;
                            f22[j] = f11_r * csca;
                            f33[j] = f33_r * csca;
                            f34[j] = 0.0;
                            f44[j] = f33_r * csca;
                        }
                    }
                }
                ScatteringMethod::Spheroid {
                    axis_ratio,
                    size_limit,
                } => {
                    let sph = random_orientation(&SpheroidConfig {
                        radius: r1,
                        wavelength,
                        refractive_index: Complex::new(self.n_blend[ilam], self.k_blend[ilam]),
                        axis_ratio,
                        size_limit,
                        n_angles: nang,
                    })?;
                    let mut ext_sph = sph.c_ext;
                    let scat_sph = sph.c_sca;
                    let is_tmatrix = sph.regime == SpheroidRegime::TMatrix;
                    let qmin = if is_tmatrix {
                        QABS_QEXT_MIN_DHS
                    } else {
                        QABS_QEXT_MIN_MIE
                    };
                    let mut abs_sph = ext_sph - scat_sph;
                    if abs_sph < ext_sph * qmin {
                        abs_sph = ext_sph * qmin;
                        ext_sph = abs_sph + scat_sph;
                        if is_tmatrix {
                            clamped_dhs = true;
                        }
                    }
                    let weight = kps.nr[is];
                    for j in 0..nang {
                        f11[j] += weight * sph.f11[j] * scat_sph;
                        f12[j] += weight * sph.f12[j] * scat_sph;
                        f22[j] += weight * sph.f22[j] * scat_sph;
                        f33[j] += weight * sph.f33[j] * scat_sph;
                        f34[j] += weight * sph.f34[j] * scat_sph;
                        f44[j] += weight * sph.f44[j] * scat_sph;
                    }
                    cext += weight * ext_sph;
                    csca += weight * scat_sph;
                    g_csca += weight * scat_sph * sph.g;
                    cabs += weight * abs_sph;
                    let v_grain = 4.0 * PI * r1.powi(3) / 3.0;
                    mass += weight * self.rho_av * v_grain;
                    vol += weight * v_grain;
                }
            }
        }

        if clamped_dhs
            && !self.config.quiet
            && !kps.weak_abs_warned.swap(true, AtomicOrdering::Relaxed)
        {
            let method_name = match self.config.method {
                ScatteringMethod::Spheroid { .. } => "T-matrix",
                _ => "DHS",
            };
            eprintln!(
                "Warning: absorption below 1e-4 of extinction clamped in {method_name} (use Mie for weakly absorbing compact spheres; further occurrences not reported)"
            );
        }

        Ok(GrainSums {
            f11,
            f12,
            f22,
            f33,
            f34,
            f44,
            csca,
            g_csca,
            cabs,
            cext,
            smat_nbad,
            mass,
            vol,
        })
    }

    /// Opacities and scattering matrix at wavelength `ilam`.
    ///
    /// Grain sizes are evaluated in parallel and their contributions summed in
    /// size order, so the result does not depend on the number of threads. A
    /// single costly wavelength can then use every core.
    fn over_wavelengths(&self, ilam: usize, kps: &KappaState) -> Result<KappaResult, KappaError> {
        let sums = if matches!(self.config.method, ScatteringMethod::Cde) {
            self.sum_over_sizes(ilam, kps, 0..kps.ns)?
        } else {
            let per_size = (0..kps.ns)
                .into_par_iter()
                .map(|is| self.sum_over_sizes(ilam, kps, is..is + 1))
                .collect::<Result<Vec<GrainSums>, KappaError>>()?;
            GrainSums::total(per_size, self.config.n_angles)
        };
        Ok(self.finish_wavelength(sums))
    }

    /// Normalizes the summed grain contributions into opacities and a scattering matrix.
    ///
    /// Converts integrated cross sections to mass opacities
    /// $\kappa = 10^{4} C / M$ ($\mathrm{cm^{2}\thinspace g^{-1}}$), applies
    /// optional forward-peak chopping (`chop_angle`), computes
    /// $g = \langle \cos\theta \rangle$ as the $C_{\mathrm{sca}}$-weighted mean of the
    /// per-grain values (or from the chopped $F_{11}$ when `chop_angle` is set),
    /// and zeroes untrusted MMF scattering matrices unless
    /// `keep_approximate_scattering` is set.
    fn finish_wavelength(&self, sums: GrainSums) -> KappaResult {
        let nang = self.config.n_angles;
        let nangf = nang as f64;
        let GrainSums {
            mut f11,
            mut f12,
            mut f22,
            mut f33,
            mut f34,
            mut f44,
            csca,
            g_csca,
            cabs,
            cext,
            smat_nbad,
            mass,
            vol,
        } = sums;
        let mut k_ext = 1e4 * cext / mass;
        let mut k_sca = 1e4 * csca / mass;
        let k_abs = 1e4 * cabs / mass;
        if csca > 0.0 {
            f11 /= csca;
            f12 /= csca;
            f22 /= csca;
            f33 /= csca;
            f34 /= csca;
            f44 /= csca;
        }

        if let Some(chop_angle) = self.config.chop_angle
            && chop_angle > 0.0
        {
            let ichop = (chop_angle / (180.0 / nangf)) as usize;
            if ichop > 0 && ichop < nang {
                for i in 0..ichop {
                    f11[i] = f11[ichop];
                    f12[i] = f12[ichop];
                    f22[i] = f22[ichop];
                    f33[i] = f33[ichop];
                    f34[i] = f34[ichop];
                    f44[i] = f44[ichop];
                }
            }
            let mut tot = 0.0;
            let mut tot2 = 0.0;
            for j in 0..nang {
                let sin_th = (PI * (j as f64 + 0.5) / nangf).sin();
                tot += f11[j] * sin_th;
                tot2 += sin_th;
            }
            if tot > 0.0 {
                let scale = tot2 / tot;
                f11 *= scale;
                f12 *= scale;
                f22 *= scale;
                f33 *= scale;
                f34 *= scale;
                f44 *= scale;
                k_sca *= tot / tot2;
                k_ext = k_sca + k_abs;
            }
        }

        let chopped = self.config.chop_angle.is_some_and(|angle| angle > 0.0);
        let mut g = if chopped {
            // The chopped phase function no longer matches the per-grain values.
            let mut tot = 0.0;
            let mut g_f11 = 0.0;
            for i in 0..nang {
                let theta = PI * (i as f64 + 0.5) / nangf;
                let sin_th = theta.sin();
                g_f11 += f11[i] * theta.cos() * sin_th;
                tot += f11[i] * sin_th;
            }
            if tot > 0.0 { g_f11 / tot } else { 0.0 }
        } else if csca > 0.0 {
            g_csca / csca
        } else {
            0.0
        };
        let trust = smat_nbad == 0;

        let keep_approx = matches!(
            self.config.method,
            ScatteringMethod::Mmf {
                keep_approximate_scattering: true,
                ..
            }
        );
        if !trust && !keep_approx {
            g = 0.0;
            f11.fill(0.0);
            f12.fill(0.0);
            f22.fill(0.0);
            f33.fill(0.0);
            f34.fill(0.0);
            f44.fill(0.0);
        }

        KappaResult {
            mueller: Mueller {
                f11,
                f12,
                f22,
                f33,
                f34,
                f44,
            },
            mass,
            vol,
            k_ext,
            k_sca,
            k_abs,
            g,
            trust,
        }
    }

    /// Creates `self.config.outdir` if absent and opens a fresh writable file
    /// at `outdir/filename`, removing any pre-existing file at that path.
    fn create_output_file(&self, filename: &str) -> Result<File, KappaError> {
        fs::create_dir_all(&self.config.outdir)?;
        let filepath = self.config.outdir.join(filename);
        if filepath.exists() {
            fs::remove_file(&filepath)?;
        }
        Ok(File::create(filepath)?)
    }

    /// Writes the wavelength grid to `kappa_lam.dat` inside `config.outdir`.
    ///
    /// # Errors
    /// Returns [`KappaError::Io`] if file creation or writing fails.
    pub fn write_wavelength_grid(&self) -> Result<(), KappaError> {
        let file = self.create_output_file("kappa_lam.dat")?;
        let mut writer = BufWriter::new(file);

        writeln!(
            writer,
            "# Wavelength grid written by kappa, can be read back in with --lam-file kappa_lam.dat"
        )?;
        writeln!(writer, "# First line: number of wavelengths")?;
        writeln!(writer, "# Then one lambda per line, in micrometer")?;
        writeln!(writer, "{}", self.wavelengths.len())?;
        for &lam in &self.wavelengths {
            writeln!(writer, "{lam:18.5e}")?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Writes the effective-medium blended refractive index table to `kappa_mix.lnk`.
    ///
    /// # Errors
    /// Returns [`KappaError::Io`] if file creation or writing fails.
    pub fn write_blended_lnk(&self) -> Result<(), KappaError> {
        let file = self.create_output_file("kappa_mix.lnk")?;
        let mut writer = BufWriter::new(file);

        writeln!(writer, "{:5} {:5.2}", self.wavelengths.len(), self.rho_av)?;
        for ilam in 0..self.wavelengths.len() {
            writeln!(
                writer,
                "{:15.5e}{:15.5e}{:15.5e}",
                self.wavelengths[ilam], self.n_blend[ilam], self.k_blend[ilam]
            )?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Writes a grain size distribution table to `kappa_sd.dat`.
    ///
    /// # Errors
    /// Returns [`KappaError::Io`] if file creation or writing fails.
    pub fn write_sizedis_file(&self, r: &RVector, nr: &RVector) -> Result<(), KappaError> {
        let file = self.create_output_file("kappa_sd.dat")?;
        let mut writer = BufWriter::new(file);

        writeln!(
            writer,
            "# Size distribution written by kappa, can be read in with --size-file kappa_sd.dat"
        )?;
        if self.config.split_subgrains.is_some() {
            writeln!(
                writer,
                "# This is only the first subparticle because of --split"
            )?;
        }
        writeln!(writer, "# First line: Number of grain size bins NA")?;
        writeln!(writer, "# Then NA lines with:  agrain[um]  n(a)")?;
        writeln!(writer, "#   n(a) is the number of grains in the bin.")?;
        writeln!(
            writer,
            "#   In a linear grid      (da   =const), this would be n(a) = f(a)*da"
        )?;
        writeln!(
            writer,
            "#   In a logarithmic grid (dloga=const), this would be n(a) = f(a)*a*dloga."
        )?;
        writeln!(
            writer,
            "#   In an arbitrary grid,  just give the number of grains in the bin."
        )?;
        writeln!(
            writer,
            "# No normalization is necessary, it is done automatically."
        )?;
        writeln!(writer, "{}", r.len())?;

        for (&rv, &nrv) in r.iter().zip(nr.iter()) {
            writeln!(writer, "{rv:18.5e} {nrv:18.5e}")?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Writes computed opacities (and optionally the scattering matrix) to `{fname}.{ext}`.
    ///
    /// # Errors
    /// Returns [`KappaError::Io`] if file creation or writing fails.
    pub fn write_opacities(&self, fname: &str, p: &Particle) -> Result<(), KappaError> {
        self.write_opacities_with_bounds(fname, p, self.amin, self.amax, self.na)
    }

    /// Writes computed opacities (and optionally the scattering matrix) to
    /// `{fname}.{ext}` using explicit size-distribution bounds `[amin, amax]`
    /// and bin count `na` (used by both standard single-file and split-grain
    /// output).
    ///
    /// In RADMC-3D mode (`for_radmc = true`), writes `.inp` files with
    /// $Z_{ij}(\theta)$ in $\mathrm{cm^{2}\thinspace g^{-1}\thinspace sr^{-1}}$
    /// interpolated onto $N_{\theta} + 1$ edge angles ($0^{\circ}$ to
    /// $180^{\circ}$) and renormalized to
    /// $2\pi \int_{0}^{\pi} Z_{11}\sin\theta\thinspace\mathrm{d}\theta = \kappa_{\mathrm{sca}}$.
    /// Otherwise writes `.dat` files with dimensionless $F_{ij}(\theta)$ on
    /// $N_{\theta}$ midpoint angles.
    fn write_opacities_with_bounds(
        &self,
        fname: &str,
        p: &Particle,
        amin: f64,
        amax: f64,
        na: usize,
    ) -> Result<(), KappaError> {
        let (ext, ml) = if self.config.for_radmc {
            ("inp", "Z11 Z12 Z22 Z33 Z34 Z44")
        } else {
            ("dat", "F11 F12 F22 F33 F34 F44")
        };
        let file = self.create_output_file(&format!("{fname}.{ext}"))?;
        let mut writer = BufWriter::new(file);

        let cc = "#";
        let ameans = self.config.size_distribution.moments_in_range(amin, amax);
        let nlam = self.wavelengths.len();
        let nang = self.config.n_angles;
        let chop_angle = self.config.chop_angle.unwrap_or(0.0);
        let fmax_header = match self.config.method {
            ScatteringMethod::Dhs { fmax, .. } => fmax,
            _ => 0.0,
        };

        writeln!(
            writer,
            "{cc}============================================================================"
        )?;
        writeln!(
            writer,
            "{} Opacities computed by kappa        <a^n>= {:11.4e} {:11.4e} {:11.4e}",
            cc, ameans[0], ameans[1], ameans[2]
        )?;
        match self.config.method {
            ScatteringMethod::Mmf {
                monomer_radius,
                structure,
                ..
            } => {
                let (val, label) = match structure {
                    AggregateStructure::FractalDimension(df) => (df, "(fractal dimension)"),
                    AggregateStructure::FillingFactor(filling) => (filling, "(filling factor)"),
                };
                writeln!(
                    writer,
                    "{cc} Method:   MMF  a0={monomer_radius:7.3}  Struct={val:7.3}{label}"
                )?;
            }
            ScatteringMethod::Cde => {
                writeln!(writer, "{cc} Method:   CDE")?;
            }
            ScatteringMethod::Mie { .. } => {
                writeln!(writer, "{cc} Method:   Mie  fmax=  0.000")?;
            }
            ScatteringMethod::Dhs { fmax, .. } => {
                writeln!(writer, "{cc} Method:   DHS  fmax={fmax:7.3}")?;
            }
            ScatteringMethod::Spheroid { axis_ratio, .. } => {
                writeln!(writer, "{cc} Method:   SPH  b/a={axis_ratio:8.3}")?;
            }
        }
        writeln!(writer, "{cc} Parameters:")?;
        match &self.config.size_distribution {
            SizeDistribution::Tabulated { source, .. } => {
                let label = source
                    .as_ref()
                    .map_or_else(|| "<tabulated>".to_string(), |s| s.display().to_string());
                writeln!(
                    writer,
                    "{cc}   amin [um]={amin:11.3} amax [um]={amax:11.3}  na  ={na:5}    file={label}"
                )?;
            }
            SizeDistribution::LogNormal { mean, sigma, .. } => {
                writeln!(
                    writer,
                    "{cc}   amin [um]={amin:11.3} amax [um]={amax:11.3}  na  ={na:5}    LogNormal={mean:.4}:{sigma:.4}"
                )?;
            }
            SizeDistribution::Normal { mean, sigma, .. } => {
                writeln!(
                    writer,
                    "{cc}   amin [um]={amin:11.3} amax [um]={amax:11.3}  na  ={na:5}    Normal={mean:.4}:{sigma:.4}"
                )?;
            }
            SizeDistribution::PowerLaw { slope, .. } => {
                writeln!(
                    writer,
                    "{cc}   amin [um]={amin:11.3} amax [um]={amax:11.3}  na  ={na:5}     apow={slope:10.2}"
                )?;
            }
            SizeDistribution::Monodisperse { radius } => {
                writeln!(
                    writer,
                    "{cc}   amin [um]={radius:11.3} amax [um]={radius:11.3}  na  =    1     monodisperse"
                )?;
            }
        }
        writeln!(
            writer,
            "{cc}   lmin [um]={:11.3} lmax [um]={:11.3}  nlam={nlam:5}     nang={nang:6}",
            self.lmin, self.lmax
        )?;
        writeln!(
            writer,
            "{cc}   porosity ={:11.3} p_mantle ={:11.3}  fmax={fmax_header:9.2} chop=  {chop_angle:4.1}",
            self.config.core_porosity, self.config.mantle_porosity
        )?;

        writeln!(writer, "{cc} Composition:")?;
        writeln!(writer, "{cc}  Where   mfrac  rho   Material")?;
        writeln!(
            writer,
            "{cc}  -----   -----  ----  -----------------------------------------------------"
        )?;
        for mat in &self.materials {
            writeln!(
                writer,
                "{cc}  {:?} {:7.3} {:6.2}  {}",
                mat.kind, mat.mass_fraction, mat.density, mat.label
            )?;
        }
        if self.rho_av > 0.0 {
            writeln!(
                writer,
                "{cc}  - - -   - - -  -  -  - - - - - - - - - - - - - - - - - - - - - - - - - - -"
            )?;
            let label = if (self.config.core_porosity + self.config.mantle_porosity) > 0.0 {
                "materials and vacuum"
            } else {
                "materials"
            };
            writeln!(
                writer,
                "{cc}  {:<6} {:7.3} {:6.2}  mixture of {:3} {label}",
                "grain",
                1.0,
                self.rho_av,
                self.materials.len()
            )?;
        }
        writeln!(
            writer,
            "{cc}----------------------------------------------------------------------------"
        )?;
        writeln!(
            writer,
            "{cc}============================================================================"
        )?;

        let is_sparse = !self.config.sparse_ranges.is_empty();
        if self.config.write_scatter {
            if self.config.for_radmc {
                writeln!(
                    writer,
                    "# Output file formatted for RADMC-3D, dustkapscatmat, RADMC normalization"
                )?;
            } else {
                writeln!(
                    writer,
                    "# Standard output file, scattering matrix normalization: <F11>=1/sr"
                )?;
            }
            writeln!(
                writer,
                "#    iformat                                     ! format number"
            )?;
            writeln!(
                writer,
                "#    nlam                                        ! number of wavelengths"
            )?;
            writeln!(
                writer,
                "#    nang                                        ! number of angles 0-180"
            )?;
            writeln!(writer, "#")?;
            if is_sparse {
                writeln!(
                    writer,
                    "#    lam(1) kabs(1) ksca(1) g(1) imat(1)         ! um, 2x cm^2/g, none, flg"
                )?;
            } else {
                writeln!(
                    writer,
                    "#    lam(1)    kabs(1)    ksca(1)    g(1)        ! um, cm^2/g, cm^2/g, none"
                )?;
            }
            writeln!(writer, "#    ...")?;
            writeln!(writer, "#")?;
            writeln!(
                writer,
                "#    {ml}                     ! (ilam=   1,iang=   1)"
            )?;
            writeln!(
                writer,
                "#============================================================================"
            )?;

            let iformat = match (self.config.for_radmc, is_sparse) {
                (true, false) => 1,
                (true, true) => 101,
                (false, false) => 0,
                (false, true) => 100,
            };
            writeln!(writer, "{iformat}")?;
            writeln!(writer, "{nlam}")?;
            writeln!(
                writer,
                "{}",
                if self.config.for_radmc {
                    nang + 1
                } else {
                    nang
                }
            )?;
            writeln!(writer)?;

            for ilam in 0..nlam {
                if is_sparse {
                    let flag = usize::from(self.sparse_indices.contains(&ilam));
                    writeln!(
                        writer,
                        "{:15.6e} {:15.6e} {:15.6e} {:15.6e}{flag:5}",
                        self.wavelengths[ilam], p.k_abs[ilam], p.k_sca[ilam], p.g[ilam]
                    )?;
                } else {
                    writeln!(
                        writer,
                        "{:15.6e} {:15.6e} {:15.6e} {:15.6e}",
                        self.wavelengths[ilam], p.k_abs[ilam], p.k_sca[ilam], p.g[ilam]
                    )?;
                }
            }

            writeln!(writer)?;
            let nangf = nang as f64;
            if self.config.for_radmc {
                for iang in 0..=nang {
                    writeln!(writer, "{:11.5}", (iang as f64) / nangf * 180.0)?;
                }
            } else {
                for iang in 0..nang {
                    writeln!(writer, "{:11.5}", (iang as f64 + 0.5) / nangf * 180.0)?;
                }
            }

            writeln!(writer)?;
            for ilam in 0..nlam {
                if !is_sparse || self.sparse_indices.contains(&ilam) {
                    let m = &p.mueller[ilam];
                    if self.config.for_radmc {
                        let mut z11 = vec![0.0; nang + 1];
                        let mut z12 = vec![0.0; nang + 1];
                        let mut z22 = vec![0.0; nang + 1];
                        let mut z33 = vec![0.0; nang + 1];
                        let mut z34 = vec![0.0; nang + 1];
                        let mut z44 = vec![0.0; nang + 1];
                        for iang in 0..=nang {
                            let i1 = iang.saturating_sub(1);
                            let i2 = iang.min(nang - 1);
                            z11[iang] = f64::midpoint(m.f11[i1], m.f11[i2]);
                            z12[iang] = f64::midpoint(m.f12[i1], m.f12[i2]);
                            z22[iang] = f64::midpoint(m.f22[i1], m.f22[i2]);
                            z33[iang] = f64::midpoint(m.f33[i1], m.f33[i2]);
                            z34[iang] = f64::midpoint(m.f34[i1], m.f34[i2]);
                            z44[iang] = f64::midpoint(m.f44[i1], m.f44[i2]);
                        }
                        let mut tot = 0.0;
                        for iang in 1..=nang {
                            let theta1 = ((iang - 1) as f64) / nangf * PI;
                            let theta2 = (iang as f64) / nangf * PI;
                            let dmu = theta1.cos() - theta2.cos();
                            tot += f64::midpoint(z11[iang - 1], z11[iang]) * dmu;
                        }
                        tot *= 2.0 * PI;
                        let scale = if tot > 0.0 { p.k_sca[ilam] / tot } else { 0.0 };
                        for iang in 0..=nang {
                            writeln!(
                                writer,
                                "{:15.6e} {:15.6e} {:15.6e} {:15.6e} {:15.6e} {:15.6e}",
                                scale * z11[iang],
                                scale * z12[iang],
                                scale * z22[iang],
                                scale * z33[iang],
                                scale * z34[iang],
                                scale * z44[iang],
                            )?;
                        }
                    } else {
                        for i in 0..nang {
                            writeln!(
                                writer,
                                "{:15.6e} {:15.6e} {:15.6e} {:15.6e} {:15.6e} {:15.6e}",
                                m.f11[i], m.f12[i], m.f22[i], m.f33[i], m.f34[i], m.f44[i]
                            )?;
                        }
                    }
                }
            }
        } else {
            let header_line = if self.config.for_radmc {
                "# Output file formatted for RADMC-3D, dustkappa, no scattering matrix"
            } else {
                "# Standard output file, no scattering matrix"
            };
            writeln!(writer, "{header_line}")?;
            writeln!(writer, "#    iformat")?;
            writeln!(writer, "#    nlambda")?;
            writeln!(
                writer,
                "#    lambda[um]  kabs [cm^2/g]  ksca [cm^2/g]    g_asymmetry"
            )?;
            writeln!(
                writer,
                "#============================================================================"
            )?;
            writeln!(writer, "{}", 3)?;
            writeln!(writer, "{nlam}")?;

            for i in 0..nlam {
                writeln!(
                    writer,
                    "{:15.6e} {:15.6e} {:15.6e} {:15.6e}",
                    self.wavelengths[i], p.k_abs[i], p.k_sca[i], p.g[i]
                )?;
            }
        }

        writer.flush()?;
        Ok(())
    }
}

/// Selects an adaptive subset of wavelength indices from a fine grid so that
/// log-linear interpolation of $n$, small-grain absorption
/// $\operatorname{Im}(\alpha)/\lambda$, and small-grain scattering
/// $|\alpha|^{2}$ matches the fine grid within $5\%$, with a maximum step of
/// $0.12$ in $\ln\lambda$.
///
/// If more than $1000$ points are required (for example, due to noisy optical
/// constants), the tolerance is relaxed by factors of $1.5$ until at most
/// $1000$ points are selected.
fn select_auto_wavelengths(
    wavelengths: &RVector,
    n_blend: &RVector,
    k_blend: &RVector,
    quiet: bool,
) -> Vec<usize> {
    const STEP_MAX: f64 = 0.12;
    const N_MAX: usize = 1000;

    let nlam = wavelengths.len();
    let mut x = Vec::with_capacity(nlam);
    let mut y0 = Vec::with_capacity(nlam);
    let mut y1 = Vec::with_capacity(nlam);
    let mut y2 = Vec::with_capacity(nlam);

    for il in 0..nlam {
        let lam = wavelengths[il];
        let m = Complex64::new(n_blend[il], k_blend[il]);
        let m2 = m * m;
        let alpha = (m2 - 1.0) / (m2 + 2.0);
        x.push(lam.ln());
        y0.push(n_blend[il].max(1e-30).ln());
        y1.push((alpha.im.max(1e-30) / lam).ln());
        y2.push(alpha.norm_sqr().max(1e-30).ln());
    }
    let ys = [&y0, &y1, &y2];

    let mut tol = 0.05_f64;
    let mut keep = vec![false; nlam];
    let mut stack = Vec::new();
    loop {
        keep.fill(false);
        keep[0] = true;
        keep[nlam - 1] = true;
        let log_tol = (1.0 + tol).ln();

        // Subdivide each interval once on a worklist instead of rescanning
        // already-converged intervals.
        stack.clear();
        stack.push((0_usize, nlam - 1));
        while let Some((i1, i2)) = stack.pop() {
            if i2 <= i1 + 1 {
                continue;
            }
            let dx = x[i2] - x[i1];
            let mut errmax = 0.0;
            let mut iworst = i1;
            for il in (i1 + 1)..i2 {
                let w = (x[il] - x[i1]) / dx;
                for y in ys {
                    let err = (y[il] - (1.0 - w) * y[i1] - w * y[i2]).abs();
                    if err > errmax {
                        errmax = err;
                        iworst = il;
                    }
                }
            }
            let split = if errmax > log_tol {
                Some(iworst)
            } else if dx > STEP_MAX {
                Some(usize::midpoint(i1, i2))
            } else {
                None
            };
            if let Some(mid) = split {
                keep[mid] = true;
                stack.push((mid, i2));
                stack.push((i1, mid));
            }
        }

        if keep.iter().filter(|&&k| k).count() <= N_MAX {
            break;
        }
        tol *= 1.5;
    }

    if tol > 0.051 && !quiet {
        eprintln!(
            "Warning: automatic wavelength grid tolerance increased to {tol:.2} due to fine structure or noise"
        );
    }

    keep.iter()
        .enumerate()
        .filter_map(|(il, &k)| k.then_some(il))
        .collect()
}

/// Returns `(last_lambda, slope_n, slope_k)` when long-wavelength log-log
/// extrapolation extends more than 10% beyond the data with an extreme
/// power-law slope ($|\mathrm{slope}_n| > 1$, $\mathrm{slope}_k > 1$, or
/// $\mathrm{slope}_k < -5$).
fn extreme_extrapolation_slopes(
    l0: &[f64],
    n0: &[f64],
    k0: &[f64],
    lmax: f64,
) -> Option<(f64, f64, f64)> {
    let n = l0.len();
    if n < 2 {
        return None;
    }
    let last_l = l0[n - 1];
    if lmax <= 1.1 * last_l {
        return None;
    }
    let dlog_l = (last_l / l0[n - 2]).log10();
    let slope_n = (n0[n - 1] / n0[n - 2]).log10() / dlog_l;
    let slope_k = (k0[n - 1] / k0[n - 2]).log10() / dlog_l;
    if slope_n.abs() > 1.0 || slope_k > 1.0 || slope_k < -5.0 {
        Some((last_l, slope_n, slope_k))
    } else {
        None
    }
}

/// Computes the set of wavelength indices to include in sparse scattering
/// matrix output from user-specified wavelength intervals `ranges`
/// ($\mu\mathrm{m}$).
///
/// Ranges narrower than the local grid step are expanded slightly so at least
/// one grid point is matched, and the immediate neighboring indices (`il - 1`,
/// `il + 1`) of every matched wavelength are also included for smooth
/// interpolation.
fn compute_sparse_indices(wavelengths: &RVector, ranges: &[(f64, f64)]) -> HashSet<usize> {
    let mut indices = HashSet::new();
    let nlam = wavelengths.len();
    if ranges.is_empty() || nlam == 0 {
        return indices;
    }

    let mut adjusted: Vec<(f64, f64)> = ranges
        .iter()
        .map(|&(a, b)| if a <= b { (a, b) } else { (b, a) })
        .collect();

    if nlam >= 2 {
        for (lo, hi) in &mut adjusted {
            let mut f = 1.0_f64;
            for il in 0..(nlam - 1) {
                let l0 = wavelengths[il];
                let l1 = wavelengths[il + 1];
                if l0.max(l1) >= *lo && l0.min(l1) <= *hi {
                    f = f.max(l1 / l0).max(l0 / l1);
                }
            }
            if *lo > 0.0 && *hi / *lo < f {
                let pad = f.sqrt() * 1.0001;
                *lo /= pad;
                *hi *= pad;
            }
        }
    }

    for (il, &lam) in wavelengths.iter().enumerate() {
        if adjusted.iter().any(|&(lo, hi)| lam >= lo && lam <= hi) {
            indices.insert(il);
            if il > 0 {
                indices.insert(il - 1);
            }
            if il + 1 < nlam {
                indices.insert(il + 1);
            }
        }
    }
    indices
}

/// Borrowed per-range quadrature grids shared across wavelength evaluations in
/// [`PreparedModel::over_wavelengths`].
#[derive(Debug)]
struct KappaState<'a> {
    /// Number of grain-size bins.
    ns: usize,
    /// Number of DHS cavity-fraction quadrature nodes ($20$ or $1$).
    nf: usize,
    /// Representative cavity-fraction index used when falling back to Mie at
    /// large size parameters.
    ifmn: usize,
    /// Grain radii $a_{i}$ ($\mu\mathrm{m}$).
    r: &'a RVector,
    /// Volume-normalized grain-size weights $w_{i}$.
    nr: &'a RVector,
    /// DHS cavity-fraction Gauss-Legendre nodes $f_{m}$.
    f: &'a RVector,
    /// DHS cavity-fraction Gauss-Legendre weights $W_{m}$.
    wf: &'a RVector,
    /// Forward-hemisphere angle cosines $\cos\theta_{j}$ for DHS.
    mu: &'a RVector,
    /// Tracks whether the DHS weak-absorption floor warning has been printed.
    weak_abs_warned: &'a AtomicBool,
}

/// Contributions of a range of grain sizes at one wavelength, before normalization.
struct GrainSums {
    f11: RVector,
    f12: RVector,
    f22: RVector,
    f33: RVector,
    f34: RVector,
    f44: RVector,
    csca: f64,
    g_csca: f64,
    cabs: f64,
    cext: f64,
    smat_nbad: usize,
    mass: f64,
    vol: f64,
}

impl GrainSums {
    /// Sums the parts in their given order.
    fn total(parts: Vec<GrainSums>, nang: usize) -> GrainSums {
        let mut t = GrainSums {
            f11: RVector::zeros(nang),
            f12: RVector::zeros(nang),
            f22: RVector::zeros(nang),
            f33: RVector::zeros(nang),
            f34: RVector::zeros(nang),
            f44: RVector::zeros(nang),
            csca: 0.0,
            g_csca: 0.0,
            cabs: 0.0,
            cext: 0.0,
            smat_nbad: 0,
            mass: 0.0,
            vol: 0.0,
        };
        for p in parts {
            t.f11 += &p.f11;
            t.f12 += &p.f12;
            t.f22 += &p.f22;
            t.f33 += &p.f33;
            t.f34 += &p.f34;
            t.f44 += &p.f44;
            t.csca += p.csca;
            t.g_csca += p.g_csca;
            t.cabs += p.cabs;
            t.cext += p.cext;
            t.smat_nbad += p.smat_nbad;
            t.mass += p.mass;
            t.vol += p.vol;
        }
        t
    }
}

/// Six independent elements of the normalized Mueller scattering matrix for
/// randomly oriented particles with a plane of symmetry
/// ([Hovenier et al. 2004](https://ui.adsabs.harvard.edu/abs/2004ASSL..318.....H/abstract)).
///
/// Each vector has length `n_angles`, evaluated at uniform angle midpoints
/// $\theta_{j} = (j + 1/2)\thinspace 180^{\circ} / N_{\theta}$ and normalized
/// so that
/// $$\frac{1}{2} \int_{0}^{\pi} F_{11}(\theta) \sin\theta \thinspace \mathrm{d}\theta = 1.$$
pub struct Mueller {
    /// Phase function $F_{11}(\theta)$.
    pub f11: RVector,
    /// Linear-polarization element $F_{12}(\theta)$.
    pub f12: RVector,
    /// Depolarization diagonal element $F_{22}(\theta)$.
    pub f22: RVector,
    /// Diagonal polarization element $F_{33}(\theta)$.
    pub f33: RVector,
    /// Circular-polarization element $F_{34}(\theta)$ (Bohren & Huffman 1983
    /// sign convention).
    pub f34: RVector,
    /// Circular-polarization diagonal element $F_{44}(\theta)$.
    pub f44: RVector,
}

/// Computed mass opacities, scattering asymmetry parameter, and Mueller
/// matrices across all wavelengths for a dust grain population.
#[derive(Default)]
pub struct Particle {
    /// Geometric-mean grain radius $\sqrt{a_{\min} a_{\max}}$ ($\mu\mathrm{m}$).
    pub radius_mean: f64,
    /// Minimum grain radius $a_{\min}$ ($\mu\mathrm{m}$).
    pub radius_min: f64,
    /// Maximum grain radius $a_{\max}$ ($\mu\mathrm{m}$).
    pub radius_max: f64,
    /// Average grain mass density $\rho$ ($\mathrm{g\thinspace cm^{-3}}$).
    pub rho: f64,
    /// Absorption mass opacity $\kappa_{\mathrm{abs}}(\lambda)$
    /// ($\mathrm{cm^{2}\thinspace g^{-1}}$).
    pub k_abs: RVector,
    /// Extinction mass opacity $\kappa_{\mathrm{ext}}(\lambda)$
    /// ($\mathrm{cm^{2}\thinspace g^{-1}}$).
    pub k_ext: RVector,
    /// Scattering mass opacity $\kappa_{\mathrm{sca}}(\lambda)$
    /// ($\mathrm{cm^{2}\thinspace g^{-1}}$).
    pub k_sca: RVector,
    /// Scattering asymmetry parameter $g(\lambda) = \langle \cos\theta \rangle$.
    pub g: RVector,
    /// Per-wavelength normalized [`Mueller`] scattering matrices (same length
    /// as the wavelength grid).
    pub mueller: Vec<Mueller>,
    /// Per-wavelength flag indicating whether the scattering matrix and $g$
    /// satisfy the solver validity criterion (always `true` outside MMF
    /// phase-shift $\Delta\phi > 1$).
    pub trust: BVector,
    /// `true` if every wavelength has `trust[ilam] == true`.
    pub is_ok: bool,
    /// Longest wavelength ($\mu\mathrm{m}$) at which `trust[ilam]` is `false`
    /// ($0$ when `is_ok` is `true`).
    pub untrusted_lmax: f64,
}

/// Per-wavelength intermediate result returned by
/// [`PreparedModel::over_wavelengths`].
struct KappaResult {
    /// Normalized Mueller matrix at this wavelength.
    mueller: Mueller,
    /// Integrated grain mass ($\mathrm{g}\thinspace \mu\mathrm{m}^{3}\thinspace \mathrm{cm}^{-3}$).
    mass: f64,
    /// Integrated grain volume ($\mu\mathrm{m}^{3}$).
    vol: f64,
    /// Extinction mass opacity $\kappa_{\mathrm{ext}}$ ($\mathrm{cm^{2}\thinspace g^{-1}}$).
    k_ext: f64,
    /// Scattering mass opacity $\kappa_{\mathrm{sca}}$ ($\mathrm{cm^{2}\thinspace g^{-1}}$).
    k_sca: f64,
    /// Absorption mass opacity $\kappa_{\mathrm{abs}}$ ($\mathrm{cm^{2}\thinspace g^{-1}}$).
    k_abs: f64,
    /// Asymmetry parameter $g = \langle \cos\theta \rangle$.
    g: f64,
    /// Whether the scattering matrix at this wavelength is trusted.
    trust: bool,
}

/// Runtime-loaded material optical constants from a `.lnk` file or a converted
/// [`StaticComponent`].
#[derive(Debug)]
pub struct Component {
    /// Human-readable material name.
    pub name: String,
    /// Material class (for example, `"Silicate"` or `"Ice"`).
    pub class: String,
    /// Structural state (for example, `"Amorphous"` or `"Crystalline"`).
    pub state: String,
    /// Bulk material mass density $\rho$ in $\mathrm{g\thinspace cm^{-3}}$.
    pub rho: f64,
    /// Number of tabulated wavelength points.
    pub size: usize,
    /// Tabulated wavelengths $\lambda$ in $\mu\mathrm{m}$ (ascending order).
    pub wavelengths: RVector,
    /// Real part of the refractive index $n(\lambda)$.
    pub n: RVector,
    /// Imaginary part of the refractive index $k(\lambda)$.
    pub k: RVector,
}

impl From<StaticComponent> for Component {
    fn from(sc: StaticComponent) -> Self {
        Self::from(&sc)
    }
}

impl From<&StaticComponent> for Component {
    fn from(sc: &StaticComponent) -> Self {
        Component {
            name: sc.name.to_string(),
            class: sc.class.to_string(),
            state: sc.state.to_string(),
            rho: sc.rho,
            size: sc.size,
            wavelengths: RVector::from(sc.wavelengths.to_vec()),
            n: RVector::from(sc.n.to_vec()),
            k: RVector::from(sc.k.to_vec()),
        }
    }
}

/// Computes the effective complex refractive index $m_{\mathrm{eff}}$ of a
/// multi-component mixture (plus optional vacuum porosity
/// $f_{\mathrm{vac}} = 1 - \sum_{j} f_{j}$) via the
/// [Bruggeman (1935)](https://ui.adsabs.harvard.edu/abs/1935AnP...416..636B/abstract)
/// effective medium equation:
/// $$\sum_{j} f_{j} \frac{m_{j}^{2} - m_{\mathrm{eff}}^{2}}{m_{j}^{2} + 2 m_{\mathrm{eff}}^{2}} = 0.$$
///
/// Solved by $100$ fixed-point iterations starting from vacuum ($m = 1 + 0i$).
/// Returns `(m_eff, converged)` where `converged` checks whether the residual
/// satisfies $|\mathrm{tot}| / |m_{\mathrm{eff}}| \le 10^{-6}$.
///
/// # Errors
/// Returns [`KappaError::Numerical`] if the input volume fractions sum to more
/// than $1 + 10^{-5}$.
fn bruggeman_blend(abun: &[f64], e_in: &[Complex64]) -> Result<(Complex64, bool), KappaError> {
    let mut abunvac = 1.0 - abun.iter().sum::<f64>();
    let mvac = Complex::new(1.0, 0.0);
    if abunvac < 0.0 {
        if abunvac.abs() < 1e-5 {
            abunvac = 0.0;
        } else {
            return Err(KappaError::Numerical(
                "unnormalized volume fractions in Bruggeman mixing".into(),
            ));
        }
    }

    let mut eps_in = [Complex64::new(0.0, 0.0); MAX_MATERIALS];
    for (dst, &e_in_j) in eps_in.iter_mut().zip(e_in.iter()) {
        *dst = e_in_j * e_in_j;
    }
    let eps_slice = &eps_in[..e_in.len()];

    let mut mm = mvac;
    let mut tot = Complex::new(0.0, 0.0);
    let mut me = Complex::new(0.0, 0.0);
    for _ in 0..100 {
        let mm2 = mm * mm;
        let two_mm2 = 2.0 * mm2;
        tot = ((1.0 - mm2) / (1.0 + two_mm2)) * abunvac;
        for (&eps_j, &abun_j) in eps_slice.iter().zip(abun.iter()) {
            tot += ((eps_j - mm2) / (eps_j + two_mm2)) * abun_j;
        }

        me = mm * ((2.0 * tot + 1.0) / (1.0 - tot)).sqrt();
        if me == mm {
            break;
        }
        mm = me;
    }
    let converged = tot.abs() / mm.abs() <= 1e-6;
    Ok((me, converged))
}

/// Coats a core of refractive index `m1` with a mantle of refractive index `m2`
/// and mantle volume fraction `vf_m` ($f_{c} = 1 - f_{m}$) using the
/// [Maxwell Garnett (1904)](https://ui.adsabs.harvard.edu/abs/1904RSPTA.203..385G/abstract)
/// effective medium rule:
/// $$m_{\mathrm{eff}}^{2} = m_{2}^{2} \frac{2 m_{2}^{2} + m_{1}^{2} - 2 f_{c} (m_{2}^{2} - m_{1}^{2})}{2 m_{2}^{2} + m_{1}^{2} + f_{c} (m_{2}^{2} - m_{1}^{2})}.$$
///
/// Returns `(m_eff.re, m_eff.im)`.
fn maxwell_garnet_blend(m1: Complex64, m2: Complex64, vf_m: f64) -> (f64, f64) {
    let vf_c = 1.0 - vf_m;
    let me = m2.powi(2)
        * ((2.0 * m2.powi(2) + m1.powi(2) - 2.0 * vf_c * (m2.powi(2) - m1.powi(2)))
            / (2.0 * m2.powi(2) + m1.powi(2) + vf_c * (m2.powi(2) - m1.powi(2))));

    (me.sqrt().re, me.sqrt().im)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::fs;
    use std::path::PathBuf;
    use std::time::SystemTime;
    use std::time::UNIX_EPOCH;

    use approx::assert_relative_eq;
    use planetes_ext::types::RVector;

    use super::{
        AggregateStructure, KappaError, MaterialKind, ScatteringMethod, SizeDistribution,
        WavelengthGrid,
    };
    use super::{KappaConfig, Material};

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
            assert_relative_eq!(pc.mueller[0].f11[i], pc.mueller[0].f11[5], max_relative = 1e-12);
        }
    }

    #[test]
    fn size_distribution_moments_outputs_and_validation() {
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
        let idx = super::compute_sparse_indices(&grid, &[(2.2, 2.2)]);
        assert!(idx.contains(&1) && idx.contains(&2));

        // Exact geometric midpoint between 2.0 and 4.0 must match both endpoints.
        let mid = (2.0_f64 * 4.0).sqrt();
        let idx_mid = super::compute_sparse_indices(&grid, &[(mid, mid)]);
        assert!(idx_mid.contains(&1) && idx_mid.contains(&2));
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
    fn extreme_extrapolation_slopes_detected() {
        let l0 = [1.0, 10.0];
        let n_ok = [1.5, 1.6];
        let k_ok = [1e-2, 1e-3];
        // Mild slopes or small extrapolation beyond data do not trigger.
        assert!(super::extreme_extrapolation_slopes(&l0, &n_ok, &k_ok, 100.0).is_none());
        assert!(super::extreme_extrapolation_slopes(&l0, &[1.0, 20.0], &k_ok, 10.5).is_none());

        // Extreme n slope (> 1), positive k slope (> 1), and steep negative k slope (< -5).
        assert!(super::extreme_extrapolation_slopes(&l0, &[1.0, 20.0], &k_ok, 100.0).is_some());
        assert!(super::extreme_extrapolation_slopes(&l0, &n_ok, &[1e-3, 1e-1], 100.0).is_some());
        assert!(super::extreme_extrapolation_slopes(&l0, &n_ok, &[1e-1, 1e-7], 100.0).is_some());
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
}
