//! Light scattering by randomly oriented spheroids via the T-matrix method.
//!
//! Computes extinction and scattering cross sections ($C_{\mathrm{ext}}$,
//! $C_{\mathrm{sca}}$), the asymmetry parameter $g = \langle \cos\theta \rangle$,
//! and the six independent elements of the Mueller scattering matrix
//! ($F_{11}, F_{12}, F_{22}, F_{33}, F_{34}, F_{44}$) for randomly oriented
//! homogeneous oblate ($b/a > 1$) and prolate ($b/a < 1$) spheroids, where $a$
//! is the semi-axis along the axis of rotational symmetry and $b$ is the
//! perpendicular semi-axis.
//!
//! Depending on the volume-equivalent size parameter
//! $x = 2\pi a_{\mathrm{eq}} / \lambda$, [`random_orientation`] selects one of
//! three regimes:
//!
//! 1. **Dipole limit ($x |m| < 0.01$):** Exact analytical Rayleigh-ellipsoid
//!    cross sections and orientation-averaged Mueller matrix from the
//!    spheroid depolarization factors
//!    ([Bohren & Huffman 1983](https://ui.adsabs.harvard.edu/abs/1983asls.book.....B/abstract),
//!    Ch. 5).
//! 2. **T-matrix regime ($x < x_{\lim}$):** Exact extended boundary condition
//!    (T-matrix) calculation of
//!    [Mishchenko & Travis (1998)](https://ui.adsabs.harvard.edu/abs/1998JQSRT..60..309M/abstract)
//!    and [Mishchenko (2000)](https://ui.adsabs.harvard.edu/abs/2000ApOpt..39.1026M/abstract),
//!    solving $T Q = -\operatorname{Rg} Q$ directly by Gaussian elimination
//!    with partial pivoting and analytically averaging the circular-polarization
//!    amplitude products over Euler angles $\phi_{0}$ and $\gamma_{0}$ with
//!    exact Gauss-Legendre quadrature over $\cos\theta_{0}$.
//! 3. **Equivalent sphere ($x \ge x_{\lim}$, $|b/a - 1| < 10^{-6}$, or
//!    non-convergence):** Lorenz-Mie theory for the volume-equivalent sphere,
//!    with surface-area scaling for $x \ge 1$ (interpolated by optical depth
//!    for absorption) or polarizability-matched refractive index for $x < 1$.
//!
//! # Provenance
//!
//! The T-matrix kernel follows the spheroid equations and convergence
//! procedure of M. I. Mishchenko
//! ([Mishchenko & Travis 1998](https://ui.adsabs.harvard.edu/abs/1998JQSRT..60..309M/abstract);
//! [Mishchenko 2000](https://ui.adsabs.harvard.edu/abs/2000ApOpt..39.1026M/abstract);
//! [Mishchenko, Travis & Lacis 2002](https://ui.adsabs.harvard.edu/abs/2002sael.book.....M/abstract),
//! Ch. 5), derived from the MIT-licensed open-source release (J. Leinonen,
//! with M. I. Mishchenko's permission). Publications using this method should
//! cite Mishchenko & Travis (1998).
//!
//! # Conventions
//!
//! - Callers supply the refractive index as $m = n + i k$ with $k \ge 0$.
//! - Mueller matrix elements are evaluated at uniform angle midpoints
//!   $\theta_{j} = (j + 1/2)\thinspace 180^{\circ} / N_{\theta}$ and normalized
//!   as in [Hovenier et al. (2004)](https://ui.adsabs.harvard.edu/abs/2004ASSL..318.....H/abstract):
//!   $$\frac{1}{2} \int_{0}^{\pi} F_{11}(\theta) \sin\theta \thinspace \mathrm{d}\theta = 1.$$
//! - The sign of $F_{34}$ follows
//!   [Bohren & Huffman (1983)](https://ui.adsabs.harvard.edu/abs/1983asls.book.....B/abstract).

use std::f64::consts::PI;

use anyhow::Result;
use anyhow::anyhow;
use num_complex::Complex64;
use num_complex::ComplexFloat;
use planetes_ext::quadrature::gauss_legendre;
use planetes_ext::types::RVector;
use statrs::function::gamma::ln_gamma;

use crate::mie::MieConfig;
use crate::mie::de_rooij_1984;

/// Maximum vector spherical harmonic order $n_{\max}$ attempted in T-matrix convergence.
const NMAX_LIMIT: usize = 100;

/// Maximum Gauss-Legendre quadrature points per hemisphere on the spheroid surface.
const NGAUSS_LIMIT: usize = 500;

/// Initial surface quadrature points per expansion order $n_{\max}$.
const NDGS: usize = 2;

/// Maximum relative change in the $m = 0$ T-matrix block when adding one
/// quadrature point; larger values indicate cancellation noise.
const NOISE_LIMIT: f64 = 1e-3;

/// Target relative accuracy of cross sections in the T-matrix convergence search.
const TMATRIX_DELTA: f64 = 1e-3;

/// Input parameters for light scattering by a randomly oriented spheroid.
#[derive(Clone, Copy, Debug)]
pub struct SpheroidConfig {
    /// Radius $a_{\mathrm{eq}} > 0$ of the volume-equivalent sphere (same
    /// length unit as `wavelength`, typically $\mu\mathrm{m}$).
    pub radius: f64,
    /// Incident wavelength $\lambda > 0$ (same length unit as `radius`).
    pub wavelength: f64,
    /// Complex refractive index $m = n + i k$ with $n > 0$ and $k \ge 0$.
    pub refractive_index: Complex64,
    /// Spheroid axis ratio $b / a > 0$, where $a$ is the symmetry axis
    /// ($b / a > 1$ oblate, $b / a < 1$ prolate, $b / a = 1$ sphere).
    pub axis_ratio: f64,
    /// Maximum size parameter $x = 2\pi a_{\mathrm{eq}} / \lambda$ for which
    /// the T-matrix solver is attempted (default $10$).
    pub size_limit: f64,
    /// Number of uniform midpoint scattering angles $N_{\theta} \ge 2$.
    pub n_angles: usize,
}

/// Physical regime used to evaluate a spheroid in [`random_orientation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpheroidRegime {
    /// Small-particle dipole limit ($x |m| < 0.01$).
    Dipole,
    /// Exact T-matrix solution with analytical orientation averaging.
    TMatrix,
    /// Volume-equivalent Lorenz-Mie sphere approximation.
    EquivalentSphere,
}

/// Cross sections, asymmetry parameter, and normalized Mueller scattering
/// matrix of a randomly oriented spheroid.
#[derive(Debug)]
pub struct SpheroidResult {
    /// Orientation-averaged extinction cross section $C_{\mathrm{ext}}$ (in
    /// squared units of `radius`).
    pub c_ext: f64,
    /// Orientation-averaged scattering cross section $C_{\mathrm{sca}}$ (in
    /// squared units of `radius`).
    pub c_sca: f64,
    /// Scattering asymmetry parameter $g = \langle \cos\theta \rangle$.
    pub g: f64,
    /// Normalized phase function $F_{11}(\theta)$.
    pub f11: RVector,
    /// Normalized linear-polarization element $F_{12}(\theta)$.
    pub f12: RVector,
    /// Normalized depolarization diagonal element $F_{22}(\theta)$.
    pub f22: RVector,
    /// Normalized diagonal polarization element $F_{33}(\theta)$.
    pub f33: RVector,
    /// Normalized circular-polarization element $F_{34}(\theta)$ (Bohren &
    /// Huffman 1983 sign convention).
    pub f34: RVector,
    /// Normalized circular-polarization diagonal element $F_{44}(\theta)$.
    pub f44: RVector,
    /// Regime that produced this result.
    pub regime: SpheroidRegime,
}

/// Computes cross sections, asymmetry parameter, and normalized Mueller
/// scattering matrix elements for a randomly oriented homogeneous spheroid.
///
/// # Errors
/// Returns an error if `radius`, `wavelength`, `axis_ratio`, or `size_limit`
/// is non-positive, if `n_angles < 2`, or if the Lorenz-Mie fallback fails.
pub fn random_orientation(cfg: &SpheroidConfig) -> Result<SpheroidResult> {
    if cfg.radius <= 0.0
        || cfg.wavelength <= 0.0
        || cfg.axis_ratio <= 0.0
        || cfg.size_limit <= 0.0
        || cfg.n_angles < 2
    {
        return Err(anyhow!("invalid spheroid configuration"));
    }

    let x = 2.0 * PI * cfg.radius / cfg.wavelength;
    let mut result = if (cfg.axis_ratio - 1.0).abs() < 1e-6 {
        spheroid_large(
            cfg.radius,
            cfg.wavelength,
            cfg.refractive_index,
            1.0,
            cfg.n_angles,
        )?
    } else if x * cfg.refractive_index.abs() < 1e-2 {
        spheroid_small(
            cfg.radius,
            cfg.wavelength,
            cfg.refractive_index,
            cfg.axis_ratio,
            cfg.n_angles,
        )
    } else if x < cfg.size_limit
        && let Some(tm_res) = spheroid_tmatrix(
            cfg.radius,
            cfg.wavelength,
            cfg.refractive_index,
            cfg.axis_ratio,
            cfg.n_angles,
        )
    {
        tm_res
    } else {
        spheroid_large(
            cfg.radius,
            cfg.wavelength,
            cfg.refractive_index,
            cfg.axis_ratio,
            cfg.n_angles,
        )?
    };

    normalize_forward_peak(
        &mut result.f11,
        &mut result.f22,
        &mut result.f33,
        &mut result.f44,
    );
    if result.regime == SpheroidRegime::TMatrix {
        result.g = phase_asymmetry(&result.f11);
    }

    Ok(result)
}

/// Exact dipole-limit cross sections and Mueller matrix for a small spheroid
/// ($x |m| < 0.01$).
fn spheroid_small(
    radius: f64,
    wavelength: f64,
    m: Complex64,
    ba: f64,
    n_angles: usize,
) -> SpheroidResult {
    let (la, lb) = spheroid_depolarization(ba);
    let eps = m * m;
    let alpha_a = (eps - 1.0) / (1.0 + la * (eps - 1.0));
    let alpha_b = (eps - 1.0) / (1.0 + lb * (eps - 1.0));

    let vol = 4.0 * PI * radius.powi(3) / 3.0;
    let wvno = 2.0 * PI / wavelength;
    let c_abs = wvno * vol * (alpha_a + 2.0 * alpha_b).im / 3.0;
    let c_sca = wvno.powi(4) * vol.powi(2) / (6.0 * PI)
        * (alpha_a.norm_sqr() + 2.0 * alpha_b.norm_sqr())
        / 3.0;
    let c_ext = c_abs + c_sca;

    // Orientation average <alpha_ij alpha_kl*> = A1 d_ij d_kl + A2 (d_ik d_jl + d_il d_jk).
    let a2 = (alpha_a - alpha_b).norm_sqr() / 15.0;
    let a1 = ((alpha_a + 2.0 * alpha_b) / 3.0).norm_sqr() - 2.0 * a2 / 3.0;
    let denom = a1 + 4.0 * a2;
    let s_plus = a1 + a2;
    let s_minus = a1 - a2;

    let mut f11 = RVector::zeros(n_angles);
    let mut f12 = RVector::zeros(n_angles);
    let mut f22 = RVector::zeros(n_angles);
    let mut f33 = RVector::zeros(n_angles);
    let f34 = RVector::zeros(n_angles);
    let mut f44 = RVector::zeros(n_angles);
    let nf = n_angles as f64;

    for j in 0..n_angles {
        let mu = ((j as f64 + 0.5) / nf * PI).cos();
        let mu2 = mu * mu;
        f11[j] = 0.75 * (s_plus * (1.0 + mu2) + 4.0 * a2) / denom;
        f12[j] = -0.75 * s_plus * (1.0 - mu2) / denom;
        f22[j] = 0.75 * s_plus * (1.0 + mu2) / denom;
        f33[j] = 1.5 * s_plus * mu / denom;
        f44[j] = 1.5 * s_minus * mu / denom;
    }

    SpheroidResult {
        c_ext,
        c_sca,
        g: 0.0,
        f11,
        f12,
        f22,
        f33,
        f34,
        f44,
        regime: SpheroidRegime::Dipole,
    }
}

/// Evaluates a spheroid via the T-matrix solver and analytical orientation
/// averaging; returns `None` when convergence fails or cross sections are
/// unphysical.
fn spheroid_tmatrix(
    radius: f64,
    wavelength: f64,
    m: Complex64,
    ba: f64,
    n_angles: usize,
) -> Option<SpheroidResult> {
    let sol = tmatrix_spheroid(radius, wavelength, m, ba, TMATRIX_DELTA)?;
    if !(sol.c_sca > 0.0 && sol.c_ext > 0.0 && sol.c_sca <= 1.02 * sol.c_ext) {
        return None;
    }

    let wvno = 2.0 * PI / wavelength;
    let (mut f11, mut f12, mut f22, mut f33, mut f34, mut f44) =
        tmatrix_scattering_matrix(&sol.t, wvno, n_angles);
    let scale = 4.0 * PI / sol.c_sca;
    f11 *= scale;
    f12 *= scale;
    f22 *= scale;
    f33 *= scale;
    f34 *= scale;
    f44 *= scale;

    Some(SpheroidResult {
        c_ext: sol.c_ext,
        c_sca: sol.c_sca,
        g: 0.0,
        f11,
        f12,
        f22,
        f33,
        f34,
        f44,
        regime: SpheroidRegime::TMatrix,
    })
}

/// Volume-equivalent Lorenz-Mie sphere approximation for large spheroids or
/// T-matrix fallback.
fn spheroid_large(
    radius: f64,
    wavelength: f64,
    m: Complex64,
    ba: f64,
    n_angles: usize,
) -> Result<SpheroidResult> {
    let x = 2.0 * PI * radius / wavelength;
    let (m_sphere, area) = if x < 1.0 {
        (spheroid_equivalent_sphere(ba, m), 1.0)
    } else {
        (m, spheroid_surface_area(ba))
    };

    let lmie = wavelength.max(radius / 5000.0);
    let nf = n_angles as f64;
    let theta_min = 180.0 * 0.5 / nf;
    let theta_max = 180.0 * (nf - 0.5) / nf;
    let step = (theta_max - theta_min) / (nf - 1.0);

    let mie = de_rooij_1984(&MieConfig {
        n_angles,
        delta: 1e-12,
        theta_min,
        theta_max,
        step,
        wavelength: lmie,
        refractive_index: m_sphere,
        radius,
    })?;

    // Opaque grains absorb in proportion to projected surface area; transparent
    // grains absorb in proportion to volume.
    let opaque = 1.0 - (-4.0 * x * m.im).exp();
    let c_abs = (mie.c_ext - mie.c_sca) * (1.0 + (area - 1.0) * opaque);
    let c_sca = mie.c_sca * area;
    let c_ext = c_abs + c_sca;
    let g = if mie.q_sca > 0.0 {
        mie.g_q_sca / mie.q_sca
    } else {
        0.0
    };

    let f22 = mie.f11.clone();
    let f44 = mie.f33.clone();

    Ok(SpheroidResult {
        c_ext,
        c_sca,
        g,
        f11: mie.f11,
        f12: mie.f12,
        f22,
        f33: mie.f33,
        f34: mie.f34,
        f44,
        regime: SpheroidRegime::EquivalentSphere,
    })
}

/// Complex refractive index of a sphere matching the orientation-averaged
/// dipole polarizability of a spheroid with axis ratio `ba` and index `m`.
fn spheroid_equivalent_sphere(ba: f64, m: Complex64) -> Complex64 {
    let (la, lb) = spheroid_depolarization(ba);
    let eps = m * m;
    let pol = ((eps - 1.0) / (1.0 + la * (eps - 1.0))
        + 2.0 * (eps - 1.0) / (1.0 + lb * (eps - 1.0)))
        / 3.0;
    let mut m_sphere = ((3.0 + 2.0 * pol) / (3.0 - pol)).sqrt();
    if m_sphere.im < 0.0 {
        m_sphere = -m_sphere;
    }
    m_sphere
}

/// Ratio of spheroid surface area to the surface area of the volume-equivalent
/// sphere.
fn spheroid_surface_area(ba: f64) -> f64 {
    let b = ba.powf(1.0 / 3.0);
    if ba > 1.0 {
        let e2 = 1.0 - 1.0 / (ba * ba);
        if e2 > 1e-5 {
            let e = e2.sqrt();
            0.5 * b * b * (1.0 + (1.0 - e2) / e * e.atanh())
        } else {
            1.0
        }
    } else {
        let e2 = 1.0 - ba * ba;
        if e2 > 1e-5 {
            let e = e2.sqrt();
            0.5 * b * b * (1.0 + e.asin() / (ba * e))
        } else {
            1.0
        }
    }
}

/// Depolarization factors $(L_{a}, L_{b})$ along and perpendicular to the
/// spheroid symmetry axis ($L_{a} + 2 L_{b} = 1$; Bohren & Huffman 1983,
/// Section 5.3).
fn spheroid_depolarization(ba: f64) -> (f64, f64) {
    let la = if ba > 1.0 {
        let e2 = 1.0 - 1.0 / (ba * ba);
        if e2 > 1e-5 {
            let e = e2.sqrt();
            (1.0 - (1.0 - e2).sqrt() / e * e.asin()) / e2
        } else {
            1.0 / 3.0 + 2.0 * e2 / 15.0
        }
    } else {
        let e2 = 1.0 - ba * ba;
        if e2 > 1e-5 {
            let e = e2.sqrt();
            (1.0 - e2) / e2 * (((1.0 + e) / (1.0 - e)).ln() / (2.0 * e) - 1.0)
        } else {
            1.0 / 3.0 - 2.0 * e2 / 15.0
        }
    };
    (la, 0.5 * (1.0 - la))
}

/// Adjusts the first angle bin so that $F_{11}$ integrates to $1$, applying
/// the same forward-peak correction to $F_{22}$, $F_{33}$, and $F_{44}$.
fn normalize_forward_peak(
    f11: &mut RVector,
    f22: &mut RVector,
    f33: &mut RVector,
    f44: &mut RVector,
) {
    let nang = f11.len();
    let nangf = nang as f64;
    let sin_th0 = (PI * 0.5 / nangf).sin();
    let mut tot = 0.0;
    let mut tot2 = 0.0;
    for j in 0..nang {
        let sin_th = (PI * (j as f64 + 0.5) / nangf).sin();
        tot += f11[j] * sin_th;
        tot2 += sin_th;
    }
    let correction = (tot2 - tot) / sin_th0;
    if f11[0] + correction > 0.0 {
        f11[0] += correction;
        f22[0] += correction;
        f33[0] += correction;
        f44[0] += correction;
    } else {
        f11[0] = 0.0;
        f22[0] = 0.0;
        f33[0] = 0.0;
        f44[0] = 0.0;
    }
}

/// Computes $g = \langle \cos\theta \rangle$ by midpoint integration of $F_{11}$.
fn phase_asymmetry(f11: &RVector) -> f64 {
    let nang = f11.len();
    let nangf = nang as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for j in 0..nang {
        let theta = PI * (j as f64 + 0.5) / nangf;
        let w = f11[j] * theta.sin();
        num += w * theta.cos();
        den += w;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

/// Compact storage for the particle-frame T-matrix $T^{(k)}_{m, n, n'}$ for
/// $k \in \{0, 1, 2, 3\}$ ($T^{11}, T^{12}, T^{21}, T^{22}$), $m \in [0, n_{\max}]$,
/// and $n, n' \in [1, n_{\max}]$.
struct TMatrixTable {
    nmax: usize,
    data: Vec<Complex64>,
}

impl TMatrixTable {
    fn new(nmax: usize) -> Self {
        Self {
            nmax,
            data: vec![Complex64::new(0.0, 0.0); 4 * (nmax + 1) * nmax * nmax],
        }
    }

    #[inline]
    fn idx(&self, block: usize, m: usize, n1: usize, n2: usize) -> usize {
        (((m * self.nmax + (n1 - 1)) * self.nmax + (n2 - 1)) * 4) + block
    }

    #[inline]
    fn get(&self, block: usize, m: usize, n1: usize, n2: usize) -> Complex64 {
        self.data[self.idx(block, m, n1, n2)]
    }

    #[inline]
    fn set(&mut self, block: usize, m: usize, n1: usize, n2: usize, val: Complex64) {
        let idx = self.idx(block, m, n1, n2);
        self.data[idx] = val;
    }
}

/// Converged T-matrix and orientation-averaged cross sections.
struct TMatrixSolution {
    t: TMatrixTable,
    c_ext: f64,
    c_sca: f64,
}

/// Precomputed spheroid surface quadrature nodes and radial Bessel functions
/// on the lower hemisphere ($\cos\theta < 0$).
struct Surface {
    nmax: usize,
    ngauss: usize,
    wvno: f64,
    mref: Complex64,
    x: Vec<f64>,
    w: Vec<f64>,
    r2: Vec<f64>,
    dr: Vec<f64>,
    /// Radial functions stored as `[(n - 1) * ngauss + i]` for contiguous
    /// quadrature loops over `i in 0..ngauss`.
    j: Vec<f64>,
    y: Vec<f64>,
    dj: Vec<f64>,
    dy: Vec<f64>,
    jm: Vec<Complex64>,
    djm: Vec<Complex64>,
}

impl Surface {
    #[allow(clippy::similar_names)]
    fn new(
        nmax: usize,
        ngauss: usize,
        radius: f64,
        wavelength: f64,
        mref: Complex64,
        ba: f64,
    ) -> Self {
        let wvno = 2.0 * PI / wavelength;
        let (xg, wg) = gauss_legendre(-1.0, 1.0, 2 * ngauss);
        let x: Vec<f64> = xg.iter().take(ngauss).copied().collect();
        let w: Vec<f64> = wg.iter().take(ngauss).copied().collect();

        let b = radius * ba.powf(1.0 / 3.0);
        let mut r2 = vec![0.0; ngauss];
        let mut dr = vec![0.0; ngauss];
        let mut r2_max = 0.0_f64;
        for i in 0..ngauss {
            let c = x[i];
            let rr = 1.0 / ((1.0 - c * c) + (ba * c).powi(2));
            r2[i] = b * b * rr;
            dr[i] = rr * c * (1.0 - c * c).sqrt() * (ba * ba - 1.0);
            r2_max = r2_max.max(r2[i]);
        }

        let nmaxf = nmax as f64;
        let krmax = wvno * r2_max.sqrt();
        let mkrmax = (krmax * mref.abs()).max(nmaxf);
        let nextra = (1.2 * krmax.max(nmaxf).sqrt() + 3.0) as usize;
        let nextram_raw = (mkrmax + 4.0 * mkrmax.powf(1.0 / 3.0) + 1.2 * mkrmax.sqrt()) as isize
            - nmax as isize
            + 5;
        let nextram = nextram_raw.max(1) as usize;

        let mut j = vec![0.0; nmax * ngauss];
        let mut y = vec![0.0; nmax * ngauss];
        let mut dj = vec![0.0; nmax * ngauss];
        let mut dy = vec![0.0; nmax * ngauss];
        let mut jm = vec![Complex64::new(0.0, 0.0); nmax * ngauss];
        let mut djm = vec![Complex64::new(0.0, 0.0); nmax * ngauss];

        let mut cj = vec![Complex64::new(0.0, 0.0); nmax];
        let mut cdj = vec![Complex64::new(0.0, 0.0); nmax];
        let mut ry = vec![0.0; nmax];
        let mut rdy = vec![0.0; nmax];
        let mut cjm = vec![Complex64::new(0.0, 0.0); nmax];
        let mut cdjm = vec![Complex64::new(0.0, 0.0); nmax];
        let mut z_buf = vec![Complex64::new(0.0, 0.0); nmax + nextra.max(nextram)];

        for (i, &r2_i) in r2.iter().enumerate() {
            let kr = wvno * r2_i.sqrt();
            bessel_j(
                Complex64::new(kr, 0.0),
                nmax,
                nextra,
                &mut z_buf,
                &mut cj,
                &mut cdj,
            );
            bessel_y(kr, nmax, &mut ry, &mut rdy);
            bessel_j(mref * kr, nmax, nextram, &mut z_buf, &mut cjm, &mut cdjm);
            for n in 0..nmax {
                let idx = n * ngauss + i;
                j[idx] = cj[n].re;
                dj[idx] = cdj[n].re;
                y[idx] = ry[n];
                dy[idx] = rdy[n];
                jm[idx] = cjm[n];
                djm[idx] = cdjm[n];
            }
        }

        Self {
            nmax,
            ngauss,
            wvno,
            mref,
            x,
            w,
            r2,
            dr,
            j,
            y,
            dj,
            dy,
            jm,
            djm,
        }
    }
}

/// Computes the converged T-matrix and orientation-averaged cross sections of
/// a spheroid, returning `None` if convergence or cancellation checks fail.
fn tmatrix_spheroid(
    radius: f64,
    wavelength: f64,
    mref: Complex64,
    ba: f64,
    delta: f64,
) -> Option<TMatrixSolution> {
    let x = 2.0 * PI * radius / wavelength;
    let nstart = ((x + 4.05 * x.powf(1.0 / 3.0)) as usize).max(4);
    if nstart >= NMAX_LIMIT {
        return None;
    }
    let nlast = NMAX_LIMIT.min(2 * nstart + 10);

    let mut qext1 = 0.0;
    let mut qsca1 = 0.0;
    let mut converged = false;
    let mut nmax = nstart;
    let mut ngauss = NDGS * nstart;
    let mut surface = Surface::new(nmax, ngauss, radius, wavelength, mref, ba);
    let mut tm = Vec::new();

    for n in nstart..=nlast {
        nmax = n;
        ngauss = NDGS * nmax;
        if n > nstart {
            surface = Surface::new(nmax, ngauss, radius, wavelength, mref, ba);
        }
        tm = tmatrix_one_m(&surface, 0)?;
        let (qext, qsca) = cross_sections_m0(&tm, nmax);
        if !(qext.is_finite() && qsca.is_finite() && qext != 0.0 && qsca != 0.0) {
            return None;
        }
        converged =
            ((qsca1 - qsca) / qsca).abs() <= delta && ((qext1 - qext) / qext).abs() <= delta;
        qext1 = qext;
        qsca1 = qsca;
        if converged {
            break;
        }
    }
    if !converged {
        return None;
    }

    let mut noise = f64::INFINITY;
    for ng in (ngauss + 1)..=NGAUSS_LIMIT {
        ngauss = ng;
        let tprev = tm;
        surface = Surface::new(nmax, ngauss, radius, wavelength, mref, ba);
        tm = tmatrix_one_m(&surface, 0)?;
        let (qext, qsca) = cross_sections_m0(&tm, nmax);
        if !(qext.is_finite() && qsca.is_finite() && qext != 0.0 && qsca != 0.0) {
            return None;
        }
        converged =
            ((qsca1 - qsca) / qsca).abs() <= delta && ((qext1 - qext) / qext).abs() <= delta;
        qext1 = qext;
        qsca1 = qsca;

        let max_diff = tm
            .iter()
            .zip(&tprev)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0_f64, f64::max);
        let max_val = tm.iter().map(|a| a.abs()).fold(0.0_f64, f64::max);
        noise = if max_val > 0.0 {
            max_diff / max_val
        } else {
            f64::INFINITY
        };
        if converged {
            break;
        }
    }

    if !noise.is_finite() || noise > NOISE_LIMIT {
        return None;
    }

    let mut t_table = TMatrixTable::new(nmax);
    let mut qext = 0.0;
    let mut qsca = 0.0;

    for m in 0..=nmax {
        if m > 0 {
            tm = tmatrix_one_m(&surface, m)?;
        }
        let n0 = m.max(1);
        let nm = nmax - n0 + 1;
        let size = 2 * nm;
        let fac = if m == 0 { 1.0 } else { 2.0 };

        for r in 0..nm {
            let n1 = r + n0;
            for c in 0..nm {
                let n2 = c + n0;
                t_table.set(0, m, n1, n2, tm[r * size + c]);
                t_table.set(1, m, n1, n2, tm[r * size + c + nm]);
                t_table.set(2, m, n1, n2, tm[(r + nm) * size + c]);
                t_table.set(3, m, n1, n2, tm[(r + nm) * size + c + nm]);
            }
        }

        for n in 0..size {
            qext += fac * tm[n * size + n].re;
        }
        let sum_sq: f64 = tm.iter().map(Complex64::norm_sqr).sum();
        qsca += fac * sum_sq;
    }

    let scale = wavelength * wavelength / (2.0 * PI);
    let c_ext = -scale * qext;
    let c_sca = scale * qsca;
    if !(c_ext.is_finite() && c_sca.is_finite()) {
        return None;
    }

    Some(TMatrixSolution {
        t: t_table,
        c_ext,
        c_sca,
    })
}

/// Estimates $m = 0$ diagonal cross sections used solely to monitor convergence.
fn cross_sections_m0(tm: &[Complex64], nmax: usize) -> (f64, f64) {
    let size = 2 * nmax;
    let mut qext = 0.0;
    let mut qsca = 0.0;
    for n in 0..nmax {
        let w = (2 * (n + 1) + 1) as f64;
        let t11 = tm[n * size + n];
        let t22 = tm[(n + nmax) * size + (n + nmax)];
        qsca += w * (t11.norm_sqr() + t22.norm_sqr());
        qext += w * (t11 + t22).re;
    }
    (qext, qsca)
}

/// Computes the $2 n_{m} \times 2 n_{m}$ T-matrix block for azimuthal order `m`
/// (stored row-major) by solving $T Q = -\operatorname{Rg} Q$.
#[allow(clippy::similar_names)]
fn tmatrix_one_m(s: &Surface, m: usize) -> Option<Vec<Complex64>> {
    let ci = Complex64::new(0.0, 1.0);
    let nmax = s.nmax;
    let ngauss = s.ngauss;
    let n0 = m.max(1);
    let nm = nmax - n0 + 1;
    let size = 2 * nm;

    let mut an = vec![0.0; nmax];
    let mut norm = vec![0.0; nmax];
    for n in 1..=nmax {
        let nf = n as f64;
        an[n - 1] = nf * (nf + 1.0);
        norm[n - 1] = ((2.0 * nf + 1.0) / (nf * (nf + 1.0))).sqrt();
    }

    // Store d1, d2 as [(n - 1) * ngauss + i] for contiguous inner loops.
    let mut d1 = vec![0.0; nmax * ngauss];
    let mut d2 = vec![0.0; nmax * ngauss];
    let mut dv1 = vec![0.0; nmax];
    let mut dv2 = vec![0.0; nmax];
    for i in 0..ngauss {
        wigner_d0m(-s.x[i], nmax, m, &mut dv1, &mut dv2);
        let mut sgn = 1.0;
        for n in 0..nmax {
            sgn = -sgn;
            d1[n * ngauss + i] = sgn * dv1[n];
            d2[n * ngauss + i] = -sgn * dv2[n];
        }
    }

    let mf = m as f64;
    let mut wr2 = vec![0.0; ngauss];
    let mut ds = vec![0.0; ngauss];
    let mut dss = vec![0.0; ngauss];
    let mut wr2_dr_kr1 = vec![0.0; ngauss];
    let mut wr2_dr_mkr1 = vec![Complex64::new(0.0, 0.0); ngauss];
    let mut ds_dr_kr1 = vec![0.0; ngauss];
    let mut ds_dr_mkr1 = vec![Complex64::new(0.0, 0.0); ngauss];
    for i in 0..ngauss {
        let sin2 = 1.0 - s.x[i] * s.x[i];
        let w2 = s.w[i] * s.r2[i];
        let dsi = w2 * mf / sin2.sqrt();
        let kr1 = 1.0 / (s.wvno * s.r2[i].sqrt());
        let mkr1 = kr1 / s.mref;
        wr2[i] = w2;
        ds[i] = dsi;
        dss[i] = mf * mf / sin2;
        wr2_dr_kr1[i] = w2 * s.dr[i] * kr1;
        wr2_dr_mkr1[i] = mkr1 * (w2 * s.dr[i]);
        ds_dr_kr1[i] = dsi * s.dr[i] * kr1;
        ds_dr_mkr1[i] = mkr1 * (dsi * s.dr[i]);
    }

    // Build Q^T and (-RgQ)^T directly so solve_transposed_system solves
    // Q^T T^T = (-RgQ)^T with contiguous row operations.
    let mut q_t = vec![Complex64::new(0.0, 0.0); size * size];
    let mut neg_rgq_t = vec![Complex64::new(0.0, 0.0); size * size];

    let kk = Complex64::new(s.wvno * s.wvno, 0.0);
    let kkm = s.mref * (s.wvno * s.wvno);

    for n2 in n0..=nmax {
        let k2 = n2 - n0;
        let an2 = an[n2 - 1];
        let d1_n2 = &d1[(n2 - 1) * ngauss..n2 * ngauss];
        let d2_n2 = &d2[(n2 - 1) * ngauss..n2 * ngauss];
        let jm_n2 = &s.jm[(n2 - 1) * ngauss..n2 * ngauss];
        let djm_n2 = &s.djm[(n2 - 1) * ngauss..n2 * ngauss];

        for n1 in n0..=nmax {
            let k1 = n1 - n0;
            let an1 = an[n1 - 1];
            let d1_n1 = &d1[(n1 - 1) * ngauss..n1 * ngauss];
            let d2_n1 = &d2[(n1 - 1) * ngauss..n1 * ngauss];
            let j_n1 = &s.j[(n1 - 1) * ngauss..n1 * ngauss];
            let y_n1 = &s.y[(n1 - 1) * ngauss..n1 * ngauss];
            let dj_n1 = &s.dj[(n1 - 1) * ngauss..n1 * ngauss];
            let dy_n1 = &s.dy[(n1 - 1) * ngauss..n1 * ngauss];

            let mut a11_r = Complex64::new(0.0, 0.0);
            let mut a12_r = Complex64::new(0.0, 0.0);
            let mut a21_r = Complex64::new(0.0, 0.0);
            let mut a22_r = Complex64::new(0.0, 0.0);
            let mut a11_y = Complex64::new(0.0, 0.0);
            let mut a12_y = Complex64::new(0.0, 0.0);
            let mut a21_y = Complex64::new(0.0, 0.0);
            let mut a22_y = Complex64::new(0.0, 0.0);

            // Since h_n = j_n + i y_n, the Q and RgQ integrals share the real j_n
            // contribution: A_Q = A_RgQ + i A_y.
            if (n1 + n2).is_multiple_of(2) {
                for i in 0..ngauss {
                    let f1 = wr2[i] * (d1_n1[i] * d1_n2[i] * dss[i] + d2_n1[i] * d2_n2[i]);
                    let jm2 = jm_n2[i];
                    let djm2 = djm_n2[i];
                    let c12_df = jm2 * f1;
                    let c12_f = jm2 * (wr2_dr_kr1[i] * an1 * d1_n1[i] * d2_n2[i]);
                    let c21_f = djm2 * f1 + wr2_dr_mkr1[i] * (an2 * d2_n1[i] * d1_n2[i]) * jm2;

                    a12_r += c12_df * dj_n1[i] + c12_f * j_n1[i];
                    a12_y += c12_df * dy_n1[i] + c12_f * y_n1[i];
                    a21_r += c21_f * j_n1[i];
                    a21_y += c21_f * y_n1[i];
                }
            } else if m > 0 {
                for i in 0..ngauss {
                    let a11 = d1_n1[i] * d1_n2[i];
                    let e1 = ds[i] * (d1_n1[i] * d2_n2[i] + d2_n1[i] * d1_n2[i]);
                    let jm2 = jm_n2[i];
                    let djm2 = djm_n2[i];
                    let c11_f = jm2 * e1;
                    let c22_df = djm2 * e1 + ds_dr_mkr1[i] * (an2 * a11) * jm2;
                    let c22_f = djm2 * (ds_dr_kr1[i] * an1 * a11);

                    a11_r += c11_f * j_n1[i];
                    a11_y += c11_f * y_n1[i];
                    a22_r += c22_df * dj_n1[i] + c22_f * j_n1[i];
                    a22_y += c22_df * dy_n1[i] + c22_f * y_n1[i];
                }
            }

            let a11_q = a11_r + ci * a11_y;
            let a12_q = a12_r + ci * a12_y;
            let a21_q = a21_r + ci * a21_y;
            let a22_q = a22_r + ci * a22_y;

            let scale = norm[n1 - 1] * norm[n2 - 1];
            let (j11_q, j12_q, j21_q, j22_q) = (
                -a11_q * scale,
                -ci * a12_q * scale,
                ci * a21_q * scale,
                -a22_q * scale,
            );
            let (j11_r, j12_r, j21_r, j22_r) = (
                -a11_r * scale,
                -ci * a12_r * scale,
                ci * a21_r * scale,
                -a22_r * scale,
            );

            // Store transposed: entry (row, col) of Q goes into q_t[col * size + row].
            q_t[k2 * size + k1] = kkm * j21_q + kk * j12_q;
            q_t[(k2 + nm) * size + k1] = kkm * j11_q + kk * j22_q;
            q_t[k2 * size + (k1 + nm)] = kkm * j22_q + kk * j11_q;
            q_t[(k2 + nm) * size + (k1 + nm)] = kkm * j12_q + kk * j21_q;

            neg_rgq_t[k2 * size + k1] = -(kkm * j21_r + kk * j12_r);
            neg_rgq_t[(k2 + nm) * size + k1] = -(kkm * j11_r + kk * j22_r);
            neg_rgq_t[k2 * size + (k1 + nm)] = -(kkm * j22_r + kk * j11_r);
            neg_rgq_t[(k2 + nm) * size + (k1 + nm)] = -(kkm * j12_r + kk * j21_r);
        }
    }

    if !solve_transposed_system(size, &mut q_t, &mut neg_rgq_t) {
        return None;
    }

    // Transpose T^T back into row-major T.
    let mut tm = vec![Complex64::new(0.0, 0.0); size * size];
    for r in 0..size {
        for c in 0..size {
            tm[r * size + c] = neg_rgq_t[c * size + r];
        }
    }
    Some(tm)
}

/// Solves $A X = B$ in place for $N \times N$ complex matrices stored row-major
/// via Gaussian elimination with partial pivoting; returns `false` on a zero
/// or non-finite pivot.
///
/// Applied to $Q^{T} T^{T} = (-\operatorname{Rg} Q)^{T}$, this solves
/// $T Q = -\operatorname{Rg} Q$ directly without inverting $Q$.
fn solve_transposed_system(n: usize, a: &mut [Complex64], b: &mut [Complex64]) -> bool {
    for k in 0..n {
        let mut jp = k;
        let mut max_norm2 = a[k * n + k].norm_sqr();
        for row in (k + 1)..n {
            let val = a[row * n + k].norm_sqr();
            if val > max_norm2 {
                max_norm2 = val;
                jp = row;
            }
        }
        if !max_norm2.is_finite() || max_norm2 == 0.0 {
            return false;
        }
        if jp != k {
            let (a_lo, a_hi) = a.split_at_mut(jp * n);
            a_lo[k * n + k..(k + 1) * n].swap_with_slice(&mut a_hi[k..n]);
            let (b_lo, b_hi) = b.split_at_mut(jp * n);
            b_lo[k * n..(k + 1) * n].swap_with_slice(&mut b_hi[..n]);
        }

        let inv_diag = 1.0 / a[k * n + k];
        let (a_top, a_bot) = a.split_at_mut((k + 1) * n);
        let a_k = &a_top[k * n + k + 1..(k + 1) * n];
        let (b_top, b_bot) = b.split_at_mut((k + 1) * n);
        let b_k = &b_top[k * n..(k + 1) * n];

        for (a_row, b_row) in a_bot.chunks_exact_mut(n).zip(b_bot.chunks_exact_mut(n)) {
            let fac = a_row[k] * inv_diag;
            for (aj, &ak) in a_row[k + 1..].iter_mut().zip(a_k) {
                *aj -= fac * ak;
            }
            for (bj, &bk) in b_row.iter_mut().zip(b_k) {
                *bj -= fac * bk;
            }
        }
    }

    for k in (0..n).rev() {
        let diag = a[k * n + k];
        if !diag.re.is_finite() || !diag.im.is_finite() || diag.norm_sqr() == 0.0 {
            return false;
        }
        let inv_diag = 1.0 / diag;
        let a_k = &a[k * n..(k + 1) * n];
        let (b_top, b_bot) = b.split_at_mut((k + 1) * n);
        let b_k = &mut b_top[k * n..(k + 1) * n];
        for (&akj, b_row) in a_k[k + 1..].iter().zip(b_bot.chunks_exact(n)) {
            for (bk, &bj) in b_k.iter_mut().zip(b_row) {
                *bk -= akj * bj;
            }
        }
        for bk in b_k.iter_mut() {
            *bk *= inv_diag;
        }
    }
    true
}

/// Evaluates the orientation-averaged differential Mueller matrix elements
/// $(Z_{11}, Z_{12}, Z_{22}, Z_{33}, Z_{34}, Z_{44})$ from the particle-frame
/// T-matrix using circular-polarization helicity amplitudes and exact
/// Gauss-Legendre quadrature over $\cos\theta_{0}$.
#[allow(clippy::similar_names)]
fn tmatrix_scattering_matrix(
    t: &TMatrixTable,
    wvno: f64,
    n_angles: usize,
) -> (RVector, RVector, RVector, RVector, RVector, RVector) {
    let nmax = t.nmax;
    let ci = Complex64::new(0.0, 1.0);
    let p_hel = [1_isize, 1, -1, -1];
    let q_hel = [1_isize, -1, 1, -1];
    let width = 2 * nmax + 1;
    let w_len = 2 * nmax + 3;
    let w_off = nmax as isize + 1;

    // c[n1 - 1, n2 - 1] = i^(n2 - n1 - 1) sqrt((2 n1 + 1)(2 n2 + 1))
    let mut c_fac = vec![Complex64::new(0.0, 0.0); nmax * nmax];
    for n2 in 1..=nmax {
        for n1 in 1..=nmax {
            let exp = n2 as isize - n1 as isize - 1;
            let mag = (((2 * n1 + 1) * (2 * n2 + 1)) as f64).sqrt();
            c_fac[(n1 - 1) * nmax + (n2 - 1)] = pow_i(exp) * mag;
        }
    }

    // Precompute ct[((ipq * nmax + (n - 1)) * width + (m + nmax)) * nmax + (nn - 1)]
    // = c_fac[n, nn] * T^{pq}_{m, n, nn} once outside the theta_0 quadrature loop.
    let mut ct = vec![Complex64::new(0.0, 0.0); 2 * nmax * width * nmax];
    for ipq in 0..2 {
        let pf = p_hel[ipq] as f64;
        let qf = q_hel[ipq] as f64;
        let pq = pf * qf;
        for n in 1..=nmax {
            let ni = n as isize;
            for m in -ni..=ni {
                let m_abs = m.unsigned_abs();
                let nn_start = m_abs.max(1);
                let base = ((ipq * nmax + (n - 1)) * width + (m + nmax as isize) as usize) * nmax;
                for nn in nn_start..=nmax {
                    let tpq = if m >= 0 {
                        t.get(0, m_abs, n, nn)
                            - pf * t.get(2, m_abs, n, nn)
                            - qf * t.get(1, m_abs, n, nn)
                            + pq * t.get(3, m_abs, n, nn)
                    } else {
                        t.get(0, m_abs, n, nn)
                            + pf * t.get(2, m_abs, n, nn)
                            + qf * t.get(1, m_abs, n, nn)
                            + pq * t.get(3, m_abs, n, nn)
                    };
                    ct[base + (nn - 1)] = c_fac[(n - 1) * nmax + (nn - 1)] * tpq;
                }
            }
        }
    }

    // dth[(j * width + (mu + nmax)) * nmax + (n - 1)] = d^n_{mu, -1}(theta_j).
    // Mirror theta_{N-1-j} = pi - theta_j via d^n_{mu,-1}(pi - theta) = (-1)^(n-1) d^n_{-mu,-1}(theta).
    let mut d_buf = vec![0.0; nmax + 1];
    let mut dth = vec![0.0; n_angles * width * nmax];
    let nf = n_angles as f64;
    let n_half = n_angles.div_ceil(2);
    for j in 0..n_half {
        let cos_t = ((j as f64 + 0.5) / nf * PI).cos();
        let back = n_angles - 1 - j;
        for mu in -(nmax as isize)..=(nmax as isize) {
            wigner_d(mu, -1, nmax, cos_t, &mut d_buf);
            let fwd_base = (j * width + (mu + nmax as isize) as usize) * nmax;
            dth[fwd_base..fwd_base + nmax].copy_from_slice(&d_buf[1..=nmax]);
            if back != j {
                let bwd_base = (back * width + (-mu + nmax as isize) as usize) * nmax;
                for n in 0..nmax {
                    dth[bwd_base + n] = if n % 2 == 0 {
                        d_buf[n + 1]
                    } else {
                        -d_buf[n + 1]
                    };
                }
            }
        }
    }

    let ng = 2 * nmax + 2;
    let (xg, wg) = gauss_legendre(-1.0, 1.0, ng);

    // Two cache-friendly views of d^n_{m, mu}(theta_0) per quadrature point:
    // - d0_q[(q_idx * width + (m + nmax)) * nmax + (nn - 1)] for mu = -1 (q_idx=0) and +1 (q_idx=1)
    // - d0_n[((n - 1) * width + (mu + nmax)) * width + (m + nmax)] contiguous in m
    let mut d0_q = vec![0.0; 2 * width * nmax];
    let mut d0_n = vec![0.0; nmax * width * width];
    let mut sm = vec![Complex64::new(0.0, 0.0); width];
    // e[(ipq * width + (mu + nmax)) * nmax + (n - 1)] = E^{pq}_{n, mu}(theta_0)
    let mut e_arr = vec![Complex64::new(0.0, 0.0); 2 * width * nmax];
    let mut w_arr = vec![Complex64::new(0.0, 0.0); 4 * w_len];
    let mut gg = vec![Complex64::new(0.0, 0.0); n_angles * 16];

    for ig in 0..(ng / 2) {
        let cos_t0 = xg[ig];
        let weight = wg[ig];

        for m in 0..=(nmax as isize) {
            for mu in -m..=m {
                wigner_d(m, mu, nmax, cos_t0, &mut d_buf);
                let sgn = if (m - mu) % 2 == 0 { 1.0 } else { -1.0 };
                let entries = [(m, mu, 1.0), (mu, m, sgn), (-mu, -m, 1.0), (-m, -mu, sgn)];
                for (em, emu, factor) in entries {
                    let im = (em + nmax as isize) as usize;
                    let imu = (emu + nmax as isize) as usize;
                    if emu == -1 || emu == 1 {
                        let q_idx = usize::from(emu == 1);
                        let q_base = (q_idx * width + im) * nmax;
                        for n in 0..nmax {
                            d0_q[q_base + n] = factor * d_buf[n + 1];
                        }
                    }
                    let mut n_off = imu * width + im;
                    let stride = width * width;
                    for n in 0..nmax {
                        d0_n[n_off] = factor * d_buf[n + 1];
                        n_off += stride;
                    }
                }
            }
        }

        // Only ipq = 0, 1 (p = +1) are needed; p = -1 follows by flipping M.
        for (ipq, &q_val) in q_hel[..2].iter().enumerate() {
            let q_idx = usize::from(-q_val == 1);
            for n in 1..=nmax {
                let ni = n as isize;
                let m_lo = (nmax as isize - ni) as usize;
                let m_hi = (nmax as isize + ni) as usize;
                for m in -ni..=ni {
                    let im = (m + nmax as isize) as usize;
                    let nn_lo = m.unsigned_abs().max(1) - 1;
                    let ct_base = ((ipq * nmax + (n - 1)) * width + im) * nmax;
                    let dq_base = (q_idx * width + im) * nmax;
                    let mut sum = Complex64::new(0.0, 0.0);
                    for (&c_val, &d_val) in ct[ct_base + nn_lo..ct_base + nmax]
                        .iter()
                        .zip(&d0_q[dq_base + nn_lo..dq_base + nmax])
                    {
                        sum += c_val * d_val;
                    }
                    sm[im] = sum;
                }

                let sm_slice = &sm[m_lo..=m_hi];
                let d0_n_base = (n - 1) * width * width;
                for imu in m_lo..=m_hi {
                    let d_row =
                        &d0_n[d0_n_base + imu * width + m_lo..=d0_n_base + imu * width + m_hi];
                    let mut acc = Complex64::new(0.0, 0.0);
                    for (&d_val, &s_val) in d_row.iter().zip(sm_slice) {
                        acc += s_val * d_val;
                    }
                    let e_idx = (ipq * width + imu) * nmax + (n - 1);
                    e_arr[e_idx] = acc;
                }
            }
        }

        for j in 0..n_angles {
            w_arr.fill(Complex64::new(0.0, 0.0));
            for (ipq, &q_shift) in q_hel[..2].iter().enumerate() {
                for mu in -(nmax as isize)..=(nmax as isize) {
                    let n_start = mu.unsigned_abs().max(1) - 1;
                    let imu = (mu + nmax as isize) as usize;
                    let dth_base = (j * width + imu) * nmax;
                    let e_base = (ipq * width + imu) * nmax;
                    let mut acc = Complex64::new(0.0, 0.0);
                    for (&d_val, &e_val) in dth[dth_base + n_start..dth_base + nmax]
                        .iter()
                        .zip(&e_arr[e_base + n_start..e_base + nmax])
                    {
                        acc += e_val * d_val;
                    }
                    let m_slot = (mu + q_shift + w_off) as usize;
                    w_arr[ipq * w_len + m_slot] = acc;
                }
            }
            // W^{-p,-q}_{-M} = W^{p,q}_{M}
            for k in 0..w_len {
                w_arr[2 * w_len + k] = w_arr[w_len + (w_len - 1 - k)];
                w_arr[3 * w_len + k] = w_arr[w_len - 1 - k];
            }

            let gg_base = j * 16;
            for jpq in 0..4 {
                let wj = &w_arr[jpq * w_len..(jpq + 1) * w_len];
                for ipq in 0..=jpq {
                    let wi = &w_arr[ipq * w_len..(ipq + 1) * w_len];
                    let mut dot = Complex64::new(0.0, 0.0);
                    for (&a_w, &b_w) in wi.iter().zip(wj) {
                        dot += a_w * b_w.conj();
                    }
                    gg[gg_base + ipq * 4 + jpq] += weight * dot;
                }
            }
        }
    }

    let inv_k2 = 1.0 / (wvno * wvno);
    for j in 0..n_angles {
        let gg_base = j * 16;
        for jpq in 0..4 {
            for ipq in 0..=jpq {
                gg[gg_base + ipq * 4 + jpq] *= inv_k2;
            }
        }
        for jpq in 0..3 {
            for ipq in (jpq + 1)..4 {
                gg[gg_base + ipq * 4 + jpq] = gg[gg_base + jpq * 4 + ipq].conj();
            }
        }
    }

    // Transform circular-polarization correlations back to linear Stokes elements.
    let mut a = [[Complex64::new(0.0, 0.0); 4]; 4];
    for ipq in 0..4 {
        let pf = p_hel[ipq] as f64;
        let qf = q_hel[ipq] as f64;
        a[0][ipq] = Complex64::new(0.25, 0.0);
        a[1][ipq] = ci * (0.25 * qf);
        a[2][ipq] = -ci * (0.25 * pf);
        a[3][ipq] = Complex64::new(0.25 * pf * qf, 0.0);
    }

    let mut z11 = RVector::zeros(n_angles);
    let mut z12 = RVector::zeros(n_angles);
    let mut z22 = RVector::zeros(n_angles);
    let mut z33 = RVector::zeros(n_angles);
    let mut z34 = RVector::zeros(n_angles);
    let mut z44 = RVector::zeros(n_angles);

    for j in 0..n_angles {
        let gg_base = j * 16;
        let mut s11 = 0.0;
        let mut s12 = 0.0;
        let mut s22 = 0.0;
        let mut s33 = 0.0;
        let mut s34 = 0.0;
        let mut s44 = 0.0;

        for jpq in 0..4 {
            for ipq in 0..4 {
                let g_val = gg[gg_base + ipq * 4 + jpq];
                let vv = a[0][ipq] * a[0][jpq].conj() * g_val;
                let vh = a[1][ipq] * a[1][jpq].conj() * g_val;
                let hv = a[2][ipq] * a[2][jpq].conj() * g_val;
                let hh = a[3][ipq] * a[3][jpq].conj() * g_val;
                s11 += 0.5 * (vv + vh + hv + hh).re;
                s12 += 0.5 * (vv - vh + hv - hh).re;
                s22 += 0.5 * (vv - vh - hv + hh).re;

                let c1 = a[0][ipq] * a[3][jpq].conj() * g_val;
                let c2 = a[1][ipq] * a[2][jpq].conj() * g_val;
                s33 += (c1 + c2).re;
                s44 += (c1 - c2).re;
                s34 += (c1 - c2).im;
            }
        }

        z11[j] = s11;
        z12[j] = s12;
        z22[j] = s22;
        z33[j] = s33;
        z34[j] = s34;
        z44[j] = s44;
    }

    (z11, z12, z22, z33, z34, z44)
}

/// Evaluates $i^{k}$ for any signed integer exponent $k$.
#[inline]
fn pow_i(exp: isize) -> Complex64 {
    match exp.rem_euclid(4) {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, -1.0),
    }
}

/// Wigner $d$-functions $d^{n}_{m, \mu}(\theta)$ for $n = 0, \dots, n_{\max}$
/// at $x = \cos\theta$ (Mishchenko, Travis & Lacis 2002, Appendix B).
fn wigner_d(m: isize, mu: isize, nmax: usize, x: f64, d: &mut [f64]) {
    d[..=nmax].fill(0.0);
    let mut nmin = m.unsigned_abs().max(mu.unsigned_abs());
    if nmin > nmax {
        return;
    }
    if nmin == 0 {
        d[0] = 1.0;
        if nmax >= 1 {
            d[1] = x;
        }
        nmin = 1;
    } else {
        let nm = nmin as f64;
        let diff = (m - mu).unsigned_abs() as i32;
        let sum = (m + mu).unsigned_abs() as i32;
        let mut val = (0.5
            * (ln_gamma(2.0 * nm + 1.0)
                - ln_gamma(f64::from(diff) + 1.0)
                - ln_gamma(f64::from(sum) + 1.0))
            - nm * std::f64::consts::LN_2)
            .exp()
            * (1.0 - x).sqrt().powi(diff)
            * (1.0 + x).sqrt().powi(sum);
        if mu < m && (m - mu) % 2 != 0 {
            val = -val;
        }
        d[nmin] = val;
    }

    let m2 = (m * m) as f64;
    let mu2 = (mu * mu) as f64;
    let m_mu = (m * mu) as f64;
    for n in nmin..nmax {
        let rn = n as f64;
        let rn1 = rn + 1.0;
        let num = (2.0 * rn + 1.0) * (rn * rn1 * x - m_mu) * d[n]
            - rn1 * (rn * rn - m2).sqrt() * (rn * rn - mu2).sqrt() * d[n - 1];
        let den = rn * (rn1 * rn1 - m2).sqrt() * (rn1 * rn1 - mu2).sqrt();
        d[n + 1] = num / den;
    }
}

/// Wigner functions $d^{n}_{0, m}(\theta)$ (`dv1`) and their angular
/// derivatives $\mathrm{d} d^{n}_{0, m} / \mathrm{d}\theta$ (`dv2`) for
/// $n = 1, \dots, n_{\max}$ at $x = \cos\theta$.
#[allow(clippy::similar_names)]
fn wigner_d0m(x: f64, nmax: usize, m: usize, dv1: &mut [f64], dv2: &mut [f64]) {
    dv1[..nmax].fill(0.0);
    dv2[..nmax].fill(0.0);
    let qs = (1.0 - x * x).sqrt();
    if m == 0 {
        let mut d1 = 1.0;
        let mut d2 = x;
        for n in 1..=nmax {
            let qn = n as f64;
            let qn1 = qn + 1.0;
            let qn2 = 2.0 * qn + 1.0;
            let d3 = (qn2 * x * d2 - qn * d1) / qn1;
            dv1[n - 1] = d2;
            dv2[n - 1] = (qn1 * qn / qn2) * (d3 - d1) / qs;
            d1 = d2;
            d2 = d3;
        }
    } else {
        let qmm = (m * m) as f64;
        let mut d1 = 0.0;
        let mut d2 = 1.0;
        for i in 1..=m {
            d2 *= ((2 * i - 1) as f64 / (2 * i) as f64).sqrt() * qs;
        }
        for n in m..=nmax {
            let qn = n as f64;
            let qn1 = qn + 1.0;
            let qn2 = 2.0 * qn + 1.0;
            let qnm = (qn * qn - qmm).sqrt();
            let qnm1 = (qn1 * qn1 - qmm).sqrt();
            let d3 = (qn2 * x * d2 - qnm * d1) / qnm1;
            dv1[n - 1] = d2;
            dv2[n - 1] = (-qn1 * qnm * d1 + qn * qnm1 * d3) / (qn2 * qs);
            d1 = d2;
            d2 = d3;
        }
    }
}

/// Spherical Bessel functions $j_{n}(x)$ and $[x j_{n}(x)]' / x$ for
/// $n = 1, \dots, n_{\max}$ and complex argument $x$, via stable downward
/// ratio recurrence starting `nextra` orders above `nmax`.
fn bessel_j(
    x: Complex64,
    nmax: usize,
    nextra: usize,
    z: &mut [Complex64],
    j: &mut [Complex64],
    dj: &mut [Complex64],
) {
    let l = nmax + nextra;
    let x1 = 1.0 / x;
    z[l - 1] = x / (2 * l + 1) as f64;
    for n in (1..l).rev() {
        z[n - 1] = 1.0 / ((2 * n + 1) as f64 * x1 - z[n]);
    }
    let j0 = x.cos() * x1 / (x1 - z[0]);
    j[0] = j0 * z[0];
    dj[0] = j0 - j[0] * x1;
    for n in 1..nmax {
        j[n] = j[n - 1] * z[n];
        dj[n] = j[n - 1] - (n + 1) as f64 * j[n] * x1;
    }
}

/// Spherical Bessel functions of the second kind $y_{n}(x)$ and
/// $[x y_{n}(x)]' / x$ for $n = 1, \dots, n_{\max}$ and real $x > 0$ via
/// stable upward recurrence.
fn bessel_y(x: f64, nmax: usize, y: &mut [f64], dy: &mut [f64]) {
    let c = x.cos();
    let s = x.sin();
    let x1 = 1.0 / x;
    y[0] = -c * x1 * x1 - s * x1;
    if nmax >= 2 {
        y[1] = (-3.0 * x1.powi(3) + x1) * c - 3.0 * x1 * x1 * s;
    }
    for n in 2..nmax {
        y[n] = (2 * n + 1) as f64 * x1 * y[n - 1] - y[n - 2];
    }
    dy[0] = -x1 * (c + y[0]);
    for n in 1..nmax {
        dy[n] = y[n - 1] - (n + 1) as f64 * x1 * y[n];
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use num_complex::Complex64;

    use crate::mie::MieConfig;
    use crate::mie::de_rooij_1984;

    use super::{SpheroidConfig, SpheroidRegime};
    use super::{random_orientation, spheroid_depolarization, spheroid_surface_area};

    #[test]
    fn depolarization_and_surface_area_limits() {
        for ba in [0.25, 0.5, 0.999, 1.0, 1.001, 1.4, 3.0] {
            let (la, lb) = spheroid_depolarization(ba);
            assert_relative_eq!(la + 2.0 * lb, 1.0, max_relative = 1e-12);
            assert!(la > 0.0 && lb > 0.0);
            let area = spheroid_surface_area(ba);
            assert!(area >= 1.0 - 1e-12);
        }
        let (la, lb) = spheroid_depolarization(1.0);
        assert_relative_eq!(la, 1.0 / 3.0, max_relative = 1e-12);
        assert_relative_eq!(lb, 1.0 / 3.0, max_relative = 1e-12);
        assert_relative_eq!(spheroid_surface_area(1.0), 1.0, max_relative = 1e-12);
    }

    #[test]
    fn nearly_spherical_spheroid_matches_mie_across_regimes() {
        let n_angles = 60;
        let nf = n_angles as f64;
        let theta_min = 180.0 * 0.5 / nf;
        let theta_max = 180.0 * (nf - 0.5) / nf;
        let step = (theta_max - theta_min) / (nf - 1.0);
        let m = Complex64::new(1.6, 0.05);

        // Dipole (x ~ 0.003), T-matrix (x ~ 2.5), and large equivalent sphere (x ~ 15).
        let cases = [
            (0.005, 10.0, SpheroidRegime::Dipole, 2e-3),
            (0.4, 1.0, SpheroidRegime::TMatrix, 1e-3),
            (2.5, 1.0, SpheroidRegime::EquivalentSphere, 1e-3),
        ];

        for (radius, wavelength, expected_regime, tol) in cases {
            let sph = random_orientation(&SpheroidConfig {
                radius,
                wavelength,
                refractive_index: m,
                axis_ratio: 1.0001,
                size_limit: 10.0,
                n_angles,
            })
            .unwrap();
            assert_eq!(sph.regime, expected_regime);

            let mie = de_rooij_1984(&MieConfig {
                n_angles,
                delta: 1e-12,
                theta_min,
                theta_max,
                step,
                wavelength,
                refractive_index: m,
                radius,
            })
            .unwrap();

            assert_relative_eq!(sph.c_ext, mie.c_ext, max_relative = tol);
            assert_relative_eq!(sph.c_sca, mie.c_sca, max_relative = tol);
            for j in 1..(n_angles - 1) {
                assert_relative_eq!(sph.f11[j], mie.f11[j], max_relative = tol);
                assert_relative_eq!(sph.f22[j], mie.f11[j], max_relative = tol);
                assert_relative_eq!(sph.f12[j], mie.f12[j], epsilon = tol);
                assert_relative_eq!(sph.f33[j], mie.f33[j], epsilon = tol);
                assert_relative_eq!(sph.f44[j], mie.f33[j], epsilon = tol);
                assert_relative_eq!(sph.f34[j], mie.f34[j], epsilon = tol);
            }
        }
    }

    #[test]
    fn oblate_and_prolate_tmatrix_physical_invariants() {
        let m = Complex64::new(1.5, 0.02);
        for ba in [0.5, 1.4, 2.0] {
            let res = random_orientation(&SpheroidConfig {
                radius: 0.5,
                wavelength: 1.0,
                refractive_index: m,
                axis_ratio: ba,
                size_limit: 10.0,
                n_angles: 90,
            })
            .unwrap();
            assert_eq!(res.regime, SpheroidRegime::TMatrix);
            assert!(res.c_ext > res.c_sca && res.c_sca > 0.0);
            assert!(res.g > 0.0 && res.g < 1.0);
            // Non-spherical depolarization: F22 <= F11 strictly away from 0/180 deg.
            assert!(res.f22[45] < res.f11[45]);
            for j in 0..90 {
                assert!(res.f11[j] > 0.0);
                assert!(res.f22[j] <= res.f11[j] * (1.0 + 1e-6));
                assert!(res.f12[j].abs() <= res.f11[j] * (1.0 + 1e-6));
            }
        }

        // Cross-check oblate (b/a = 1.4) and prolate (b/a = 0.5) T-matrix values.
        let mass = 2.0 * 4.0 * std::f64::consts::PI * 0.5_f64.powi(3) / 3.0;
        let oblate = random_orientation(&SpheroidConfig {
            radius: 0.5,
            wavelength: 1.0,
            refractive_index: m,
            axis_ratio: 1.4,
            size_limit: 10.0,
            n_angles: 10,
        })
        .unwrap();
        assert_relative_eq!(
            1e4 * (oblate.c_ext - oblate.c_sca) / mass,
            2.060_594e3,
            max_relative = 1e-5
        );
        assert_relative_eq!(1e4 * oblate.c_sca / mass, 2.344_849e4, max_relative = 1e-5);
        assert_relative_eq!(oblate.g, 0.752_920_6, max_relative = 1e-5);
        assert_relative_eq!(oblate.f11[1], 5.978_306, max_relative = 1e-5);
        assert_relative_eq!(oblate.f12[1], -0.170_448_3, max_relative = 1e-5);
        assert_relative_eq!(oblate.f22[1], 5.966_709, max_relative = 1e-5);
        assert_relative_eq!(oblate.f33[1], 5.948_122, max_relative = 1e-5);
        assert_relative_eq!(oblate.f34[1], 0.431_184_7, max_relative = 1e-5);
        assert_relative_eq!(oblate.f44[1], 5.943_716, max_relative = 1e-5);

        let prolate = random_orientation(&SpheroidConfig {
            radius: 0.5,
            wavelength: 1.0,
            refractive_index: m,
            axis_ratio: 0.5,
            size_limit: 10.0,
            n_angles: 10,
        })
        .unwrap();
        assert_relative_eq!(
            1e4 * (prolate.c_ext - prolate.c_sca) / mass,
            2.083_732e3,
            max_relative = 1e-5
        );
        assert_relative_eq!(1e4 * prolate.c_sca / mass, 2.319_762e4, max_relative = 1e-5);
        assert_relative_eq!(prolate.g, 0.763_131_3, max_relative = 1e-5);
        assert_relative_eq!(prolate.f11[4], 0.207_551_0, max_relative = 1e-5);
        assert_relative_eq!(prolate.f12[4], 0.026_852_88, max_relative = 1e-5);
        assert_relative_eq!(prolate.f22[4], 0.169_197_9, max_relative = 1e-5);
        assert_relative_eq!(prolate.f33[4], 0.120_949_2, max_relative = 1e-5);
        assert_relative_eq!(prolate.f34[4], -0.079_725_84, max_relative = 1e-5);
        assert_relative_eq!(prolate.f44[4], 0.153_651_7, max_relative = 1e-5);
    }
}
