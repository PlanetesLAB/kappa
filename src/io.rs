//! ASCII file readers for optical constants (`.lnk`), tabulated grain size
//! distributions, and wavelength grids.
//!
//! All readers ignore blank lines and comment lines beginning with `#`, `!`,
//! or `*` (after leading whitespace).

use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;

use anyhow::Result;
use anyhow::anyhow;
use planetes_ext::types::RVector;

use crate::opac::Component;

/// Returns `true` if `line` (after trimming whitespace) is empty or begins
/// with a recognized comment prefix (`#`, `!`, or `*`).
fn is_comment_or_empty(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed.starts_with('!')
        || trimmed.starts_with('*')
}

/// Reads an optical constants (`.lnk`) file and constructs a [`Component`].
///
/// # File Format
/// - Optional metadata comments before the header of the form `# Name: ...`,
///   `# Class: ...`, and `# State: ...`.
/// - First non-comment line (header): `nlam [rho]`, where `nlam` is the number
///   of tabulated wavelength rows and `rho` is the material density in
///   $\mathrm{g\thinspace cm^{-3}}$. If `rho` is omitted from the header,
///   `rho_in` is used as a fallback.
/// - Subsequent `nlam` non-comment data lines: `lambda  n  k` giving
///   wavelength $\lambda$ ($\mu\mathrm{m}$) and complex refractive index
///   $m = n + i k$.
///
/// Data listed in descending wavelength order are automatically reversed to
/// ascending order, and non-positive $n$ or $k$ values are clamped to
/// $10^{-10}$ so that downstream log-log interpolation remains well-defined.
///
/// # Arguments
/// - `file`: Path to the `.lnk` file.
/// - `rho_in`: Optional fallback material density ($\mathrm{g\thinspace cm^{-3}}$)
///   used only when the file header omits `rho`.
///
/// # Errors
/// Returns an error if the file cannot be opened or read, if the header count
/// or density is missing or invalid, if any data row is missing or non-finite
/// (or has $\lambda \le 0$), or if fewer than `nlam` rows are present.
pub fn read_lnk_file(file: &str, rho_in: Option<f64>) -> Result<Component> {
    let file = File::open(file)?;
    let reader = BufReader::new(file);
    let all_lines: Vec<String> = reader.lines().collect::<std::io::Result<_>>()?;
    let mut lines_iter = all_lines.iter();

    let mut name = String::new();
    let mut class = String::new();
    let mut state = String::new();

    let header: String = lines_iter
        .find_map(|line| {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                if let Some((key, value)) = trimmed.trim_start_matches('#').trim().split_once(':') {
                    match key.trim() {
                        "Name" => name = value.trim().into(),
                        "Class" => class = value.trim().into(),
                        "State" => state = value.trim().into(),
                        _ => {}
                    }
                }
                None
            } else if is_comment_or_empty(trimmed) {
                None
            } else {
                Some(trimmed.into())
            }
        })
        .ok_or_else(|| anyhow!("Missing header in .lnk file"))?;

    // Header: nlam [rho]
    let mut header_parts = header.split_whitespace();
    let size: usize = header_parts
        .next()
        .ok_or_else(|| anyhow!("Missing wavelength count in .lnk header"))?
        .parse()
        .map_err(|_| anyhow!("Invalid wavelength count in .lnk header"))?;
    if size == 0 {
        return Err(anyhow!("Wavelength count in .lnk header must be positive"));
    }

    let rho: f64 = header_parts
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .or(rho_in)
        .ok_or_else(|| anyhow!("Missing material density `rho` in .lnk header"))?;
    if rho <= 0.0 || !rho.is_finite() {
        return Err(anyhow!("Material density `rho` must be finite and positive"));
    }

    let mut l0 = Vec::with_capacity(size);
    let mut n0 = Vec::with_capacity(size);
    let mut k0 = Vec::with_capacity(size);

    for line in lines_iter {
        if is_comment_or_empty(line) {
            continue;
        }
        let mut parts = line.split_whitespace();
        let l_val: f64 = parts
            .next()
            .ok_or_else(|| anyhow!("Missing wavelength column in .lnk file"))?
            .parse()
            .map_err(|_| anyhow!("Invalid wavelength value in .lnk file"))?;
        let n_val: f64 = parts
            .next()
            .ok_or_else(|| anyhow!("Missing refractive index `n` column in .lnk file"))?
            .parse()
            .map_err(|_| anyhow!("Invalid refractive index `n` in .lnk file"))?;
        let k_val: f64 = parts
            .next()
            .ok_or_else(|| anyhow!("Missing extinction coefficient `k` column in .lnk file"))?
            .parse()
            .map_err(|_| anyhow!("Invalid extinction coefficient `k` in .lnk file"))?;
        if l_val <= 0.0 || !l_val.is_finite() || !n_val.is_finite() || !k_val.is_finite() {
            return Err(anyhow!("Non-finite or non-positive wavelength in .lnk file"));
        }
        l0.push(l_val);
        n0.push(n_val);
        k0.push(k_val);
        if l0.len() == size {
            break;
        }
    }

    if l0.len() < size {
        return Err(anyhow!(
            "Too few data rows in .lnk file: expected {size}, found {}",
            l0.len()
        ));
    }

    // Reverse if wavelengths are listed in descending order
    if l0[l0.len() - 1] < l0[0] {
        l0.reverse();
        n0.reverse();
        k0.reverse();
    }

    // Clamp non-positive n, k to 1e-10 for log-log interpolation
    for (n, k) in n0.iter_mut().zip(k0.iter_mut()) {
        if *n <= 0.0 {
            *n = 1e-10;
        }
        if *k <= 0.0 {
            *k = 1e-10;
        }
    }

    Ok(Component {
        name,
        class,
        state,
        rho,
        size,
        wavelengths: RVector::from_vec(l0),
        n: RVector::from_vec(n0),
        k: RVector::from_vec(k0),
    })
}

/// Reads a tabulated grain size distribution file and returns
/// `(radii, weights, moments)`.
///
/// # File Format
/// - First non-comment line: integer bin count $N_{a} > 0$.
/// - Subsequent $N_{a}$ non-comment data lines: `a  w` giving grain radius
///   $a_{i} > 0$ ($\mu\mathrm{m}$) and non-negative number weight $w_{i} \ge 0$.
///
/// # Returns
/// Tuple `(radii, weights, moments)` where `moments` contains the first three
/// number-weighted root moments:
/// $$\left[\frac{\sum w_{i} a_{i}}{\sum w_{i}},\ \left(\frac{\sum w_{i} a_{i}^{2}}{\sum w_{i}}\right)^{1/2},\ \left(\frac{\sum w_{i} a_{i}^{3}}{\sum w_{i}}\right)^{1/3}\right].$$
///
/// # Errors
/// Returns an error if the file cannot be opened or read, if the header count
/// or any data row is missing or invalid ($a_{i} \le 0$, $w_{i} < 0$, or
/// non-finite), if fewer than $N_{a}$ rows are present, or if the total weight
/// $\sum w_{i} \le 0$.
pub fn read_sizedis_file(file: &str) -> Result<(RVector, RVector, [f64; 3])> {
    let file = File::open(file)?;
    let reader = BufReader::new(file);
    let all_lines: Vec<String> = reader.lines().collect::<std::io::Result<_>>()?;
    let mut lines_iter = all_lines.iter();

    let header = lines_iter
        .find(|line| !is_comment_or_empty(line))
        .ok_or_else(|| anyhow!("Missing header in size distribution file"))?;
    let na: usize = header
        .split_whitespace()
        .next()
        .ok_or_else(|| anyhow!("Missing bin count in size distribution file"))?
        .parse()
        .map_err(|_| anyhow!("Invalid bin count in size distribution file"))?;
    if na == 0 {
        return Err(anyhow!("Size distribution bin count must be positive"));
    }

    let mut r_vec = Vec::with_capacity(na);
    let mut nr_vec = Vec::with_capacity(na);
    let mut tot = [0.0; 3];
    let mut totn = 0.0;

    for line in lines_iter {
        if is_comment_or_empty(line) {
            continue;
        }
        let mut parts = line.split_whitespace();
        let r: f64 = parts
            .next()
            .ok_or_else(|| anyhow!("Missing radius column in size distribution file"))?
            .parse()
            .map_err(|_| anyhow!("Invalid radius value in size distribution file"))?;
        let nr: f64 = parts
            .next()
            .ok_or_else(|| anyhow!("Missing number weight column in size distribution file"))?
            .parse()
            .map_err(|_| anyhow!("Invalid number weight in size distribution file"))?;
        if r <= 0.0 || !r.is_finite() || nr < 0.0 || !nr.is_finite() {
            return Err(anyhow!(
                "Invalid size distribution entry: radius must be positive and weight non-negative"
            ));
        }
        r_vec.push(r);
        nr_vec.push(nr);
        totn += nr;
        tot[0] += nr * r;
        tot[1] += nr * r.powi(2);
        tot[2] += nr * r.powi(3);
        if r_vec.len() == na {
            break;
        }
    }

    if r_vec.len() < na {
        return Err(anyhow!(
            "Too few data rows in size distribution file: expected {na}, found {}",
            r_vec.len()
        ));
    }
    if totn <= 0.0 {
        return Err(anyhow!("Size distribution has zero total number weight"));
    }

    let moments = [
        tot[0] / totn,
        (tot[1] / totn).sqrt(),
        (tot[2] / totn).powf(1.0 / 3.0),
    ];

    Ok((RVector::from_vec(r_vec), RVector::from_vec(nr_vec), moments))
}

/// Reads a wavelength grid from a single-column or multi-column (for example,
/// `.lnk`) file and returns `(n_wavelengths, wavelengths)`.
///
/// # File Format
/// - First non-comment line: integer wavelength count $N_{\lambda} > 0$ (any
///   trailing tokens on the header line are ignored).
/// - Subsequent $N_{\lambda}$ non-comment data lines: wavelength
///   $\lambda_{i} > 0$ ($\mu\mathrm{m}$) in the first whitespace-separated
///   column (extra columns are ignored).
///
/// # Errors
/// Returns an error if the file cannot be opened or read, if the header count
/// or any wavelength entry is missing, non-positive, non-finite, or malformed,
/// or if fewer than $N_{\lambda}$ rows are present.
pub fn read_wavelength_grid(file: &str) -> Result<(usize, RVector)> {
    let file = File::open(file)?;
    let reader = BufReader::new(file);
    let all_lines: Vec<String> = reader.lines().collect::<std::io::Result<_>>()?;
    let mut lines_iter = all_lines.iter();

    let header = lines_iter
        .find(|line| !is_comment_or_empty(line))
        .ok_or_else(|| anyhow!("Missing header in wavelength grid file"))?;
    let nlam: usize = header
        .split_whitespace()
        .next()
        .ok_or_else(|| anyhow!("Missing wavelength count in wavelength grid file"))?
        .parse()
        .map_err(|_| anyhow!("Invalid wavelength count in wavelength grid file"))?;
    if nlam == 0 {
        return Err(anyhow!("Wavelength count must be positive"));
    }

    let mut lam = Vec::with_capacity(nlam);
    for line in lines_iter {
        if is_comment_or_empty(line) {
            continue;
        }
        let val: f64 = line
            .split_whitespace()
            .next()
            .ok_or_else(|| anyhow!("Missing wavelength value in wavelength grid file"))?
            .parse()
            .map_err(|_| anyhow!("Invalid wavelength value in wavelength grid file"))?;
        if val <= 0.0 || !val.is_finite() {
            return Err(anyhow!(
                "Wavelength values must be finite and positive, got {val}"
            ));
        }
        lam.push(val);
        if lam.len() == nlam {
            break;
        }
    }

    if lam.len() < nlam {
        return Err(anyhow!(
            "Too few wavelength rows: expected {nlam}, found {}",
            lam.len()
        ));
    }

    Ok((nlam, RVector::from_vec(lam)))
}
