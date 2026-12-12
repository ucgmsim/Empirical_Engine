//! Kuehn et al. (2020) NGA-Subduction GMPE, in the two configurations
//! `oq_wrapper` uses, each for any of the model's regions ([`Region`]):
//!
//! - "K_20_NZ": `KuehnEtAl2020SInter` / `KuehnEtAl2020SSlab` ([`k20_base`],
//!   `oq_wrapper` uses `region="NZL"`): regional coefficients, the regional
//!   basin term (`z1pt0` for NZL and TWN, `z2pt5` for CAS and JPN), the
//!   original sigma model.
//! - "K_20": `NZNSHM2022_KuehnEtAl2020SInter` / `NZNSHM2022_KuehnEtAl2020SSlab`
//!   with `modified_sigma=True` ([`k20`], `oq_wrapper` uses `region="GLO"`):
//!   regional coefficients, the NZ NSHM2022 backarc term for slab sites, the
//!   "modified sigma" nonlinear standard-deviation model, and the epistemic
//!   `sigma_mu` adjustment (`sigma_mu_epsilon`).
//!
//! Both share the base model's mean ([`mean_values`]), so one module serves
//! both; [`Region`] selects the coefficient columns, the magnitude break and
//! the basin model. Specialised to `m_b=None`, `m9_basin_term=None`,
//! `usgs_basin_scaling=False`, `ak23_bias_adj=False`, `ak23_cb14_sig=False`:
//! the magnitude break is the regional default (shifted by `dm_b` for
//! interface events in JPN and SAM), and the Alaska/USGS options are omitted.
//! The Seattle basin region (`SEA`) is omitted. The `sigma_mu` tables are the
//! global ones only, so `sigma_mu_epsilon` must be 0 for every region but
//! [`Region::Glo`].
//!
//! The NZ NSHM2022 class never applies a basin term, whatever the region (its
//! `get_basin_term` starts from zero depths), so the basin term is driven by
//! the depths alone: callers that need none pass NaN.
//!
//! Equation numbers ("Eq. N") refer to Kuehn et al. (2021), "Partially
//! Non-Ergodic Ground-Motion Model for Subduction Regions using the
//! NGA-Subduction Database", PEER Report 2020/04, as cited in OpenQuake. The
//! NZ-specific backarc term and modified sigma model are not in that report
//! (see Bradley et al., 2024, BSSA, for the NZ NSHM2022 GMCM).
//!
//! # Verification gap
//!
//! OpenQuake has no reference CSVs for "K_20" itself (GLO coefficients with
//! the backarc term and modified sigma). The `nz22/kuehn2020` CSVs it does have
//! use NZL coefficients, so `nz22_backarc_and_modified_sigma_match_openquake`
//! runs this module's NZ22 code path with [`Region::Nzl`] against them, and
//! the GLO coefficients are checked separately (`global_matches_openquake`).
//! The `oq_wrapper` fixtures cover "K_20" end to end, but only with
//! `backarc=False`. During porting, 300 random scenarios (backarc on and off,
//! M up to 9.3, rrup up to 1250 km, SA up to 12 s, all epistemic branches)
//! were also compared against `oq_wrapper.run_gmm` with no mismatch at
//! rtol 1e-6; that comparison is not part of the test suite.
//!
//! OpenQuake uses `period = 0.0` for PGV as well as PGA. Where that changes
//! the result (backarc term, rho_W/rho_B), the code says so.
//!
//! Derived from OpenQuake hazardlib (Copyright (C) GEM Foundation), licensed
//! under AGPL-3.0-or-later. Transcribed to Rust and modified by ucgmsim, 2026.

pub mod coeffs {
    include!(concat!(env!("OUT_DIR"), "/k20_coefficients.rs"));
}

use crate::error::GMMError;
use crate::gmm::{evaluate, GMM};
use crate::im::IM;
use crate::nz22_const::{backarc_term, PERIODS_AG20, RHO_BS, RHO_WS};
use crate::result::{GMMResult, MeanStd};
use crate::row_inputs;
use crate::utils::log_interp;
use coeffs::{Coeffs, PGA_COEFFS};
use pyo3::prelude::*;
use std::sync::OnceLock;

/// Constants of Eq. 4.3 to 4.8 (`CONSTS` in OpenQuake): c (Eq. 4.8) and n
/// (Eq. 4.8), delta_m and delta_z (Eq. 4.3), Mref (Eq. 4.4), c_10 (Eq. 4.7).
const C_SITE: f64 = 1.88;
const N_SITE: f64 = 1.18;
const DELTA_M: f64 = 0.1;
const DELTA_Z: f64 = 1.0;
const M_REF: f64 = 6.0;
const C_10: f64 = 0.0;
/// Depth-term reference and break depths (Eq. 4.7), interface then slab.
const Z_REF: [f64; 2] = [15.0, 50.0];
const Z_B: [f64; 2] = [30.0, 80.0];
/// Aleatory amplification variability phi_lnAF (NZ modified sigma).
const PHI_AMP: f64 = 0.3;
/// Regional basin-depth models (`Z_MODEL`), Eq. 4.11: ln Z1.0 (m) for NZL
/// and TWN, ln Z2.5 (m) for CAS and JPN.
const C_Z_CAS: [f64; 4] = [
    8.294049640102028,
    std::f64::consts::LN_10,
    6.396929655216146,
    0.27081458999999997,
];
const C_Z_JPN: [f64; 4] = [
    7.689368537500001,
    std::f64::consts::LN_10,
    6.309186400000001,
    0.7528670225000001,
];
const C_Z_NZL: [f64; 4] = [
    6.859789675000001,
    std::f64::consts::LN_10,
    5.745692775,
    0.91563524375,
];
const C_Z_TWN: [f64; 4] = [
    6.30560665,
    std::f64::consts::LN_10,
    6.1104992125,
    0.43671101999999995,
];

/// Region of the model (OpenQuake's `region` codes): the global model, or one
/// of the regional adjustments. Exposed to Python as
/// `gm_models._core.K20Region`.
#[pyclass(
    frozen,
    eq,
    eq_int,
    from_py_object,
    module = "gm_models._core",
    name = "K20Region"
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Region {
    /// Global (`GLO`).
    Glo,
    /// Alaska (`USA-AK`).
    UsaAk,
    /// Cascadia (`CAS`).
    Cas,
    /// Central America and Mexico (`CAM`).
    Cam,
    /// Japan (`JPN`).
    Jpn,
    /// New Zealand (`NZL`).
    Nzl,
    /// South America (`SAM`).
    Sam,
    /// Taiwan (`TWN`).
    Twn,
}

/// The regional terms of `REGION_TERMS_IF` / `REGION_TERMS_SLAB` that are
/// coefficients: (c1 interface, c1 slab, c6, c7).
fn regional_coeffs(c: &Coeffs, region: Region) -> (f64, f64, f64, f64) {
    match region {
        Region::Glo => (c.mu_c_1_if, c.mu_c_1_slab, c.mu_c_6, c.mu_c_7),
        Region::UsaAk => (
            c.c_1_if_reg_al,
            c.c_1_slab_reg_al,
            c.c_6_2_reg_al,
            c.c_7_reg_al,
        ),
        Region::Cas => (
            c.c_1_if_reg_ca,
            c.c_1_slab_reg_ca,
            c.c_6_2_reg_ca,
            c.c_7_reg_ca,
        ),
        Region::Cam => (
            c.c_1_if_reg_cam,
            c.c_1_slab_reg_cam,
            c.c_6_2_reg_cam,
            c.c_7_reg_cam,
        ),
        Region::Jpn => (
            c.c_1_if_reg_ja,
            c.c_1_slab_reg_ja,
            c.c_6_2_reg_ja,
            c.c_7_reg_ja,
        ),
        Region::Nzl => (
            c.c_1_if_reg_nz,
            c.c_1_slab_reg_nz,
            c.c_6_2_reg_nz,
            c.c_7_reg_nz,
        ),
        Region::Sam => (
            c.c_1_if_reg_sa,
            c.c_1_slab_reg_sa,
            c.c_6_2_reg_sa,
            c.c_7_reg_sa,
        ),
        Region::Twn => (
            c.c_1_if_reg_tw,
            c.c_1_slab_reg_tw,
            c.c_6_2_reg_tw,
            c.c_7_reg_tw,
        ),
    }
}

/// Default magnitude break m_b (`REGION_TERMS_*[region]["mb"]`), interface then
/// slab.
fn magnitude_break(region: Region) -> [f64; 2] {
    match region {
        Region::Glo => [7.9, 7.6],
        Region::UsaAk => [8.6, 7.2],
        Region::Cas => [8.0, 7.2],
        Region::Cam => [7.5, 7.4],
        Region::Jpn => [8.5, 7.6],
        Region::Nzl => [8.3, 7.6],
        Region::Sam => [8.6, 7.3],
        Region::Twn => [7.1, 7.7],
    }
}

#[derive(Debug, Clone, Copy)]
pub struct K20Row {
    pub slab: bool,
    pub mag: f64,
    pub rrup: f64,
    pub vs30: f64,
    pub ztor: f64,
    pub z1pt0: f64,
    pub z2pt5: f64,
    pub backarc: bool,
}

row_inputs! {
    /// K20 inputs, one row per rupture-site pair. `z1pt0` is in metres and
    /// `z2pt5` in km (as OpenQuake takes them), -999 meaning "infer from vs30";
    /// `z1pt0` drives the basin term of NZL and TWN, `z2pt5` that of CAS and
    /// JPN. Exposed to Python as `gm_models._core.K20Inputs`, built with
    /// `K20Inputs.interface(...)` or `K20Inputs.slab(...)`.
    K20Inputs, K20Row {
        /// Subduction interface inputs.
        interface(mag: f64, rrup: f64, vs30: f64, ztor: f64, z1pt0: f64, z2pt5: f64) {
            slab: false,
            backarc: false,
        },
        /// Subduction slab inputs.
        slab(
            mag: f64,
            rrup: f64,
            vs30: f64,
            ztor: f64,
            z1pt0: f64,
            z2pt5: f64,
            backarc: bool,
        ) {
            slab: true,
        },
    }
}

/// Logistic hinge function, Eq. 4.3.
fn log_hinge(x: f64, x0: f64, a: f64, b0: f64, b1: f64, delta: f64) -> f64 {
    let xdiff = x - x0;
    a + b0 * xdiff + (b1 - b0) * delta * (1.0 + (xdiff / delta).exp()).ln()
}

/// ln of the reference basin depth (m) for `vs30`, Eq. 4.11, with the
/// regional basin-depth model `c_z`.
fn ln_z_ref(c_z: &[f64; 4], vs30: f64) -> f64 {
    let e = ((vs30.ln() - c_z[2]) / c_z[3]).exp();
    c_z[0] + (c_z[1] - c_z[0]) * e / (1.0 + e)
}

/// Basin response term, Eq. 4.10, for the regions that have one: depth to Vs
/// = 1 km/s (`z1pt0`, metres) for NZL and TWN, to 2.5 km/s (`z2pt5`, km) for
/// CAS and JPN. -999 means "infer from vs30" in OpenQuake, which makes the
/// term `c_11` (zero basin anomaly). A non-positive or NaN depth gives 0, as
/// does a region without a basin model.
fn basin_term(c: &Coeffs, region: Region, row: &K20Row) -> f64 {
    // Depth as given, and its metres per unit.
    let (c11, c12, c_z, depth, to_m) = match region {
        Region::Nzl => (c.c_11_nz, c.c_12_nz, &C_Z_NZL, row.z1pt0, 1.0),
        Region::Twn => (c.c_11_tw, c.c_12_tw, &C_Z_TWN, row.z1pt0, 1.0),
        Region::Cas => (c.c_11_ca, c.c_12_ca, &C_Z_CAS, row.z2pt5, 1000.0),
        Region::Jpn => (c.c_11_ja, c.c_12_ja, &C_Z_JPN, row.z2pt5, 1000.0),
        Region::Glo | Region::UsaAk | Region::Cam | Region::Sam => return 0.0,
    };
    let z = if depth == -999.0 {
        ln_z_ref(c_z, row.vs30).exp()
    } else {
        depth * to_m
    };
    if z > 0.0 {
        c11 + c12 * (z.ln() - ln_z_ref(c_z, row.vs30))
    } else {
        0.0
    }
}

/// Mean ln ground motion without basin and backarc terms, Eq. 4.1: base term
/// (Eq. 4.1), magnitude scaling (Eq. 4.4), geometric spreading (Eq. 4.5),
/// anelastic attenuation (Eq. 4.9), depth scaling (Eq. 4.7) and the shallow
/// site response (Eq. 4.8), evaluated at `vs30` with the reference-rock PGA
/// `pga1100` driving the nonlinear part.
fn mean_values(c: &Coeffs, row: &K20Row, region: Region, m_b: f64, vs30: f64, pga1100: f64) -> f64 {
    let i = usize::from(row.slab);
    let (c1_if, c1_slab, c6, c7) = regional_coeffs(c, region);
    let (c1, c2, c4, c9, dz_b) = if row.slab {
        (c1_slab, c.c_2_slab, c.c_4_slab, c.c_9_slab, c.dz_b_slab)
    } else {
        (c1_if, c.c_2_if, c.c_4_if, c.c_9_if, c.dz_b_if)
    };

    let fm = log_hinge(row.mag, m_b, c4 * (m_b - M_REF), c4, c.c_5, DELTA_M);
    let h = 10f64.powf(c.c_nft_1 + c.c_nft_2 * (row.mag - 6.0));
    let fgeom = (c2 + c.c_3 * row.mag) * (row.rrup + h).ln();
    let z_break = Z_B[i] + dz_b;
    let fztor = log_hinge(
        row.ztor,
        z_break,
        c9 * (z_break - Z_REF[i]),
        c9,
        C_10,
        DELTA_Z,
    );

    let vs_mod = vs30 / c.k1;
    let fsite = if vs30 > c.k1 {
        c7 * vs_mod.ln() + c.k2 * N_SITE * vs_mod.ln()
    } else {
        c7 * vs_mod.ln()
            + c.k2 * ((pga1100 + C_SITE * vs_mod.powf(N_SITE)).ln() - (pga1100 + C_SITE).ln())
    };

    c1 + fm + fgeom + c6 * row.rrup + fztor + fsite
}

/// NZ NSHM2022 backarc correction, 0 unless `row` is a slab site flagged
/// `backarc`.
fn slab_backarc(im: IM, row: &K20Row) -> Result<f64, GMMError> {
    if row.backarc {
        backarc_term(im, row.rrup)
    } else {
        Ok(0.0)
    }
}

/// Linear-interpolation weights of `x` in the ascending `grid`, clamped to
/// its ends: the lower index and the weight of the upper neighbour.
fn bracket(grid: &[f64], x: f64) -> (usize, f64) {
    let i = grid.partition_point(|&g| g <= x).clamp(1, grid.len() - 1) - 1;
    (i, ((x - grid[i]) / (grid[i + 1] - grid[i])).clamp(0.0, 1.0))
}

/// Within-model epistemic uncertainty sigma_mu tables (global model), embedded
/// from `data/k20_sigma_mu_{if,slab}.csv`: one row per (M, R) pair with
/// columns `M,R,PGA,PGV,<SA periods>`, M-major.
struct SigmaMu {
    mags: Vec<f64>,
    rrups: Vec<f64>,
    periods: Vec<f64>,
    /// `[PGA, PGV, SA...]` per (M, R) pair.
    values: Vec<Vec<f64>>,
}

impl SigmaMu {
    fn parse(csv: &str) -> Self {
        let mut lines = csv.lines();
        let header: Vec<f64> = lines
            .next()
            .unwrap()
            .split(',')
            .skip(4)
            .map(|p| p.parse().unwrap())
            .collect();
        let rows: Vec<Vec<f64>> = lines
            .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
            .collect();
        let mut mags: Vec<f64> = rows.iter().map(|r| r[0]).collect();
        mags.dedup();
        let rrups = rows
            .iter()
            .take(rows.len() / mags.len())
            .map(|r| r[1])
            .collect();
        Self {
            mags,
            rrups,
            periods: header,
            values: rows.into_iter().map(|r| r[2..].to_vec()).collect(),
        }
    }

    /// OpenQuake's `get_sigma_mu_adjustment`: bilinear in (M, R) for PGA and
    /// PGV, trilinear in (M, R, ln T) for SA. OpenQuake pads the tables so
    /// that values outside them are constant, which clamping reproduces.
    fn at(&self, im: IM, mag: f64, rrup: f64) -> f64 {
        let (i, tm) = bracket(&self.mags, mag);
        let (j, tr) = bracket(&self.rrups, rrup);
        let nr = self.rrups.len();
        let corner = |di: usize, dj: usize| &self.values[(i + di) * nr + j + dj];
        let lerp = |a: f64, b: f64, t: f64| a + t * (b - a);
        let bilinear = |k: usize| {
            lerp(
                lerp(corner(0, 0)[k], corner(0, 1)[k], tr),
                lerp(corner(1, 0)[k], corner(1, 1)[k], tr),
                tm,
            )
        };
        match im {
            IM::PGA {} => bilinear(0),
            IM::SA { period } => {
                let ln_t: Vec<f64> = self.periods.iter().map(|p| p.ln()).collect();
                let (k, tt) = bracket(&ln_t, period.ln());
                lerp(bilinear(2 + k), bilinear(2 + k + 1), tt)
            }
            _ => bilinear(1),
        }
    }
}

/// `data/k20_sigma_mu_{if,slab}.csv`, parsed on first use.
fn sigma_mu_table(slab: bool) -> &'static SigmaMu {
    static TABLES: [OnceLock<SigmaMu>; 2] = [OnceLock::new(), OnceLock::new()];
    TABLES[usize::from(slab)].get_or_init(|| {
        SigmaMu::parse(if slab {
            include_str!("../data/k20_sigma_mu_slab.csv")
        } else {
            include_str!("../data/k20_sigma_mu_if.csv")
        })
    })
}

/// NZ "modified sigma" nonlinear standard-deviation model (tau, phi). Sites
/// with `vs30 <= k1` have the nonlinear site term, whose derivative with
/// respect to ln PGA (taken from Abrahamson and Gulerce 2020, with Vsref =
/// k1) propagates the PGA reference-rock variability, following Abrahamson and
/// Gulerce (2022), Earthquake Spectra 38(4); rho_W and rho_B are from their
/// Table E6.
fn nonlinear_stddevs(c: &Coeffs, im: IM, vs30: f64, pga1100: f64) -> Result<(f64, f64), GMMError> {
    if vs30 > c.k1 {
        return Ok((c.tau, c.phi));
    }
    let c_pga = &PGA_COEFFS;
    let (rho_w, rho_b) = match im {
        IM::SA { period } if period >= 0.01 => (
            log_interp(&PERIODS_AG20, &RHO_WS, period)?,
            log_interp(&PERIODS_AG20, &RHO_BS, period)?,
        ),
        // Includes PGV, via OpenQuake's `PGV().period == 0.0`.
        _ => (1.0, 1.0),
    };
    let vnorm = vs30 / c.k1;
    let partial_f_pga = c.k2
        * pga1100
        * (-1.0 / (pga1100 + C_SITE) + 1.0 / (pga1100 + C_SITE * vnorm.powf(N_SITE)));
    let phi_b = (c.phi.powi(2) - PHI_AMP.powi(2)).sqrt();
    let phi_b_pga = (c_pga.phi.powi(2) - PHI_AMP.powi(2)).sqrt();
    let tau2 = c.tau.powi(2)
        + partial_f_pga.powi(2) * c_pga.tau.powi(2)
        + 2.0 * partial_f_pga * c_pga.tau * c.tau * rho_b;
    let phi2 = c.phi.powi(2)
        + partial_f_pga.powi(2) * phi_b_pga.powi(2)
        + 2.0 * partial_f_pga * phi_b_pga * phi_b * rho_w;
    Ok((tau2.sqrt(), phi2.sqrt()))
}

/// The Kuehn et al. (2020) model, in the configuration set by
/// [`GMM::Params`]. SA periods outside the table are an error.
pub struct K20;

impl GMM for K20 {
    type Row = K20Row;
    type Coeffs = Coeffs;
    /// Region, `sigma_mu_epsilon` and `modified_sigma`.
    type Params = (Region, f64, bool);

    fn coeffs(im: IM, _: Self::Params) -> Result<Coeffs, GMMError> {
        Coeffs::for_im(im)
    }

    fn compute(
        im: IM,
        c: &Coeffs,
        row: &K20Row,
        (region, sigma_mu_epsilon, modified_sigma): Self::Params,
    ) -> Result<MeanStd, GMMError> {
        compute(im, c, row, region, sigma_mu_epsilon, modified_sigma)
    }
}

/// [`K20`] as `NZNSHM2022_KuehnEtAl2020SInter` /
/// `NZNSHM2022_KuehnEtAl2020SSlab` ("K_20" in `oq_wrapper`, with
/// `region=K20Region.Glo`), for every row. That class has no basin term, so
/// callers pass NaN depths. The tectonic type is set by how `inputs` was
/// built. Exposed to Python as `gm_models._core.k20`.
#[pyfunction]
#[pyo3(signature = (inputs, im, sigma_mu_epsilon, modified_sigma, *, region))]
pub fn k20(
    py: Python<'_>,
    inputs: PyRef<'_, K20Inputs>,
    im: IM,
    sigma_mu_epsilon: f64,
    modified_sigma: bool,
    region: Region,
) -> PyResult<GMMResult> {
    evaluate::<K20>(
        py,
        &inputs.rows,
        im,
        (region, sigma_mu_epsilon, modified_sigma),
    )
}

/// [`K20`] as `KuehnEtAl2020SInter` / `KuehnEtAl2020SSlab` ("K_20_NZ" in
/// `oq_wrapper`, with `region=K20Region.Nzl`), for every row (`backarc` is
/// ignored). Exposed to Python as `gm_models._core.k20_base`.
#[pyfunction]
#[pyo3(signature = (inputs, im, *, region))]
pub fn k20_base(
    py: Python<'_>,
    inputs: PyRef<'_, K20Inputs>,
    im: IM,
    region: Region,
) -> PyResult<GMMResult> {
    evaluate::<K20>(py, &inputs.rows, im, (region, 0.0, false))
}

/// Computes mean + standard deviations for a single site/rupture pair.
///
/// `c` must be `Coeffs::for_im(im)`; it is passed in so callers looping over
/// sites look it up once rather than per site. `backarc` is read from `row`
/// whatever the region, and the basin term applies to the basin regions
/// whenever their depth (`z1pt0` or `z2pt5`) is not NaN. `modified_sigma` is
/// the NZ NSHM2022 model, the default being the original `sqrt(tau^2 + phi^2)`.
/// A nonzero `sigma_mu_epsilon` is an error for any region but
/// [`Region::Glo`], which is the only `sigma_mu` table embedded.
pub fn compute(
    im: IM,
    c: &Coeffs,
    row: &K20Row,
    region: Region,
    sigma_mu_epsilon: f64,
    modified_sigma: bool,
) -> Result<MeanStd, GMMError> {
    if sigma_mu_epsilon != 0.0 && region != Region::Glo {
        return Err(GMMError::Unsupported(format!(
            "sigma_mu_epsilon is only supported for the global region, not {region:?}"
        )));
    }
    let c_pga = &PGA_COEFFS;
    let m_b = magnitude_break(region)[usize::from(row.slab)];
    // The per-IM break shift of interface events in Japan and South America.
    // PGA on rock and on soil keep the unshifted break, as in OpenQuake.
    let m_break = if !row.slab && matches!(region, Region::Jpn | Region::Sam) {
        m_b + c.dm_b
    } else {
        m_b
    };

    // PGA on reference rock (Vs30 = 1100 m/s, no nonlinearity), with the
    // backarc term of PGA. No basin term.
    let pga1100 =
        (mean_values(c_pga, row, region, m_b, 1100.0, 0.0) + slab_backarc(IM::PGA {}, row)?).exp();
    // PGA on soil, a floor for PGA and SA(T <= 0.1 s) so SA(T) never falls
    // below PGA.
    let pga_soil = mean_values(c_pga, row, region, m_b, row.vs30, pga1100)
        + basin_term(c_pga, region, row)
        + slab_backarc(IM::PGA {}, row)?;

    let mean_im = mean_values(c, row, region, m_break, row.vs30, pga1100)
        + basin_term(c, region, row)
        + slab_backarc(im, row)?;
    let mean = match im {
        IM::PGA {} => pga_soil,
        IM::SA { period } if period <= 0.1 => mean_im.max(pga_soil),
        _ => mean_im,
    };
    let mean = if sigma_mu_epsilon != 0.0 {
        mean + sigma_mu_epsilon * sigma_mu_table(row.slab).at(im, row.mag, row.rrup)
    } else {
        mean
    };

    let (tau, phi) = if modified_sigma {
        nonlinear_stddevs(c, im, row.vs30, pga1100)?
    } else {
        (c.tau, c.phi)
    };
    Ok(MeanStd {
        mean,
        total: tau.hypot(phi),
        inter: tau,
        intra: phi,
    })
}

/// Layer 1 verification against OpenQuake's reference tables, read from the
/// `external/oq-engine` submodule. `#[ignore]`d so a plain `cargo test` works
/// without the submodule; run them with `cargo test -- --ignored`.
///
/// - `kuehn2020/*_GLOBAL_*` (`KuehnEtAl2020SInter/SSlab`, default constructor)
///   check the shared mean, the original sigma, and `sigma_mu_epsilon = +-1`,
///   which `NZNSHM2022_KuehnEtAl2020*` with `region="GLO"` reproduces exactly
///   when no site is backarc.
/// - `kuehn2020/*_NEWZEALAND_*` (`KuehnEtAl2020*(region="NZL")`) check the
///   K_20_NZ configuration including the basin term.
/// - `nz22/kuehn2020/*_NZL_GNS_*` (`NZNSHM2022_KuehnEtAl2020*(region="NZL")`)
///   check the backarc term and the modified sigma. OpenQuake has no reference
///   tables for the global region of the NZ NSHM2022 classes, so they run the
///   NZL coefficients (the backarc and sigma code is region independent).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::oq_test::check_csv;
    use std::collections::HashMap;

    fn row(slab: bool) -> impl Fn(&HashMap<&str, &str>) -> K20Row {
        move |rec| {
            let num = |k: &str| -> f64 { rec[k].parse().unwrap() };
            K20Row {
                slab,
                mag: num("rup_mag"),
                rrup: num("dist_rrup"),
                vs30: num("site_vs30"),
                ztor: num("rup_ztor"),
                z1pt0: rec
                    .get("site_z1pt0")
                    .map_or(f64::NAN, |v| v.parse().unwrap()),
                z2pt5: rec
                    .get("site_z2pt5")
                    .map_or(f64::NAN, |v| v.parse().unwrap()),
                backarc: rec
                    .get("site_backarc")
                    .is_some_and(|v| v.parse::<f64>().unwrap() != 0.0),
            }
        }
    }

    fn check(
        file: &str,
        region: Region,
        sigma_mu_epsilon: f64,
        modified_sigma: bool,
        pick: fn(&MeanStd) -> f64,
    ) {
        check_csv(file, row(file.contains("INSLAB")), |im, row| {
            let c = Coeffs::for_im(im).unwrap();
            pick(&compute(im, &c, row, region, sigma_mu_epsilon, modified_sigma).unwrap())
        });
    }

    const TECTS: [&str; 2] = ["INTERFACE", "INSLAB"];

    #[test]
    #[ignore = "needs the external/oq-engine submodule; run with `cargo test -- --ignored`"]
    fn global_matches_openquake() {
        for tect in TECTS {
            let f = |name: &str| format!("kuehn2020/KUEHN2020_{tect}_GLOBAL_{name}.csv");
            check(&f("MEAN"), Region::Glo, 0.0, false, |r| r.mean.exp());
            check(&f("epsilon1_MEAN"), Region::Glo, 1.0, true, |r| {
                r.mean.exp()
            });
            check(&f("epsilon-1_MEAN"), Region::Glo, -1.0, true, |r| {
                r.mean.exp()
            });
            check(&f("TOTAL_STDDEV"), Region::Glo, 0.0, false, |r| r.total);
            check(&f("INTER_EVENT_STDDEV"), Region::Glo, 0.0, false, |r| {
                r.inter
            });
            check(&f("INTRA_EVENT_STDDEV"), Region::Glo, 0.0, false, |r| {
                r.intra
            });
        }
    }

    #[test]
    #[ignore = "needs the external/oq-engine submodule; run with `cargo test -- --ignored`"]
    fn new_zealand_matches_openquake() {
        for tect in TECTS {
            let f = |name: &str| format!("kuehn2020/KUEHN2020_{tect}_NEWZEALAND_{name}.csv");
            check(&f("MEAN"), Region::Nzl, 0.0, false, |r| r.mean.exp());
            check(&f("TOTAL_STDDEV"), Region::Nzl, 0.0, false, |r| r.total);
            check(&f("INTER_EVENT_STDDEV"), Region::Nzl, 0.0, false, |r| {
                r.inter
            });
            check(&f("INTRA_EVENT_STDDEV"), Region::Nzl, 0.0, false, |r| {
                r.intra
            });
        }
    }

    /// `kuehn2020/*_<REGION>_*` (`KuehnEtAl2020*(region=...)`) for the other
    /// regions: regional coefficients, magnitude breaks (with the Japan and
    /// South America `dm_b` shift) and the Taiwan (Z1.0) and Cascadia and
    /// Japan (Z2.5) basin terms.
    #[test]
    #[ignore = "needs the external/oq-engine submodule; run with `cargo test -- --ignored`"]
    fn other_regions_match_openquake() {
        for (name, region) in [
            ("ALASKA", Region::UsaAk),
            ("CASCADIA", Region::Cas),
            ("CAM", Region::Cam),
            ("JAPAN", Region::Jpn),
            ("SOUTHAMERICA", Region::Sam),
            ("TAIWAN", Region::Twn),
        ] {
            for tect in TECTS {
                let f = |stat: &str| format!("kuehn2020/KUEHN2020_{tect}_{name}_{stat}.csv");
                check(&f("MEAN"), region, 0.0, false, |r| r.mean.exp());
                check(&f("TOTAL_STDDEV"), region, 0.0, false, |r| r.total);
                check(&f("INTER_EVENT_STDDEV"), region, 0.0, false, |r| r.inter);
                check(&f("INTRA_EVENT_STDDEV"), region, 0.0, false, |r| r.intra);
            }
        }
    }

    #[test]
    #[ignore = "needs the external/oq-engine submodule; run with `cargo test -- --ignored`"]
    fn nz22_backarc_and_modified_sigma_match_openquake() {
        for tect in TECTS {
            let f = |name: &str| format!("nz22/kuehn2020/KUEHN20_{tect}_NZL_GNS_{name}.csv");
            check(&f("MEAN"), Region::Nzl, 0.0, false, |r| r.mean.exp());
            check(
                &f("TOTAL_STDDEV_ORIGINAL_SIGMA"),
                Region::Nzl,
                0.0,
                false,
                |r| r.total,
            );
            check(
                &f("TOTAL_STDDEV_MODIFIED_SIGMA"),
                Region::Nzl,
                0.0,
                true,
                |r| r.total,
            );
        }
    }
}

/// Property tests over the supported input domain. These need no external
/// data, so they run in a plain `cargo test`.
#[cfg(test)]
mod proptests {
    use super::*;
    use approx::relative_eq;
    use proptest::prelude::*;

    fn im() -> impl Strategy<Value = IM> {
        prop_oneof![
            Just(IM::PGA {}),
            Just(IM::PGV {}),
            (0.01..=10.0f64).prop_map(|period| IM::SA { period }),
        ]
    }

    fn row() -> impl Strategy<Value = K20Row> {
        (
            any::<bool>(),
            5.0..9.5f64,
            0.1..1000.0f64,
            100.0..2000.0f64,
            0.0..100.0f64,
            prop_oneof![Just(-999.0), Just(f64::NAN), 0.0..2000.0f64],
            prop_oneof![Just(-999.0), Just(f64::NAN), 0.0..10.0f64],
            any::<bool>(),
        )
            .prop_map(
                |(slab, mag, rrup, vs30, ztor, z1pt0, z2pt5, backarc)| K20Row {
                    slab,
                    mag,
                    rrup,
                    vs30,
                    ztor,
                    z1pt0,
                    z2pt5,
                    backarc: slab && backarc,
                },
            )
    }

    const REGIONS: [Region; 8] = [
        Region::Glo,
        Region::UsaAk,
        Region::Cas,
        Region::Cam,
        Region::Jpn,
        Region::Nzl,
        Region::Sam,
        Region::Twn,
    ];

    proptest! {
        #[test]
        fn outputs_are_finite_and_stddevs_consistent(
            im in im(),
            row in row(),
            region in proptest::sample::select(REGIONS.to_vec()),
            sigma_mu_epsilon in -1.2815..=1.2815f64,
            modified_sigma in any::<bool>(),
        ) {
            let eps = if region == Region::Glo { sigma_mu_epsilon } else { 0.0 };
            let c = Coeffs::for_im(im).unwrap();
            let r = compute(im, &c, &row, region, eps, modified_sigma).unwrap();
            prop_assert!(r.mean.is_finite());
            prop_assert!(r.inter > 0.0 && r.intra > 0.0);
            let (lhs, rhs) = (r.total.powi(2), r.inter.powi(2) + r.intra.powi(2));
            prop_assert!(relative_eq!(lhs, rhs, max_relative = 1e-12), "total^2 {lhs} != inter^2 + intra^2 {rhs}");
        }
    }

    #[test]
    fn sigma_mu_is_global_only() {
        let row = K20Row {
            slab: false,
            mag: 7.0,
            rrup: 50.0,
            vs30: 400.0,
            ztor: 10.0,
            z1pt0: f64::NAN,
            z2pt5: f64::NAN,
            backarc: false,
        };
        let c = Coeffs::for_im(IM::PGA {}).unwrap();
        assert!(compute(IM::PGA {}, &c, &row, Region::Glo, 1.0, false).is_ok());
        assert!(compute(IM::PGA {}, &c, &row, Region::Sam, 1.0, false).is_err());
    }

    #[test]
    fn sigma_mu_is_constant_outside_the_tables() {
        let t = sigma_mu_table(false);
        for im in [IM::PGA {}, IM::PGV {}, IM::SA { period: 1.0 }] {
            assert_eq!(t.at(im, 20.0, 5000.0), t.at(im, 9.5, 1000.0));
            assert_eq!(t.at(im, 1.0, 0.1), t.at(im, 4.0, 10.0));
        }
        assert_eq!(
            t.at(IM::SA { period: 100.0 }, 6.0, 50.0),
            t.at(IM::SA { period: 10.0 }, 6.0, 50.0)
        );
    }
}
