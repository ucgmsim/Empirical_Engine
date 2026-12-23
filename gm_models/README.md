# gm_models

Native (Rust) reimplementations of empirical ground motion models, for use alongside [`oq_wrapper`](../oq_wrapper). Model math and the input columns live in Rust (`src-rust/`, one module per model built on `src-rust/gmm.rs`); input validation, epistemic-branch handling, and result assembly are shared in Python (`gm_models/models.py`).

## Usage

```python
import gm_models as gmm

ds = gmm.P_21.run(
    gmm.constants.TectType.SUBDUCTION_INTERFACE, rupture_df, "pSA", periods=[0.1, 1.0]
)
```

Every model is a `gmm.Model` (`gmm.P_21`, `gmm.ASK_14`, ...) whose `run` takes the tectonic type, a rupture/site dataframe (OpenQuake column names, Z1.0 and Z2.5 in km, as for `oq_wrapper.run_gmm`) and the IM, and returns an `xarray.Dataset` (see below). Models with epistemic branches take `epistemic_branch=`, the NZ NSHM2022 ones `modified_sigma=`, models with regional terms `region=` (see [Regions](#regions)), and passing an argument a model does not have is an error.

The columns a model needs are the parameter names of its Rust inputs constructor for the tectonic type, e.g. `inspect.signature(gmm.P_21.inputs[TectType.SUBDUCTION_SLAB])`, and a missing one is reported by name. Optional columns: `vs30measured`, `is_aftershock` (default False), `xvf` (default 0) and `z2pt5` (default NaN, no basin term; required by K_20_NZ in its CAS and JPN regions).

For callers that hold the inputs as arrays (e.g. a PSHA engine), `Model.run_arrays` takes the same arguments with a mapping of named 1-D arrays (the column names, Z1.0 and Z2.5 in km) in place of the dataframe, and returns a `gmm.ModelArrays` of `ln_mean`, `std_total`, `std_inter` and `std_intra`, each C-contiguous float64 of shape `(period, n)` for pSA (`(frequency, n)` for EAS, `(n,)` otherwise). It applies the same checks and defaults and gives the same values as `run`, which is a thin dataframe wrapper around it. The Rust models release the GIL while they run, so threads can call either concurrently.

Tectonic types (`gmm.constants.TectType`) are `ACTIVE_SHALLOW`, `VOLCANIC`, `SUBDUCTION_INTERFACE`, `SUBDUCTION_SLAB` and `STABLE_CONTINENTAL`. No model supports `STABLE_CONTINENTAL` yet. The values are stored as text elsewhere (e.g. `imdb`'s `tect_type` column), so they never change.

## Models

Each model is a **New Zealand** model (fitted to, or adjusted for, New Zealand data: A_22, S_22, Br_13, and the NZ NSHM2022 modifications K_20, P_21 and AG_20 with their backarc term and modified sigma), a **regional** model of another region (fixed to California, Cascadia or Europe), or a **global** model, as below. A model with a `region=` parameter is global or regional depending on the region.

- **K_20**: NZ NSHM2022 modification of Kuehn et al. (2020), subduction interface/slab (backarc term, modified sigma, epistemic branches). New Zealand model; region `GLO` by default, any K_20 region (epistemic branches only in `GLO`).
- **K_20_NZ**: Kuehn et al. (2020) NGA-Subduction model with regional coefficients and basin term. Region `NZL` by default, any K_20 region.
- **P_20**: Parker et al. (2020) NGA-Subduction global model, subduction interface/slab, no regional adjustments.
- **P_21**: NZ NSHM2022 modification of Parker et al. (2020), global (GLO) region, the subduction interface/slab model used in NZ's NSHM2022 logic tree.
- **AG_20**: NZ NSHM2022 modification of Abrahamson and Gulerce (2020), global (GLO) region with the slab backarc term and epistemic branches.
- **AG_20_NZ**: Abrahamson and Gulerce (2020) with the New Zealand (NZL) regional adjustment, no backarc term.
- **A_22**: Atkinson (2022) NZ NSHM backbone model for active shallow crust (and volcanic), subduction interface and slab, with the NSHM2022 modified sigma.
- **S_22**: Stafford (2022) NZ NSHM backbone model (modified Chiou and Youngs 2014) for active shallow crust (and volcanic).
- **ASK_14**: Abrahamson, Silva and Kamai (2014) NGA-West2, default California model for mainshocks (no aftershock or regional terms), active shallow and volcanic.
- **BSSA_14**: Boore, Stewart, Seyhan and Atkinson (2014) NGA-West2 without basin term, active shallow and volcanic. Global by default (`GLO`), or the China/Turkey (`CHN_TUR`) or Italy/Japan (`ITA_JPN`) anelastic attenuation.
- **CY_14**: Chiou and Youngs (2014) NGA-West2, default OpenQuake configuration (California region, hanging-wall term on), for active shallow and volcanic.
- **Br_13**: Bradley (2013) New Zealand active shallow crust model (`Bradley2013`, and `Bradley2013Volc` for volcanic), PGA and SA.
- **CB_14**: Campbell and Bozorgnia (2014) NGA-West2, with estimated rupture width and OpenQuake's `sigma_mu_epsilon` epistemic branches (active shallow and volcanic).
- **CB_10**: Campbell and Bozorgnia (2008) NGA with the 2010 CAV model (active shallow; PGA, PGV, CAV, SA).
- **ZA_06**: Zhao et al. (2006), active shallow crust, subduction interface and slab.
- **A_18**: Abrahamson et al. (2018) update of the BC Hydro subduction model (Cascadia adjustment, central branch), interface and slab.
- **AS_16**: Afshari and Stewart (2016) significant durations (`Ds575`, `Ds595`, `Ds2080`) for active shallow crust, California basin model.
- **BA_18**: Bayless and Abrahamson (2018) effective amplitude spectrum (`EAS`, `frequencies=`) for active shallow crust. Above the 24 Hz regression limit it follows the paper rather than OpenQuake, whose total sigma there reads placeholder coefficients (see `src-rust/ba18.rs`).
- **BCH_16**: BC Hydro (Abrahamson et al. 2016) with the ESHM20 theta6 calibration and the "Step" forearc/backarc taper, interface and slab.

Models with no fixed region (global models): P_20, CB_14, CB_10, ZA_06, AS_16 and BA_18, and BSSA_14 in its default region. Models fixed to a region other than New Zealand: ASK_14 and CY_14 (California), A_18 (Cascadia adjustment) and BCH_16 (ESHM20 calibration, Europe).

## Regions

A model with regional terms has `Model.regions`, keyed by the region codes of its publication (OpenQuake's where it has them), and a `default_region`: the one `oq_wrapper` and the NZ NSHM 2022 logic tree use, so a run without `region=` is unchanged. Region codes are per model, because the publications divide the world differently (Kuehn et al. 2020 has one South America region, Parker et al. 2020 two). The region a model ran in is the `region` attribute of its result.

| Model | Regions (default first) | Regional terms |
|---|---|---|
| K_20, K_20_NZ | `GLO` (K_20), `NZL` (K_20_NZ), `USA-AK`, `CAS`, `CAM`, `JPN`, `SAM`, `TWN` | c1, c6, c7, magnitude break, basin term (Z1.0 for NZL and TWN, Z2.5 for CAS and JPN; K_20 has none) |
| BSSA_14 | `GLO`, `CHN_TUR`, `ITA_JPN` | anelastic attenuation Dc3 |

Models with regional terms in their publication but no `region=` yet: P_20 and P_21 (Parker et al. 2020: Alaska, Aleutian, Cascadia, Central America, Japan, South America, Taiwan), AG_20 (other than `AG_20_NZ`), ASK_14, CY_14 and CB_14 (Japan, China, Taiwan, Italy, Wenchuan terms) and A_18. Their region is fixed as listed above.

## Logic trees

A `gmm.LogicTree` holds, per tectonic type, weighted models (`gmm.ModelBranch(model, weight, region=None, label=None)`) and the weights of the epistemic branches. `LogicTree.run` runs every branch and combines them as a mixture, as `oq_wrapper.run_gmm_logic_tree` does. It returns the combined `ln_mean` and `std_total`, plus every branch's values along a `branch` dimension (coordinates `model`, the branch label, and `epistemic_branch`, both indexed, then `region` and `weight`).

`gmm.NSHM2022` is the NZ NSHM 2022 GMCM logic tree (Bradley et al. 2024), for the IMs all its models accept (`gmm.NSHM2022.ims`: PGA and pSA), with the same models, weights and mixture combination as `oq_wrapper.run_gmm_logic_tree`, and `gmm.run_nshm2022` runs it. `gmm.LOGIC_TREES` holds the logic trees by name; NSHM2022 is the only one.

`LogicTree.run_arrays` and `gmm.run_nshm2022_arrays` are the array form of the branch values, for PSHA engines that evaluate the tree on many batches of rupture-site pairs, possibly from a thread pool. They build no dataframe or Dataset and leave the branches uncombined:

```python
result = gmm.run_nshm2022_arrays(tect_type, {"mag": mag, "rrup": rrup, ...}, "pSA", periods)
result.ln_mean    # (branch, period, n), C-contiguous float64; (branch, n) for PGA
result.std_total  # same shape
result.weight     # (branch,), summing to 1
result.model, result.epistemic_branch, result.region  # branch labels
```

The values equal `run_nshm2022`'s `branch_ln_mean` and `branch_std_total` exactly (`run` is built on the same path), with the branches in the same order.

## Examples

`examples/run_model.py` runs a single model (Br_13) and `examples/run_logic_tree.py` the NSHM 2022 logic tree per tectonic type, both on the NZGMDB records in `oq_wrapper`'s benchmark data.

## Licence

Unlike the rest of this repository (MIT), `gm_models` is licensed under the GNU Affero General Public License v3.0 or later (see [`LICENSE`](LICENSE)). The models are transcribed from OpenQuake's `openquake.hazardlib` (Copyright (C) GEM Foundation, AGPL-3.0-or-later) and modified, so this package is a derivative work of OpenQuake.

## Verification

Two layers:

1. **OpenQuake verification** (`cargo test -- --ignored`): compares directly against OpenQuake's (`openquake.hazardlib`) own independently-sourced reference tables, read from the `external/oq-engine` git submodule (`git submodule update --init external/oq-engine`), which pins the oq-engine commit. The tests are `#[ignore]`d so a plain `cargo test` works without the submodule. CI runs them in `openquake-verification.yml`; `openquake-data-drift.yml` checks weekly whether the reference data changed on oq-engine master and opens an issue if so.
2. **oq_wrapper benchmark parity** (`pytest tests/`): compares the values of the full Python-facing output against `oq_wrapper`'s existing benchmark parquet fixtures. The output format differs on purpose: models return an `xarray.Dataset` (variables `ln_mean`, `std_total`, `std_inter`, `std_intra`, with a numeric `period` dimension for pSA and `frequency` for EAS) rather than `oq_wrapper`'s flat DataFrame with `pSA_{period}_std_Total`-style columns.

Where OpenQuake's own tests only match a reference table loosely (the tables come from the model authors' original code, rounded), the Rust test uses OpenQuake's tolerance instead of the default 0.1%: BSSA_14 (2% mean, 1% sigma), ZA_06 (0.4% mean), A_22 (0.5% mean), AS_16 (3% mean) and BA_18 (0.8% mean). The exact comparison for every model is the oq_wrapper benchmark parity (layer 2).

SA periods outside a model's coefficient table are an error; only ZA_06 has an opt-in `extrapolate` option (`oq_wrapper`'s constant-displacement extrapolation above 5 s, off by default).

A plain `cargo test` also runs property tests (`proptest`) over the supported input domain, which need no external data.

Coefficient tables in `data/` are exported from OpenQuake with `scripts/export_coeffs.py` and compiled in by `build.rs`.

## Benchmarks

`cargo bench` runs the criterion benchmarks in `benches/` and writes an HTML report to `target/criterion/report/index.html`. `cargo bench -- --profile-time 5` also writes flamegraphs (via `pprof`).

## Building

```sh
uv sync --extra test   # builds the Rust extension via setuptools-rust
git submodule update --init external/oq-engine
cargo test -- --ignored   # Layer 1
uv run --extra test pytest tests -v   # Layer 2
```
