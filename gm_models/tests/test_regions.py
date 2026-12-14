"""Region handling of `gm_models.Model` (the regional values themselves are
checked against OpenQuake in the Rust tests)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import gm_models as gmm

INTERFACE = gmm.constants.TectType.SUBDUCTION_INTERFACE
CRUSTAL = gmm.constants.TectType.ACTIVE_SHALLOW
SUBDUCTION = pd.DataFrame(
    {
        "mag": [7.0, 8.5],
        "rrup": [50.0, 150.0],
        "vs30": [400.0, 760.0],
        "ztor": [10.0, 20.0],
        "z1pt0": [0.3, 0.1],
        "z2pt5": [2.0, 1.0],
    }
)
CRUST = pd.DataFrame(
    {
        "mag": [6.0, 7.0],
        "rake": [90.0, 0.0],
        "rjb": [20.0, 150.0],
        "rrup": [21.0, 150.5],
        "vs30": [400.0, 760.0],
    }
)


def test_default_region_is_the_previous_configuration() -> None:
    default = gmm.K_20_NZ.run(INTERFACE, SUBDUCTION, "pSA", [0.1, 1.0])
    nzl = gmm.K_20_NZ.run(INTERFACE, SUBDUCTION, "pSA", [0.1, 1.0], region="NZL")
    xr.testing.assert_identical(default, nzl)
    assert default.attrs["region"] == "NZL"
    assert gmm.K_20.run(INTERFACE, SUBDUCTION, "PGA").attrs["region"] == "GLO"
    assert gmm.BSSA_14.run(CRUSTAL, CRUST, "PGA").attrs["region"] == "GLO"


@pytest.mark.parametrize("region", sorted(set(gmm.models.K20_REGIONS) - {"NZL"}))
def test_k20_regions_differ_from_new_zealand(region: str) -> None:
    nzl = gmm.K_20_NZ.run(INTERFACE, SUBDUCTION, "pSA", [1.0])
    other = gmm.K_20_NZ.run(INTERFACE, SUBDUCTION, "pSA", [1.0], region=region)
    assert other.attrs["region"] == region
    assert np.isfinite(other["ln_mean"]).all()
    assert not np.allclose(nzl["ln_mean"], other["ln_mean"])


def test_bssa14_low_q_region_attenuates_faster() -> None:
    glo = gmm.BSSA_14.run(CRUSTAL, CRUST, "PGA")
    ita_jpn = gmm.BSSA_14.run(CRUSTAL, CRUST, "PGA", region="ITA_JPN")
    chn_tur = gmm.BSSA_14.run(CRUSTAL, CRUST, "PGA", region="CHN_TUR")
    # Dc3 < 0 for Italy/Japan and > 0 for China/Turkey at PGA, so more and less
    # anelastic attenuation than the global model, more so further away.
    assert (ita_jpn["ln_mean"] < glo["ln_mean"]).all()
    assert (chn_tur["ln_mean"] > glo["ln_mean"]).all()
    gap = glo["ln_mean"] - ita_jpn["ln_mean"]
    assert gap[1] > gap[0]


def test_z2pt5_is_required_in_its_basin_regions_only() -> None:
    no_z2pt5 = SUBDUCTION.drop(columns="z2pt5")
    gmm.K_20_NZ.run(INTERFACE, no_z2pt5, "PGA", region="SAM")
    with pytest.raises(ValueError, match="missing required columns: \\['z2pt5'\\]"):
        gmm.K_20_NZ.run(INTERFACE, no_z2pt5, "PGA", region="CAS")
    # Infer-from-vs30 depths (-999) give the zero-anomaly basin term.
    gmm.K_20_NZ.run(INTERFACE, SUBDUCTION.assign(z2pt5=-999.0), "PGA", region="JPN")


def test_z2pt5_stays_required_where_it_was() -> None:
    rup = pd.DataFrame(
        {
            "mag": [6.0],
            "rake": [0.0],
            "dip": [90.0],
            "ztor": [0.0],
            "rrup": [20.0],
            "rjb": [20.0],
            "rx": [20.0],
            "hypo_depth": [10.0],
            "vs30": [400.0],
            "z1pt0": [0.3],
        }
    )
    with pytest.raises(ValueError, match="'z2pt5'"):
        gmm.CB_14.run(CRUSTAL, rup, "PGA")


def test_rejects_unknown_and_inapplicable_regions() -> None:
    with pytest.raises(ValueError, match="has no region 'XYZ'"):
        gmm.K_20.run(INTERFACE, SUBDUCTION, "PGA", region="XYZ")
    with pytest.raises(ValueError, match="has no regions"):
        gmm.P_21.run(INTERFACE, SUBDUCTION, "PGA", region="GLO")


def test_k20_epistemic_branches_are_global_only() -> None:
    gmm.K_20.run(INTERFACE, SUBDUCTION, "PGA", region="SAM")
    with pytest.raises(ValueError, match="only supported for the global region"):
        gmm.K_20.run(
            INTERFACE,
            SUBDUCTION,
            "PGA",
            region="SAM",
            epistemic_branch=gmm.constants.EpistemicBranch.UPPER,
        )


def test_model_checks_its_region_fields() -> None:
    with pytest.raises(ValueError, match="default_region"):
        gmm.Model(
            "X", gmm.K_20.core, gmm.K_20.inputs, gmm.K_20.ims, regions={"GLO": None}
        )
    with pytest.raises(ValueError, match="has no regions \\['NZL'\\]"):
        gmm.Model(
            "X",
            gmm.K_20.core,
            gmm.K_20.inputs,
            gmm.K_20.ims,
            regions={"GLO": None},
            default_region="GLO",
            region_columns={"NZL": frozenset({"z1pt0"})},
        )


def test_no_model_supports_stable_continental_yet() -> None:
    stable = gmm.constants.TectType.STABLE_CONTINENTAL
    with pytest.raises(ValueError, match="does not support tectonic type"):
        gmm.BSSA_14.run(stable, CRUST, "PGA")
