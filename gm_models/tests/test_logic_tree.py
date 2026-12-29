"""`gm_models.LogicTree`: a tree defined here, and its validation.

The tree in this module is a test fixture, not a recommended logic tree for
any region: its models and weights are arbitrary.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import gm_models as gmm

INTERFACE = gmm.constants.TectType.SUBDUCTION_INTERFACE
EPISTEMIC = gmm.constants.EpistemicBranch
RUPTURES = pd.DataFrame(
    {
        "mag": [7.0, 8.5, 9.0],
        "rrup": [50.0, 150.0, 30.0],
        "vs30": [400.0, 760.0, 250.0],
        "ztor": [10.0, 20.0, 5.0],
        "z1pt0": [0.3, 0.1, 0.5],
    }
)
PERIODS = [0.1, 1.0, 3.0]

# Arbitrary test-only tree: the same model in two regions, a model with
# epistemic branches and one without.
TEST_TREE = gmm.LogicTree(
    "TEST_ONLY",
    {
        INTERFACE: [
            gmm.ModelBranch(gmm.K_20_NZ, 0.25, region="SAM", label="K_20_SAM"),
            gmm.ModelBranch(gmm.K_20_NZ, 0.25, label="K_20_NZL"),
            gmm.ModelBranch(gmm.AG_20, 0.2),
            gmm.ModelBranch(gmm.P_20, 0.3),
        ]
    },
    {EPISTEMIC.LOWER: 0.2, EPISTEMIC.CENTRAL: 0.6, EPISTEMIC.UPPER: 0.2},
)


def test_runs_a_tree_defined_here() -> None:
    ds = TEST_TREE.run(INTERFACE, RUPTURES, "pSA", PERIODS)
    assert ds.attrs == {"model": "TEST_ONLY", "tect_type": str(INTERFACE)}
    assert list(ds["model"].values) == ["K_20_SAM", "K_20_NZL", *["AG_20"] * 3, "P_20"]
    # AG_20 and P_20 have no region parameter (yet).
    assert list(ds["region"].values) == ["SAM", "NZL", "", "", "", ""]
    assert ds["weight"].sum() == pytest.approx(1)
    assert ds["weight"].sel(model="AG_20", epistemic_branch="UPPER") == pytest.approx(
        0.2 * 0.2
    )

    # Each branch is its model run on its own.
    sam = gmm.K_20_NZ.run(INTERFACE, RUPTURES, "pSA", PERIODS, region="SAM")
    xr.testing.assert_allclose(
        ds["branch_ln_mean"]
        .sel(model="K_20_SAM", epistemic_branch="CENTRAL")
        .drop_vars(["branch", "model", "epistemic_branch", "region", "weight"]),
        sam["ln_mean"],
    )

    # The mixture of the branches, computed directly.
    w = ds["weight"].values[:, None, None]
    mu = ds["branch_ln_mean"].values
    sigma = ds["branch_std_total"].values
    ln_mean = (w * mu).sum(0)
    np.testing.assert_allclose(ds["ln_mean"].values, ln_mean)
    np.testing.assert_allclose(
        ds["std_total"].values, np.sqrt((w * (sigma**2 + (mu - ln_mean) ** 2)).sum(0))
    )


def test_period_range_is_the_intersection_of_its_models() -> None:
    tree = gmm.LogicTree(
        "TEST_ONLY",
        {INTERFACE: [gmm.ModelBranch(gmm.ZA_06, 0.5), gmm.ModelBranch(gmm.P_20, 0.5)]},
    )
    assert gmm.ZA_06.period_range(INTERFACE) == (0.01, 5)
    assert gmm.P_20.period_range(INTERFACE) == (0.01, 10)
    assert tree.period_range(INTERFACE) == (0.01, 5)


def test_nshm2022_is_a_logic_tree() -> None:
    assert gmm.LOGIC_TREES["NSHM2022"] is gmm.NSHM2022
    # A_22, S_22 and AG_20 have no PGV.
    assert gmm.NSHM2022.ims == {"PGA", "pSA"}
    with pytest.raises(ValueError, match="only defines \\['PGA', 'pSA'\\], not PGV"):
        gmm.run_nshm2022(INTERFACE, RUPTURES, "PGV", PERIODS)
    with pytest.raises(ValueError, match="does not support tectonic type"):
        gmm.NSHM2022.run(
            gmm.constants.TectType.STABLE_CONTINENTAL, RUPTURES, "pSA", PERIODS
        )


@pytest.mark.parametrize(
    ("branches", "match"),
    [
        ([gmm.ModelBranch(gmm.P_20, 0.5)], "weights do not sum to 1"),
        (
            [gmm.ModelBranch(gmm.P_20, 0.5), gmm.ModelBranch(gmm.P_20, 0.5)],
            "duplicate labels",
        ),
        ([gmm.ModelBranch(gmm.K_20, 1, region="XYZ")], "has no region 'XYZ'"),
        ([gmm.ModelBranch(gmm.P_20, 1, region="GLO")], "has no region 'GLO'"),
        ([gmm.ModelBranch(gmm.S_22, 1)], "does not support"),
    ],
)
def test_rejects_invalid_trees(branches: list[gmm.ModelBranch], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gmm.LogicTree("BAD", {INTERFACE: branches})


def test_rejects_epistemic_weights_not_summing_to_one() -> None:
    with pytest.raises(ValueError, match="epistemic weights"):
        gmm.LogicTree(
            "BAD",
            {INTERFACE: [gmm.ModelBranch(gmm.P_20, 1)]},
            {EPISTEMIC.CENTRAL: 0.5},
        )
