"""Argument handling shared by every model (`gm_models.Model.run`)."""

import numpy as np
import pandas as pd
import pytest

import gm_models as gmm

INTERFACE = gmm.constants.TectType.SUBDUCTION_INTERFACE
RUPTURES = pd.DataFrame(
    {"mag": [7.0, 8.0], "rrup": [50.0, 100.0], "vs30": [400.0, 760.0]}
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epistemic_branch": gmm.constants.EpistemicBranch.UPPER},
        {"modified_sigma": False},
        {"extrapolate": True},
    ],
)
def test_rejects_arguments_the_model_does_not_take(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="has no"):
        gmm.A_18.run(INTERFACE, RUPTURES, "PGA", **kwargs)


def test_reports_missing_columns_and_unsupported_tect_types() -> None:
    with pytest.raises(ValueError, match="missing required columns: \\['vs30'\\]"):
        gmm.A_18.run(INTERFACE, RUPTURES.drop(columns="vs30"), "PGA")
    with pytest.raises(ValueError, match="tectonic type"):
        gmm.A_18.run(gmm.constants.TectType.ACTIVE_SHALLOW, RUPTURES, "PGA")


def test_periods_may_be_a_numpy_array() -> None:
    ds = gmm.A_18.run(INTERFACE, RUPTURES, "pSA", np.array([0.1, 1.0]))
    assert ds["ln_mean"].shape == (2, 2)


# One rupture-site pair with every column any model takes (z1pt0 in km).
ALL_COLUMNS = pd.DataFrame(
    {
        "mag": [6.5],
        "rake": [0.0],
        "dip": [45.0],
        "ztor": [5.0],
        "zbot": [20.0],
        "rrup": [30.0],
        "rjb": [28.0],
        "rx": [10.0],
        "ry0": [0.0],
        "vs30": [400.0],
        "z1pt0": [0.3],
        "z2pt5": [1.5],
        "hypo_depth": [10.0],
        "width": [15.0],
        "backarc": [False],
        "rhypo": [32.0],
        "rvolc": [0.0],
    }
)
ALL_IMS = ["PGA", "PGV", "pSA", "CAV", "Ds575", "Ds595", "Ds2080", "EAS"]


@pytest.mark.parametrize(
    "model",
    [model for model in vars(gmm.models).values() if isinstance(model, gmm.Model)],
    ids=lambda model: model.name,
)
def test_ims_are_the_ims_the_model_accepts(model: gmm.Model) -> None:
    accepted = set()
    for tect_type in model.inputs:
        for im in ALL_IMS:
            try:
                model.run(tect_type, ALL_COLUMNS, im, [1.0], frequencies=[1.0])
            except ValueError:
                continue
            accepted.add(im)
    assert accepted == model.ims


SLAB = gmm.constants.TectType.SUBDUCTION_SLAB
SLAB_RUPTURES = RUPTURES.assign(
    hypo_depth=[40.0, 80.0], backarc=[True, False], ztor=[30.0, 60.0], z1pt0=[0.1, 0.5]
)


@pytest.mark.parametrize(
    ("model", "tect_type", "im", "periods", "kwargs"),
    [
        # Asymmetric epistemic branch and modified sigma.
        (
            gmm.A_22,
            gmm.constants.TectType.ACTIVE_SHALLOW,
            "pSA",
            [0.1, 1.0],
            {
                "epistemic_branch": gmm.constants.EpistemicBranch.UPPER,
                "modified_sigma": False,
            },
        ),
        # Boolean input (backarc) and sigma_mu_epsilon branch.
        (
            gmm.P_21,
            SLAB,
            "PGA",
            None,
            {"epistemic_branch": gmm.constants.EpistemicBranch.LOWER},
        ),
        # Z1.0 in km, converted to metres, and a region.
        (gmm.K_20_NZ, SLAB, "pSA", [0.5], {"region": "TWN"}),
        # Model option.
        (gmm.ZA_06, SLAB, "pSA", [1.0, 6.0], {"extrapolate": True}),
    ],
)
def test_run_arrays_matches_run(
    model: gmm.Model,
    tect_type: gmm.constants.TectType,
    im: str,
    periods: list[float] | None,
    kwargs: dict,
) -> None:
    ds = model.run(tect_type, SLAB_RUPTURES, im, periods, **kwargs)
    inputs = {str(name): column.to_numpy() for name, column in SLAB_RUPTURES.items()}
    result = model.run_arrays(tect_type, inputs, im, periods, **kwargs)
    for var in ("ln_mean", "std_total", "std_inter", "std_intra"):
        array = getattr(result, var)
        assert array.flags.c_contiguous
        expected = ds[var] if periods is None else ds[var].transpose("period", ...)
        np.testing.assert_array_equal(array, expected.values)


def test_run_arrays_reports_missing_inputs() -> None:
    inputs = {"mag": np.array([7.0]), "rrup": np.array([50.0])}
    with pytest.raises(ValueError, match="missing required columns: \\['vs30'\\]"):
        gmm.A_18.run_arrays(INTERFACE, inputs, "PGA")
