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
