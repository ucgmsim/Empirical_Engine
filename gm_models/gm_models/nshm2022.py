"""NZ NSHM 2022 ground motion characterisation model (GMCM) logic tree.

Weights from Bradley et al. (2024), as in `oq_wrapper`'s
``gmm_logic_tree_configs/nshm_2022_config.yaml``: each model's weight is split
0.3 / 0.4 / 0.3 over its LOWER / CENTRAL / UPPER epistemic branches. Every
model runs in its default region (see `Model.regions`), which is the region
the NZ NSHM 2022 uses.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from . import constants
from .logic_tree import LogicTree, LogicTreeArrays, ModelBranch
from .models import (
    A_22,
    AG_20,
    ASK_14,
    BSSA_14,
    CB_14,
    CY_14,
    K_20,
    P_21,
    S_22,
    Br_13,
    Model,
)

BRANCH_WEIGHTS = constants.EPISTEMIC_WEIGHTS

# Crustal: A_22 and S_22, plus the four NGA-West2 models and Br_13 sharing 0.33.
_CRUSTAL_MODELS = {
    A_22: 0.28,
    S_22: 0.39,
    **dict.fromkeys((ASK_14, CY_14, CB_14, BSSA_14, Br_13), 0.33 * 0.2),
}

# Model -> model weight, per tectonic type.
MODELS: dict[constants.TectType, dict[Model, float]] = {
    constants.TectType.ACTIVE_SHALLOW: _CRUSTAL_MODELS,
    constants.TectType.VOLCANIC: _CRUSTAL_MODELS,
    constants.TectType.SUBDUCTION_INTERFACE: {
        A_22: 0.27,
        AG_20: 0.25,
        K_20: 0.24,
        P_21: 0.24,
    },
    constants.TectType.SUBDUCTION_SLAB: {
        A_22: 0.28,
        AG_20: 0.25,
        K_20: 0.24,
        P_21: 0.23,
    },
}


NSHM2022 = LogicTree(
    "NSHM2022",
    {
        tect_type: [ModelBranch(model, weight) for model, weight in models.items()]
        for tect_type, models in MODELS.items()
    },
    BRANCH_WEIGHTS,
)


def run_nshm2022(
    tect_type: constants.TectType,
    rupture_df: pd.DataFrame,
    im: str,
    periods: Sequence[float] | np.ndarray | None = None,
) -> xr.Dataset:
    """Run the NZ NSHM 2022 GMCM logic tree, `NSHM2022`.

    Parameters
    ----------
    tect_type : TectType
        Tectonic type.
    rupture_df : pd.DataFrame
        Rupture/site dataframe, with the columns every model of `tect_type`
        needs (the parameters of its inputs constructors, see `Model`).
    im : str
        Intensity measure, one of `NSHM2022.ims`.
    periods : Sequence[float] or np.ndarray, optional
        Periods to compute, required if `im` is ``"pSA"``.

    Returns
    -------
    xr.Dataset
        The mixture of the branches and the per-branch values, see
        `LogicTree.run`.
    """
    return NSHM2022.run(tect_type, rupture_df, im, periods)


def run_nshm2022_arrays(
    tect_type: constants.TectType,
    inputs: Mapping[str, npt.ArrayLike],
    im: str,
    periods: Sequence[float] | np.ndarray | None = None,
) -> LogicTreeArrays:
    """Run every branch of `NSHM2022` on named input arrays.

    The array form of `run_nshm2022`'s ``branch_ln_mean`` and
    ``branch_std_total``, for PSHA engines: no dataframe or Dataset is built
    and the Rust models run with the GIL released, so threads can call it
    concurrently. See `LogicTree.run_arrays`.

    Parameters
    ----------
    tect_type : TectType
        Tectonic type.
    inputs : Mapping[str, npt.ArrayLike]
        Column name -> 1-D array, one value per rupture-site pair, with the
        columns every model of `tect_type` needs (as `run_nshm2022`'s
        dataframe columns, Z1.0 and Z2.5 in km).
    im : str
        Intensity measure, one of `NSHM2022.ims`.
    periods : Sequence[float] or np.ndarray, optional
        Periods to compute, required if `im` is ``"pSA"``.

    Returns
    -------
    LogicTreeArrays
        Branch ``ln_mean`` and ``std_total`` of shape ``(branch, period, n)``
        (``(branch, n)`` for PGA), C-contiguous float64, and the branch
        ``weight`` (summing to 1), ``model``, ``epistemic_branch`` and
        ``region``.
    """
    return NSHM2022.run_arrays(tect_type, inputs, im, periods)
