"""NZ NSHM 2022 ground motion characterisation model (GMCM) logic tree.

Weights from Bradley et al. (2024), as in `oq_wrapper`'s
``gmm_logic_tree_configs/nshm_2022_config.yaml``: each model's weight is split
0.3 / 0.4 / 0.3 over its LOWER / CENTRAL / UPPER epistemic branches. Every
model runs in its default region (see `Model.regions`), which is the region
the NZ NSHM 2022 uses.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr

from . import constants
from .logic_tree import LogicTree, ModelBranch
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

BRANCH_WEIGHTS = {
    constants.EpistemicBranch.LOWER: 0.3,
    constants.EpistemicBranch.CENTRAL: 0.4,
    constants.EpistemicBranch.UPPER: 0.3,
}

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
    ims=frozenset({"pSA"}),
)


def run_nshm2022(
    tect_type: constants.TectType,
    rupture_df: pd.DataFrame,
    im: str,
    periods: Sequence[float] | np.ndarray,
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
        Intensity measure, only ``"pSA"`` (the logic tree defines no other).
    periods : Sequence[float] or np.ndarray
        Periods to compute.

    Returns
    -------
    xr.Dataset
        The mixture of the branches and the per-branch values, see
        `LogicTree.run`.
    """
    return NSHM2022.run(tect_type, rupture_df, im, periods)
