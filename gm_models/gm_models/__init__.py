"""Native (Rust) reimplementations of empirical ground motion models."""

from . import constants
from .logic_tree import LogicTree, LogicTreeArrays, ModelBranch
from .models import (
    A_18,
    A_22,
    AG_20,
    AG_20_NZ,
    AS_16,
    ASK_14,
    BA_18,
    BCH_16,
    BSSA_14,
    CB_10,
    CB_14,
    CY_14,
    K_20,
    K_20_NZ,
    P_20,
    P_21,
    S_22,
    ZA_06,
    Br_13,
    Model,
    ModelArrays,
)
from .nshm2022 import NSHM2022, run_nshm2022, run_nshm2022_arrays

# Logic trees by name. Only the NZ NSHM 2022 one is defined.
LOGIC_TREES: dict[str, LogicTree] = {NSHM2022.name: NSHM2022}

__all__ = [
    "AG_20",
    "AG_20_NZ",
    "ASK_14",
    "AS_16",
    "A_18",
    "A_22",
    "BA_18",
    "BCH_16",
    "BSSA_14",
    "CB_10",
    "CB_14",
    "CY_14",
    "K_20",
    "K_20_NZ",
    "LOGIC_TREES",
    "NSHM2022",
    "P_20",
    "P_21",
    "S_22",
    "ZA_06",
    "Br_13",
    "LogicTree",
    "LogicTreeArrays",
    "Model",
    "ModelArrays",
    "ModelBranch",
    "constants",
    "run_nshm2022",
    "run_nshm2022_arrays",
]
