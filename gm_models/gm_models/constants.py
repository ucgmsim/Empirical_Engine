"""Constants shared across the ground motion models."""

from enum import StrEnum

from . import _core


class TectType(StrEnum):
    """Tectonic type.

    The values are stored as text by other packages (e.g. the ``tect_type``
    column of ``imdb``), so a value must never change. ``STABLE_CONTINENTAL``
    (stable continental regions, OpenQuake's "Stable Shallow Crust") has no
    model yet: every `gm_models.Model` rejects it.
    """

    ACTIVE_SHALLOW = "ACTIVE_SHALLOW"
    VOLCANIC = "VOLCANIC"
    SUBDUCTION_INTERFACE = "SUBDUCTION_INTERFACE"
    SUBDUCTION_SLAB = "SUBDUCTION_SLAB"
    STABLE_CONTINENTAL = "STABLE_CONTINENTAL"


class EpistemicBranch(StrEnum):
    """Epistemic uncertainty branch, mirroring `oq_wrapper.constants.EpistemicBranch`."""

    LOWER = "LOWER"
    CENTRAL = "CENTRAL"
    UPPER = "UPPER"


# `sigma_mu_epsilon` per branch, shared by every model that has it. Matches
# oq_wrapper.constants.GMM_EPISTEMIC_BRANCH_KWARGS_MAPPING, where CENTRAL is
# omitted and so takes OpenQuake's default of 0.
SIGMA_MU_EPSILON = {
    EpistemicBranch.LOWER: -1.2815,
    EpistemicBranch.CENTRAL: 0.0,
    EpistemicBranch.UPPER: 1.2815,
}

# Weight of each epistemic branch in the NZ NSHM 2022 logic tree (Bradley et
# al. 2024), the default of `gm_models.LogicTree.epistemic_weights`.
EPISTEMIC_WEIGHTS = {
    EpistemicBranch.LOWER: 0.3,
    EpistemicBranch.CENTRAL: 0.4,
    EpistemicBranch.UPPER: 0.3,
}

# Epistemic branch -> Rust branch, for the models with asymmetric branches
# (A_22, S_22) rather than `sigma_mu_epsilon`.
CORE_BRANCHES = {
    EpistemicBranch.LOWER: _core.Branch.Lower,
    EpistemicBranch.CENTRAL: _core.Branch.Central,
    EpistemicBranch.UPPER: _core.Branch.Upper,
}
