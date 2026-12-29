"""Ground motion logic trees, with the models and weights as data.

A `LogicTree` gives, per tectonic type, a set of weighted models
(`ModelBranch`), each run in a region of its own. A model with epistemic
branches is split over them by the tree's `LogicTree.epistemic_weights`. The
NZ NSHM 2022 logic tree (`gm_models.nshm2022.NSHM2022`) is one instance.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd
import xarray as xr

from .constants import EPISTEMIC_WEIGHTS, EpistemicBranch, TectType
from .models import Model


@dataclass(frozen=True)
class ModelBranch:
    """A weighted model of a logic tree.

    Attributes
    ----------
    model : Model
        Ground motion model.
    weight : float
        Model weight, split over the model's epistemic branches if it has any.
    region : str or None
        Region code of `model` (see `Model.regions`), None for the model's
        default region.
    label : str or None
        Name of the branch's ``model`` coordinate, `model`'s name if None. Set
        it to tell apart two branches of the same model, e.g. in two regions.
    """

    model: Model
    weight: float
    region: str | None = None
    label: str | None = None

    @property
    def name(self) -> str:
        """The branch's ``model`` coordinate.

        Returns
        -------
        str
            `label`, or `model`'s name if None.
        """
        return self.label or self.model.name


@dataclass(frozen=True)
class LogicTree:
    """A ground motion logic tree.

    Attributes
    ----------
    name : str
        Logic tree name, stored as the ``model`` attribute of its results.
    models : Mapping[TectType, Sequence[ModelBranch]]
        Weighted models per tectonic type. The weights of each tectonic type
        sum to 1.
    epistemic_weights : Mapping[EpistemicBranch, float]
        Weight of each epistemic branch of a model that has them (summing to
        1). A model without epistemic branches is one branch, labelled
        ``CENTRAL``, with the whole model weight.
    """

    name: str
    models: Mapping[TectType, Sequence[ModelBranch]]
    epistemic_weights: Mapping[EpistemicBranch, float] = field(
        default_factory=lambda: dict(EPISTEMIC_WEIGHTS)
    )

    @cached_property
    def ims(self) -> frozenset[str]:
        """Intensity measures the tree is defined for.

        Returns
        -------
        frozenset[str]
            The IMs every model of the tree accepts (`Model.ims`).
        """
        ims = [
            branch.model.ims for branches in self.models.values() for branch in branches
        ]
        return frozenset.intersection(*ims) if ims else frozenset()

    def period_range(self, tect_type: TectType) -> tuple[float, float]:
        """Get the range of pSA periods the tree supports.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type, one of `models`.

        Returns
        -------
        tuple[float, float]
            Smallest and largest period in seconds that every model of
            `tect_type` supports (`Model.period_range`).

        Raises
        ------
        ValueError
            If `tect_type` is not in the tree or a model has no pSA.
        """
        if tect_type not in self.models:
            raise ValueError(f"{self.name} does not support tectonic type {tect_type}")
        ranges = [
            branch.model.period_range(tect_type) for branch in self.models[tect_type]
        ]
        return max(low for low, _ in ranges), min(high for _, high in ranges)

    def __post_init__(self) -> None:
        """Check the weights, labels, tectonic types and regions.

        Raises
        ------
        ValueError
            If weights do not sum to 1, two branches of a tectonic type share
            a label, or a model does not support its tectonic type or region.
        """
        if not math.isclose(sum(self.epistemic_weights.values()), 1):
            raise ValueError(f"{self.name}: epistemic weights do not sum to 1")
        for tect_type, branches in self.models.items():
            if not math.isclose(sum(branch.weight for branch in branches), 1):
                raise ValueError(f"{self.name}: {tect_type} weights do not sum to 1")
            names = [branch.name for branch in branches]
            if len(set(names)) != len(names):
                raise ValueError(f"{self.name}: {tect_type} has duplicate labels")
            for branch in branches:
                try:
                    branch.model.check_tect_type(tect_type)
                    branch.model.resolve_region(branch.region)
                except ValueError as e:
                    raise ValueError(f"{self.name}: {e}") from e

    def run(
        self,
        tect_type: TectType,
        rupture_df: pd.DataFrame,
        im: str,
        periods: Sequence[float] | np.ndarray | None = None,
        *,
        frequencies: Sequence[float] | np.ndarray | None = None,
    ) -> xr.Dataset:
        """Run the logic tree.

        The branches are combined as a mixture, as in
        `oq_wrapper.run_gmm_logic_tree`: the mean is the weighted mean of the
        branch ln means, and the total variance is the weighted mean of the
        branch variances plus the between-branch variance of the ln means.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type.
        rupture_df : pd.DataFrame
            Rupture/site dataframe, with the columns every model of
            `tect_type` needs in its region (see `Model`).
        im : str
            Intensity measure, one of `ims`.
        periods : Sequence[float] or np.ndarray, optional
            Periods to compute, required if `im` is ``"pSA"``.
        frequencies : Sequence[float] or np.ndarray, optional
            Frequencies (Hz) to compute, required if `im` is ``"EAS"``.

        Returns
        -------
        xr.Dataset
            ``ln_mean`` and ``std_total`` over ``(site, period)`` (the IM's
            dimensions, see `Model.run`), and the per-branch
            ``branch_ln_mean`` and ``branch_std_total`` over ``(branch, ...)``.
            The ``branch`` dimension has coordinates ``model`` (the branch
            label), ``epistemic_branch`` (both indexed, so a branch is
            selected with ``.sel(model=..., epistemic_branch=...)``),
            ``region`` and ``weight``. Inter- and intra-event standard
            deviations are not combined.

        Raises
        ------
        ValueError
            If `im` is not one of `ims`, `tect_type` is not in the tree, or a
            model rejects `rupture_df`, `periods` or `frequencies`.
        """
        if im not in self.ims:
            raise ValueError(
                f"The {self.name} logic tree only defines {sorted(self.ims)}, not {im}"
            )
        if tect_type not in self.models:
            raise ValueError(f"{self.name} does not support tectonic type {tect_type}")
        runs = []
        coords: dict[str, list[object]] = {
            "model": [],
            "epistemic_branch": [],
            "region": [],
            "weight": [],
        }
        for branch in self.models[tect_type]:
            for epistemic_branch, weight in (
                self.epistemic_weights.items()
                if branch.model.epistemic is not None
                else [(None, 1.0)]
            ):
                runs.append(
                    branch.model.run(
                        tect_type,
                        rupture_df,
                        im,
                        periods,
                        frequencies=frequencies,
                        epistemic_branch=epistemic_branch,
                        region=branch.region,
                    )[["ln_mean", "std_total"]]
                )
                coords["model"].append(branch.name)
                coords["epistemic_branch"].append(
                    str(epistemic_branch or EpistemicBranch.CENTRAL)
                )
                # "" for a model without regions.
                coords["region"].append(
                    branch.model.resolve_region(branch.region) or ""
                )
                coords["weight"].append(branch.weight * weight)
        ds = (
            xr.concat(runs, dim="branch", combine_attrs="drop")
            .assign_coords(
                {name: ("branch", values) for name, values in coords.items()}
            )
            .set_xindex(["model", "epistemic_branch"])
        )
        ln_mean = (ds.weight * ds.ln_mean).sum("branch")
        return xr.Dataset(
            {
                "ln_mean": ln_mean,
                "std_total": np.sqrt(
                    (ds.weight * (ds.std_total**2 + (ds.ln_mean - ln_mean) ** 2)).sum(
                        "branch"
                    )
                ),
                "branch_ln_mean": ds.ln_mean,
                "branch_std_total": ds.std_total,
            },
            attrs={"model": self.name, "tect_type": str(tect_type)},
        )
