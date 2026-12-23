"""Ground motion logic trees, with the models and weights as data.

A `LogicTree` gives, per tectonic type, a set of weighted models
(`ModelBranch`), each run in a region of its own. A model with epistemic
branches is split over them by the tree's `LogicTree.epistemic_weights`. The
NZ NSHM 2022 logic tree (`gm_models.nshm2022.NSHM2022`) is one instance.
"""

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from .constants import EPISTEMIC_WEIGHTS, EpistemicBranch, TectType
from .models import Model, columns_of
from .utils import IMAxis, evaluate_into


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
class LogicTreeArrays:
    """Per-branch results of a logic tree as arrays, from `LogicTree.run_arrays`.

    Attributes
    ----------
    ln_mean : np.ndarray
        Branch means, in natural-log space. C-contiguous float64 of shape
        ``(branch, period, n)`` for ``pSA`` (``(branch, frequency, n)`` for
        ``EAS``, ``(branch, n)`` otherwise), ``n`` the number of
        rupture-site pairs in the order of the inputs.
    std_total : np.ndarray
        Branch total standard deviations, shaped as `ln_mean`.
    weight : np.ndarray
        Branch weights, shape ``(branch,)``, summing to 1.
    model : tuple[str, ...]
        Branch labels (`ModelBranch.name`), one per branch.
    epistemic_branch : tuple[str, ...]
        Epistemic branch of each branch, ``"CENTRAL"`` for a model without
        epistemic branches.
    region : tuple[str, ...]
        Region of each branch, ``""`` for a model without regions.
    """

    ln_mean: np.ndarray
    std_total: np.ndarray
    weight: np.ndarray
    model: tuple[str, ...]
    epistemic_branch: tuple[str, ...]
    region: tuple[str, ...]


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
        arrays, axis = self._run_arrays(
            tect_type, columns_of(rupture_df), im, periods, frequencies
        )
        site_dim = rupture_df.index.name or "index"
        # (branch, site[, period]) views of the (branch[, period], site) arrays.
        dims = ("branch", site_dim) + ((axis.dim,) if axis.dim is not None else ())
        branches = {
            var: (dims, np.moveaxis(getattr(arrays, var), -1, 1))
            for var in ("ln_mean", "std_total")
        }
        coords: dict[Hashable, object] = {
            site_dim: rupture_df.index,
            "model": ("branch", list(arrays.model)),
            "epistemic_branch": ("branch", list(arrays.epistemic_branch)),
            "region": ("branch", list(arrays.region)),
            "weight": ("branch", arrays.weight),
        }
        if axis.dim is not None:
            unit = "s" if axis.dim == "period" else "Hz"
            coords[axis.dim] = (axis.dim, axis.values, {"units": unit})
        ds = xr.Dataset(branches, coords=coords).set_xindex(
            ["model", "epistemic_branch"]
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

    def run_arrays(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        im: str,
        periods: Sequence[float] | np.ndarray | None = None,
        *,
        frequencies: Sequence[float] | np.ndarray | None = None,
    ) -> LogicTreeArrays:
        """Run every branch of the logic tree on named input arrays.

        The array form of `run`'s ``branch_ln_mean`` and ``branch_std_total``
        for callers that hold the inputs as arrays (e.g. a PSHA engine), with
        the same values, without building a dataframe or Datasets. The Rust
        models run with the GIL released, so threads can call this
        concurrently. The branches are not combined.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type.
        inputs : Mapping[str, npt.ArrayLike]
            Column name -> 1-D array, one value per rupture-site pair, with
            the columns every model of `tect_type` needs in its region (as
            `run`'s dataframe columns, Z1.0 and Z2.5 in km). Other names are
            ignored.
        im : str
            Intensity measure, one of `ims`.
        periods : Sequence[float] or np.ndarray, optional
            Periods to compute, required if `im` is ``"pSA"``.
        frequencies : Sequence[float] or np.ndarray, optional
            Frequencies (Hz) to compute, required if `im` is ``"EAS"``.

        Returns
        -------
        LogicTreeArrays
            Branch ``ln_mean`` and ``std_total`` of shape ``(branch, period,
            n)`` (C-contiguous), and the branch weights and labels.

        Raises
        ------
        ValueError
            As for `run`, and if the input arrays differ in length.
        """
        return self._run_arrays(tect_type, inputs, im, periods, frequencies)[0]

    def _run_arrays(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        im: str,
        periods: Sequence[float] | np.ndarray | None,
        frequencies: Sequence[float] | np.ndarray | None,
    ) -> tuple[LogicTreeArrays, IMAxis]:
        """Run every branch of the logic tree, see `run_arrays`.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type.
        inputs : Mapping[str, npt.ArrayLike]
            Named input arrays.
        im : str
            Intensity measure.
        periods : Sequence[float] or np.ndarray or None
            Periods, for ``pSA``.
        frequencies : Sequence[float] or np.ndarray or None
            Frequencies, for ``EAS``.

        Returns
        -------
        arrays : LogicTreeArrays
            The branch values, weights and labels.
        axis : IMAxis
            The IMs computed.

        Raises
        ------
        ValueError
            If `im` is not one of `ims`, `tect_type` is not in the tree,
            or a model rejects `inputs` or the IMs.
        """
        if im not in self.ims:
            raise ValueError(
                f"The {self.name} logic tree only defines {sorted(self.ims)}, not {im}"
            )
        if tect_type not in self.models:
            raise ValueError(f"{self.name} does not support tectonic type {tect_type}")
        model_branches = self.models[tect_type]
        # The Rust inputs and pair count of each model branch, shared by its
        # epistemic branches.
        core_inputs = [
            branch.model._core_inputs(
                tect_type, inputs, branch.model.resolve_region(branch.region)
            )
            for branch in model_branches
        ]
        # (model branch index, epistemic branch, weight) per branch.
        branches = [
            (i, epistemic_branch, branch.weight * weight)
            for i, branch in enumerate(model_branches)
            for epistemic_branch, weight in (
                self.epistemic_weights.items()
                if branch.model.epistemic is not None
                else [(None, 1.0)]
            )
        ]
        # After the model checks, as in `Model.run`.
        axis = IMAxis.of(im, periods, frequencies)
        # Every model reads ``mag``, so the Rust inputs agree in length.
        n = core_inputs[0][1]
        ln_mean = axis.empty(len(branches), n=n)
        std_total = axis.empty(len(branches), n=n)
        for b, (i, epistemic_branch, _) in enumerate(branches):
            branch = model_branches[i]
            compute, _ = branch.model._prepare(
                tect_type, epistemic_branch, None, branch.region, {}
            )
            evaluate_into(
                partial(compute, core_inputs[i][0]),
                axis,
                {"ln_mean": ln_mean[b], "std_total": std_total[b]},
            )
        arrays = LogicTreeArrays(
            ln_mean=axis.squeeze(ln_mean),
            std_total=axis.squeeze(std_total),
            weight=np.array([weight for *_, weight in branches]),
            model=tuple(model_branches[i].name for i, *_ in branches),
            epistemic_branch=tuple(
                str(epistemic_branch or EpistemicBranch.CENTRAL)
                for _, epistemic_branch, _ in branches
            ),
            # "" for a model without regions.
            region=tuple(
                model_branches[i].model.resolve_region(model_branches[i].region) or ""
                for i, *_ in branches
            ),
        )
        return arrays, axis
