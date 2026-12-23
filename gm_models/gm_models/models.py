"""The ground motion models, each a `Model` around its Rust implementation.

A model's GMPE math lives in the compiled `gm_models._core` extension (see
`src-rust/`). Its inputs constructors' signatures name the columns it needs,
which `Model.run` takes from the rupture dataframe (OpenQuake column names,
Z1.0 and Z2.5 in km, as for `oq_wrapper.run_gmm`) and `Model.run_arrays` from
a mapping of named arrays.

A model with regional terms has `Model.regions`, keyed by the region codes of
its publication (or OpenQuake's), and a default region: the one `oq_wrapper`
and the NZ NSHM 2022 logic tree use. Region codes are the model's own, as the
publications divide the world differently (e.g. Kuehn et al. 2020 has one
South America region, Parker et al. 2020 two).
"""

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from . import _core, utils
from .constants import CORE_BRANCHES, SIGMA_MU_EPSILON, EpistemicBranch, TectType


def _z1pt0_m(z1pt0: npt.ArrayLike) -> np.ndarray:
    """Return ``z1pt0`` in metres, as the Rust models (and OpenQuake) take it.

    Parameters
    ----------
    z1pt0 : npt.ArrayLike
        Z1.0 in km.

    Returns
    -------
    np.ndarray
        Z1.0 in metres.

    Raises
    ------
    ValueError
        If ``z1pt0`` looks like it is already in metres.
    """
    z1pt0 = np.asarray(z1pt0, dtype=np.float64)
    if (z1pt0 >= 10).any():
        raise ValueError(
            "Z1.0 values are too high. Did you pass in metre values instead of kilometres?"
        )
    return z1pt0 * 1000


@cache
def _columns(ctor: Callable[..., object]) -> tuple[str, ...]:
    """Return the columns an inputs constructor takes, its parameter names.

    Parameters
    ----------
    ctor : Callable[..., object]
        Rust inputs constructor, e.g. `_core.A18Inputs.slab`.

    Returns
    -------
    tuple[str, ...]
        Its parameter names, in order.
    """
    return tuple(inspect.signature(ctor).parameters)


def columns_of(rupture_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return the columns of a rupture dataframe as named arrays.

    Parameters
    ----------
    rupture_df : pd.DataFrame
        Rupture/site dataframe.

    Returns
    -------
    dict[str, np.ndarray]
        Column name -> values (no copy where pandas holds them as one numpy
        array), the ``inputs`` of `Model.run_arrays`.
    """
    return {str(name): column.to_numpy() for name, column in rupture_df.items()}


# Model outputs, the attributes of `_core.GMMResult`.
VARIABLES = ("ln_mean", "std_total", "std_inter", "std_intra")


@dataclass(frozen=True)
class ModelArrays:
    """A model's results as arrays, from `Model.run_arrays`.

    Each array is C-contiguous float64 of shape ``(period, n)`` for ``pSA``,
    ``(frequency, n)`` for ``EAS`` and ``(n,)`` otherwise, ``n`` the number
    of rupture-site pairs, in the order of the inputs.

    Attributes
    ----------
    ln_mean : np.ndarray
        Mean, in natural-log space.
    std_total : np.ndarray
        Total standard deviation.
    std_inter : np.ndarray
        Inter-event standard deviation.
    std_intra : np.ndarray
        Intra-event standard deviation.
    """

    ln_mean: np.ndarray
    std_total: np.ndarray
    std_inter: np.ndarray
    std_intra: np.ndarray


# Optional columns and their default, for every model.
_DEFAULTS = {"vs30measured": False, "is_aftershock": False, "xvf": 0.0}
_BOOL_COLUMNS = {"backarc", "vs30measured", "is_aftershock"}


@dataclass(frozen=True, eq=False)
class Model:
    """A ground motion model.

    Attributes
    ----------
    name : str
        Model name, as in `oq_wrapper` (e.g. ``"ASK_14"``).
    core : Callable[..., _core.GMMResult]
        Rust model function, e.g. `_core.ask14`. Called with the inputs, the
        IM, the epistemic argument (if `epistemic`), ``modified_sigma`` (if
        `modified_sigma`) and `options` as keywords.
    inputs : Mapping[TectType, Callable[..., object]]
        Rust inputs constructor per supported tectonic type, e.g.
        `_core.A18Inputs.slab`. Its parameter names are the columns it takes.
    ims : frozenset[str]
        Intensity measures `core` accepts, as `run` takes them (see
        `gm_models.utils.evaluate_ims`).
    epistemic : Mapping[EpistemicBranch, object] or None
        `core`'s epistemic argument per branch (`SIGMA_MU_EPSILON` or
        `CORE_BRANCHES`), None if the model has no epistemic branches.
    modified_sigma : bool
        Whether `core` takes ``modified_sigma``.
    options : Mapping[str, bool]
        Further keyword options of `core` and their defaults.
    fixed : Mapping[str, float or bool]
        Inputs the model fixes rather than reading from the rupture dataframe.
    check : Callable[[Mapping[str, npt.ArrayLike]], None] or None
        Extra validation of the named input arrays (see `run_arrays`),
        raising ``ValueError``.
    regions : Mapping[str, object] or None
        `core`'s ``region`` argument per region code, None if the model has
        no regional terms.
    default_region : str or None
        Region used when `run` is given none, one of `regions`.
    defaults : Mapping[str, float]
        Optional columns of this model and their default, on top of the
        ones every model has (``vs30measured``, ``is_aftershock``, ``xvf``).
    region_columns : Mapping[str, frozenset[str]]
        Optional columns that a region requires, e.g. the ``z2pt5`` of a
        basin term.
    """

    name: str
    core: Callable[..., _core.GMMResult]
    inputs: Mapping[TectType, Callable[..., object]]
    ims: frozenset[str]
    epistemic: Mapping[EpistemicBranch, object] | None = None
    modified_sigma: bool = False
    options: Mapping[str, bool] = field(default_factory=dict)
    fixed: Mapping[str, float | bool] = field(default_factory=dict)
    check: Callable[[Mapping[str, npt.ArrayLike]], None] | None = None
    regions: Mapping[str, object] | None = None
    default_region: str | None = None
    defaults: Mapping[str, float] = field(default_factory=dict)
    region_columns: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that the region fields agree.

        Raises
        ------
        ValueError
            If `default_region` is not one of `regions`, or `region_columns`
            names a region the model does not have.
        """
        regions = self.regions or {}
        if (self.regions is None) != (self.default_region is None) or (
            self.default_region is not None and self.default_region not in regions
        ):
            raise ValueError(
                f"{self.name}: default_region {self.default_region!r} is not one of"
                f" its regions {list(regions)}"
            )
        if unknown := self.region_columns.keys() - regions.keys():
            raise ValueError(f"{self.name} has no regions {sorted(unknown)}")

    def check_tect_type(self, tect_type: TectType) -> None:
        """Raise ``ValueError`` if the model does not support `tect_type`.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type.
        """
        if tect_type not in self.inputs:
            raise ValueError(f"{self.name} does not support tectonic type {tect_type}")

    def resolve_region(self, region: str | None) -> str | None:
        """Resolve a region code, `default_region` if `region` is None.

        Parameters
        ----------
        region : str or None
            Region code, one of `regions`, or None for `default_region`.

        Returns
        -------
        str or None
            The region code, None for a model without `regions`.

        Raises
        ------
        ValueError
            If `region` is given and is not one of `regions`.
        """
        if region is None:
            return self.default_region
        if self.regions is None:
            raise ValueError(
                f"{self.name} has no region {region!r} (it has no regions)"
            )
        if region not in self.regions:
            raise ValueError(
                f"{self.name} has no region {region!r}, expected one of"
                f" {list(self.regions)}"
            )
        return region

    def run(
        self,
        tect_type: TectType,
        rupture_df: pd.DataFrame,
        im: str,
        periods: Sequence[float] | np.ndarray | None = None,
        *,
        frequencies: Sequence[float] | np.ndarray | None = None,
        epistemic_branch: EpistemicBranch | None = None,
        modified_sigma: bool | None = None,
        region: str | None = None,
        **options: bool,
    ) -> xr.Dataset:
        """Run the model.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type, one of `inputs`.
        rupture_df : pd.DataFrame
            Rupture/site dataframe with the columns the model needs for
            `tect_type` (a missing one is reported).
        im : str
            Intensity measure, see `gm_models.utils.evaluate_ims`.
        periods : Sequence[float] or np.ndarray, optional
            Periods to compute, required if `im` is ``"pSA"``.
        frequencies : Sequence[float] or np.ndarray, optional
            Frequencies (Hz) to compute, required if `im` is ``"EAS"``.
        epistemic_branch : EpistemicBranch, optional
            Epistemic branch, `EpistemicBranch.CENTRAL` by default. Only for
            models with `epistemic` branches.
        modified_sigma : bool, optional
            Whether to use the NZ NSHM 2022 "modified sigma" model, True by
            default as in the logic tree (Bradley et al. 2024) and
            `oq_wrapper`. Only for models with `modified_sigma`.
        region : str, optional
            Region code, one of `regions`, `default_region` by default. Only
            for models with `regions`.
        **options : bool
            Model `options`, e.g. ``extrapolate`` for ZA_06.

        Returns
        -------
        xr.Dataset
            Variables ``ln_mean`` (natural-log space), ``std_total``,
            ``std_inter`` and ``std_intra`` over `rupture_df`'s index (plus
            ``period`` or ``frequency``), with the model settings (including
            the region) as attributes. See `gm_models.utils.evaluate_ims`.

        Raises
        ------
        ValueError
            If `tect_type` is unsupported, an argument does not apply to the
            model, `region` is not one of `regions`, `rupture_df` is missing
            columns or fails `check`, or the model rejects `im`, `periods`,
            `frequencies` or the combination of region and epistemic branch.
        """
        arrays, attrs, axis = self._evaluate(
            tect_type,
            columns_of(rupture_df),
            im,
            periods,
            frequencies,
            epistemic_branch=epistemic_branch,
            modified_sigma=modified_sigma,
            region=region,
            options=options,
        )
        return utils.to_dataset(arrays, rupture_df.index, axis, attrs)

    def run_arrays(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        im: str,
        periods: Sequence[float] | np.ndarray | None = None,
        *,
        frequencies: Sequence[float] | np.ndarray | None = None,
        epistemic_branch: EpistemicBranch | None = None,
        modified_sigma: bool | None = None,
        region: str | None = None,
        **options: bool,
    ) -> ModelArrays:
        """Run the model on named input arrays, returning arrays.

        The array form of `run`, for callers that hold the inputs as arrays
        (e.g. a PSHA engine): the same checks, defaults and values, without
        building a dataframe or Dataset. The Rust model runs with the GIL
        released, so threads can call this concurrently.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type, one of `inputs`.
        inputs : Mapping[str, npt.ArrayLike]
            Column name -> 1-D array, one value per rupture-site pair: the
            columns `run` reads from its dataframe (Z1.0 and Z2.5 in km).
            Other names are ignored.
        im : str
            Intensity measure, see `run`.
        periods : Sequence[float] or np.ndarray, optional
            Periods to compute, required if `im` is ``"pSA"``.
        frequencies : Sequence[float] or np.ndarray, optional
            Frequencies (Hz) to compute, required if `im` is ``"EAS"``.
        epistemic_branch : EpistemicBranch, optional
            Epistemic branch, see `run`.
        modified_sigma : bool, optional
            Whether to use the NZ NSHM 2022 "modified sigma" model, see `run`.
        region : str, optional
            Region code, see `run`.
        **options : bool
            Model `options`, see `run`.

        Returns
        -------
        ModelArrays
            ``ln_mean``, ``std_total``, ``std_inter`` and ``std_intra``, shape
            ``(period, n)`` for ``pSA`` (``(frequency, n)`` for ``EAS``,
            ``(n,)`` otherwise), C-contiguous.

        Raises
        ------
        ValueError
            As for `run`, and if the input arrays differ in length.
        """
        arrays, _, _ = self._evaluate(
            tect_type,
            inputs,
            im,
            periods,
            frequencies,
            epistemic_branch=epistemic_branch,
            modified_sigma=modified_sigma,
            region=region,
            options=options,
        )
        return ModelArrays(**arrays)

    def _evaluate(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        im: str,
        periods: Sequence[float] | np.ndarray | None,
        frequencies: Sequence[float] | np.ndarray | None,
        *,
        epistemic_branch: EpistemicBranch | None,
        modified_sigma: bool | None,
        region: str | None,
        options: Mapping[str, bool],
    ) -> tuple[dict[str, np.ndarray], dict[str, str | int | float], utils.IMAxis]:
        """Run the model, see `run_arrays`.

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
        epistemic_branch : EpistemicBranch or None
            Epistemic branch.
        modified_sigma : bool or None
            Modified sigma switch.
        region : str or None
            Region code.
        options : Mapping[str, bool]
            Model options.

        Returns
        -------
        arrays : dict[str, np.ndarray]
            Each of `VARIABLES`, shaped as in `ModelArrays`.
        attrs : dict[str, str | int | float]
            The model settings, the attributes of `run`'s Dataset.
        axis : utils.IMAxis
            The IMs computed.
        """
        compute, attrs = self._prepare(
            tect_type, epistemic_branch, modified_sigma, region, options
        )
        core_inputs, n = self._core_inputs(
            tect_type, inputs, self.resolve_region(region)
        )
        # After the other checks, as the model checks its arguments first.
        axis = utils.IMAxis.of(im, periods, frequencies)
        arrays = {var: axis.empty(n=n) for var in VARIABLES}
        utils.evaluate_into(partial(compute, core_inputs), axis, arrays)
        return {var: axis.squeeze(arr) for var, arr in arrays.items()}, attrs, axis

    def _prepare(
        self,
        tect_type: TectType,
        epistemic_branch: EpistemicBranch | None,
        modified_sigma: bool | None,
        region: str | None,
        options: Mapping[str, bool],
    ) -> tuple[
        Callable[[object, _core.IM], _core.GMMResult], dict[str, str | int | float]
    ]:
        """Check the model settings and bind them to `core`.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type.
        epistemic_branch : EpistemicBranch or None
            Epistemic branch.
        modified_sigma : bool or None
            Modified sigma switch.
        region : str or None
            Region code.
        options : Mapping[str, bool]
            Model options.

        Returns
        -------
        compute : Callable[[object, _core.IM], _core.GMMResult]
            `core` with the settings, taking the Rust inputs and an IM.
        attrs : dict[str, str | int | float]
            The settings (``region`` the resolved region, if the model has
            regions), the attributes of `run`'s Dataset.

        Raises
        ------
        ValueError
            If `tect_type` is unsupported, an argument does not apply to the
            model or `region` is not one of `regions`.
        """
        self.check_tect_type(tect_type)
        if unknown := options.keys() - self.options.keys():
            raise ValueError(f"{self.name} has no options {sorted(unknown)}")
        if self.epistemic is None and epistemic_branch is not None:
            raise ValueError(f"{self.name} has no epistemic branches")
        if not self.modified_sigma and modified_sigma is not None:
            raise ValueError(f"{self.name} has no modified sigma model")
        region = self.resolve_region(region)

        # Attributes as int where bool: netCDF attributes can't be bool.
        args: list[object] = []
        attrs: dict[str, str | int | float] = {
            "model": self.name,
            "tect_type": str(tect_type),
        }
        core_options: dict[str, object] = {}
        if self.regions is not None and region is not None:
            core_options["region"] = self.regions[region]
            attrs["region"] = region
        if self.epistemic is not None:
            epistemic_branch = epistemic_branch or EpistemicBranch.CENTRAL
            args.append(self.epistemic[epistemic_branch])
            attrs["epistemic_branch"] = str(epistemic_branch)
        if self.modified_sigma:
            modified_sigma = True if modified_sigma is None else modified_sigma
            args.append(modified_sigma)
            attrs["modified_sigma"] = int(modified_sigma)
        options = {**self.options, **options}
        attrs |= {key: int(value) for key, value in options.items()}
        core_options |= options
        return (
            lambda core_inputs, core_im: self.core(
                core_inputs, core_im, *args, **core_options
            ),
            attrs,
        )

    def _core_inputs(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        region: str | None,
    ) -> tuple[object, int]:
        """Check the named input arrays and build the Rust inputs from them.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type, one of `inputs`.
        inputs : Mapping[str, npt.ArrayLike]
            Named input arrays, see `run_arrays`.
        region : str or None
            Resolved region code (see `resolve_region`), None for a model
            without regions.

        Returns
        -------
        core_inputs : object
            The Rust inputs, for `core`.
        n : int
            Number of rupture-site pairs.

        Raises
        ------
        ValueError
            If `inputs` is missing columns, fails `check` or its arrays differ
            in length.
        """
        if self.check is not None:
            self.check(inputs)
        ctor = self.inputs[tect_type]
        columns = _columns(ctor)
        defaults = {**_DEFAULTS, **self.defaults}
        optional = defaults.keys() - self.region_columns.get(region or "", frozenset())
        utils.validate_columns(
            inputs.keys(), set(columns) - self.fixed.keys() - optional
        )
        given = [name for name in columns if name in inputs and name not in self.fixed]
        if not given:
            raise ValueError(f"{self.name}: no input arrays given")
        n = len(np.asarray(inputs[given[0]]))
        core_inputs = ctor(
            *(
                np.full(n, self.fixed[name])
                if name in self.fixed
                else _z1pt0_m(inputs[name])
                if name == "z1pt0"
                else np.asarray(
                    inputs[name] if name in inputs else np.full(n, defaults[name]),
                    dtype=np.bool_ if name in _BOOL_COLUMNS else np.float64,
                )
                for name in columns
            )
        )
        return core_inputs, n


_CRUSTAL = (TectType.ACTIVE_SHALLOW, TectType.VOLCANIC)

# Intensity measures the models accept.
_PGA_SA = frozenset({"PGA", "pSA"})
_PGA_PGV_SA = _PGA_SA | {"PGV"}
_PGA_PGV_SA_CAV = _PGA_PGV_SA | {"CAV"}


def _reject_aftershocks(inputs: Mapping[str, npt.ArrayLike]) -> None:
    """Raise ``ValueError`` if `inputs` flags aftershocks (ASK_14 has no aftershock term).

    Parameters
    ----------
    inputs : Mapping[str, npt.ArrayLike]
        Named input arrays, with an optional ``is_aftershock``.
    """
    if np.any(inputs.get("is_aftershock", False)):
        raise ValueError("ASK_14 aftershock scaling is not supported")


# Kuehn et al. (2020) regions, OpenQuake's codes. CAS and JPN have a Z2.5 basin
# term, NZL and TWN a Z1.0 one. The Seattle basin (SEA) is not implemented.
K20_REGIONS = {
    "GLO": _core.K20Region.Glo,
    "USA-AK": _core.K20Region.UsaAk,
    "CAS": _core.K20Region.Cas,
    "CAM": _core.K20Region.Cam,
    "JPN": _core.K20Region.Jpn,
    "NZL": _core.K20Region.Nzl,
    "SAM": _core.K20Region.Sam,
    "TWN": _core.K20Region.Twn,
}
# NZ NSHM2022 modification of Kuehn et al. (2020), global (GLO) region by
# default: backarc term, modified sigma, epistemic branches (GLO only, the one
# sigma_mu table embedded).
K_20 = Model(
    "K_20",
    _core.k20,
    {
        TectType.SUBDUCTION_INTERFACE: _core.K20Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.K20Inputs.slab,
    },
    _PGA_PGV_SA,
    epistemic=SIGMA_MU_EPSILON,
    modified_sigma=True,
    # The NZ NSHM2022 class has no basin term in any region: NaN depths are
    # ignored.
    fixed={"z1pt0": np.nan, "z2pt5": np.nan},
    regions=K20_REGIONS,
    default_region="GLO",
)
# Kuehn et al. (2020) with regional coefficients and basin term, New Zealand
# (NZL) by default.
K_20_NZ = Model(
    "K_20_NZ",
    _core.k20_base,
    K_20.inputs,
    _PGA_PGV_SA,
    fixed={"backarc": False},
    regions=K20_REGIONS,
    default_region="NZL",
    # A NaN depth switches the basin term off; CAS and JPN need Z2.5.
    defaults={"z2pt5": np.nan},
    region_columns={"CAS": frozenset({"z2pt5"}), "JPN": frozenset({"z2pt5"})},
)
# Parker et al. (2020) NGA-Subduction global model, no regional adjustments.
P_20 = Model(
    "P_20",
    _core.p20,
    {
        TectType.SUBDUCTION_INTERFACE: _core.P20Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.P20Inputs.slab,
    },
    _PGA_PGV_SA,
)
# NZ NSHM2022 modification of Parker et al. (2020), global (GLO) region.
P_21 = Model(
    "P_21",
    _core.p21,
    {
        TectType.SUBDUCTION_INTERFACE: _core.P21Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.P21Inputs.slab,
    },
    _PGA_PGV_SA,
    epistemic=SIGMA_MU_EPSILON,
    modified_sigma=True,
)
# NZ NSHM2022 modification of Abrahamson and Gulerce (2020), global (GLO)
# region with the slab backarc term and epistemic branches.
AG_20 = Model(
    "AG_20",
    _core.ag20,
    {
        TectType.SUBDUCTION_INTERFACE: _core.AG20Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.AG20Inputs.slab,
    },
    _PGA_SA,
    epistemic=SIGMA_MU_EPSILON,
)
# Abrahamson and Gulerce (2020) with the New Zealand (NZL) regional
# adjustment, no backarc term.
AG_20_NZ = Model(
    "AG_20_NZ", _core.ag20_nz, AG_20.inputs, _PGA_SA, fixed={"backarc": False}
)
# Atkinson (2022) NZ NSHM backbone model. Volcanic uses the crustal model, as
# in oq_wrapper.
A_22 = Model(
    "A_22",
    _core.a22,
    {
        **dict.fromkeys(_CRUSTAL, _core.A22Inputs.crust),
        TectType.SUBDUCTION_INTERFACE: _core.A22Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.A22Inputs.slab,
    },
    _PGA_SA,
    epistemic=CORE_BRANCHES,
    modified_sigma=True,
)
# Stafford (2022) NZ NSHM backbone model (modified Chiou and Youngs 2014).
S_22 = Model(
    "S_22",
    _core.s22,
    dict.fromkeys(_CRUSTAL, _core.S22Inputs),
    _PGA_SA,
    epistemic=CORE_BRANCHES,
)
# Abrahamson, Silva and Kamai (2014), default California model for mainshocks.
# ``vs30measured`` defaults to False.
ASK_14 = Model(
    "ASK_14",
    _core.ask14,
    dict.fromkeys(_CRUSTAL, _core.Ask14Inputs),
    _PGA_PGV_SA,
    epistemic=SIGMA_MU_EPSILON,
    check=_reject_aftershocks,
)
# Boore, Stewart, Seyhan and Atkinson (2014) without basin term, global
# anelastic attenuation by default. The other regions are the paper's Dc3
# regions: China and Turkey, Italy and Japan.
BSSA_14 = Model(
    "BSSA_14",
    _core.bssa14,
    dict.fromkeys(_CRUSTAL, _core.Bssa14Inputs),
    _PGA_PGV_SA,
    epistemic=SIGMA_MU_EPSILON,
    regions={
        "GLO": _core.Bssa14Region.Global,
        "CHN_TUR": _core.Bssa14Region.ChinaTurkey,
        "ITA_JPN": _core.Bssa14Region.ItalyJapan,
    },
    default_region="GLO",
)
# Chiou and Youngs (2014), default OpenQuake configuration (California region,
# hanging-wall term on).
CY_14 = Model(
    "CY_14",
    _core.cy14,
    dict.fromkeys(_CRUSTAL, _core.CY14Inputs),
    _PGA_PGV_SA,
    epistemic=SIGMA_MU_EPSILON,
)
# Bradley (2013) NZ model, `Bradley2013` (active shallow) and `Bradley2013Volc`
# (volcanic).
Br_13 = Model(
    "Br_13",
    _core.br13,
    {
        TectType.ACTIVE_SHALLOW: _core.Br13Inputs.crust,
        TectType.VOLCANIC: _core.Br13Inputs.volcanic,
    },
    _PGA_SA,
    epistemic=SIGMA_MU_EPSILON,
)
# Campbell and Bozorgnia (2014), rupture width always estimated (Eq. 39).
CB_14 = Model(
    "CB_14",
    _core.cb14,
    dict.fromkeys(_CRUSTAL, _core.CB14Inputs),
    _PGA_PGV_SA_CAV,
    epistemic=SIGMA_MU_EPSILON,
)
# Campbell and Bozorgnia (2008) with the 2010 CAV model.
CB_10 = Model(
    "CB_10", _core.cb10, {TectType.ACTIVE_SHALLOW: _core.CB10Inputs}, _PGA_PGV_SA_CAV
)
# Zhao et al. (2006). `extrapolate` is oq_wrapper's constant-displacement
# extrapolation above 5 s.
ZA_06 = Model(
    "ZA_06",
    _core.za06,
    {
        TectType.ACTIVE_SHALLOW: _core.Za06Inputs.asc,
        TectType.SUBDUCTION_INTERFACE: _core.Za06Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.Za06Inputs.slab,
    },
    _PGA_SA,
    options={"extrapolate": False},
)
# Abrahamson et al. (2018) BC Hydro update (Cascadia adjustment, central branch).
A_18 = Model(
    "A_18",
    _core.a18,
    {
        TectType.SUBDUCTION_INTERFACE: _core.A18Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.A18Inputs.slab,
    },
    _PGA_SA,
)
# BC Hydro (Abrahamson et al. 2016) with the ESHM20 theta6 calibration and the
# "Step" forearc/backarc taper. ``xvf`` (signed distance to the volcanic front
# in km, positive on the forearc side, negative on the backarc side) defaults
# to 0, as in oq_wrapper.
BCH_16 = Model(
    "BCH_16",
    _core.bch16,
    {
        TectType.SUBDUCTION_INTERFACE: _core.Bch16Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.Bch16Inputs.slab,
    },
    _PGA_SA,
)
# Afshari and Stewart (2016) significant durations (Ds575, Ds595, Ds2080).
AS_16 = Model(
    "AS_16",
    _core.as16,
    {TectType.ACTIVE_SHALLOW: _core.AS16Inputs},
    frozenset({"Ds575", "Ds595", "Ds2080"}),
)
# Bayless and Abrahamson (2018) effective amplitude spectrum (EAS only).
BA_18 = Model(
    "BA_18", _core.ba18, {TectType.ACTIVE_SHALLOW: _core.BA18Inputs}, frozenset({"EAS"})
)
