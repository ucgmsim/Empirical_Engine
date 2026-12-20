"""The ground motion models, each a `Model` around its Rust implementation.

A model's GMPE math lives in the compiled `gm_models._core` extension (see
`src-rust/`). Its inputs constructors' signatures name the columns it needs,
which `Model.run` takes from the rupture dataframe (OpenQuake column names,
Z1.0 in km, as for `oq_wrapper.run_gmm`) and `Model.evaluate_arrays` from a
mapping of named arrays.
"""

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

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


# Optional columns and their default.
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
        Extra validation of the inputs (see `evaluate_arrays`), raising
        ``ValueError``.
    """

    name: str
    core: Callable[..., _core.GMMResult]
    inputs: Mapping[TectType, Callable[..., object]]
    epistemic: Mapping[EpistemicBranch, object] | None = None
    modified_sigma: bool = False
    options: Mapping[str, bool] = field(default_factory=dict)
    fixed: Mapping[str, float | bool] = field(default_factory=dict)
    check: Callable[[Mapping[str, npt.ArrayLike]], None] | None = None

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
        **options : bool
            Model `options`, e.g. ``extrapolate`` for ZA_06.

        Returns
        -------
        xr.Dataset
            Variables ``ln_mean`` (natural-log space), ``std_total``,
            ``std_inter`` and ``std_intra`` over `rupture_df`'s index (plus
            ``period`` or ``frequency``), with the model settings as
            attributes. See `gm_models.utils.evaluate_ims`.

        Raises
        ------
        ValueError
            If `tect_type` is unsupported, an argument does not apply to the
            model, `rupture_df` is missing columns or fails `check`, or the
            model rejects `im`, `periods` or `frequencies`.
        """
        compute = self._prepare(
            tect_type,
            {str(name): column for name, column in rupture_df.items()},
            epistemic_branch,
            modified_sigma,
            options,
        )
        # Attributes as int where bool: netCDF attributes can't be bool.
        attrs: dict[str, str | int | float] = {
            "model": self.name,
            "tect_type": str(tect_type),
        }
        if self.epistemic is not None:
            attrs["epistemic_branch"] = str(epistemic_branch or EpistemicBranch.CENTRAL)
        if self.modified_sigma:
            attrs["modified_sigma"] = int(
                True if modified_sigma is None else modified_sigma
            )
        attrs |= {key: int(value) for key, value in {**self.options, **options}.items()}
        return utils.evaluate_ims(
            compute,
            rupture_df.index,
            im,
            periods,
            attrs=attrs,
            frequencies=frequencies,
        )

    def evaluate_arrays(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        im: _core.IM,
        *,
        epistemic_branch: EpistemicBranch | None = None,
        modified_sigma: bool | None = None,
        **options: bool,
    ) -> _core.GMMResult:
        """Evaluate the model for one intensity measure on named input arrays.

        This is the array API under `run`, for callers that hold the inputs
        as arrays rather than a dataframe.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type, one of the model's `Model.inputs`.
        inputs : Mapping[str, npt.ArrayLike]
            Input name -> 1-D array, one value per rupture-site pair, with the
            names the model needs for `tect_type` (a missing one is
            reported). Names as for `run`'s columns, Z1.0 in km. Other names
            are ignored.
        im : IM
            Intensity measure, e.g. ``gm_models.IM.SA(period=1.0)`` or
            ``gm_models.IM.PGA()``.
        epistemic_branch : EpistemicBranch, optional
            Epistemic branch, as for `run`.
        modified_sigma : bool, optional
            Whether to use the NZ NSHM 2022 "modified sigma" model, as for
            `run`.
        **options : bool
            Model `options`, as for `run`.

        Returns
        -------
        GMMResult
            ``ln_mean`` (natural-log space), ``std_total``, ``std_inter``
            and ``std_intra`` arrays, in the order of the inputs.

        Raises
        ------
        ValueError
            If `tect_type` is unsupported, an argument does not apply to the
            model, `inputs` is missing names or fails `check`, the arrays
            differ in length, or the model rejects `im`.
        """
        return self._prepare(
            tect_type, inputs, epistemic_branch, modified_sigma, options
        )(im)

    def _prepare(
        self,
        tect_type: TectType,
        inputs: Mapping[str, npt.ArrayLike],
        epistemic_branch: EpistemicBranch | None,
        modified_sigma: bool | None,
        options: Mapping[str, bool],
    ) -> Callable[[_core.IM], _core.GMMResult]:
        """Check the arguments and build the Rust inputs once, for any number of IMs.

        Parameters
        ----------
        tect_type : TectType
            Tectonic type, see `evaluate_arrays`.
        inputs : Mapping[str, npt.ArrayLike]
            Named input arrays, see `evaluate_arrays`.
        epistemic_branch : EpistemicBranch or None
            Epistemic branch, see `evaluate_arrays`.
        modified_sigma : bool or None
            Modified sigma switch, see `evaluate_arrays`.
        options : Mapping[str, bool]
            Model options, see `evaluate_arrays`.

        Returns
        -------
        Callable[[IM], GMMResult]
            Evaluates the model for one IM.
        """
        if tect_type not in self.inputs:
            raise ValueError(f"{self.name} does not support tectonic type {tect_type}")
        if unknown := options.keys() - self.options.keys():
            raise ValueError(f"{self.name} has no options {sorted(unknown)}")
        if self.epistemic is None and epistemic_branch is not None:
            raise ValueError(f"{self.name} has no epistemic branches")
        if not self.modified_sigma and modified_sigma is not None:
            raise ValueError(f"{self.name} has no modified sigma model")
        if self.check is not None:
            self.check(inputs)

        ctor = self.inputs[tect_type]
        names = inspect.signature(ctor).parameters.keys()
        if missing := names - self.fixed.keys() - _DEFAULTS.keys() - inputs.keys():
            raise ValueError(f"inputs are missing required columns: {sorted(missing)}")
        n = np.size(inputs[next(name for name in names if name in inputs)])
        core_inputs = ctor(
            *(
                np.full(n, self.fixed[name])
                if name in self.fixed
                else _z1pt0_m(inputs[name])
                if name == "z1pt0"
                else np.asarray(
                    inputs[name] if name in inputs else np.full(n, _DEFAULTS[name]),
                    dtype=np.bool_ if name in _BOOL_COLUMNS else np.float64,
                )
                for name in names
            )
        )

        args: list[object] = []
        if self.epistemic is not None:
            args.append(self.epistemic[epistemic_branch or EpistemicBranch.CENTRAL])
        if self.modified_sigma:
            args.append(True if modified_sigma is None else modified_sigma)
        options = {**self.options, **options}
        return lambda im: self.core(core_inputs, im, *args, **options)


_CRUSTAL = (TectType.ACTIVE_SHALLOW, TectType.VOLCANIC)


def _reject_aftershocks(inputs: Mapping[str, npt.ArrayLike]) -> None:
    """Raise ``ValueError`` if `inputs` flags aftershocks (ASK_14 has no aftershock term).

    Parameters
    ----------
    inputs : Mapping[str, npt.ArrayLike]
        Model inputs, with an optional ``is_aftershock`` array.
    """
    if np.any(inputs.get("is_aftershock", False)):
        raise ValueError("ASK_14 aftershock scaling is not supported")


# NZ NSHM2022 modification of Kuehn et al. (2020), global (GLO) region: backarc
# term, modified sigma, epistemic branches.
K_20 = Model(
    "K_20",
    _core.k20,
    {
        TectType.SUBDUCTION_INTERFACE: _core.K20Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.K20Inputs.slab,
    },
    epistemic=SIGMA_MU_EPSILON,
    modified_sigma=True,
    # No basin term in the global region: NaN depths are ignored.
    fixed={"z1pt0": np.nan},
)
# Kuehn et al. (2020) with the New Zealand regional coefficients and basin term.
K_20_NZ = Model("K_20_NZ", _core.k20_nz, K_20.inputs, fixed={"backarc": False})
# Parker et al. (2020) NGA-Subduction global model, no regional adjustments.
P_20 = Model(
    "P_20",
    _core.p20,
    {
        TectType.SUBDUCTION_INTERFACE: _core.P20Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.P20Inputs.slab,
    },
)
# NZ NSHM2022 modification of Parker et al. (2020), global (GLO) region.
P_21 = Model(
    "P_21",
    _core.p21,
    {
        TectType.SUBDUCTION_INTERFACE: _core.P21Inputs.interface,
        TectType.SUBDUCTION_SLAB: _core.P21Inputs.slab,
    },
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
    epistemic=SIGMA_MU_EPSILON,
)
# Abrahamson and Gulerce (2020) with the New Zealand (NZL) regional
# adjustment, no backarc term.
AG_20_NZ = Model("AG_20_NZ", _core.ag20_nz, AG_20.inputs, fixed={"backarc": False})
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
    epistemic=CORE_BRANCHES,
    modified_sigma=True,
)
# Stafford (2022) NZ NSHM backbone model (modified Chiou and Youngs 2014).
S_22 = Model(
    "S_22",
    _core.s22,
    dict.fromkeys(_CRUSTAL, _core.S22Inputs),
    epistemic=CORE_BRANCHES,
)
# Abrahamson, Silva and Kamai (2014), default California model for mainshocks.
# ``vs30measured`` defaults to False.
ASK_14 = Model(
    "ASK_14",
    _core.ask14,
    dict.fromkeys(_CRUSTAL, _core.Ask14Inputs),
    epistemic=SIGMA_MU_EPSILON,
    check=_reject_aftershocks,
)
# Boore, Stewart, Seyhan and Atkinson (2014), global model without basin term.
BSSA_14 = Model(
    "BSSA_14",
    _core.bssa14,
    dict.fromkeys(_CRUSTAL, _core.Bssa14Inputs),
    epistemic=SIGMA_MU_EPSILON,
)
# Chiou and Youngs (2014), default OpenQuake configuration (California region,
# hanging-wall term on).
CY_14 = Model(
    "CY_14",
    _core.cy14,
    dict.fromkeys(_CRUSTAL, _core.CY14Inputs),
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
    epistemic=SIGMA_MU_EPSILON,
)
# Campbell and Bozorgnia (2014), rupture width always estimated (Eq. 39).
CB_14 = Model(
    "CB_14",
    _core.cb14,
    dict.fromkeys(_CRUSTAL, _core.CB14Inputs),
    epistemic=SIGMA_MU_EPSILON,
)
# Campbell and Bozorgnia (2008) with the 2010 CAV model.
CB_10 = Model("CB_10", _core.cb10, {TectType.ACTIVE_SHALLOW: _core.CB10Inputs})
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
)
# Afshari and Stewart (2016) significant durations (Ds575, Ds595, Ds2080).
AS_16 = Model("AS_16", _core.as16, {TectType.ACTIVE_SHALLOW: _core.AS16Inputs})
# Bayless and Abrahamson (2018) effective amplitude spectrum (EAS only).
BA_18 = Model("BA_18", _core.ba18, {TectType.ACTIVE_SHALLOW: _core.BA18Inputs})
