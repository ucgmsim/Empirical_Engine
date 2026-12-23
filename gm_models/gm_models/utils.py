"""Helpers shared across the ground motion models."""

from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from . import _core


def validate_columns(available: Collection[str], required: set[str]) -> None:
    """Raise ``ValueError`` if inputs are missing required columns.

    Parameters
    ----------
    available : Collection[str]
        Names of the columns (or input arrays) given.
    required : set[str]
        Column names the model needs.
    """
    missing = required - set(available)
    if missing:
        raise ValueError(f"inputs are missing required columns: {sorted(missing)}")


# Scalar IMs, and the ln_mean units of every IM.
_SCALAR_IMS = {
    "PGA": _core.IM.PGA,
    "PGV": _core.IM.PGV,
    "CAV": _core.IM.CAV,
    "Ds575": _core.IM.Ds575,
    "Ds595": _core.IM.Ds595,
    "Ds2080": _core.IM.Ds2080,
}
_UNITS = {
    "PGA": "ln(g)",
    "pSA": "ln(g)",
    "PGV": "ln(cm/s)",
    "CAV": "ln(g-s)",
    "EAS": "ln(g-s)",
    "Ds575": "ln(s)",
    "Ds595": "ln(s)",
    "Ds2080": "ln(s)",
}


@dataclass(frozen=True)
class IMAxis:
    """The `_core.IM` values of one IM type, and its dimension.

    Attributes
    ----------
    im : str
        Intensity measure, as `Model.run` takes it.
    core_ims : list[_core.IM]
        The Rust IMs, one per period or frequency, or one for a scalar IM.
    dim : str or None
        ``"period"`` for ``pSA``, ``"frequency"`` for ``EAS``, None for a
        scalar IM.
    values : np.ndarray or None
        The periods (s) or frequencies (Hz), None for a scalar IM.
    """

    im: str
    core_ims: list[_core.IM]
    dim: str | None = None
    values: np.ndarray | None = None

    @classmethod
    def of(
        cls,
        im: str,
        periods: Sequence[float] | np.ndarray | None = None,
        frequencies: Sequence[float] | np.ndarray | None = None,
    ) -> "IMAxis":
        """Return the axis of `im`.

        Parameters
        ----------
        im : str
            Intensity measure: ``"pSA"``, ``"EAS"``, or one of ``"PGA"``,
            ``"PGV"``, ``"CAV"``, ``"Ds575"``, ``"Ds595"``, ``"Ds2080"``.
        periods : Sequence[float] or np.ndarray, optional
            Periods to compute, required if `im` is ``"pSA"``. Ignored
            otherwise.
        frequencies : Sequence[float] or np.ndarray, optional
            Frequencies (Hz) to compute, required if `im` is ``"EAS"``.
            Ignored otherwise.

        Returns
        -------
        IMAxis
            The axis of `im`.

        Raises
        ------
        ValueError
            If `im` is unsupported, or `im` is ``"pSA"`` without `periods` or
            ``"EAS"`` without `frequencies`.
        """
        if im in ("pSA", "EAS"):
            dim, values, make_im = (
                ("period", periods, lambda v: _core.IM.SA(period=v))
                if im == "pSA"
                else ("frequency", frequencies, lambda v: _core.IM.EAS(frequency=v))
            )
            if values is None or len(values) == 0:
                raise ValueError(f"{dim} values must be provided when im='{im}'")
            values = np.asarray(values, dtype=np.float64)
            return cls(im, [make_im(float(v)) for v in values], dim, values)
        if im in _SCALAR_IMS:
            return cls(im, [_SCALAR_IMS[im]()])
        raise ValueError(
            f"Unsupported im '{im}': expected 'pSA', 'EAS' or one of {list(_SCALAR_IMS)}"
        )

    def empty(self, *leading: int, n: int) -> np.ndarray:
        """Return an uninitialised C-contiguous array with an IM axis.

        Parameters
        ----------
        *leading : int
            Leading dimensions, e.g. the number of logic tree branches.
        n : int
            Number of rupture-site pairs, the last dimension.

        Returns
        -------
        np.ndarray
            Float64 array of shape ``(*leading, len(core_ims), n)``. `squeeze`
            removes the IM axis of a scalar IM without copying.
        """
        return np.empty((*leading, len(self.core_ims), n))

    def squeeze(self, array: np.ndarray) -> np.ndarray:
        """Remove the IM axis (second last) of a scalar IM.

        Parameters
        ----------
        array : np.ndarray
            C-contiguous array from `empty`.

        Returns
        -------
        np.ndarray
            `array` for ``pSA`` and ``EAS``, otherwise a contiguous view of
            it without the IM axis.
        """
        if self.dim is not None:
            return array
        return array.reshape(*array.shape[:-2], array.shape[-1])


def evaluate_into(
    compute: Callable[[_core.IM], _core.GMMResult],
    axis: IMAxis,
    out: Mapping[str, np.ndarray],
) -> None:
    """Evaluate a model for every IM of `axis`, writing the results into `out`.

    Parameters
    ----------
    compute : Callable[[_core.IM], _core.GMMResult]
        Evaluates the model for one `_core.IM` over all rupture-site pairs.
    axis : IMAxis
        The IMs to evaluate.
    out : Mapping[str, np.ndarray]
        `_core.GMMResult` attribute (e.g. ``"ln_mean"``) -> array of shape
        ``(len(axis.core_ims), n)`` to fill. Only these attributes are read.
    """
    for j, core_im in enumerate(axis.core_ims):
        result = compute(core_im)
        for var, arr in out.items():
            arr[j] = getattr(result, var)


def to_dataset(
    arrays: Mapping[str, np.ndarray],
    index: pd.Index,
    axis: IMAxis,
    attrs: Mapping[str, str | int | float] | None = None,
) -> xr.Dataset:
    """Collect a model's results in a Dataset.

    Parameters
    ----------
    arrays : Mapping[str, np.ndarray]
        Variable name -> values, shape ``(len(axis.values), n)`` for ``pSA``
        and ``EAS``, ``(n,)`` otherwise.
    index : pd.Index
        Rupture-site index, of length ``n``. Its name (``"index"`` if
        unnamed) becomes the site dimension.
    axis : IMAxis
        The IM the values are for.
    attrs : Mapping[str, str | int | float], optional
        Extra Dataset attributes, e.g. the model name and its settings.

    Returns
    -------
    xr.Dataset
        The variables of `arrays` (``ln_mean`` in natural-log space), with
        dimensions ``(site, period)`` for ``pSA``, ``(site, frequency)`` for
        ``EAS``, and ``(site,)`` otherwise. The arrays are not copied, so the
        period (or frequency) dimension stays the outer one in memory.
    """
    site_dim = index.name or "index"
    coords: dict[Hashable, object] = {site_dim: index}
    if axis.dim is not None:
        data = {var: ((site_dim, axis.dim), arr.T) for var, arr in arrays.items()}
        unit = "s" if axis.dim == "period" else "Hz"
        coords[axis.dim] = (axis.dim, axis.values, {"units": unit})
    else:
        data = {var: ((site_dim,), arr) for var, arr in arrays.items()}
    ds = xr.Dataset(data, coords=coords, attrs={"im": axis.im, **(attrs or {})})
    ds["ln_mean"].attrs["units"] = _UNITS[axis.im]
    return ds
