"""NSHM 2022 logic tree weights (combination is checked by the oq_wrapper parity
test), and the array entry point `gm_models.run_nshm2022_arrays`."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

import gm_models as gmm

TECT_TYPES = [
    gmm.constants.TectType.ACTIVE_SHALLOW,
    gmm.constants.TectType.VOLCANIC,
    gmm.constants.TectType.SUBDUCTION_INTERFACE,
    gmm.constants.TectType.SUBDUCTION_SLAB,
]
PERIODS = [0.01, 0.1, 0.5, 1.0, 3.0, 10.0]


def ruptures(n: int, seed: int = 0) -> pd.DataFrame:
    """Random rupture-site pairs with every column the NSHM 2022 models need."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "mag": rng.uniform(5, 9, n),
            "rake": rng.uniform(-180, 180, n),
            "dip": rng.uniform(10, 90, n),
            "ztor": rng.uniform(0, 20, n),
            "zbot": rng.uniform(20, 40, n),
            "hypo_depth": rng.uniform(20, 70, n),
            "width": rng.uniform(5, 50, n),
            "rrup": rng.uniform(1, 300, n),
            "rjb": rng.uniform(0, 300, n),
            "rx": rng.uniform(-100, 100, n),
            "ry0": rng.uniform(0, 50, n),
            "vs30": rng.uniform(150, 1500, n),
            "z1pt0": rng.uniform(0.005, 0.9, n),
            "z2pt5": rng.uniform(0.1, 6, n),
            "backarc": rng.random(n) < 0.3,
        },
        # A non-default index, which the array path does not see.
        index=pd.Index(np.arange(n) * 7 + 3, name="pair"),
    )


def test_weights_sum_to_one() -> None:
    assert sum(gmm.nshm2022.BRANCH_WEIGHTS.values()) == pytest.approx(1)
    for models in gmm.nshm2022.MODELS.values():
        assert sum(models.values()) == pytest.approx(1)


@pytest.mark.parametrize("tect_type", TECT_TYPES)
@pytest.mark.parametrize(("im", "periods"), [("pSA", PERIODS), ("PGA", None)])
def test_arrays_equal_the_dataframe_path(
    tect_type: gmm.constants.TectType, im: str, periods: list[float] | None
) -> None:
    df = ruptures(200)
    ds = gmm.run_nshm2022(tect_type, df, im, periods)
    inputs = {name: df[name].to_numpy() for name in df.columns}
    result = gmm.run_nshm2022_arrays(tect_type, inputs, im, periods)

    n_branches = ds.sizes["branch"]
    shape = (n_branches, len(PERIODS), len(df)) if periods else (n_branches, len(df))
    order = ("branch", "period", "pair") if periods else ("branch", "pair")
    for var in ("ln_mean", "std_total"):
        array = getattr(result, var)
        assert array.shape == shape
        assert array.dtype == np.float64
        assert array.flags.c_contiguous
        np.testing.assert_array_equal(
            array, ds[f"branch_{var}"].transpose(*order).values
        )
    np.testing.assert_array_equal(result.weight, ds["weight"].values)
    assert result.weight.sum() == pytest.approx(1)
    assert list(result.model) == list(ds["model"].values)
    assert list(result.epistemic_branch) == list(ds["epistemic_branch"].values)
    assert list(result.region) == list(ds["region"].values)


def test_arrays_accept_other_dtypes_and_ignore_extra_inputs() -> None:
    tect_type = gmm.constants.TectType.SUBDUCTION_SLAB
    df = ruptures(50)
    expected = gmm.run_nshm2022_arrays(
        tect_type, {name: df[name].to_numpy() for name in df.columns}, "PGA"
    )
    inputs = {name: df[name].to_list() for name in df.columns}
    inputs["unused"] = ["not a number"]
    result = gmm.run_nshm2022_arrays(tect_type, inputs, "PGA")
    np.testing.assert_array_equal(result.ln_mean, expected.ln_mean)


def test_arrays_report_bad_inputs() -> None:
    tect_type = gmm.constants.TectType.ACTIVE_SHALLOW
    inputs = {str(name): col.to_numpy() for name, col in ruptures(10).items()}
    with pytest.raises(ValueError, match="missing required columns: \\['rjb'\\]"):
        gmm.run_nshm2022_arrays(
            tect_type, {k: v for k, v in inputs.items() if k != "rjb"}, "PGA"
        )
    with pytest.raises(ValueError, match="length"):
        gmm.run_nshm2022_arrays(tect_type, inputs | {"rjb": inputs["rjb"][:5]}, "PGA")
    with pytest.raises(ValueError, match="not PGV"):
        gmm.run_nshm2022_arrays(tect_type, inputs, "PGV")
    with pytest.raises(ValueError, match="period values must be provided"):
        gmm.run_nshm2022_arrays(tect_type, inputs, "pSA")


@pytest.mark.parametrize("tect_type", TECT_TYPES)
def test_arrays_run_concurrently_from_threads(
    tect_type: gmm.constants.TectType,
) -> None:
    batches = [
        {str(name): col.to_numpy() for name, col in ruptures(300, seed).items()}
        for seed in range(16)
    ]
    serial = [
        gmm.run_nshm2022_arrays(tect_type, inputs, "pSA", PERIODS) for inputs in batches
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        threaded = list(
            pool.map(
                lambda inputs: gmm.run_nshm2022_arrays(
                    tect_type, inputs, "pSA", PERIODS
                ),
                batches,
            )
        )
    for expected, result in zip(serial, threaded, strict=True):
        np.testing.assert_array_equal(result.ln_mean, expected.ln_mean)
        np.testing.assert_array_equal(result.std_total, expected.std_total)
