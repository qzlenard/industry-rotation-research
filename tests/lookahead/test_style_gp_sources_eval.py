import numpy as np
import pytest
from general_quant.attribution.style_gp_sources import (
    pair_path,
    unit,
    covpay,
    simultaneous,
    sets_overlap,
)
from general_quant.attribution.style_gp_scale import timing


def test_all_disjoint_pairs_and_no_self_pairs():
    rng = np.random.default_rng(5)
    x = unit(rng.normal(size=(72, 64, 30)))
    y = unit(rng.normal(size=x.shape))
    for same in [False, True]:
        a = x.reshape(3, 24, 64, 30)
        b = a if same else y.reshape(3, 24, 64, 30)
        check = np.array(
            [
                np.sum(a[:, i] * b[:, j], axis=-1)
                for i in range(24)
                for j in range(24)
                if not same or i != j
            ]
        ).mean((0, 1))
        np.testing.assert_allclose(
            pair_path(x, x if same else y, same), check, atol=1e-12
        )
    assert sets_overlap({"p": [{1}, {2}], "q": [{3}, {4}]}, "p", "q", 1) == 0
    assert sets_overlap({"p": [{1}, {2}]}, "p", "p", 1) == 0


def test_covariance_recentered_and_paired():
    rng = np.random.default_rng(4)
    y = rng.normal(size=64)
    a, b = rng.normal(size=(2, 72, 64))
    assert np.isclose(covpay(a - b, y), covpay(a, y) - covpay(b, y))
    assert np.isclose(covpay(a + 4, y + 3), covpay(a, y))
    idx = np.r_[np.arange(8), np.arange(14, 61)]
    assert np.isclose(
        timing(a - b, y, (np.bincount(idx, minlength=64) / len(idx))[None])[0],
        covpay((a - b)[:, idx], y[idx]),
    )
    assert abs(covpay(np.ones_like(a), y)) < 1e-12


def test_simultaneous_envelope():
    rng = np.random.default_rng(83)
    items = [(dict(mean=float(j)), rng.normal(size=19999) + j) for j in range(4)]
    simultaneous(items)
    assert all(2.1 < v["critical"] < 2.8 for v, _ in items)
    with pytest.raises(ValueError):
        simultaneous([(dict(mean=1), np.ones(10))])
