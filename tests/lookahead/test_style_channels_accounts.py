"""Check unmodified ranking with constrained holdings and weighted contrasts."""

import numpy as np
import pandas as pd
from general_quant.attribution.style_channels import contrasts, constrained_book
from general_quant.attribution.style_opportunity import projection
from general_quant.portfolio.beta_sleeve import capped_five


def test_book_holds_the_capped_selection_but_measures_original_score():
    rng = np.random.default_rng(46)
    y = rng.normal(size=(26, 30)) * 0.03
    z, b, res = projection(rng.normal(size=(26, 30, 3)), y)
    meta = pd.DataFrame(
        dict(
            path=[21, 28],
            setting=["base", "control"],
            target="U",
            draw=0,
            case=["EW__base", "EW__control"],
            background="EW",
            window="response64",
        )
    )
    p = np.ones((2, 26, 3))
    s = np.einsum("ptk,tik->tpi", p, z)
    phys = s[:, 0]
    w = np.zeros_like(s)
    w[:, 1] = capped_five(phys, phys, 0.1)
    c = {"costs_bps": [0, 10, 20, 50], "feature_set": ["a", "b", "c"], "beta_cap": 0.1}
    months = pd.period_range("2021-01", periods=26, freq="M").astype(str).to_numpy()
    books, t = constrained_book(
        meta,
        p,
        s,
        w,
        z,
        y,
        b,
        res,
        b.std(0),
        months,
        np.arange(30),
        np.tile(0.01 * np.eye(30), (26, 1, 1)),
        np.full(26, 0.05),
        c,
        phys,
    )
    r = books["P0"][1]
    np.testing.assert_allclose(r["ic"][0], r["ic"][1])
    assert abs(r["beta"][1]).max() <= 0.1 + 1.0e-10
    assert r["adjusted"][1].mean() > 0.95
    np.testing.assert_allclose(r["gross"][1], (w[:, 1] * y).sum(1))
    np.testing.assert_allclose(books["P1"][1]["te"][0], books["P1"][1]["te"][1])


def test_pair_names_unique_and_zero_sum():
    spec = contrasts({"backgrounds": ["D1", "Old", "H0", "EW"]})
    assert all(sum(w for _, w in terms) == 0 for _, _, terms in spec)
    assert "EW-H0_freeze_pair_change" in {x[1] for x in spec}
