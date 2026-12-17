"""Historical clock, regressed risk budgets and pairing of repeated real-signal pools."""

import numpy as np
import pandas as pd
from general_quant.portfolio.style_noise_controls import choose
from general_quant.portfolio.beta_sleeve import baskets
from general_quant.portfolio.style_information import allocate
from general_quant.attribution.style_noise_controls import (
    paired_indices,
    routing,
    ledger_batch,
    effects,
    distribution,
    split_detail,
)
from general_quant.risk.style_budget import monthly_covariance


def test_same_as_exhaustive_legacy():
    rng = np.random.default_rng(203)
    ph = rng.normal(size=30)
    scores = rng.normal(size=(9, 2, 30))
    cov = rng.standard_normal((30, 30))
    cov = cov @ cov.T * 0.00007
    m = dict(budget=0.06, beta_tolerance=0.005)
    a, x = allocate(0, scores, ph, cov, m)
    j = np.arange(0, 18, 2)
    b, y = choose(scores.reshape(-1, 30), ph, cov, m, j, j + 1)
    assert a == b
    for reference, batched in zip(x, y):
        for k in range(4):
            orig = reference[k]
            q = batched[k]
            if k == 0:
                q = baskets(30)[q]
            np.testing.assert_allclose(q[:18].reshape(orig[:, 0].shape), orig[:, 0])
            np.testing.assert_allclose(q[18:36].reshape(orig[:, 2].shape), orig[:, 2])
            np.testing.assert_allclose(q[36:45], orig[:, 1, 0])
            np.testing.assert_allclose(q[45:], orig[:, 1, 1])


def test_labels_do_not_enter_budget():
    rng = np.random.default_rng(11)
    t = pd.date_range("2018-01-31", periods=100, freq="ME")
    clock = pd.DataFrame(
        dict(
            execution_close_date=t + pd.Timedelta(days=1),
            label_available_at=t + pd.offsets.MonthEnd(1) + pd.Timedelta(days=2),
        )
    )
    data = rng.normal(size=(100, 30))

    def calc():
        return monthly_covariance(clock, data, np.arange(30).astype(str), 36, 36, 0.5)[
            0
        ]

    a = calc()
    data[35:] *= 3
    b = calc()
    np.testing.assert_allclose(a[0], b[0])
    assert np.any(abs(a[-1] - b[-1]) > 0.01)


def test_paired_accounts_and_uncertainty():
    rng = np.random.default_rng(505)
    m = dict(
        budget=0.06,
        beta_tolerance=0.005,
        accounts=["P0", "P1"],
        losses=["L2", "U", "L3"],
        pairs=["J5-J1", "J7-R", "J1-J0"],
        controls=["free", "midpoint", "zero"],
    )
    c = dict(
        matrix=m,
        seed=10,
        acceptance=dict(
            primary=["J5-J1", "J7-R"],
            controls=["free", "midpoint"],
            accounts=m["accounts"],
            block=6,
            sensitivity=[3, 12],
            margin_bp=5,
            repetitions=150,
        ),
    )
    paths = pd.DataFrame(
        [
            (a, i, k)
            for a in ["J1", "J5", "J7", "R"]
            for i in range(48 if a == "J1" else 24)
            for k in m["losses"]
        ]
        + [("J0", 0, "none")],
        columns=["arm", "draw", "loss"],
    )
    pairs = paired_indices(paths, m)
    meta = routing(paths, pairs)
    n = len(paths)
    assert np.array_equal(pairs.left.to_numpy()[:72], pairs.left.to_numpy()[72:144])
    assert (pairs.right.to_numpy()[-144:] == n - 1).all()
    y = rng.normal(size=(64, 30)) * 0.03
    ph = rng.normal(size=30)
    cov = np.eye(30) * 0.002
    a, res = choose(
        rng.normal(size=(n, 30)),
        ph,
        cov,
        m,
        pairs.left.to_numpy(),
        pairs.right.to_numpy(),
    )
    stats = {}
    out = {}
    months = (
        pd.date_range("2021-01-31", periods=64, freq="ME").strftime("%Y-%m").to_numpy()
    )
    for route, values in zip(m["accounts"], res):
        v = {
            k: np.stack([q] * 64)
            for k, q in zip(
                ["ids", "ratio", "beta", "te", "mid", "delta", "count"], values
            )
        }
        q, month, err = ledger_batch(
            y,
            np.tile(ph, (64, 1)),
            np.tile(cov, (64, 1, 1)),
            v["ids"],
            v["ratio"],
            v["te"],
            v["beta"],
            np.full(64, a) if route == "P1" else None,
        )
        assert err < 1.0e-12
        stats[route] = pd.concat([meta, q], axis=1).assign(rank_ic=0.0, route=route)
        v.update(month)
        out[route] = v
        np.testing.assert_allclose(
            1 + q.annual, np.prod(1 + v["net"], axis=1) ** (12 / 64)
        )
        assert len(
            split_detail(v["net"], y, months, np.repeat(["a", "b"], 32))
        ) == 8 * len(meta)
    assert len(distribution(pd.concat(stats.values(), ignore_index=True), 0)) > 0
    result = effects(m, c, paths, pairs, out, stats, months)
    assert len(result["paired"]) == 18
    assert result["paired"].primary.sum() == 8
    assert result["matches"].max_single_error.max() <= 0.00500001
    np.testing.assert_allclose(
        result["paired"].iloc[0].bp,
        1.0e4 * (out["P0"]["net"][144:216].mean() - out["P0"]["net"][:144].mean()),
    )
