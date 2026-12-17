import numpy as np
from general_quant.attribution.style_axis_expansion import (
    book_batch,
    paired,
    ceiling,
    direct_contributions,
    split_series,
    add_hybrids,
    Inference,
    entry_exposure,
)
from general_quant.models.style_beta_coupling import whiten


def trial():
    rng = np.random.default_rng(30)
    z = rng.normal(size=(100, 30, 10))
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    y = rng.normal(size=(100, 30)) * 0.04
    q, _ = whiten(z)
    res = (
        y
        - y.mean(1, keepdims=True)
        - (q @ (q.transpose(0, 2, 1) @ y[:, :, None] / 30))[:, :, 0]
    )
    data = dict(
        months=np.array(
            [str(2018 + i // 12) + "-" + str(i % 12 + 1).zfill(2) for i in range(100)]
        ),
        z=z,
        y=y,
        res=res,
        physical=z[:, :, -1],
    )
    p = {
        k: rng.normal(size=(72, 64, 10)) * 0.02
        for k in ["O0", "ZCA", "project", "AR0", "AW0", "AP0", "AR5", "AW5"]
    }
    for k in ("AR0", "AW0", "AP0"):
        p[k][:, :, -1] = 0
    c = {
        "matrix": {"omitted": {"A": [9]}},
        "costs_bps": [0, 10, 20, 50],
        "bootstrap": 99,
        "seed": 17,
    }
    cov = np.tile(np.eye(30) * 0.001, (64, 1, 1))
    return p, data, c, cov


def test_weight_timing_common_budget_score_old_new():
    p, d, c, cov = trial()
    z = d["z"][36:]
    endpoints = add_hybrids(p, z, c)
    limit = ceiling(p, z, cov, np.ones(64) * 0.04)
    v, acc, yr, audit = book_batch(p, list(p), d, cov, limit, c, 0)
    assert len(acc) == len(v) * 72 * 8
    assert audit[1]["spread"] < 1e-11
    for k in v:
        assert (paired(v[k], v[k])["overlap"] == 5).all()
    for (g, arm), keys in endpoints.items():
        for route in ("P0", "P1"):
            ans = split_series(v, p, keys, g, c, d, route)
            np.testing.assert_allclose(ans["net"], ans["new"] + ans["old"], atol=1e-10)
            np.testing.assert_allclose(
                ans["net"],
                sum(
                    ans[k] for k in ("old_realized", "new_realized", "residual", "cost")
                ),
                atol=1e-10,
            )
    d["y"][64:] *= -1
    limit2 = ceiling(p, z, cov, np.ones(64) * 0.04)
    np.testing.assert_array_equal(limit, limit2)
    short = {k: p[k] for k in ["O0", "ZCA"]}
    u, *_ = book_batch(short, list(short), d, cov, limit2, c, 0)
    for k in short:
        np.testing.assert_array_equal(u[k]["top"], v[k]["top"])
        np.testing.assert_allclose(u[k]["P1"][:, :28], v[k]["P1"][:, :28], atol=1e-12)


def test_no_identity_shortcut_and_shared_draws():
    p, d, c, _ = trial()
    z = d["z"][36:]
    score = np.einsum("tij,btj->tbi", z, p["O0"])
    tab = entry_exposure(z, score, [("a", range(10)), ("b", list(reversed(range(10))))])
    np.testing.assert_allclose(tab.groupby("variant").fixed_share.sum(), 1)
    a, b, x = direct_contributions(*[np.array([i]) for i in [0, 1, 2, 5]])
    assert a == 2 and b == 3 and x == 2
    st = Inference(c, d["months"][36:])
    seq = np.tile(np.arange(64.0), (72, 1))
    for k in [1, -1]:
        st.register("audit", str(k), k * seq, k * seq)
    tab = st.finalize()
    assert list(tab.supported) == [1, -1]
