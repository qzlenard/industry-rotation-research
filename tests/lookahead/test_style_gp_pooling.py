import numpy as np
import pandas as pd
import pytest

from general_quant.models.style_gp_pooling import forecasts, pooled, standardize
from general_quant.risk.style_budget import monthly_covariance
from general_quant.portfolio.style_budget import match_active
from general_quant.backtest.style_sleeves import ledger
from general_quant.attribution.style_gp_pooling import ic, inference
from general_quant.models.style_alignment import freeze, blocks


def calendar():
    x = pd.date_range("2010-01-01", periods=48, freq="MS")
    end = x + pd.offsets.MonthBegin()
    return pd.DataFrame(
        dict(
            execution_close_date=x,
            return_end_close_date=end,
            label_available_at=end + pd.Timedelta(days=1),
        )
    )


def test_causality_and_embargo():
    rng = np.random.default_rng(99)
    c = calendar()
    u = rng.normal(size=(48, 24, 4))
    b = rng.normal(size=(48, 4))
    a = forecasts(c, u, b, 36, 1)[0]
    b[39:] *= -99
    u[41:] += 44
    d = forecasts(c, u, b, 36, 1)[0]
    for k in a:
        np.testing.assert_allclose(a[k][:5], d[k][:5])
    np.testing.assert_allclose(a["M0"][0], b[:35].mean(0))
    np.testing.assert_allclose(a["M1"][0], b[23:35].mean(0))


def test_ridge_exact_scaling_and_m4():
    rng = np.random.default_rng(24)
    u = rng.normal(size=(48, 24, 3))
    b = rng.normal(size=(48, 3))
    u[5, 1, 0] = np.nan
    ix = np.arange(35)
    z = standardize(u, ix)[0]
    pred, _ = pooled(z, b, ix, 1)
    singles = freeze(u, b, ix)[0]
    np.testing.assert_allclose(pred["M4"], singles.mean(1))
    for j in range(3):
        x = z[ix, :, j]
        a = b[ix, j].mean()
        beta = np.linalg.lstsq(
            np.vstack([x, np.sqrt(35) * np.eye(24)]),
            np.r_[b[ix, j] - a, np.zeros(24)],
            rcond=None,
        )[0]
        np.testing.assert_allclose(pred["M5"][:, j], a + z[:, :, j] @ beta)
    one, _ = pooled(z[:, [1]], b, ix, 1)
    np.testing.assert_allclose(one["M5"], singles[:, 1])


def test_covariance_maturity_and_shrink():
    c = calendar()
    r = np.random.default_rng(10).normal(size=(48, 6))
    ids = list("fedcba")
    cov, base, lim = monthly_covariance(c, r, ids, 36, 36, 0.5)
    v = r[:35] - r[:35].mean(1, keepdims=True)
    x = np.cov(v.T)
    assert lim[0] == 35 and lim[-1] == 46
    np.testing.assert_allclose(cov[0], 0.5 * (x + np.diag(x.diagonal())), atol=1e-11)
    r[35:] *= 15
    np.testing.assert_allclose(monthly_covariance(c, r, ids, 36, 36, 0.5)[0][0], cov[0])


def test_matching_and_drift_and_rank():
    w = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    mixed, frac, risk, new = match_active(w, np.diag([0.1, 0.2, 0.3])[None])
    assert frac[0, 0] == 1 and frac[0, 1] < 1 and mixed.min() >= 0
    np.testing.assert_allclose(new, risk.min())
    with pytest.raises(ValueError):
        match_active(w, np.zeros((1, 3, 3)))
    x = ledger(np.full((2, 2), 0.5), np.array([[0.2, 0], [0, 0]]), [10])
    np.testing.assert_allclose(x.traded, [1, 1 / 11])
    np.testing.assert_allclose(x.net10, [0.099, -0.001 / 11])
    np.testing.assert_allclose(ic(w[:, 0], w[:, 1]), [-0.5])
    assert inference(np.ones(20), blocks(20, 4, 99, 50))["p"] == 0.01
