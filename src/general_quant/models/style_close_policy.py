"""Train-only mixture coefficients and GP residual forecasts on the frozen industry panel."""

import numpy as np
from scipy.optimize import lsq_linear
from scipy.linalg import solve
from .style_gp_growth import samples

GROUPS = {
    "MH1": ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9),),
    "MH2": ((0, 9), (1, 2, 3, 4, 5, 6, 7, 8)),
    "MH3": ((0, 9), (1,), (2, 3, 4, 5, 6, 7, 8)),
    "MH4": ((0, 9), (1, 2), (3, 4, 8), (5, 6, 7)),
    "MH5": tuple((i,) for i in range(10)),
}


def release(ready, cut, t):
    ix = np.flatnonzero((np.arange(len(ready)) < t) & (ready <= cut[t]))
    if len(ix) < 23 or ix[-1] != t - 2 or not np.array_equal(ix, np.arange(len(ix))):
        raise ValueError("unsettled label")
    return ix


def partition(groups):
    eye = np.eye(10)
    B = np.stack([eye[list(g)].sum(axis=0) for g in groups], 1)
    np.testing.assert_array_equal(B.sum(1), np.ones(10))
    return B


def bounded(A, b, projection, prior, rate):
    gram = projection.T @ A @ projection
    rhs = projection.T @ b
    k = len(gram)
    strength = max(1.0e-14, rate * np.trace(gram) / k)
    L = np.linalg.cholesky(gram + strength * np.eye(k))
    y = np.linalg.solve(L, rhs + strength * prior)
    result = lsq_linear(L.T, y, bounds=(0.0, 1.0), method="bvls", tol=1.0e-11)
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def mixture(h, basis, truth, ready, cut, rate):
    """One path. basis[t,i,k] is the score change from switching one target direction."""
    if basis.shape != (len(h), 30, 10) or h.shape != truth.shape:
        raise ValueError("invalid response grid")
    splits = {n: partition(g) for n, g in GROUPS.items()}
    r = np.linalg.norm(basis.sum(2), axis=1)
    state = np.array(
        [i > 0 and r[i] > np.median(r[max(0, i - 12) : i]) for i in range(len(h))]
    )
    A = basis.transpose(0, 2, 1) @ basis
    y = truth - truth.mean(1, keepdims=True) - h
    b = np.einsum("tik,ti->tk", basis, y)
    weights = []
    for t in range(24, len(h)):
        ix = release(ready, cut, t)
        a0 = A[ix].sum(0)
        b0 = b[ix].sum(0)
        pars = []
        center = 0.5
        for name, P in splits.items():
            k = bounded(a0, b0, P, np.full(P.shape[1], center), rate)
            if name == "MH1":
                center = k[0]
            if name == "MH2":
                anchor = k
            pars.append(P @ k)
        select = ix[state[ix] == state[t]]
        P = splits["MH2"]
        k = (
            bounded(A[select].sum(0), b[select].sum(0), P, anchor, rate)
            if len(select) >= 8
            else anchor
        )
        pars.append(P @ k)
        weights.append(pars)
    weights = np.stack(weights)
    return (
        weights,
        h[24:, None, :] + np.einsum("tik,tjk->tji", basis[24:], weights),
        state,
    )


def neutral_panel(z, eligible):
    safe = np.where(eligible[:, :, None], z, 0.0)
    one = eligible.astype(float)
    span = np.concatenate([one[:, :, None], safe], axis=2)
    return np.eye(30)[None] * one[:, :, None] - span @ np.linalg.pinv(span)


def residual_model(ranks, slots, years, panel, ready, cutoff, penalty):
    """Use only seasonally available industry GP ranks to predict the style residual."""
    z = panel["z"]
    ok = panel["eligible"]
    proj = neutral_panel(z, ok)
    n = len(z)
    data = np.zeros((n, 30, len(slots)))
    days = np.arange(3, n)
    for lag in range(4):
        raw = ranks[(days - lag)[:, None], slots]
        data[3:] += np.nan_to_num(raw.transpose(0, 2, 1)) * np.sqrt(30) / 4
    live = np.arange(n)[:, None] >= (years - 2015) * 12 + 3
    data = np.where(live[:, None, :], data, 0.0)
    data = proj @ data
    out = np.empty((n - 48, 30))
    coef = []
    for t in range(48, n, 12):
        tr, te = samples(ready, cutoff, t)
        realized = (proj[tr] @ np.where(ok[tr], panel["y"][tr], 0.0)[:, :, None])[
            :, :, 0
        ]
        x = data[tr].reshape(-1, len(slots))
        gram = x.T @ x
        ridge = penalty * ok[tr].sum()
        gram.flat[:: len(gram) + 1] += ridge
        beta = solve(gram, x.T @ realized.ravel(), assume_a="pos")
        out[te - 48] = data[te] @ beta
        coef.append(beta)
    np.testing.assert_allclose(np.einsum("ti,tik->tk", out, z[48:]), 0.0, atol=1.0e-9)
    return out, np.stack(coef)


def swap_decisions(x, reward, possible, ready, cut, penalty):
    """Forecast incremental net bp of a single H-to-M proposal, separately on each path."""
    params = []
    prediction = []
    for t in range(24, len(x)):
        ix = release(ready, cut, t)
        hist = ix[possible[ix]]
        if len(hist) < 8:
            prediction.append(0.0)
            params.append(np.zeros((3, x.shape[1] + 1)))
            continue
        data = x[hist]
        mean = data.mean(0)
        scale = np.maximum(data.std(0), 1.0e-9)
        a = np.clip((data - mean) / scale, -3.0, 3.0)
        center = a.mean(0)
        a -= center
        b = reward[hist]
        slope = np.linalg.solve(
            a.T @ a + penalty * len(hist) * np.eye(a.shape[1]), a.T @ (b - b.mean())
        )
        intercept = b.mean() - center @ slope
        prediction.append(intercept + np.clip((x[t] - mean) / scale, -3.0, 3.0) @ slope)
        params.append(
            np.stack(
                [np.r_[mean, len(hist)], np.r_[scale, 1.0], np.r_[slope, intercept]]
            )
        )
    pred = np.array(prediction)
    return (pred > 0) & possible[24:], pred, np.stack(params)
