"""Equal-complexity loss changes on the frozen J0 industry score design."""

import numpy as np
from scipy.optimize import brentq
from .style_gp_growth import standardize

OBJECTIVES = ("F", "S", "M", "H", "D", "R")


def risk_matrix(z, eligible):
    z = np.where(eligible[:, :, None], z, 0.0)
    g = (z.transpose(0, 2, 1) @ z) / eligible.sum(1)[:, None, None]
    if not np.isfinite(g).all() or np.linalg.eigvalsh(g).min() < 1.0e-10:
        raise ValueError("unidentified directions")
    return g


def top_exposure(z, y, eligible):
    if not np.isfinite(y[eligible]).all() or (eligible.sum(1) < 5).any():
        raise ValueError("incomplete settled label")
    winners = np.argsort(np.where(eligible, -y, np.inf), axis=1, kind="stable")[:, :5]
    return (
        z[np.arange(len(z))[:, None], winners].mean(1)
        - np.sum(np.where(eligible[:, :, None], z, 0.0), axis=1)
        / eligible.sum(1)[:, None]
    )


def loss_labels(z, b, y, eligible):
    g = risk_matrix(z, eligible)
    m = (g @ b[:, :, None])[:, :, 0]
    h = top_exposure(z, y, eligible)
    scale = np.linalg.norm(m) / np.linalg.norm(h)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid oracle norm")
    return g, m, h, scale


def penalties(spectrum, targets):
    e = np.maximum(spectrum.ravel(), 0)
    if np.any(targets <= 0) or np.any(
        targets >= np.count_nonzero(e > e.max() * 1.0e-12)
    ):
        raise ValueError("infeasible degrees of freedom")
    df = lambda a: np.sum(e / (e + a))
    v = np.array(
        [
            np.exp(
                brentq(
                    lambda a: df(np.exp(a)) - t,
                    np.log(e.max()) - 32,
                    np.log(e.max()) + 14,
                )
            )
            for t in targets
        ]
    )
    return v, np.array([df(a) for a in v])


def dual(train, cross, transform, response, targets):
    """Solve all diagonal or coupled ridge regressions in sample space.

    train[k] is the n-by-n kernel for coordinate k including its feature scale.
    Targets index reference complexities. The second dimension of the output
    indexes right hand sides sharing the same metric and ridge penalty.
    """
    n = train.shape[1]
    if transform is None:
        e, v = np.linalg.eigh(train)
        e = np.maximum(e, 0.0)
        lam, df = penalties(e, targets)
        b = np.einsum("ktj,rtk->rkj", v, response)
        projection = cross @ v
        value = np.einsum(
            "kqj,arkj->arqk",
            projection,
            b[None] / (e[None, None] + lam[:, None, None, None]),
        )
    else:
        design = np.einsum(
            "tik,kts,sjk->tisj", transform, train, transform, optimize=True
        ).reshape(n * 10, n * 10)
        e, v = np.linalg.eigh(design)
        e = np.maximum(e, 0.0)
        lam, df = penalties(e, targets)
        r = response.reshape(len(response), -1) @ v
        alpha = ((r[None] / (e[None, None] + lam[:, None, None])) @ v.T).reshape(
            len(lam), len(r), n, 10
        )
        value = np.einsum("kqt,tik,arti->arqk", cross, transform, alpha, optimize=True)
    return value, lam, df


def prediction(x, n, avg, sd, g, gtest, b, m, h, c, targets, ridge):
    data = np.ascontiguousarray((x * sd).transpose(2, 0, 1))
    train = data[:, :n] @ data[:, :n].transpose(0, 2, 1)
    cross = data[:, n:] @ data[:, :n].transpose(0, 2, 1)
    gm = g @ avg
    raw = b - avg
    margin = m - gm
    w, v = np.linalg.eigh(g)
    root = (v * np.sqrt(w)[:, None, :]) @ v.transpose(0, 2, 1)
    a, la, da = dual(train, cross, None, np.stack([raw, margin]), targets)
    s, ls, ds = dual(
        train, cross, root, np.einsum("tij,tj->ti", root, raw)[None], targets
    )
    q, lq, dq = dual(train, cross, g, np.stack([margin, c * h - gm]), targets)
    B = a[:, 1].transpose(1, 2, 0)
    inverse = np.linalg.solve(gtest, B).transpose(2, 0, 1)
    regular = np.linalg.solve(gtest + ridge * np.eye(10), B).transpose(2, 0, 1)
    forecasts = avg + np.stack([a[:, 0], s[:, 0], q[:, 0], q[:, 1], inverse, regular])
    return (
        forecasts,
        np.stack([la, ls, lq, lq, la, la]),
        np.stack([da, ds, dq, dq, da, da]),
    )


def annual(states, slots, years, panel, train, test, goal, ridge):
    if train[-1] + 2 != test[0] or years.max() > 2017:
        raise ValueError("calendar gap or intake violation")
    b = panel["b"][train]
    avg = b.mean(0)
    sd = b.std(0)
    g, m, h, c = loss_labels(
        panel["z"][train], b, panel["y"][train], panel["eligible"][train]
    )
    gt = risk_matrix(panel["z"][test], panel["eligible"][test])
    out = np.empty((6, 2, 3, len(test), 4, 10))
    logs = []
    for model in range(2):
        for lag in range(4):
            data = states[model, (np.r_[train, test] - lag)[:, None], slots]
            x, keep = standardize(data, train, years, True)
            target = goal[model, :, lag]
            v, p, df = prediction(
                x, len(train), avg, sd, g, gt, b, m, h, c, target, ridge
            )
            out[:, model, :, :, lag] = v
            for i, name in enumerate(OBJECTIVES):
                for j in range(3):
                    logs.append(
                        (
                            name,
                            model,
                            j,
                            lag,
                            p[i, j],
                            df[i, j],
                            target[j],
                            int(keep.all(1).sum()),
                        )
                    )
    return out, logs, c
