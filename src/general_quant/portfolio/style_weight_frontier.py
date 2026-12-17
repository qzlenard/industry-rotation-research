"""Attainable five-industry baskets on a ray of scores. No outcome is used in this module."""

import numpy as np
from .style_beta_matching import basket_risk

UPPER = np.triu_indices(30, 1)


def frontier(a, b, cov):
    """Each holding set persists over a connected interval, because all 125 inequalities are linear."""
    if a.shape != (30,) or b.shape != (30,) or not np.all(np.isfinite(a + b)):
        raise ValueError("incomplete scores")
    i, j = UPPER
    diff = b[i] - b[j]
    cross = np.divide(a[j] - a[i], diff, out=np.zeros_like(diff), where=diff != 0)
    left = np.unique(np.r_[0.0, cross[cross > 0]])
    query = np.r_[(left[:-1] + left[1:]) / 2, 2 * left[-1] + 1]
    points = a[None] + query[:, None] * b
    idx = np.sort(np.argpartition(-points, 4, axis=1)[:, :5], axis=1)
    keep = np.r_[True, (np.diff(idx, axis=0) != 0).any(1)]
    ids = idx[keep].astype("uint8")
    lo = left[keep]
    hi = np.r_[lo[1:], np.inf]
    te = basket_risk(ids, cov)
    if len(np.unique(ids, axis=0)) != len(ids):
        raise ArithmeticError("unstable tie in line arrangement")
    return ids, lo, hi, te


def lookup(front, k):
    return np.searchsorted(front[1], k, side="right") - 1


def positions(ids, ratio):
    w = np.zeros((*ids.shape[:-1], 30))
    np.put_along_axis(w, ids, 0.2, axis=-1)
    return 1 / 30 + (w - 1 / 30) * np.asarray(ratio)[..., None]


def scores(coeff, z):
    x = np.einsum("ptk,tnk->tpn", coeff, z)
    beta = z[:, :, [0, 9]]
    b = np.einsum("tij,tpj->tpi", beta @ np.linalg.pinv(beta), x)
    return x - b, b


def grid_ids(a, b, grid):
    return np.stack(
        [
            np.sort(np.argsort(-(a + k * b), axis=-1, kind="stable")[..., :5], axis=-1)
            for k in grid
        ],
        axis=2,
    ).astype("uint8")


def row_fronts(args):
    a, b, cov = args
    rows = []
    lower = np.inf
    for intercept, slope in zip(a, b):
        f = frontier(intercept, slope, cov)
        rows.append(f)
        lower = min(lower, f[3].min())
    return rows, lower
