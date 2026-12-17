"""Active market exposure constraints for multiple simultaneous paired comparisons."""

import os
import numpy as np
from .beta_sleeve import baskets
from .style_beta_matching import basket_risk, ExposureSet, TOL


def targets(space, values):
    v = values / space.width[0]
    lo = np.searchsorted(space.sorted, v - (1 + TOL))
    hi = np.searchsorted(space.sorted, v + (1 + TOL), side="right")
    delta = np.zeros(len(v))
    for j in np.flatnonzero(lo == hi):
        u = space.grid[:, 0]
        hit = np.argmin(np.abs(u - v[j]))
        delta[j] = (u[hit] - v[j]) * space.width[0]
        lo[j] = np.searchsorted(space.sorted, u[hit] - (1 + TOL))
        hi[j] = np.searchsorted(space.sorted, u[hit] + (1 + TOL), side="right")
    return lo, hi, delta


def best_many(scores, b, space, origin, beta, ix, values):
    """Optimize over contiguous Beta ranges, retaining the original optimum if eligible."""
    lo, hi, delta = targets(space, values)
    order = space.ids[space.order]
    a, c, d, e, f = np.ascontiguousarray(b[order].T, dtype=np.intp)
    ids = origin[ix].copy()
    # Use exact range membership even at floating point boundaries.
    loc = np.full(len(b), -1, int)
    loc[order] = np.arange(len(order))
    pos = loc[ids]
    for j in np.flatnonzero((pos < lo) | (pos >= hi)):
        s = scores[ix[j]]
        r = slice(lo[j], hi[j])
        score = s[a[r]] + s[c[r]] + s[d[r]] + s[e[r]] + s[f[r]]
        ids[j] = order[r][score == score.max()].min()
    err = np.abs(beta[ids] - values - delta)
    if np.max(err) > space.width[0] + 1.0e-10:
        raise ArithmeticError("Beta match")
    return ids, delta, hi - lo


def choose(scores, physical, cov, m, left, right):
    """All calculations use only current signals and a lagged covariance matrix."""
    if scores.ndim != 2 or scores.shape[1] != 30 or not np.isfinite(scores).all():
        raise ValueError("expected 30 finished industry scores")
    b = baskets(30)
    te = basket_risk(b, cov)
    active = (physical - physical.mean())[b].mean(1)
    rank = np.argsort(-scores, axis=1, kind="stable")
    picks = np.sort(rank[:, :5], axis=1)
    code = 30 ** np.arange(4, -1, -1, dtype=np.int64)
    origin = np.searchsorted(b @ code, picks @ code)
    assert np.array_equal(b[origin], picks)
    cap = min(m["budget"], float(te[origin].min()))
    out = []
    for scaled in (False, True):
        eligible = te >= cap - 1.0e-12 if scaled else np.ones(len(b), bool)
        frac = np.minimum(1.0, cap / te) if scaled else np.ones(len(b))
        beta = active * frac
        space = ExposureSet(beta[:, None], eligible, [m["beta_tolerance"]])
        mid = (beta[origin[left]] + beta[origin[right]]) * 0.5
        ix = np.concatenate([np.arange(len(origin)), left, right])
        goals = np.concatenate([np.zeros(len(origin)), mid, mid])
        ids, delta, count = best_many(scores, b, space, origin, beta, ix, goals)
        n = len(origin)
        k = len(mid)
        if np.any(delta[:n]) or not np.array_equal(delta[n : n + k], delta[n + k :]):
            raise ArithmeticError("zero infeasible or incompatible exposure targets")
        allids = np.r_[origin, ids]
        r = frac[allids]
        if scaled:
            np.testing.assert_allclose(te[allids] * r, cap, atol=1.0e-11, rtol=0)
        out.append(
            (
                allids.astype(np.int32),
                r,
                beta[allids],
                te[allids] * r,
                mid,
                delta[n : n + k],
                count[n : n + k],
                int(count[0]),
            )
        )
    return cap, out


def initialize(gate, left, right, m):
    global shared
    shared = gate, left, right, m


def work(job):
    gate, left, right, m = shared
    t, scores, ph, cov = job
    if t < 24:
        gate.wait(timeout=360)
    return os.getpid(), choose(scores, ph, cov, m, left, right)
