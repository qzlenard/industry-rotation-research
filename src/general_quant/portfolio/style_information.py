"""Pure top-five industry portfolios with centered market Beta and equal ex-ante risk."""

import os
import numpy as np
from .beta_sleeve import baskets
from .style_beta_matching import basket_risk, ExposureSet, best


def initialize(gate):
    global barrier
    barrier = gate


def allocate(t, scores, physical, cov, params):
    # Score array: paired source/draw/goal, model, industry.
    if scores.shape[1:] != (2, 30) or not np.isfinite(scores).all():
        raise ValueError("invalid contemporaneous scores")
    b = baskets(30)
    te = basket_risk(b, cov)
    active = (physical - physical.mean())[b].mean(1)
    rank = np.argsort(-scores, axis=-1, kind="stable")
    picks = np.sort(rank[:, :, :5], axis=-1)
    code = 30 ** np.arange(4, -1, -1, dtype=np.int64)
    origin = np.searchsorted(b @ code, picks @ code)
    assert np.array_equal(b[origin], picks)
    target = min(params["budget"], float(te[origin].min()))
    tol = params["beta_tolerance"]
    out = []
    for scaled in (False, True):
        eligible = te >= target - 1e-12 if scaled else np.ones(len(te), bool)
        fraction = np.minimum(1.0, target / te) if scaled else np.ones(len(te))
        beta = active * fraction
        space = ExposureSet(beta[:, None], eligible, [tol])
        mid = beta[origin].mean(1)
        zero, shift = space.query([0.0])
        if abs(shift[0]) > 1e-10:
            raise ValueError("no common zero-Beta portfolio")
        result = np.zeros((len(scores), 3, 2), dtype=np.int64)
        result[:, 0] = origin
        count = np.zeros((len(scores), 3))
        count[:, 0] = eligible.sum()
        count[:, 2] = len(zero)
        delta = np.zeros_like(mid)
        for j, m in enumerate(mid):
            allowed, move = space.query([m])
            count[j, 1] = len(allowed)
            delta[j] = move[0]
            for k in range(2):
                result[j, 1, k] = best(scores[j, k], b, allowed)
                result[j, 2, k] = best(scores[j, k], b, zero)
        err = np.abs(beta[result[:, 1]] - (mid + delta)[:, None])
        assert err.max() <= tol + 1e-10 and abs(beta[result[:, 2]]).max() <= tol + 1e-10
        ratios = fraction[result]
        if scaled:
            assert abs(te[result] * ratios - target).max() < 1.0e-10
        out.append(
            (
                b[result].astype(np.int8),
                ratios,
                beta[result],
                te[result] * ratios,
                count,
                mid,
                delta,
            )
        )
    return target, out


def work(job):
    t = job[0]
    if t < 24:
        barrier.wait(timeout=360)
    return os.getpid(), allocate(*job)
