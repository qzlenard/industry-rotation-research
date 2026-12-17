"""Continuous style forecasts with a fixed, training-only design."""

import os
import numpy as np


def standardize(state, ix):
    mean = np.nanmean(state[ix], axis=0)
    x = np.nan_to_num(state - mean)
    scale = x[ix].std(axis=0)
    if (scale < 1e-12).any() or not np.isfinite(mean).all():
        raise ValueError("invalid training design")
    return x / scale, mean, scale


def pooled(u, b, ix, penalty):
    """u[date, GP, style]. Objective uses mean squared loss per style."""
    n = len(ix)
    a = b[ix].mean(0)
    x = u[ix].transpose(2, 0, 1)
    xt = x.transpose(0, 2, 1)
    cross = xt @ (b[ix] - a).T[..., None] / n
    gram = xt @ x / n
    ridge = np.linalg.solve(gram + penalty * np.eye(u.shape[1]), cross)
    coef = {"M4": 0.5 * cross[..., 0].T / u.shape[1], "M5": ridge[..., 0].T}
    return {k: a + (u * v).sum(1) for k, v in coef.items()}, coef


def prepare_workers(barrier):
    global _start
    _start = barrier


def drop_one(args):
    _start.wait(timeout=120)
    return ablation(args)


def ablation(args):
    j, u, b, ix, penalty, cut = args
    preds, _ = pooled(np.delete(u, j, axis=1), b, ix, penalty)
    return j, os.getpid(), {k: p[cut:] for k, p in preds.items()}


def forecasts(clock, state, b, cut, penalty):
    from general_quant.models.style_alignment import freeze, matured

    ix = matured(clock, cut)
    if not np.array_equal(ix, np.arange(cut - 1)):
        raise ValueError("training boundary")
    pred, selected, common, ref, _, valid = freeze(state, b, ix)
    if not valid.all():
        raise ValueError("ineligible GP in the frozen 24")
    u, center, scale = standardize(state, ix)
    combined, coef = pooled(u, b, ix, penalty)
    np.testing.assert_allclose(pred.mean(1), combined["M4"], atol=1e-14)
    recent = [matured(clock, i)[-12:] for i in range(cut, len(clock))]
    panel = {
        "M0": np.tile(ref, (len(clock) - cut, 1)),
        "M1": np.array([b[j].mean(0) for j in recent]),
        "M2": pred[cut:, common],
        "M3": pred[cut:, selected, np.arange(b.shape[1])],
        **{k: v[cut:] for k, v in combined.items()},
    }
    return panel, coef, u, center, scale, ix, selected, common
