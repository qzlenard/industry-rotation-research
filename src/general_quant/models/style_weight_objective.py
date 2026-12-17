"""Model selection with a per-path, same-arm-frequency validation control."""

import numpy as np


def selection_scores(actions, dynamic_net, fixed_net, *, full_ledger=True):
    """Input [time,input,candidate,path], [input,candidate,path,time], [time,path,arm].

    Call only on settled validation rows. Dynamic and fixed accounts must share
    start, horizon, one-way cost and notional. No frequency enters predictions.
    """
    a, y, f = map(np.asarray, (actions, dynamic_net, fixed_net))
    if a.ndim != 4 or f.ndim != 3 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("invalid action or fixed panel")
    t, h, r, p = a.shape
    if t < 2 or y.shape != (h, r, p, t) or f.shape[:2] != (t, p) or min(h, r, p) < 1:
        raise ValueError("misaligned validation histories")
    if (
        a.min() < 0
        or a.max() >= f.shape[2]
        or not np.isfinite(y).all()
        or not np.isfinite(f).all()
    ):
        raise ValueError("unavailable payoff or invalid action")
    frequencies = np.eye(f.shape[2])[a].mean(0)
    fixed_mean = f.mean(0)
    matched = np.einsum("hrpk,pk->hrp", frequencies, fixed_mean)
    path_gap = y.mean(3) - matched
    # A constant arm from identical opening positions must reproduce its fixed ledger.
    static = (a == a[:1]).all(0)
    if full_ledger and np.any(abs(path_gap[static]) > 1.0e-8):
        raise ValueError("fixed and dynamic account resets disagree")
    if full_ledger:
        path_gap[static] = 0.0
    return dict(
        net=y.mean((2, 3)),
        matched=matched.mean(2),
        timing=path_gap.mean(2),
        changing=(~static).mean(2),
        frequencies=frequencies,
    )


def select_rho(scores, candidates, objective):
    """Pre-sorted grid with deterministic equal-score preference."""
    if objective not in ("net", "timing"):
        raise ValueError("unknown selection objective")
    opts = np.asarray(candidates, dtype=float)
    matrix = scores[objective]
    if (
        opts.ndim != 1
        or matrix.ndim != 2
        or matrix.shape[1] != len(opts)
        or not len(opts)
        or not np.isfinite(opts).all()
        or np.any(np.diff(opts) <= 0)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("invalid candidate grid")
    return opts[np.argmax(matrix, axis=1)]
