"""W ordinal solver, with an initial penalty scaled from the matched Y2 training fit."""

import numpy as np
from .style_window_w0_w7 import WindowFit, pair_data, TARGETS
from .style_admission_features import prepare


def calibrated(fit, loss, avg, sd, start, goal):
    log = np.log(start)
    w = None
    prev = old = None
    for it in range(6):
        w, df, err = fit.single(loss, avg, sd, np.exp(log), w)
        gap = df - goal
        if abs(gap) < 0.012:
            return fit.restore(w, sd), np.exp(log), df, err, it + 1
        slope = (
            0.55 * goal
            if it == 0
            else np.clip((prev - gap) / (log - old), 0.25 * goal, 0.95 * goal)
        )
        prev, old = gap, log
        log += np.clip(gap / slope, -1, 1)
    return fit.match(loss, avg, sd, np.exp(log), goal)


def fit_one(states, train, test, birth, ids, extra, arm, panel, ref, prices, m, lag):
    n = len(train)
    rows = np.r_[train, test]
    x, keep = prepare(states[m], rows, train, ids, birth, lag, arm, extra)
    b = panel["b"][train]
    sd = b.std(0)
    avg = b.mean(0)
    fit = WindowFit(x[:n])
    prediction = np.empty((3, len(test), 10))
    log = []
    gram = fit.gram
    trace = np.trace(gram, axis1=1, axis2=2)
    eff = trace**2 / np.einsum("ijk,ijk->i", gram, gram)
    for h, key in enumerate(TARGETS):
        target = ref[m, h, lag]
        loss = pair_data(
            panel["y"][train], panel["z"][train], panel["eligible"][train], sd, key
        )
        initial = prices[m, h, lag] * trace.mean()
        coef, lam, df, err, it = calibrated(fit, loss, avg, sd, initial, target)
        prediction[h] = avg + np.einsum("tfk,fk->tk", x[n:], coef)
        log.append(
            [m, h, lag, x.shape[1], int(keep.all(1).sum()), lam, df, target, err, it]
        )
    return (
        prediction,
        log,
        np.column_stack((trace, eff, keep.sum(0), np.any(x[:n] != 0, axis=0).sum(0))),
    )
