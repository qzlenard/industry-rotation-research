"""Exact recalibration of all W targets for deterministic dictionaries with a shared design."""

import numpy as np
from .style_admission_features import prepare
from .style_window_w0_w7 import WindowFit, pair_data, TARGETS

SHARED = {
    "J9",
    "J10",
    "J11",
    "trim",
    "pca",
    "competition",
    "gamma25",
    "gamma75",
    "gamma100",
    "old9",
    "old10",
    "old11",
}


def solve_path(fit, loss, avg, sd, prices, targets):
    """Interpolation initializes the convex optimizer only. Every point is refitted and checked."""
    ids = np.argsort(targets)
    order = [0, len(ids) - 1]
    while len(order) < len(ids):
        nearest = np.min(abs(targets[ids, None] - targets[ids[order]]), axis=1)
        nearest[order] = -1.0
        order.append(int(np.argmax(nearest)))
    anchors = []
    records = {}
    for i in ids[order]:
        target = targets[i]
        prior = sorted(anchors, key=lambda item: abs(item[0] - target))[:5]
        if prior:
            a = np.array([p[0] for p in prior])
            indices = np.arange(len(a))
            dist = a[:, None] - a[None, :]
            np.fill_diagonal(dist, 1.0)
            wt = np.prod(
                np.where(indices[:, None] == indices[None, :], 1.0, target - a[None, :])
                / dist,
                axis=1,
            )
            v = wt @ np.stack([p[2] for p in prior])
            log = float(wt @ np.array([p[1] for p in prior]))
            if len(a) == 1:
                log -= (target - a[0]) / (0.55 * target)
        else:
            log = np.log(prices[i])
            v = None
        prev = last = None
        for calls in range(1, 10):
            w, df, err = fit.single(loss, avg, sd, np.exp(log), v)
            gap = df - target
            if abs(gap) < 0.002:
                break
            slope = (
                0.55 * target
                if calls == 1
                else np.clip((prev - gap) / (log - last), 0.25 * target, 0.95 * target)
            )
            prev, last = gap, log
            log += np.clip(gap / slope, -1.0, 1.0)
            v = w
        else:
            raise ArithmeticError("failed shared-design calibration")
        if all(abs(p[0] - df) > 0.05 for p in anchors):
            anchors.append((df, log, w))
        records[i] = (w, np.exp(log), df, err, calls)
    return records


def shared_fit(
    states, train, test, birth, ids, extra, arm, panel, ref, prices, m, lag, h, lock
):
    n = len(train)
    b = panel["b"][train]
    sd = b.std(0)
    avg = b.mean(0)
    with lock:
        x, keep = prepare(
            states[m], np.r_[train, test], train, ids, birth, lag, arm, extra
        )
        fit = WindowFit(x[:n])
        # X_test @ X_train.T @ inverse maps row-space coefficients back to forecasts.
        q = x[n:].transpose(2, 0, 1) @ fit.x.transpose(0, 2, 1) @ fit.inverse
        width = x.shape[1]
        trace = np.trace(fit.gram, axis1=1, axis2=2)
        eff = trace**2 / np.einsum("ijk,ijk->i", fit.gram, fit.gram)
        diagnostic = np.column_stack(
            (trace, eff, keep.sum(0), np.any(x[:n] != 0, axis=0).sum(0))
        )
        del x, fit.x
    loss = pair_data(
        panel["y"][train], panel["z"][train], panel["eligible"][train], sd, TARGETS[h]
    )
    records = solve_path(fit, loss, avg, sd, prices * trace.mean(), ref)
    forecasts = np.empty((len(ref), len(test), 10))
    rows = []
    for i, (w, price, df, err, calls) in records.items():
        forecasts[i] = avg + sd * np.einsum("ktn,kn->tk", q, w.reshape(10, -1))
        rows.append(
            [i, m, h, lag, width, int(keep.all(1).sum()), price, df, ref[i], err, calls]
        )
    return forecasts, rows, diagnostic
