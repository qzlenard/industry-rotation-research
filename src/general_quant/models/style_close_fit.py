"""Visibility-aware schedules, fixed-complexity fitting and linear mixed-target basis."""

import numpy as np
from .style_gp_growth import standardize
from .style_window_w0_w7 import WindowFit, pair_data, eligible_window, TARGETS
from .style_admission_fit import calibrated
from .style_weight_objects import loss_labels, dual
from .style_mh_combination import combine_labels


def window_plan(ready, cutoff):
    for t in range(48, 124):
        tr = eligible_window(ready, cutoff[t], 3)
        if tr[-1] != t - 2:
            raise ValueError("embargo")
        if t % 12 == 0:
            block = np.arange(t, min(t + 12, 124))
            yield "W0", tr, block
            if t == 48:
                yield "W1", tr, np.arange(t, 124)
            else:
                for key, n in [("W2", 44), ("W3", 60), ("W4", 84)]:
                    if len(tr) >= n:
                        yield key, tr[-n:], block
            yield "W5", tr, block
        else:
            yield "W6M", tr, np.arange(t, min(t + (3 if t % 3 == 0 else 1), 124))


def time_design(raw, tr, birth):
    if tr[0] == 3:
        return standardize(raw, tr, birth, True)
    n = len(tr)
    first = (birth - 2015) * 12 + 3
    count = (tr[:, None] >= first).sum(0)
    if count.min() < 8 or not np.all(np.diff(tr) == 1):
        raise ValueError("unseasoned or disjoint")
    seen = np.isfinite(raw[:n]) & (tr[:, None, None] >= first[None, :, None])
    num = seen.sum(0)
    mu = np.sum(raw[:n], axis=0, where=seen) / np.maximum(num, 1)
    x = raw - mu
    np.copyto(x[:n], 0.0, where=~seen)
    np.nan_to_num(x, copy=False)
    sd = np.sqrt(np.einsum("tfi,tfi->fi", x[:n], x[:n]) / count[:, None])
    keep = (num >= np.ceil(0.8 * count[:, None])) & (sd > 1.0e-12)
    x /= np.where(keep, sd, 1.0)
    x *= keep
    return x, keep


def setup(panel, tr, half=None, base=False, ordinal=True):
    b, z, y, ok = [panel[k][tr] for k in ("b", "z", "y", "eligible")]
    g, m, h, c = loss_labels(z, b, y, ok)
    weights = np.ones(len(tr)) if half is None else np.exp2((tr - tr[-1]) / half)
    weights /= weights.mean()
    mu, sd = b.mean(0), b.std(0)
    labels = combine_labels(m, h, c)
    rhs = labels[[0, 1, 3, 4]] - g @ mu
    if base:
        rhs = np.concatenate(
            [rhs, ((m - c * h)[:, None, :] * np.eye(10)).transpose(1, 0, 2)]
        )
    mult = np.sqrt(weights)
    loss = []
    if ordinal:
        for label in TARGETS:
            d, w = pair_data(y, z, ok, sd, label)
            loss.append((d, w * weights[:, None]))
    return mu, sd, g * mult[:, None, None], rhs * mult[None, :, None], loss, c


def solve(x, inputs, goal, init, known=None):
    mu, sd, g, rhs, loss, _ = inputs
    n = len(g)
    design = WindowFit(x[:n]) if known is None else None
    u = np.ascontiguousarray((x * sd).transpose(2, 0, 1))
    gram = u[:, :n] @ u[:, :n].transpose(0, 2, 1)
    cross = u[:, n:] @ u[:, :n].transpose(0, 2, 1)
    delta, pen, edf = dual(gram, cross, g, rhs, goal)
    delta[:, :4] += mu
    result = np.empty((3, 1 + len(rhs), len(x) - n, 10))
    result[:, 1:] = delta
    logs = []
    for i in range(3):
        if known is None:
            theta, price, df, err, it = calibrated(
                design, loss[i], mu, sd, init[i], goal[i]
            )
            result[i, 0] = mu + np.einsum("tfk,fk->tk", x[n:], theta)
        else:
            result[i, 0] = known[i]
            price, df, err, it = [np.nan] * 3 + [0]
        logs.append([goal[i], edf[i], pen[i], df, price, err, it])
    return result, np.asarray(logs)
