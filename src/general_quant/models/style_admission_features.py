"""Visibility-masked grouped designs and incremental direction controls."""

import numpy as np
from scipy.sparse import csr_matrix
from .style_gp_growth import standardize
from .style_admission_roster import subset


def competition(states, train, birth, b, group, preferred):
    """Train-only 1D slope competition, final third reserved with one-month embargo."""
    n = len(train)
    split = n * 2 // 3
    x = np.mean([states[train - l] for l in range(4)], axis=0)
    x[train[:, None] < (birth[None, :] - 2015) * 12 + 3] = np.nan
    a = x[: split - 1]
    valid = np.isfinite(a)
    cnt = valid.sum(0)
    mean = np.nansum(a, axis=0) / np.maximum(cnt, 1)
    y = b[: split - 1]
    mu = y.mean(0)
    u = np.nan_to_num(a - mean)
    var = np.sum(u * u, axis=0)
    slope = np.einsum("tfi,ti->fi", u, y - mu) / np.maximum(var * 1.1, 1.0e-10)
    d = x[split:] - mean
    m = np.isfinite(d)
    q = (b[split:] - mu)[:, None, :]
    gain = np.nansum(2 * q * d * slope - (d * slope) ** 2, axis=0)
    value = (gain / np.maximum((m * q**2).sum(0), 1.0e-12)).mean(1)
    valid = (cnt.min(1) >= 8) & (m.sum(0).min(1) >= 6)
    score = np.where(valid, value, -np.inf)
    score[preferred] = np.maximum(score[preferred], -1.0e6)
    # Where the incumbent lacks history, avoid automatic promotion of a challenger.
    locked = preferred[~valid[preferred]]
    score[locked] = np.inf
    return subset(group, -score)


def component_weights(states, train, birth, group, orient):
    """One unsupervised loading per family member, pooled across ten O0 inputs."""
    x, _ = standardize(
        np.concatenate([states[train], states[train[-1:]]]), train, birth, True
    )
    x = x[:-1].transpose(1, 0, 2).reshape(len(birth), -1)
    order = np.argsort(group, kind="stable")
    weights = orient.astype(float).copy()
    for ids in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if len(ids) < 2 or group[ids[0]] < 0:
            continue
        u = x[ids]
        if len(ids) < 80:
            values, v = np.linalg.eigh(u @ u.T)
            w = v[:, -1]
        else:
            from scipy.sparse.linalg import eigsh, LinearOperator

            op = LinearOperator(
                (len(ids), len(ids)), matvec=lambda a: u @ (u.T @ a), dtype=float
            )
            values, v = eigsh(
                op, k=1, which="LA", v0=orient[ids].astype(float), tol=1.0e-8
            )
            w = v[:, 0]
        if values[-1] > 1.0e-10:
            weights[ids] = w / abs(w).sum()
    return weights


def components(x, train, years):
    # Multi-output ridge on the early GP dictionary. No fitted values before birth.
    y = x.copy()
    first = np.count_nonzero(years <= 2017)
    assert first == 1069
    old = x[:, :first].transpose(2, 0, 1)
    n = len(train)
    gram = old @ old.transpose(0, 2, 1) / first
    novelty = []
    for v in np.unique(years[first:]):
        ids = np.flatnonzero(years == v)
        lo = (int(v) - 2015) * 12
        if lo >= n:
            raise ValueError("unavailable cohort")
        coef = np.linalg.solve(
            gram[:, lo:n, lo:n] + np.eye(n - lo), x[lo:n, ids].transpose(2, 0, 1)
        )
        fitted = (gram[:, lo:, lo:n] @ coef).transpose(1, 2, 0)
        y[lo:, ids] = fitted
        den = (x[lo:n, ids] ** 2).sum(0)
        err = ((x[lo:n, ids] - y[lo:n, ids]) ** 2).sum(0)
        novelty.append(np.clip(err / np.maximum(1.0e-12, den), 0, 1))
    q = np.concatenate(novelty, axis=0)
    return first, y, q


def new_direction(x, train, years, arm):
    first, fit, q = components(x, train, years)
    if arm == "projection":
        return fit
    if arm == "residual":
        x[:, first:] -= fit[:, first:]
    elif arm == "novelty":
        x[:, first:] *= np.sqrt(q)
    else:
        raise ValueError(arm)
    return x


def group_input(x, train, years, labels, orient, keep, mode):
    _, ids = np.unique(labels, return_inverse=True)
    ids = ids.ravel()
    n = len(train)
    count = np.bincount(ids)
    if mode in ("J10", "J11", "old10", "old11", "gamma25", "gamma75", "gamma100"):
        gamma = {
            "J10": 0.5,
            "J11": 0,
            "old10": 0.5,
            "old11": 0,
            "gamma25": 0.25,
            "gamma75": 0.75,
            "gamma100": 1.0,
        }[mode]
        if gamma:
            x *= np.power(count[ids], -gamma)[None, :, None]
        return x
    # Each cell uses only its actually seasoned group members.
    size = len(count)
    first = (years - 2015) * 12
    member = np.arange(len(years))
    w = csr_matrix((orient, (ids, member)), shape=(size, len(years)))
    v = csr_matrix((np.abs(orient), (ids, member)), shape=w.shape)

    def combine(arr, m):
        return (
            (m @ arr.transpose(1, 0, 2).reshape(len(member), -1))
            .reshape(size, len(x), 10)
            .transpose(1, 0, 2)
        )

    live = (np.arange(len(x))[:, None] >= first) & True
    active = live[:, :, None] & keep
    den = combine(active.astype(float), v)
    y = combine(x, w) / np.where(den > 0, den, 1)
    if mode == "trim":
        order = np.argsort(ids)
        for k in np.where(count >= 10)[0]:
            offset = int(count[:k].sum())
            cols = order[offset : offset + count[k]]
            mask = active[:, cols]
            z = np.sort(
                np.where(mask, x[:, cols] * orient[cols][None, :, None], np.inf), axis=1
            )
            h = mask.sum(1, keepdims=True)
            i = np.arange(len(cols))[None, :, None]
            use = (i >= h // 10) & (i < h - h // 10)
            y[:, k] = np.where(use, z, 0.0).sum(1) / np.maximum(use.sum(1), 1)
    # Scale the family itself without washing out the post-standardization gamma arms.
    var = np.sum(y[:n] ** 2, axis=0) / np.maximum((den[:n] > 0).sum(0), 1)
    y /= np.where(var > 1e-16, np.sqrt(var), 1)
    return y


def prepare(states, rows, train, ids, years, lag, arm, extra):
    if isinstance(ids, list):
        width = max(map(len, ids))
        slots = np.zeros((width, 10), int)
        flag = np.zeros_like(slots, bool)
        for k, cols in enumerate(ids):
            slots[: len(cols), k] = cols
            flag[: len(cols), k] = True
        raw = states[(rows - lag)[:, None, None], slots, np.arange(10)]
        x = np.zeros_like(raw)
        keep = flag.copy()
        for k, cols in enumerate(ids):
            tmp, live = standardize(
                raw[:, : len(cols), k : k + 1], train, years[cols], True
            )
            x[:, : len(cols), k] = tmp[:, :, 0]
            keep[: len(cols), k] = live[:, 0]
        return x, keep
    birth = years[ids]
    x, keep = standardize(states[(rows - lag)[:, None], ids], train, birth, True)
    if arm in ("projection", "residual", "novelty"):
        x = new_direction(x, train, birth, arm)
    elif arm == "lineage":
        x *= extra[None, :, None]
    elif extra is not None:
        group, orient = extra
        x = group_input(x, train, birth, group, orient, keep, arm.split("_")[0])
    return x, keep
