"""Training-only feature visibility and effective dimension matching for GP vintages."""

import numpy as np
from .style_window_w0_w7 import WindowFit, pair_data, eligible_window, TARGETS
from .style_family_losses import design


def cohort(arm, year, years):
    latest = {"Y1": 2015, "Y2": year - 2, "Y3": year - 2, "Y4": year - 1, "Y5": 2017}[
        arm
    ]
    return np.asarray(years) <= latest


def samples(ready, cutoff, t):
    idx = eligible_window(ready, cutoff[t], 3)
    if idx[-1] != t - 2 or len(idx) < 44 or t % 12:
        raise ValueError("unexpected annual training cutoff")
    return idx, np.arange(t, min(t + 12, len(ready)))


def standardize(raw, train, years, strict):
    """raw contains one age, one coordinate system and selected train then query rows."""
    n = len(train)
    if (
        raw.shape[1] != len(years)
        or len(raw) <= n
        or not np.array_equal(train, np.arange(3, n + 3))
    ):
        raise ValueError("unaligned rows")
    if not strict:
        return design(raw, np.arange(n))
    first = (years - 2015) * 12 + 3
    age = train[-1] - first + 1
    if (age < 8).any():
        raise ValueError("immature cohort")
    # Each lag uses only target rows with all four states dated after the annual intake.
    available = train[:, None] >= first
    y = raw[:n]
    seen = np.isfinite(y) & available[:, :, None]
    count = seen.sum(0)
    mean = np.sum(y, axis=0, where=seen) / np.maximum(count, 1)
    x = raw - mean
    np.copyto(x[:n], 0.0, where=~seen)
    np.nan_to_num(x, copy=False)
    sd = np.sqrt(np.einsum("tfi,tfi->fi", x[:n], x[:n]) / age[:, None])
    keep = (count >= np.ceil(0.8 * age[:, None])) & (sd > 1.0e-12)
    x /= np.where(keep, sd, 1.0)
    x *= keep
    return x, keep


def annual_fit(states, slots, years, panel, train, test, arm, goal, initial):
    inds = np.r_[train, test]
    n = len(train)
    b = panel["b"][train]
    avg = b.mean(0)
    sd = b.std(0)
    loss = [
        pair_data(panel["y"][train], panel["z"][train], panel["eligible"][train], sd, t)
        for t in TARGETS
    ]
    out = np.empty((2, 3, len(test), 4, 10))
    log = []
    for m in range(2):
        for lag in range(4):
            raw = states[m, (inds - lag)[:, None], slots[None, :]]
            u, keep = standardize(raw, train, years, arm in ("Y2", "Y5"))
            del raw
            model = WindowFit(u[:n])
            for j, t in enumerate(TARGETS):
                lam = initial[m, j, lag]
                ref = goal[m, j, lag]
                coef, price, df, err, calls = model.match(loss[j], avg, sd, lam, ref)
                out[m, j, :, lag] = avg + np.einsum("tfk,fk->tk", u[n:], coef)
                log.append(
                    (
                        m,
                        t,
                        lag,
                        len(years),
                        int(keep.all(1).sum()),
                        price,
                        df,
                        ref,
                        err,
                        calls,
                    )
                )
            del model, u
    if not np.isfinite(out).all():
        raise ValueError("nonfinite forecast")
    return out, log
