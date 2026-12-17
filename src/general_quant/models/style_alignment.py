"""Frozen univariate alignment forecasts of industry style premia."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def matured(clock, pos):
    stamp = clock.execution_close_date.iloc[pos]
    valid = (clock.label_available_at < stamp) & (clock.return_end_close_date < stamp)
    return np.flatnonzero(valid.to_numpy() & (np.arange(len(clock)) < pos))


def alignment(signals, z):
    """T x G x N -> T x G x K Spearman, strictly contemporaneous."""
    out = np.full((*signals.shape[:2], z.shape[2]), np.nan)
    for t, group in enumerate(signals):
        for j, s in enumerate(group):
            good = np.isfinite(s)
            if good.sum() < 24 or np.ptp(s[good]) == 0:
                continue
            r = rankdata(np.column_stack([s[good], z[t, good]]), axis=0)
            r -= r.mean(0)
            scale = np.linalg.norm(r, axis=0)
            out[t, j] = (r[:, 0] @ r[:, 1:]) / (scale[0] * scale[1:])
    return out


def freeze(state, b, ix):
    x = state[ix]
    n = np.isfinite(x).sum(0)
    mu = np.nansum(x, axis=0) / np.maximum(n, 1)
    center = np.nan_to_num(state - mu)
    sigma = center[ix].std(0)
    u = center / np.where(sigma > 1e-12, sigma, 1)
    ref = b[ix].mean(0)
    sd = b[ix].std(0)
    rho = (u[ix] * (b[ix, None, :] - ref)).mean(0) / sd
    ok = (n >= 28) & (sigma > 1e-12)
    if not ok.all(1).any():
        raise ValueError("no common signal support")
    picked = np.where(ok, np.abs(rho), -1).argmax(0)
    shared = np.where(ok.all(1), (rho**2).mean(1), -1).argmax()
    pred = ref + 0.5 * u * rho * sd
    return pred, picked, shared, ref, rho, ok


def blocks(n, length, draws, seed):
    gen = np.random.default_rng(seed)
    s = gen.integers(n, size=(draws, (n + length - 1) // length))
    return ((s[..., None] + np.arange(length)) % n).reshape(draws, -1)[:, :n]


def fdr(p):
    p = np.asarray(p)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[
        ::-1
    ]
    return np.minimum(q[np.argsort(order)], 1)


def evaluate_gp(pred, choice, common, ref, rho, ok, b, names, boot):
    rows = []
    for k, name in enumerate(names):
        base = (b[:, k] - ref[k]) ** 2
        shared = (b[:, k] - pred[:, common, k]) ** 2
        for j in range(len(ok)):
            s = pred[:, j, k]
            err = (b[:, k] - s) ** 2
            d = base - err
            delta = d.mean()
            p = (1 + ((d[boot].mean(1) - delta) >= delta).sum()) / (len(boot) + 1)
            i = len(d) // 2
            rows.append(
                dict(
                    style=name,
                    gp=j,
                    eligible=ok[j, k],
                    selected=choice[k] == j,
                    shared=j == common,
                    train_r=rho[j, k],
                    oos_r=np.corrcoef(s, b[:, k])[0, 1] if s.std() > 1e-14 else np.nan,
                    hit=(s * b[:, k] > 0).mean(),
                    mse_gain=1 - err.mean() / base.mean(),
                    gain_vs_shared=1 - err.mean() / shared.mean(),
                    first_gain=1 - err[:i].mean() / base[:i].mean(),
                    second_gain=1 - err[i:].mean() / base[i:].mean(),
                    p=p if ok[j, k] else 1.0,
                )
            )
    table = pd.DataFrame(rows)
    table["q_all"] = fdr(table.p)
    table.loc[table.selected, "q_selected"] = fdr(table.loc[table.selected, "p"])
    table["pass_specific"] = (
        table.selected
        & (table.q_selected <= 0.1)
        & (table.first_gain > 0)
        & (table.second_gain > 0)
        & (table.gain_vs_shared > 0)
    )
    return table
