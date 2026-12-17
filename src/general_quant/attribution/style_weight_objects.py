"""Matched controls for targeting slopes, marginal projections and actual positions."""

import numpy as np
import pandas as pd
from .style_family_losses import corr, rank, accounts
from .style_gp_scale import account
from .style_weight_separation import performance
from .style_window_w0_w7 import risk_stats, shift_timing
from general_quant.models.style_alignment import blocks
from general_quant.portfolio.style_weight_objects import exposure

FIELDS = "net10 net0 net20 net50 ic hits beta_joint eight_joint residual cost beta te turn sleeve hhi".split()


def measurements(arm, model, book, z, b, m, h, y, c, physical, prem, px, features):
    score, ids, _, coef = book
    pred = (score @ z / 30).transpose(1, 0, 2)
    traded = exposure(ids, z).transpose(1, 0, 2)
    truth = y - y.mean(1, keepdims=True)
    raw = physical - physical.mean(1, keepdims=True)
    implied = (
        np.einsum("tpi,ti->pt", score, raw / (raw * raw).sum(1, keepdims=True)) * 1.0e4
    )
    errors = dict(
        F=coef - b,
        S=score - truth[:, None],
        M=pred - m,
        H=pred - c[:, None] * h,
        P=traded - h,
    )
    row = dict(
        case=arm,
        model=model,
        **{k: np.mean(v * v) for k, v in errors.items()},
        score_rms=np.mean(score**2) ** 0.5,
        coeff_rms=np.mean(coef**2) ** 0.5,
    )
    targets = []

    def record(k, label, x, actual):
        targets.append(
            dict(
                case=arm,
                model=model,
                kind=k,
                axis=label,
                correlation=corr(x, actual).mean(),
                spearman=corr(rank(x), rank(actual)).mean(),
                accuracy=(x * actual > 0).mean(),
                rmse=np.mean((x - actual) ** 2) ** 0.5,
                rms=np.mean(x * x) ** 0.5,
            )
        )

    for k, a, r in [
        ("F", coef, b),
        ("M", pred, m),
        ("H", pred / c[:, None], h),
        ("P", traded, h),
    ]:
        for j, label in enumerate(features):
            record(k, label, a[:, :, j], r[:, j])
    for k, tr in [("implied_beta", prem), ("index", px)]:
        record("raw", k, implied, tr)
    return row, targets


def overlap(ids, base):
    return (ids[:, :, :, None] == base[:, :, None, :]).sum((2, 3)).T


def ledger(
    key, picks, k, score, instruction, base, y, ex, cov, budget, real, dates, px, prem
):
    arm, model, route = key
    n = len(picks)
    y, ex, cov, dates, px, prem = [arr[-n:] for arr in (y, ex, cov, dates, px, prem)]
    b = accounts(np.full((n, 1, 30), 1 / 30), y)
    bench = b[0][0] * 1.0e4 - 10 * b[1][0]
    a, _ = account(
        picks,
        k,
        y,
        ex,
        cov,
        budget[-n:] if route == "P1" else None,
        {s: v[-n:] for s, v in real.items()},
    )
    a["ic"] = corr(rank(score), rank(y)[:, None, :]).T
    a["k"] = instruction.T
    idx = pd.MultiIndex.from_product(
        [["L2", "U", "L3"], range(24), dates], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    meta = dict(case=arm, model=model, route=route)
    row, pf, yr = performance(
        a, dates, idx.iloc[::n, :2].reset_index(drop=True), meta, bench, [0, 10, 20, 50]
    )
    matched = overlap(picks, base)
    row.update(
        **meta,
        **risk_stats(a, px, prem),
        benchmark=bench.mean(),
        fee=a["cost"].mean(),
        months=n,
        icir=a["ic"].mean() / a["ic"].mean(0).std(),
        common=matched.mean(),
        same=(matched == 5).mean(),
    )
    data = {name: a[name] for name in FIELDS}
    idx = idx.assign(
        **meta,
        **{q: v.ravel() for q, v in data.items()},
        k=a["k"].ravel(),
        common=matched.ravel(),
        market=shift_timing(a["beta"], px).ravel(),
        style=shift_timing(a["beta"], prem).ravel(),
    )
    return key, data, row, pf, yr, idx


def resample(n, reps, seed):
    out = {}
    for length in (3, 6, 12):
        ix = blocks(n, length, reps, seed)
        w = np.zeros((reps, n))
        np.add.at(w, (np.arange(reps)[:, None], ix), 1 / n)
        out[length] = w
    return out


def matched(dynamic, fixed, act):
    """Rows carry observed actions, columns the months earning fixed-sleeve returns."""
    n, p, k = fixed.shape
    if dynamic.shape != (p, n) or act.shape != (n, p):
        raise ValueError("paths misaligned")
    return (
        dynamic.mean(0)[:, None] - np.einsum("tpk,spk->ts", np.eye(k)[act], fixed) / p
    )


def decision(pairs, draws, primary, base, margin):
    use = pairs[
        (pairs.metric == "net10")
        & (pairs.route == "P0")
        & pairs.case.isin(primary)
        & (pairs.base == base)
    ]
    assert len(use) == 8
    rep = np.stack([draws[r.case, r.base, r.model, r.route] for r in use.itertuples()])
    sd = rep.std(1, ddof=1)
    distance = abs(rep - use.delta.to_numpy()[:, None])
    level = np.quantile(
        np.divide(
            distance,
            sd[:, None],
            out=np.zeros_like(distance),
            where=sd[:, None] > 1.0e-10,
        ).max(0),
        0.95,
    )
    pairs.loc[use.index, "joint_low"] = use.delta - sd * level
    pairs.loc[use.index, "joint_high"] = use.delta + sd * level
    for i, r in pairs.loc[use.index].iterrows():
        other = pairs[
            (pairs.case == r.case) & (pairs.base == base) & (pairs.model == r.model)
        ]
        good = other[(other.metric == "net10") & (other.route == "P1")].delta.item() > 0
        if base == "Base":
            t = other[other.metric == "timing"]
            assert len(t) == 2
            good = good and (t.delta > 0).all()
        pairs.loc[i, "passed"] = bool(
            good
            and r.delta > margin
            and min(r.joint_low, r.first, r.second) > 0
            and sum(k > 0 for k in (r.L2, r.U, r.L3)) >= 2
        )
    return [
        arm for arm in primary if pairs.loc[use.index[use.case == arm], "passed"].all()
    ]
