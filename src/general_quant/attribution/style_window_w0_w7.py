"""Pathwise validation and accounting for the W rolling window comparison."""

import numpy as np
import pandas as pd
from general_quant.models.style_window_policy import releases, candidate_actions, infer
from general_quant.models.style_alignment import blocks
from general_quant.models.style_window_w0_w7 import TARGETS
from general_quant.portfolio.style_weight_frontier import positions
from .style_weight_frontier import fixed_pay
from .style_weight_separation import (
    nested_net,
    turnover_matrix,
    ledgers,
    timing_matrix,
    performance,
    describe,
    shuffled_turn,
)
from .style_family_losses import accounts, corr, rank
from .style_beta_matching import decomposition


def segments(index):
    return np.split(np.arange(len(index)), np.flatnonzero(np.diff(index) > 1) + 1)


def label_book(index, picks, y):
    """Do not charge consecutive transitions over an embargoed or skipped month."""
    ledgers0 = []
    hops = []
    for loc in segments(index):
        ii = index[loc]
        ledgers0.append(fixed_pay(picks[ii], y[ii], 10))
        hops.append(
            turnover_matrix(positions(picks[ii], 1.0), y[ii]).transpose(1, 0, 2, 3)
        )
    return np.concatenate(ledgers0), np.concatenate(hops)


def upper_task(t, ix, ready, cutoffs, limit, signals, picks, y, ev, mat):
    use = releases(ix, ready, cutoffs, t, limit)
    known = use[-8:]
    book, _ = label_book(use, picks, y)
    actions = candidate_actions(
        signals[use],
        book,
        ready[use],
        cutoffs[use],
        mat["multipliers"],
        mat["inputs"],
        mat["rho"],
    )
    realized = np.concatenate(
        [nested_net(actions[u], picks[known[u]], y[known[u]]) for u in segments(known)],
        axis=-1,
    )
    fixed, _ = label_book(known, picks, y)
    count = (ready[use][None, :] <= cutoffs[use][:, None]).sum(1)
    reopened, trans = label_book(use[count > 0], picks, y)
    chosen, rho, timing, log = infer(
        signals[use],
        book,
        signals[ev],
        ready[use],
        cutoffs[use],
        realized,
        fixed,
        actions,
        reopened,
        trans,
        mat,
    )
    return chosen, rho, timing, log, use


def kernel(realized, exposure, price):
    """Quadratic form in bootstrap calendar weights with sample means re-estimated."""
    return realized.mean(0)[None, :] - np.outer(exposure.mean(0), price)


def aggregate(a, arm, fixed, px):
    f = np.eye(fixed.shape[-1])[arm.T]
    match = np.einsum("pk,ptk->pt", f.mean(1), fixed)
    actual = a["net10"]
    delta = actual - match
    h = timing_matrix(f, actual, fixed)
    g = kernel(a["beta"] * px, a["beta"], px)
    np.testing.assert_allclose(h.mean(), delta.mean(), atol=1.0e-8)
    return h, g, match


def pricing(z, y, raw):
    c = y - y.mean(1, keepdims=True)
    x = raw - raw.mean(1, keepdims=True)
    return (x * c).sum(1) / (x * x).sum(1) * 1.0e4


def shift_timing(positions0, prices):
    return (positions0 - positions0.mean(1, keepdims=True)) * (prices - prices.mean())


def calculate_leg(
    key,
    sel,
    scale,
    scores,
    y,
    ex,
    cov,
    budget,
    real,
    benchmark,
    dates,
    tag,
    costs,
    multiplier,
):
    case, model, route, rule = key
    acc, _ = ledgers(
        sel, scale, scores, y, ex, cov, budget if route == "P1" else None, real
    )
    meta = dict(case=case, model=model, route=route, rule=rule)
    acc["k"] = multiplier
    perf, stats, years = performance(acc, dates, tag, meta, benchmark, costs)
    return acc, dict(**meta, **perf), stats, years


def sample_weights(length, n, seed, b):
    """Shared 76-month calendar. Restrict weights to each comparison's own dates."""
    draws = blocks(76, b, n, seed)
    out = np.zeros((n, 76))
    np.add.at(out, (np.arange(n)[:, None], draws), 1.0)
    counts = out[:, -length:]
    return counts / counts.sum(1, keepdims=True)


def linear(y):
    return np.broadcast_to(y.mean(0), (y.shape[1], y.shape[1])).copy()


def risk_stats(acc, px, implied):
    market = shift_timing(acc["beta"], px)
    rotated = shift_timing(acc["beta"], implied)
    return dict(
        beta_market=market.mean(),
        beta_style=rotated.mean(),
        beta_level=acc["beta"].mean() * px.mean(),
        joint=acc["beta_joint"].mean(),
        other=acc["eight_joint"].mean(),
        residual=acc["residual"].mean(),
        beta_abs=abs(acc["beta"]).mean(),
        sleeve=acc["sleeve"].mean(),
        beta_pnl=(acc["beta"] * px).mean(),
    )


def ledger_set(
    case, model, dates, y, z, phys, px, cov, budget, split, all_codes, grid, costs
):
    """Run both routes, with one fixed account per arm for the time-frequency control."""
    from general_quant.models.style_channels import axes
    from general_quant.portfolio.style_weight_frontier import grid_ids
    from general_quant.portfolio.style_beta_matching import basket_risk

    a, b = split
    n, p = a.shape[:2]
    ex = np.concatenate(
        [(phys - phys.mean(1, keepdims=True))[:, :, None], axes(z)[0]], axis=2
    )
    prem = pricing(z, y, phys)
    # Reuse the original attribution exactly, adapting its fixed initial offset.
    raw = {
        "z": z,
        "y": y,
        "res": y
        - y.mean(1, keepdims=True)
        - (z @ (np.linalg.pinv(z) @ (y - y.mean(1, keepdims=True))[:, :, None]))[
            :, :, 0
        ],
    }
    realized = decomposition(
        {k: np.concatenate([np.zeros_like(v[:36]), v]) for k, v in raw.items()},
        ex[:, :, 1:],
    )
    idx = pd.MultiIndex.from_product(
        [TARGETS, range(24), dates], names=["target", "draw", "origin"]
    )
    labels = idx.to_frame(index=False)
    tag = labels.iloc[::n, :2].reset_index(drop=True)
    ew = accounts(np.full((n, 1, 30), 1 / 30), y)
    bench = ew[0][0] * 1.0e4 - 10 * ew[1][0]
    pool = grid_ids(a, b, grid)
    ix = np.arange(n)[:, None], np.arange(p)
    codes = {
        "k" + format(v, "g"): np.full((n, p), i, dtype=int) for i, v in enumerate(grid)
    }
    codes.update({k: np.full((n, p), -1, dtype=int) for k in ["projection", "drop"]})
    codes.update(all_codes)
    raw_risk = np.stack(
        [basket_risk(l.reshape(-1, 5), c).reshape(p, -1) for l, c in zip(pool, cov)]
    )
    portfolio = []
    stats = []
    years = []
    monthly = []
    rows = []
    mats = {}
    err = 0.0
    freq = []
    for rt in ("P0", "P1"):
        ratios = (
            budget[:, None, None] / raw_risk if rt == "P1" else np.ones_like(raw_risk)
        )
        trans = turnover_matrix(positions(pool, ratios), y)
        fixed = []
        for rule, code in codes.items():
            key = case, model, rt, rule
            if rule in ("drop", "projection"):
                score = a if rule == "drop" else b
                pick = np.sort(
                    np.argsort(-score, axis=2, kind="stable")[:, :, :5], axis=2
                ).astype("uint8")
                scale = (
                    budget[:, None]
                    / np.stack([basket_risk(l, c) for l, c in zip(pick, cov)])
                    if rt == "P1"
                    else np.ones_like(code, dtype=float)
                )
            else:
                score = a + b * grid[code][..., None]
                pick = pool[(*ix, code)]
                scale = ratios[(*ix, code)]
            acc, row, pf, yr = calculate_leg(
                key,
                pick,
                scale,
                score,
                y,
                ex,
                cov,
                budget,
                realized,
                bench,
                dates,
                tag,
                costs,
                np.where(code < 0, np.nan, grid[code]).T,
            )
            if rt == "P1":
                err = max(err, float(abs(acc["te"] - budget).max()))
            row.update(risk_stats(acc, px, prem))
            row["icir"] = acc["ic"].mean() / acc["ic"].mean(0).std()
            row["timing"] = np.nan
            row["benchmark"] = bench.mean()
            row["fee"] = acc["cost"].mean()
            row["excess"] = acc["net10"].mean() - bench.mean()
            row["timing_first"] = row["timing_second"] = row["timing_no5"] = np.nan
            row["timing_beta"] = row["timing_other"] = row["timing_residual"] = row[
                "timing_fee"
            ] = np.nan
            if rule.startswith("k"):
                fixed.append(acc)
            if rule not in ("drop", "projection"):
                acc["k"] = grid[code].T
                row.update(
                    k=acc["k"].mean(), switching=(np.diff(code, axis=0) != 0).mean()
                )
                for j, k in enumerate(grid):
                    row["f" + format(k, "g")] = (code == j).mean()
            if rule == "k1":
                mats[rt, "net"] = linear(acc["net10"])
                mats[rt, "beta"] = kernel(acc["beta"] * px, acc["beta"], px)
                mats[rt, "style"] = kernel(acc["beta"] * prem, acc["beta"], prem)
                mats[rt, "ic"] = linear(acc["ic"])
                mats[rt, "joint"] = linear(acc["beta_joint"])
                for rate in (0, 20, 50):
                    mats[rt, "net" + str(rate)] = linear(acc["net" + str(rate)])
                for h, name in enumerate(TARGETS):
                    u = slice(h * 24, (h + 1) * 24)
                    mats[rt, "net" + name] = linear(acc["net10"][u])
                    mats[rt, "beta" + name] = kernel(
                        acc["beta"][u] * px, acc["beta"][u], px
                    )
            if rule in ("projection", "drop", "k1.25"):
                mats[rt, rule] = linear(acc["net10"])
            if rule in all_codes:

                def panel(field):
                    return np.stack([v[field] for v in fixed], axis=2)

                f = panel("net10")
                h, g, ref = aggregate(acc, code, f, px)
                freq_mix = np.eye(len(grid))[code.T].mean(1)

                def diff(field):
                    return (
                        acc[field] - np.einsum("pk,ptk->pt", freq_mix, panel(field))
                    ).mean()

                row.update(
                    timing=h.mean(),
                    matched=ref.mean(),
                    timing_beta=diff("beta_joint"),
                    timing_other=diff("eight_joint"),
                    timing_residual=diff("residual"),
                    timing_fee=diff("cost"),
                )
                np.testing.assert_allclose(
                    sum(
                        row["timing_" + v] for v in ("beta", "other", "residual", "fee")
                    ),
                    h.mean(),
                    atol=1.0e-7,
                )
                acc["same"] = ref
                acc["timing"] = acc["net10"] - ref
                row["shuffle"] = (
                    acc["net10"]
                    - (
                        np.einsum("pk,ptk->pt", freq_mix, panel("gross"))
                        - 10 * shuffled_turn(np.eye(len(grid))[code.T].sum(1), trans)
                    )
                ).mean()
                top = np.argsort(acc["timing"].mean(0), kind="stable")[:-5]
                for prefix, slice0 in [
                    ("first", slice(0, n // 2)),
                    ("second", slice(n // 2, None)),
                    ("no5", top),
                ]:
                    row["timing_" + prefix] = h[slice0][:, slice0].mean()
                for rate in costs:
                    row["timing" + str(rate)] = diff("net" + str(rate))
                if rule in ("T_gp", "F_gp", "T_age", "T_both", "C_gp", "M_gp"):
                    name = "active" if rule == "T_gp" else rule
                    mats[rt, name] = h
                    mats[rt, name + "_net"] = linear(acc["net10"])
                    if rule == "T_gp":
                        for j, goal in enumerate(TARGETS):
                            r = slice(24 * j, 24 * j + 24)
                            mats[rt, name + goal] = timing_matrix(
                                np.eye(len(grid))[code[:, r].T], acc["net10"][r], f[r]
                            )
            row["hit_ratio"] = acc["hits"].mean() / 5
            rows.append(row)
            stats.extend(pf)
            years.extend(yr)
            portfolio.append((key, pick, scale))
            meta = dict(zip(["case", "model", "route", "rule"], key))
            avg = positions(pick, scale).mean((0, 1))
            freq.append(dict(**meta, **{f"w{i}": v for i, v in enumerate(avg)}))
            acc["market_contribution"] = shift_timing(acc["beta"], px)
            acc["style_contribution"] = shift_timing(acc["beta"], prem)
            fields = [
                "net0",
                "net10",
                "net20",
                "net50",
                "turn",
                "gross",
                "cost",
                "ic",
                "hits",
                "te",
                "sleeve",
                "beta",
                "beta_joint",
                "eight_joint",
                "residual",
                "market_contribution",
                "style_contribution",
                "timing",
                "same",
                "k",
            ]
            monthly.append(
                labels.assign(**meta, **{k: acc[k].ravel() for k in fields if k in acc})
            )
    for r in ("P0", "P1"):
        mats[r, "T_vs_1"] = mats[r, "active_net"] - mats[r, "net"]
        mats[r, "T_vs_125"] = mats[r, "active_net"] - mats[r, "k1.25"]
        mats[r, "refresh_net"] = mats[r, "active_net"] - mats[r, "F_gp_net"]
        mats[r, "refresh_timing"] = mats[r, "active"] - mats[r, "F_gp"]
        mats[r, "beta_removed"] = mats[r, "net"] - mats[r, "drop"]
        mats[r, "eight_removed"] = mats[r, "net"] - mats[r, "projection"]
    return rows, mats, portfolio, stats, years, monthly, freq, err


def contrast_stats(h, weights):
    """Identical months and bootstrap calendar on both sides of each comparison."""
    n = len(h)
    v = ((weights @ h) * weights).sum(1)
    monthly = (h + h.T).mean(1) - h.mean()
    use = np.argsort(monthly, kind="stable")[:-5]
    return dict(
        delta=h.mean(),
        first=h[: n // 2, : n // 2].mean(),
        second=h[n // 2 :, n // 2 :].mean(),
        exclude_best=h[use][:, use].mean(),
        **describe(v),
    ), v


def infer_job(task):
    seed, n, items = task
    ws = {b: sample_weights(n, 19999, seed, b) for b in (3, 6, 12)}
    return [
        (
            key,
            contrast_stats(h, ws[6]),
            {
                f"{k}{b}": v
                for b in (3, 12)
                for k, v in describe(((ws[b] @ h) * ws[b]).sum(1)).items()
            },
        )
        for key, h in items
    ]


def family_intervals(data, rep, margin):
    df = pd.DataFrame(data)
    use = df[(df.route == "P0") & df.metric.isin(["net", "beta", "active"])]
    assert len(use) == 42
    sims = np.array([rep[i] for i in use.index])
    sd = sims.std(1, ddof=1)
    z = np.divide(
        abs(sims - use.delta.to_numpy()[:, None]),
        sd[:, None],
        out=np.zeros_like(sims),
        where=sd[:, None] > 1.0e-10,
    )
    critical = np.quantile(z.max(0), 0.95)
    df.loc[use.index, "sim_low"] = use.delta.to_numpy() - sd * critical
    df.loc[use.index, "sim_high"] = use.delta.to_numpy() + sd * critical
    df["passes"] = False
    for i, a in df.loc[use.index].iterrows():
        other = df[
            (df.case == a.case)
            & (df.base == a.base)
            & (df.model == a.model)
            & (df.metric == a.metric)
            & (df.route == "P1")
        ]
        assert len(other) == 1
        df.loc[i, "passes"] = bool(
            min(a.sim_low, a["first"], a.second, other.delta.item()) > 1.0e-9
            and sum(a[g] > 1.0e-9 for g in TARGETS) >= 2
            and (a.metric == "beta" or a.delta > margin)
        )
    return df
