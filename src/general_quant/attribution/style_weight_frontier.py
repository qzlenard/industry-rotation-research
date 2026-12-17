"""Hindsight ceilings and calendar evidence, isolated from weight fitting."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from general_quant.portfolio.beta_sleeve import baskets
from general_quant.portfolio.style_beta_matching import basket_risk
from general_quant.portfolio.style_weight_frontier import positions, lookup
from .style_axis_expansion import Inference, calendar
from .style_beta_matching import decomposition
from .style_gp_scale import account
from .style_gp_sources import covpay
from .style_family_losses import accounts, corr, rank, summary


def maximize(weights, y, cost):
    """Full-information Bellman recursion for log terminal wealth, no terminal liquidation."""
    if len(weights) != len(y) or cost < 0 or np.min(1 + y) <= 2 * cost:
        raise ValueError("invalid payoff")
    ptr = []
    post = None
    for t, w in enumerate(weights):
        gross = w @ y[t]
        if t == 0:
            value = np.log1p(gross - cost)
        else:
            trans = cdist(post, w, metric="cityblock")
            links = value[:, None] + np.log1p(gross[None, :] - cost * trans)
            ptr.append(links.argmax(0))
            value = links.max(0)
        post = w * (1 + y[t]) / (1 + gross[:, None])
    chain = [value.argmax()]
    for prev in reversed(ptr):
        chain.append(prev[chain[-1]])
    path = np.array(chain[::-1])
    return path, float(value.max())


def dominate(gross, now, nxt, cost):
    """Keep any basket that could compensate a gross shortfall via either adjacent fee."""
    gap = 2 * cost
    if nxt is not None:
        gap += 2 * cost * (1 + now.max()) / (1 + nxt.min() - 2 * cost)
    return np.flatnonzero(gross >= gross.max() - gap - 1.0e-12)


def all_candidates(args):
    cov, limit, now, nxt, cost = args
    ids = baskets(30)
    te = basket_risk(ids, cov)
    pay = now[ids].mean(1)
    result = []
    for rt in range(2):
        feasible = np.flatnonzero(te >= limit) if rt else np.arange(len(ids))
        ratio = limit / te[feasible] if rt else np.ones(len(feasible))
        gross = now.mean() + (pay[feasible] - now.mean()) * ratio
        best = int(gross.argmax())
        kept = dominate(gross, now, nxt, cost)
        if not rt:
            np.testing.assert_allclose(
                gross[best], np.sort(now)[-5:].mean(), atol=1.0e-12
            )
        result.append(
            (
                ids[feasible[kept]].astype("uint8"),
                ratio[kept],
                np.argmax(kept == best),
                len(feasible),
                gross[best],
                te[int(np.argmax(pay))],
            )
        )
    return result


def theory(rows, y, cost):
    out = {}
    for j, rt in enumerate(("P0", "P1")):
        items = [r[j] for r in rows]
        seq = [positions(q[0], q[1]) for q in items]
        idx, value = maximize(seq, y, cost)
        for label, path in (("industry", idx), ("gross5", [q[2] for q in items])):
            ids = np.stack([q[0][p] for q, p in zip(items, path)])
            frac = np.array([q[1][p] for q, p in zip(items, path)])
            out[rt, label] = ids, frac, value if label == "industry" else None
    return out


def best_weights(fronts, budget, y, grid, cost):
    """Oracle per path. Intervals are left/right limits, not point estimates."""
    tab = {}
    option_counts = []
    for j, rt in enumerate(("P0", "P1")):
        for kind in ("grid", "band", "free"):
            arms = []
            sets = []
            ratios = []
            choices = []
            for t, f in enumerate(fronts):
                ids, lo, hi, risk = f
                if kind == "grid":
                    active = np.unique(lookup(f, grid))
                elif kind == "band":
                    active = np.flatnonzero((hi > min(grid)) & (lo < max(grid)))
                else:
                    active = np.arange(len(ids))
                ratio = budget[t] / risk[active] if j else np.ones(len(active))
                assert ratio.max() <= 1.0 + 1.0e-11
                w = positions(ids[active], ratio)
                order = w @ y[t]
                opts = np.flatnonzero(order >= order.max() - 1.0e-12)
                choices.append((len(active), active[opts[0]], float(order.max())))
                sets.append(active)
                arms.append(w)
                ratios.append(ratio)
            path, value = maximize(arms, y, cost)
            route = []
            for t, (f, p) in enumerate(zip(fronts, path)):
                h = sets[t][p]
                lo, hi = f[1][h], f[2][h]
                low0, high0 = (
                    (max(lo, min(grid)), min(hi, max(grid)))
                    if kind != "free"
                    else (lo, hi)
                )
                mid = np.clip(1.25, low0, high0)
                if kind == "grid":
                    valid = lookup(f, grid) == h
                    mid = grid[np.argmin(np.where(valid, abs(grid - 1.25), np.inf))]
                    low0, high0 = min(grid[valid]), max(grid[valid])
                elif mid == lo or mid == hi:
                    mid = (low0 + high0) / 2 if np.isfinite(high0) else low0 + 1
                assert lookup(f, mid) == h
                route.append(
                    (
                        low0,
                        high0,
                        mid,
                        choices[t][0],
                        h,
                        choices[t][1],
                        choices[t][2],
                        ratios[t][p],
                        *[int(lookup(f, x) == h) for x in grid],
                    )
                )
            idx = [q[4] for q in route]
            tab[rt, kind] = (
                np.stack([f[0][p] for f, p in zip(fronts, idx)]),
                np.array(route),
                value,
            )
    return tab


def fixed_pay(picks, y, rate):
    n, p, k, _ = picks.shape
    w = positions(picks, 1.0).reshape(n, p * k, 30)
    gross, turn = accounts(w, y)
    return (gross * 1.0e4 - turn * rate).T.reshape(n, p, k)


def relation(x, y):
    z = x.ravel()
    v = y.ravel()
    if min(z.std(), v.std()) <= 1.0e-12:
        return np.nan
    return float(np.corrcoef(z, v)[0, 1])


def signal_diagnostics(
    model,
    states,
    params,
    policy,
    forecast,
    all_net,
    decision,
    oracle,
    grid,
    months,
    stats,
):
    """Forecast changes and levels separately. Never feed this table back into the policy."""
    records = []
    bins = []
    logs = []
    spread = all_net[:, :, -1] - all_net[:, :, 0]
    pooled = spread.mean(1)

    def stat(label, x, y):
        monthly = x.mean(1)
        cross = y.mean(1)
        v = stats.w[6]
        a, b = v @ monthly, v @ cross
        num = v @ (monthly * cross) - a * b
        den = np.sqrt(
            np.maximum(v @ (monthly**2) - a * a, 0)
            * np.maximum(v @ (cross**2) - b * b, 0)
        )
        rep = num / np.maximum(den, 1.0e-15)
        return dict(
            model=model,
            signal=label,
            monthly_corr=relation(monthly, cross),
            path_mean_corr=np.mean(corr(x.T, y.T)),
            change_corr=relation(np.diff(monthly), np.diff(cross)),
            low=np.quantile(rep, 0.025),
            high=np.quantile(rep, 0.975),
            positive=np.mean(rep > 0),
        )

    for j, key in enumerate(("age", "gp", "votes")):
        x = states[:, :, j]
        records.append(stat(key, x, spread))
        tier = np.sum(x[:, :, None] > params["cut"][:, j], axis=2)
        for k in range(3):
            sel = tier == k
            if not sel.any():
                continue
            bins.append(
                dict(
                    model=model,
                    feature=key,
                    tier=k,
                    count=int(sel.sum()),
                    months=int(sel.any(1).sum()),
                    x=x[sel].mean(),
                    spread=spread[sel].mean(),
                    positive=(spread[sel] > 0).mean(),
                    k_oracle=oracle[:, :, 2][sel].mean(),
                    best_high=oracle[:, :, 13][sel].mean(),
                    **{
                        "w" + str(h): all_net[:, :, v][sel].mean()
                        for v, h in enumerate(grid)
                    },
                )
            )
    for i, key in enumerate(policy):
        x = forecast[i, :, :, -1] - forecast[i, :, :, 0]
        selected = decision[i]
        o = oracle
        accuracy = np.take_along_axis(o[:, :, 8:], selected[:, :, None], axis=2)[
            :, :, 0
        ]
        pred = x.mean(1)
        records.append(
            dict(
                **stat("pred_" + key, x, spread),
                correct=((pred > 0) == (pooled > 0)).mean(),
                correct_change=((np.diff(pred) > 0) == (np.diff(pooled) > 0)).mean(),
                r2_vs_train=1
                - np.mean((x - spread) ** 2)
                / np.mean((spread - (params["base"][-1] - params["base"][0])) ** 2),
                oracle_match=accuracy.mean(),
                anchor_match=o[:, :, 11].mean(),
                train_match=o[:, :, 8 + params["constant"]].mean(),
                change=(np.diff(selected, axis=0) != 0).mean(),
                unique=np.unique(selected).size,
            )
        )
        for t, m in enumerate(months):
            logs.append(
                dict(
                    model=model,
                    policy=key,
                    origin=m,
                    spread=pooled[t],
                    prediction=pred[t],
                    age=states[t, :, 0].mean(),
                    gp=states[t, :, 1].mean(),
                    votes=states[t, :, 2].mean(),
                    mean_k=grid[selected[t]].mean(),
                    oracle_match=accuracy[t].mean(),
                    anchor_match=o[t, :, 11].mean(),
                    oracle_k=o[t, :, 2].mean(),
                    oracle_includes_low=o[t, :, 8].mean(),
                    oracle_includes_high=o[t, :, 13].mean(),
                )
            )
    return records, bins, logs


def joint(stats, planned, margin):
    # A collapsed rule can equal a benchmark exactly. Keep such a row without dividing by zero.
    center = np.stack([x.mean(0) for _, _, _, x, _ in planned])
    reps = stats.w[6] @ center.T
    sd = reps.std(0, ddof=1)
    deviations = abs(reps - center.mean(1)) / np.where(sd > 1.0e-10, sd, np.inf)
    critical = np.quantile(deviations.max(1), 0.95)
    rows = []
    for (model, label, ref, x, v), err in zip(planned, sd):
        row = stats.statistics(x, True)
        mu = row["mean"]
        low, high = mu - critical * err, mu + critical * err
        ok = (
            mu > margin
            and min(low, v.mean(), row["first"], row["second"]) > 0
            and row["targets"] >= 2
        )
        rows.append(
            dict(
                model=model,
                method=label,
                anchor=ref,
                P1=v.mean(),
                **row,
                sim_low=low,
                sim_high=high,
                constant=err <= 1.0e-10,
                passed=bool(ok),
            )
        )
    return pd.DataFrame(rows)


def accounts_report(
    c,
    d,
    cov,
    budget,
    ex,
    books,
    params,
    signals,
    selected,
    forecast,
    scoremap,
    oracle,
    save,
):
    mat = c["front"]["matrix"]
    grid = np.array(mat["multipliers"])
    fixed = ["w" + format(t, "g") for t in grid]
    months = d["months"][36:]
    y = d["y"][36:]
    bench = y.mean(1)
    bench_ledger = accounts(np.full((64, 1, 30), 1 / 30), y)
    bench_net = bench * 1.0e4 - 10 * bench_ledger[1][0]
    stats = Inference(c, months)
    realized = decomposition(d, ex[:, :, 1:])
    price = (ex[:, :, 0] * y).sum(1) / (ex[:, :, 0] ** 2).sum(1) * 1.0e4
    cols = pd.MultiIndex.from_product(
        [mat["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    tag = cols.iloc[::64, :2].reset_index(drop=True)
    records = []
    details = []
    perf = []
    annual = []
    freq = []
    errors = []
    cap = []
    time = []
    diagnostics = []
    bins = []
    notes = []
    primary = []
    moments = []
    series = []
    summaries = []
    for ii, model in enumerate(mat["models"]):
        hold = {}
        returns = {}
        a, b = scoremap[model]
        for rt in mat["routes"]:
            for key, (ix, frac, k, log_optimum) in books[model, rt].items():
                acc, w = account(
                    ix, frac, y, ex, cov, budget if rt == "P1" else None, realized
                )
                after = w * (1 + y[:, None])
                drift = np.zeros_like(w)
                drift[1:] = after[:-1] / after[:-1].sum(2, keepdims=True)
                money = (after.sum(2) - 1) * 1.0e4 - 10 * abs(w - drift).sum(2)
                net = acc["net10"]
                err = abs(net - money.T).max()
                assert err < 1.0e-7
                if log_optimum is not None:
                    np.testing.assert_allclose(
                        np.log1p(net * 1.0e-4).sum(1),
                        np.broadcast_to(log_optimum, (72,)),
                        atol=1.0e-10,
                        rtol=0,
                    )
                errors.append(
                    dict(
                        model=model,
                        route=rt,
                        method=key,
                        rows=net.size,
                        error=err,
                        te_error=abs(acc["te"] - budget).max() if rt == "P1" else 0.0,
                    )
                )
                if k is not None:
                    score = a + b * k[:, :, None]
                    acc["ic"] = corr(rank(score), rank(y)[:, None]).T
                    rebuilt = np.sort(
                        np.argsort(-score, axis=2, kind="stable")[:, :, :5], axis=-1
                    )
                    np.testing.assert_array_equal(rebuilt, ix)
                else:
                    acc["ic"] = np.full_like(net, np.nan)
                acc["k"] = k.T if k is not None else np.full_like(net, np.nan)
                ref = books[model, rt]["w1.25"][0]
                acc["overlap"] = (ix[:, :, :, None] == ref[:, :, None, :]).sum((2, 3)).T
                hold[rt, key] = acc
                records.append(
                    cols.assign(
                        model=model,
                        method=key,
                        route=rt,
                        **{h: v.ravel() for h, v in acc.items()},
                    )
                )
                meta = dict(model=model, method=key, route=rt)
                cp = np.zeros_like(w)
                np.put_along_axis(cp, ix, 1.0, axis=2)
                freq.append(
                    pd.DataFrame(
                        dict(
                            **meta,
                            industry=d["ids"],
                            pick=cp.mean((0, 1)),
                            weight=w.mean((0, 1)),
                        )
                    )
                )
                for rate in c["costs_bps"]:
                    s = summary(acc["net" + str(rate)] * 1.0e-4, bench)
                    perf.append(tag.assign(**meta, bps=rate, cash=0.0, **s))
                    if rate == 10:
                        returns[rt, key] = s["annual"]
                        summaries.append(
                            dict(
                                **meta,
                                annual=np.median(s["annual"]),
                                sharpe=np.median(s["sharpe"]),
                                dd=np.median(s["dd"]),
                                net=net.mean(),
                                gross=acc["gross"].mean(),
                                turnover=acc["turn"].mean(),
                                hits=acc["hits"].mean(),
                                ic=acc["ic"].mean(),
                                timing=covpay(acc["beta"], price),
                                te=acc["te"].mean(),
                                overlap=acc["overlap"].mean(),
                                avg_k=acc["k"].mean(),
                                active=net.mean() - bench_net.mean(),
                                cum=np.median(np.prod(1 + net * 1.0e-4, axis=1) - 1),
                            )
                        )
                for year in sorted({u[:4] for u in months}):
                    sl = np.array([q.startswith(year) for q in months])
                    annual.append(
                        tag.assign(
                            **meta,
                            year=year,
                            months=int(sl.sum()),
                            growth=np.prod(1 + net[:, sl] * 1.0e-4, axis=1) - 1,
                            benchmark=np.prod(1 + bench[sl]) - 1,
                        )
                    )
                for target, sl in calendar(c):
                    details.append(
                        dict(
                            **meta,
                            target=target,
                            timing=covpay(acc["beta"][sl], price),
                            annual=np.median(returns[rt, key][sl]),
                            **{h: v[sl].mean() for h, v in acc.items()},
                        )
                    )
                series.append(
                    pd.DataFrame(
                        dict(
                            **meta,
                            origin=months,
                            net=net.mean(0),
                            gross=acc["gross"].mean(0),
                            benchmark=bench_net,
                            beta=acc["beta"].mean(0),
                            k=acc["k"].mean(0),
                            hits=acc["hits"].mean(0),
                        )
                    )
                )

            def net(key):
                return hold[rt, key]["net10"]

            fixed_net = np.stack([net(x) for x in fixed], axis=-1)
            for method in books[model, rt]:
                if method not in ("industry", "gross5"):
                    for anchor in ("w1", "w1.25", "train"):
                        x = net(method) - net(anchor)
                        moments.append(
                            dict(
                                model=model,
                                route=rt,
                                method=method,
                                anchor=anchor,
                                **stats.statistics(x, True),
                            )
                        )
                for ref in ("industry", "gross5"):
                    yref = net(ref)
                    delta = net(method)
                    ann = np.median(returns[rt, method])
                    ann0 = np.median(returns[rt, ref])
                    cum = np.median(np.prod(1 + delta * 1.0e-4, axis=1) - 1)
                    cum0 = np.median(np.prod(1 + yref * 1.0e-4, axis=1) - 1)
                    cap.append(
                        dict(
                            model=model,
                            route=rt,
                            method=method,
                            ref=ref,
                            annual=ann,
                            ref_annual=ann0,
                            annual_share=ann / ann0,
                            cum=cum,
                            ref_cum=cum0,
                            cum_share=cum / cum0,
                            mean_share=delta.mean() / yref.mean(),
                            active_share=(delta - bench_net).mean()
                            / (yref - bench_net).mean(),
                            gross_share=hold[rt, method]["gross"].mean()
                            / hold[rt, ref]["gross"].mean(),
                            gross_active=(
                                hold[rt, method]["gross"].mean() - bench.mean() * 1.0e4
                            )
                            / (hold[rt, ref]["gross"].mean() - bench.mean() * 1.0e4),
                        )
                    )
            for method in ("grid", "band", "free", "industry", "gross5"):
                if method in ("grid", "band", "free"):
                    idx = ("grid", "band", "free").index(method)
                    prior = net(("w1.25", "grid", "band")[idx])
                    assert np.all(
                        np.log1p(net(method) * 1.0e-4).sum(1)
                        >= np.log1p(prior * 1.0e-4).sum(1) - 1.0e-10
                    )
            for key in books[model, rt]:
                assert (returns[rt, "industry"] + 1.0e-10 >= returns[rt, key]).all()
                if key not in ("industry", "gross5"):
                    assert (returns[rt, "free"] + 1.0e-10 >= returns[rt, key]).all()
            for j, key in enumerate(mat["policies"]):
                ix = selected[ii, j].T
                freq_by_path = (ix[:, :, None] == np.arange(len(grid))).mean(1)
                mix = (fixed_net * freq_by_path[:, None]).sum(2)
                chosen = np.take_along_axis(fixed_net, ix[:, :, None], axis=2)[:, :, 0]
                gap = net(key) - mix
                time.append(
                    dict(
                        model=model,
                        route=rt,
                        method=key,
                        **stats.statistics(gap, True),
                        level=(mix - net("w1.25")).mean(),
                        timing=(chosen - mix).mean(),
                        fees=(net(key) - chosen).mean(),
                        lag1=(net(key) - net(key + "_lag1")).mean(),
                        lag3=(net(key) - net(key + "_lag3")).mean(),
                    )
                )
            if rt == "P0":
                o = oracle[model, rt, "grid"]
                rec, groups, rows = signal_diagnostics(
                    model,
                    signals[ii],
                    params[ii],
                    mat["policies"],
                    forecast[ii],
                    fixed_net.transpose(1, 0, 2),
                    selected[ii],
                    o,
                    grid,
                    months,
                    stats,
                )
                diagnostics += rec
                bins += groups
                notes += rows
        for method in mat["primary"]:
            for anchor in mat["anchors"]:
                primary.append(
                    (
                        model,
                        method,
                        anchor,
                        *[
                            hold[t, method]["net10"] - hold[t, anchor]["net10"]
                            for t in mat["routes"]
                        ],
                    )
                )
    main = joint(stats, primary, c["front"]["acceptance"]["margin_bp"])
    assert len(main) == 18
    save("primary.csv", main)
    for name, rows in [
        ("accounts", perf),
        ("annual", annual),
        ("monthly", records),
        ("frequency", freq),
        ("calendar", series),
    ]:
        save(
            name + (".csv" if name in ("frequency", "calendar") else ".parquet"),
            pd.concat(rows, ignore_index=True),
        )
    for name, rows in [
        ("summary", summaries),
        ("capture", cap),
        ("comparisons", moments),
        ("timing", time),
        ("diagnostics", diagnostics),
        ("bins", bins),
        ("signal_calendar", notes),
        ("detail", details),
        ("audit", errors),
    ]:
        save(name + ".csv", pd.DataFrame(rows))
    return dict(
        primary=len(main),
        passed=int(main.passed.sum()),
        rows=sum(x["rows"] for x in errors),
        net_error=float(max(x["error"] for x in errors)),
        risk_error=float(max(x["te_error"] for x in errors)),
    )
