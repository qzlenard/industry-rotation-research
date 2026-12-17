"""Historical attribution for source-balanced models, with shared calendar inference."""

from itertools import combinations
import numpy as np
import pandas as pd
from .style_axis_expansion import Inference, calendar
from .style_beta_matching import decomposition
from .style_family_losses import corr, rank, summary
from .style_gp_scale import account, describe, timing, distribution
from .style_gp_comparison import deltas
from .style_opportunity import top_weights


def covpay(x, price):
    """bp/month. Center within the evaluated calendar, including for subperiods."""
    return float(np.mean((x - np.mean(x)) * (price - np.mean(price))))


def simultaneous(cases):
    """Max standardized deviation envelope, preserving joint resampling across rows."""
    mu = np.array([v["mean"] for v, _ in cases])
    samples = np.stack([b for _, b in cases])
    sd = samples.std(1, ddof=1)
    if not np.all(sd > 0):
        raise ValueError("nonidentified calendar distribution")
    q = np.quantile(abs((samples - mu[:, None]) / sd[:, None]).max(0), 0.95)
    for (row, _), a, b in zip(cases, mu, sd):
        row.update(sim_low=a - q * b, sim_high=a + q * b, critical=q)


def forecasts(c, d, scores, coef, ex, names, save):
    """Report both the raw native forecasts and CSI single-axis projections."""
    z = d["z"][36:]
    y = d["y"][36:]
    y = y - y.mean(1, keepdims=True)
    prices = []
    rows = []
    style = []
    implied = {}
    for h, tag in enumerate(["CSI", "C", "D"]):
        w = ex[:, :, h]
        w = w / (w * w).sum(-1, keepdims=True)
        outcome = (w * y).sum(1)
        prices.append(outcome * 1.0e4)
        pred = np.einsum("tmpi,ti->mpt", scores, w)
        for key, x in zip(names, pred):
            if h == 0:
                implied[key] = x
            for target, ix in calendar(c):
                rows.append(
                    dict(
                        name=key,
                        axis=tag,
                        target=target,
                        pearson=corr(x[ix], outcome).mean(),
                        spearman=corr(rank(x[ix]), rank(outcome)).mean(),
                        hit=(x[ix] * outcome > 0).mean(),
                    )
                )
    for model, ax in [("O0", list(range(10))), ("Beta", [0, 9])]:
        real = np.einsum("tki,ti->tk", np.linalg.pinv(z[:, :, ax]), y)
        for k, key in enumerate(names):
            if not key.startswith(model + "_") or key.endswith("Static"):
                continue
            x = coef[key]
            np.testing.assert_allclose(
                scores[:, k], np.einsum("tnk,ptk->tpn", z, x), atol=1.0e-10
            )
            for j, a in enumerate(ax):
                for target, ix in calendar(c):
                    u, v = x[ix, :, a], real[:, j]
                    style.append(
                        dict(
                            name=key,
                            target=target,
                            axis=c["feature_set"][a],
                            pearson=corr(u, v).mean(),
                            spearman=corr(rank(u), rank(v)).mean(),
                            hit=(u * v > 0).mean(),
                            mse=((u - v) ** 2).mean(),
                        )
                    )
    save("implied.csv", pd.DataFrame(rows))
    save("native.csv", pd.DataFrame(style))
    save(
        "payoffs.csv",
        pd.DataFrame(
            dict(origin=d["months"][36:], CSI=prices[0], C=prices[1], D=prices[2])
        ),
    )
    return np.stack(prices), implied


def signal_tests(c, stats, accounts, implied, premium, save):
    """Compare realized exposures with target-specific fixed risk premia, at common budget."""
    rows = []
    main = {"timing": [], "net": []}
    for key, x in accounts["P0"].items():
        if key.endswith("Static"):
            continue
        model, arm, num = key.split("_")
        base = model + "_Static"
        for m in ("timing", "net"):
            data = []
            for route in ("P0", "P1"):
                a, b = accounts[route][key], accounts[route][base]
                k = "beta" if m == "timing" else "net10"
                data.append(a[k] - b[k])

            def effect(z, idx=slice(None)):
                return (
                    covpay(z[:, idx], premium[idx])
                    if m == "timing"
                    else float(z[:, idx].mean())
                )

            def reps(length):
                w = stats.w[length]
                return (
                    timing(data[0], premium, w)
                    if m == "timing"
                    else w @ data[0].mean(0)
                )

            raw = x[k]
            y = data[0]
            sim = reps(6)
            info = dict(
                name=key,
                model=model,
                arm=arm,
                size=int(num),
                metric=m,
                mean=effect(y),
                absolute=effect(raw),
                baseline=effect(raw - y),
                P1=effect(data[1]),
                first=effect(y, slice(32)),
                second=effect(y, slice(32, None)),
                no2026=effect(y, slice(60)),
                pred=corr(implied[key], premium).mean(),
                dynamic_pred=corr(implied[key] - implied[base], premium).mean(),
                **{target: effect(y[ix]) for target, ix in calendar(c)[:3]},
                **distribution(sim),
            )
            for length in [3, 12]:
                info["low" + str(length)], info["high" + str(length)] = np.quantile(
                    reps(length), [0.025, 0.975]
                )
            rows.append(info)
            if model == "Beta" and int(arm[1:]) < 4 and num == "96":
                main[m].append((info, sim))
    for metric, items in main.items():
        assert len(items) == 4
        simultaneous(items)
        for row, _ in items:
            ok = min(row["sim_low"], row["P1"], row["first"], row["second"]) > 0
            ok &= row["mean"] > c["sources"]["acceptance"]["margin_bp"]
            ok &= sum(row[k] > 0 for k in c["targets"]) >= 2
            if metric == "timing":
                ok &= row["pred"] > 0 and row["absolute"] > 0
            row["supported"] = bool(ok)
    save("signal_tests.csv", pd.DataFrame(rows))
    save("primary.csv", pd.DataFrame([r for group in main.values() for r, _ in group]))
    return {k: sum(q["supported"] for q, _ in v) for k, v in main.items()}


def unit(x):
    y = x - x.mean(-1, keepdims=True)
    return y / np.linalg.norm(y, axis=-1, keepdims=True)


def pair_path(x, y, same):
    """Monthly mean correlation or overlap, all 24x24 pairs; exclude self within arms."""
    a, b = [u.reshape(3, 24, 64, -1) for u in [x, y]]
    tot = (a.sum(1) * b.sum(1)).sum(-1)
    if same:
        tot -= (a * b).sum((1, 3))
    return tot.mean(0) / (24 * (23 if same else 24))


def sets_overlap(groups, key1, key2, n):
    a, b = groups[key1], groups[key2]
    return (
        np.mean(
            [
                len(x & y)
                for i, x in enumerate(a)
                for j, y in enumerate(b)
                if i != j or key1 != key2
            ]
        )
        / n
    )


def convergence(c, d, stats, names, scores, accounts, implied, roster, save):
    mat = c["sources"]["matrix"]
    all_groups = {}
    for arm, sizes in mat["sizes"].items():
        df = roster.loc[roster.arm == arm].sort_values(["draw", "ordinal"])
        for n in sizes:
            all_groups[arm + "_" + str(n)] = [
                set(a) for a in df.family_id.to_numpy().reshape(24, -1)[:, :n]
            ]
    est = []
    paths = []
    common = []
    main = []
    for model in mat["models"]:
        base = scores[:, names.index(model + "_Static")].transpose(1, 0, 2)
        all_cases = {}
        for key in all_groups:
            name = model + "_" + key
            q = scores[:, names.index(name)].transpose(1, 0, 2)
            top = top_weights(q) * 5
            code = (top @ (2.0 ** np.arange(30))).reshape(3, 24, 64)
            raw = accounts["P0"][name]["beta"].reshape(3, 24, 64)
            scaler = accounts["P1"][name]["beta"].reshape(3, 24, 64)
            net = accounts["P0"][name]["net10"].mean(0)
            u = implied[name].reshape(3, 24, 64)
            residual = u - implied[model + "_Static"].reshape(3, 24, 64)
            all_cases[key] = (
                unit(q),
                unit(rank(q)),
                top,
                unit(q - base),
                code,
                raw,
                scaler,
                net,
                unit(u),
                unit(residual),
            )
        reg = {}
        for n in mat["sizes"]["C6"]:
            arms = [a for a, seq in mat["sizes"].items() if n in seq]
            for i, j in list(combinations(arms, 2)) + [(k, k) for k in arms]:
                left, right = i + "_" + str(n), j + "_" + str(n)
                a, b = all_cases[left], all_cases[right]
                same = i == j
                ia, ib = (
                    np.triu_indices(24, 1)
                    if same
                    else np.indices((24, 24)).reshape(2, -1)
                )
                vals = {
                    name: pair_path(a[k], b[k], same)
                    for k, name in enumerate(
                        ["score", "rank", "overlap", "dynamic_score"]
                    )
                }
                vals.update(
                    equal=(a[4][:, ia] == b[4][:, ib]).mean((0, 1)),
                    gap=abs(a[5][:, ia] - b[5][:, ib]).mean((0, 1)),
                    P1_gap=abs(a[6][:, ia] - b[6][:, ib]).mean((0, 1)),
                    net=a[7] - b[7],
                )
                tag = dict(model=model, size=n, left=i, right=j)
                label = modelscope(i, j)
                s = sets_overlap(all_groups, left, right, n)
                if label == "pure":
                    assert s == 0
                    reg.setdefault(n, []).append(vals)
                row = dict(
                    **tag,
                    scope=label,
                    shared=s,
                    **{k: v.mean() for k, v in vals.items()},
                )
                for k, h in enumerate(["forecast", "dynamic_forecast"], 8):
                    row[h] = np.mean((a[k][:, ia] * b[k][:, ib]).sum(-1))
                if not same:
                    lo, hi = np.quantile(stats.w[6] @ vals["net"], [0.025, 0.975])
                    row.update(
                        low=lo,
                        high=hi,
                        close=bool(
                            row["rank"] >= 0.95
                            and row["overlap"] >= 4.5
                            and row["gap"] <= 0.01
                            and lo > -5
                            and hi < 5
                        ),
                    )
                est.append(row)
                paths.append(pd.DataFrame(dict(**tag, origin=d["months"][36:], **vals)))
        for n, v in reg.items():
            assert len(v) == 6
            common.append(
                dict(
                    model=model, size=n, **{k: np.mean([x[k] for x in v]) for k in v[0]}
                )
            )
        family = []
        for metric in ["rank", "overlap"]:
            monthly = {
                n: np.mean([e[metric] for e in col], axis=0) for n, col in reg.items()
            }
            y = monthly[96] - monthly[24]
            sim = stats.w[6] @ y
            row = dict(
                model=model,
                metric=metric,
                mean=y.mean(),
                first=y[:32].mean(),
                second=y[32:].mean(),
                **distribution(sim),
            )
            for length in (3, 12):
                row["low" + str(length)], row["high" + str(length)] = np.quantile(
                    stats.w[length] @ y, [0.025, 0.975]
                )
            family.append((row, sim))
        simultaneous(family)
        for row, _ in family:
            row.update(supported=min(row["sim_low"], row["first"], row["second"]) > 0)
            main.append(row)
    save("convergence.csv", pd.DataFrame(est))
    save("convergence_monthly.parquet", pd.concat(paths, ignore_index=True))
    save("pure.csv", pd.DataFrame(common))
    save("growth.csv", pd.DataFrame(main))
    return main


def modelscope(i, j):
    if i == j:
        return "within"
    if j < "C4":
        return "pure"
    return "mix" if i >= "C4" else "cross"


def assess(
    c, d, names, pairs, codes, scores, coef, ex, cov, budget, matched, roster, save
):
    months = d["months"][36:]
    y = d["y"][36:]
    bench = y.mean(1)
    stats = Inference(c, months)
    pricing, implied = forecasts(c, d, scores, coef, ex, names, save)
    real = decomposition(d, ex[:, :, 1:])
    path = pd.MultiIndex.from_product(
        [c["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    tags = path.iloc[::64, :2].reset_index(drop=True)
    profile = []
    logs = []
    perfs = []
    periods = []
    freq = []
    regimes = []
    rows = []
    by_month = []
    feasibility = []
    series = {}
    accounts = {}
    ideal = top_weights(y)
    outcomes = rank(y)[:, None]
    part = rank(y - d["res"][36:])[:, None]
    for rt, route in enumerate(("P0", "P1")):
        picks, fraction, meta = matched[rt]
        lev = budget if rt else None
        cases = []
        for i, name in enumerate(names):
            a, weight = account(picks[:, i], fraction[:, i], y, ex, cov, lev, real)
            selection = top_weights(scores[:, i])
            np.testing.assert_allclose(
                weight,
                1 / 30 + (selection - 1 / 30) * fraction[:, i, :, None],
                atol=1.0e-11,
            )
            ranks = rank(scores[:, i])
            a.update(
                ic=corr(ranks, outcomes).T,
                style_ic=corr(ranks, part).T,
                regret=((ideal * y).sum(1) - np.einsum("tpi,ti->pt", selection, y))
                * 1.0e4,
            )
            cases.append(a)
            logs.append(
                path.assign(
                    route=route, name=name, **{k: v.ravel() for k, v in a.items()}
                )
            )
            model, arm, *size = name.split("_")
            profile.extend(
                describe(
                    c,
                    d,
                    stats,
                    route,
                    i,
                    name,
                    int(size[0]) if size else 0,
                    arm,
                    model,
                    a,
                    pricing,
                )
            )
            freq.append(
                pd.DataFrame(
                    dict(
                        name=name,
                        route=route,
                        industry=d["ids"],
                        picked=(selection > 0).mean((0, 1)),
                        weight=weight.mean((0, 1)),
                    )
                )
            )
            for rate in c["costs_bps"]:
                perfs.append(
                    tags.assign(
                        name=name,
                        route=route,
                        cash=0.0,
                        bps=rate,
                        **summary(a["net" + str(rate)] * 1.0e-4, bench),
                    )
                )
            for year in sorted(set(x[:4] for x in months)):
                ix = np.array([x[:4] == year for x in months])
                periods.append(
                    tags.assign(
                        name=name,
                        route=route,
                        year=year,
                        months=ix.sum(),
                        growth=np.prod(1 + a["net10"][:, ix] * 1.0e-4, axis=1) - 1,
                        benchmark=np.prod(1 + bench[ix]) - 1,
                    )
                )
            for tag, ix in [
                ("positive", pricing[0] > 0),
                ("nonpositive", pricing[0] <= 0),
            ]:
                regimes.append(
                    dict(
                        name=name,
                        route=route,
                        regime=tag,
                        months=ix.sum(),
                        net10=a["net10"][:, ix].mean(),
                        beta=a["beta"][:, ix].mean(),
                        ic=a["ic"][:, ix].mean(),
                        turn=a["turn"][:, ix].mean(),
                    )
                )
        accounts[route] = dict(zip(names, cases))
        print(
            "Evaluating", route, "with", len(codes), "matched comparisons", flush=True
        )
        controls = []
        for h, (i, j) in enumerate(pairs):
            code = codes[h]
            start = len(names) + 2 * h
            x, z = [
                account(picks[:, k], fraction[:, k], y, ex, cov, lev, real)[0]
                for k in (start, start + 1)
            ]
            mid = (cases[i]["beta"] + cases[j]["beta"]) / 2
            m = meta[:, h].transpose(1, 0, 2)
            np.testing.assert_allclose(mid, m[:, :, 1], atol=1.0e-11, rtol=0)
            center = mid + m[:, :, 2]
            gap = abs(x["beta"] - z["beta"])
            assert m[:, :, 0].min() > 0 and gap.max() < 0.0100000001
            assert max(abs(q["beta"] - center).max() for q in (x, z)) <= 0.0050000001
            feasibility.append(
                dict(
                    pair=code,
                    route=route,
                    moved=(abs(m[:, :, 2]) > 1.0e-12).mean(),
                    median=np.median(m[:, :, 0]),
                    one=(m[:, :, 0] == 1).mean(),
                    gap=gap.mean(),
                    max_gap=gap.max(),
                )
            )
            data = {
                side + "_" + k: r[k].ravel()
                for side, r in (("a", x), ("b", z))
                for k in ["net10", "beta", "te", "sleeve", "gross", "turn", "hits"]
            }
            controls.append(
                path.assign(
                    pair=code,
                    count=m[:, :, 0].ravel(),
                    shift=m[:, :, 2].ravel(),
                    **data,
                )
            )
            for kind, left, right, a0, b0 in [
                ("B0", cases[i], cases[j], i, j),
                ("B3", x, z, start, start + 1),
            ]:
                deltas(
                    stats,
                    months,
                    pricing,
                    route,
                    code,
                    kind,
                    left,
                    right,
                    picks[:, a0],
                    picks[:, b0],
                    c,
                    rows,
                    by_month,
                    series,
                )
        save("matched_" + route + ".parquet", pd.concat(controls, ignore_index=True))
    for file, items in [
        ("accounts", perfs),
        ("annual", periods),
        ("monthly", logs),
        ("paired", by_month),
    ]:
        save(file + ".parquet", pd.concat(items, ignore_index=True))
    save("frequency.csv", pd.concat(freq, ignore_index=True))
    for k, info in [
        ("regimes", regimes),
        ("feasibility", feasibility),
        ("contrasts", rows),
        ("profile", profile),
    ]:
        save(k + ".csv", pd.DataFrame(info))
    support = signal_tests(c, stats, accounts, implied, pricing[0], save)
    print("Checking dispersion across disjoint sources and mixtures", flush=True)
    growth = convergence(c, d, stats, names, scores, accounts, implied, roster, save)
    return dict(
        historical_support=support,
        growth_flags=int(sum(t["supported"] for t in growth)),
        max_b3_gap=float(pd.DataFrame(feasibility).max_gap.max()),
    )
