"""Paired calendar inference for substitution, masked output and style allocations."""

import numpy as np
import pandas as pd
from .style_axis_expansion import Inference, calendar
from .style_beta_matching import decomposition
from .style_family_losses import corr, rank, summary
from .style_gp_scale import account, describe
from .style_gp_comparison import deltas
from .style_opportunity import top_weights
from .style_gp_sources import forecasts, covpay


def checks(mat):
    """Contrasts are cashflow differences; interpolation is an outcome benchmark only."""
    for model in ("O0", "Beta"):
        p = model + "_"
        for g in mat["supplement"] if model == "O0" else ["W"]:
            for n in mat["replacement"]:
                w = n / mat["base"]
                m, s = p + f"M{g}{n}", p + f"L{g}{n}"
                yield (
                    ("replace" if g == "W" else "review"),
                    m + "-line",
                    {m: 1.0, p + "P": w - 1, p + g: -w},
                )
                yield "review", m + "-blend", {m: 1.0, s: -1.0}
                yield "review", s + "-line", {s: 1.0, p + "P": w - 1, p + g: -w}
    for g in mat["supplement"]:
        for size in mat["sizes"]:
            k = f"O0_{g}{size}"
            base = "O0_P"
            a, n, t, h, r = [k + x for x in "ANTHK"]
            for tail in "ANTH":
                group = "review"
                if (g == "W" and tail in "NH") or (g != "W" and tail in "ANT"):
                    group = g
                yield group, k + tail + "-P", {k + tail: 1.0, base: -1.0}
                yield (
                    "review",
                    k + tail + "-moreP",
                    {k + tail: 1.0, base + str(size + 96): -1.0},
                )
            yield ("W" if g == "W" else "review"), n + "-A", {n: 1.0, a: -1.0}
            yield "review", n + "-H", {n: 1.0, h: -1.0}
            yield "review", k + "-beta_path", {r: 0.5, base: -0.5, n: 0.5, h: -0.5}
            yield "review", k + "-other_path", {h: 0.5, base: -0.5, n: 0.5, r: -0.5}
            yield "review", k + "-joint", {n: 1.0, base: 1.0, r: -1.0, h: -1.0}


def diagnostics(mat, ac, coef, implied, stats, pricing, margin, save):
    rows = []
    monthly = []
    effects = []
    for family, code, weights in checks(mat):
        assert abs(sum(weights.values())) < 1.0e-10
        both = {}
        for route, paths in ac.items():

            def combine(field):
                return sum(paths[key][field] * w for key, w in weights.items())

            y = combine("net10")
            both[route] = y
            pos = combine("beta")
            ti = covpay(pos, pricing)
            bygoal = y.reshape(3, 24, 64).mean((1, 2))
            summary_row = dict(
                family=family,
                contrast=code,
                route=route,
                timing=ti,
                static=pos.mean() * pricing.mean(),
                L2=bygoal[0],
                U=bygoal[1],
                L3=bygoal[2],
                **stats.statistics(y, True),
            )
            for k in [
                "ic",
                "hits",
                "beta_joint",
                "eight_joint",
                "residual",
                "liquidity",
                "cost",
                "net0",
                "net20",
                "net50",
                "style_ic",
                "common",
                "difference",
                "turn",
                "regret",
                "beta",
                "beta_first",
                "beta_last",
            ]:
                summary_row[k] = combine(k).mean()
            rows.append(summary_row)
            monthly.append(
                pd.DataFrame(
                    dict(
                        contrast=code,
                        route=route,
                        origin=stats.months,
                        net=y.mean(0),
                        beta=pos.mean(0),
                        ic=combine("ic").mean(0),
                        hits=combine("hits").mean(0),
                    )
                )
            )
        if family != "review":
            stats.register(family, code, both["P0"], both["P1"])
    main = stats.finalize()
    assert main.groupby("family").size().to_dict() == {
        "replace": 6,
        "W": 9,
        "F": 9,
        "V": 9,
    }
    main["decision"] = np.where(abs(main["mean"]) > margin, main.supported, 0)
    for name, data in ac["P0"].items():
        baseline = name.split("_")[0] + "_P"
        b = ac["P0"][baseline]
        first, base = coef[name], coef[baseline]
        diff = first - base
        for target, ix in calendar(stats.c):
            beta = diff[ix][..., [0, 9]]
            other = diff[ix][..., 1:9]
            effects.append(
                dict(
                    name=name,
                    target=target,
                    beta_rms=np.sqrt(np.mean(beta**2)),
                    beta_peak=abs(beta).max(),
                    other_rms=np.sqrt(np.mean(other**2)),
                    csi_shift=np.sqrt(
                        np.mean((implied[name][ix] - implied[baseline][ix]) ** 2)
                    ),
                    csi_corr=corr(implied[name][ix], implied[baseline][ix]).mean(),
                    gap=abs(data["beta"][ix] - b["beta"][ix]).mean(),
                    P1_gap=abs(
                        ac["P1"][name]["beta"][ix] - ac["P1"][baseline]["beta"][ix]
                    ).mean(),
                )
            )
    save("primary.csv", main)
    save("effects.csv", pd.DataFrame(effects))
    save("mechanism.csv", pd.DataFrame(rows))
    save("mechanism_monthly.parquet", pd.concat(monthly, ignore_index=True))
    return int((main.decision == 1).sum()), int((main.decision == -1).sum())


def axes_detail(z, y, weight, coef, names, features, route):
    """Joint ten-axis realized attribution plus native coefficient accuracy."""
    centered = y - y.mean(1, keepdims=True)
    realized = np.einsum("tki,ti->tk", np.linalg.pinv(z), centered)
    exposure = np.einsum("tpi,tik->ptk", weight - 1 / 30, z)
    pay = exposure * realized[None] * 1.0e4
    fixed = exposure.mean(1) * realized.mean(0) * 1.0e4
    pred = coef.transpose(2, 0, 1)
    accuracy = corr(pred, realized.T[:, None]).mean(1)
    return pd.DataFrame(
        dict(
            name=names,
            axis=features,
            route=route,
            prediction=accuracy,
            absolute=pay.mean((0, 1)),
            static=fixed.mean(0),
            timing=pay.mean((0, 1)) - fixed.mean(0),
            mean_beta=exposure.mean((0, 1)),
            mean_abs=abs(exposure).mean((0, 1)),
        )
    )


def assess(
    c, d, names, pairs, codes, scores, coef, ex, cov, budget, matched, sizes, save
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
    axes = []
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
            model, arm = name.split("_")
            if model == "O0":
                detail = axes_detail(
                    d["z"][36:], y, weight, coef[name], name, c["feature_set"], route
                )
                np.testing.assert_allclose(
                    detail.loc[detail.axis == "liquidity", "absolute"].item(),
                    a["liquidity"].mean(),
                    atol=1.0e-7,
                )
                np.testing.assert_allclose(
                    detail.absolute.sum(),
                    a["beta_joint"].mean() + a["eight_joint"].mean(),
                    atol=1.0e-6,
                )
                axes.append(detail)
            profile.extend(
                describe(
                    c, d, stats, route, i, name, sizes[name], arm, model, a, pricing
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
    save("axes.csv", pd.concat(axes, ignore_index=True))
    confirmed, rejected = diagnostics(
        c["routing"]["matrix"],
        accounts,
        coef,
        implied,
        stats,
        pricing[0],
        c["routing"]["acceptance"]["margin_bp"],
        save,
    )
    return dict(
        confirmed=confirmed,
        rejected=rejected,
        primary=33,
        max_b3_gap=float(pd.DataFrame(feasibility).max_gap.max()),
    )
