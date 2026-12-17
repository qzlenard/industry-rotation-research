"""Paired calendar inference, risk accounting and score diagnostics on V forecasts."""

import numpy as np
import pandas as pd
from .style_family_losses import accounts, corr, rank, summary
from .style_beta_matching import decomposition
from .style_axis_expansion import Inference, calendar
from .style_opportunity import top_weights


def layout(mat):
    # A/B/C at 192 are identical. Keep one physical account per model.
    keys = [
        (n, r, m)
        for n in mat["sizes"]
        for r in mat["controls"]
        if n != 192 or r == "A"
        for m in mat["models"]
    ]

    def idx(n, r, m):
        return keys.index((n, "A" if n == 192 else r, m))

    pairs = []
    for n, r, m in keys:
        if n != 192:
            pairs.append((idx(n, r, m), idx(192, r, m)))
        if m == "O0":
            pairs.extend(
                (idx(n, r, a), idx(n, r, b))
                for a, b in [("O0", "Beta"), ("Proj", "Beta"), ("O0", "Proj")]
            )
    names = [f"{m}_{r}{n}" for n, r, m in keys]
    codes = [names[i] + "-" + names[j] for i, j in pairs]
    return keys, names, pairs, codes


def timing(x, y, w):
    """Resample a mean exposure path against the same market payoff for every draw."""
    pos = x.mean(0)
    return w @ (pos * y) - (w @ pos) * (w @ y)


def distribution(reps):
    a, b, m, c, d = np.quantile(reps, [0.025, 0.25, 0.5, 0.75, 0.975])
    return dict(low=a, q25=b, median=m, q75=c, high=d, positive=np.mean(reps > 0))


def headline(c, stats, all_cases, keys, paired, feasible, premium):
    """Pre-specified 12 tests. Re-estimate both means in every covariance resample."""
    rules = c["v"]["acceptance"]

    def ix(n, m):
        return keys.index((n, "C" if n != 192 else "A", m))

    raw = []
    for n in rules["main"]:
        for metric in [
            "net10",
            "ic",
            "timing",
            "project_gain",
            "orth_gain",
            "selection",
        ]:

            def unpack(rt):
                def b(nk, model, k):
                    return all_cases[rt, ix(nk, model)][k]

                def gap(nk, a, bm):
                    return b(nk, a, "net10") - b(nk, bm, "net10")

                if metric == "selection":
                    return paired[rt, ix(n, "O0"), ix(192, "O0")]
                if metric in ("project_gain", "orth_gain"):
                    pair = (
                        ("Proj", "Beta") if metric == "project_gain" else ("O0", "Proj")
                    )
                    return gap(n, *pair) - gap(192, *pair)
                col = "beta" if metric == "timing" else metric
                return b(n, "O0", col) - b(192, "O0", col)

            def effect(x):
                return (
                    np.mean(x * premium[: x.shape[1]])
                    - np.mean(x) * premium[: x.shape[1]].mean()
                    if metric == "timing"
                    else x.mean()
                )

            x, y = unpack("P0"), unpack("P1")
            center = effect(x)
            by_target = [effect(x[q]) for _, q in calendar(c)[:3]]
            half = [
                (np.mean(x[:, q] * premium[q]) - x[:, q].mean() * premium[q].mean())
                if metric == "timing"
                else x[:, q].mean()
                for q in [slice(32), slice(32, None)]
            ]

            def reps(k):
                return (
                    timing(x, premium, stats.w[k])
                    if metric == "timing"
                    else stats.w[k] @ x.mean(0)
                )

            r = reps(6)
            row = dict(
                size=n,
                metric=metric,
                mean=center,
                first=half[0],
                second=half[1],
                P1=effect(y),
                **dict(zip(c["targets"], by_target)),
                **distribution(r),
            )
            for k in [3, 12]:
                z = reps(k)
                row["low" + str(k)], row["high" + str(k)] = np.quantile(
                    z, [0.025, 0.975]
                )
            raw.append((row, r))
    assert len(raw) == rules["family"]
    arr = np.stack([v for _, v in raw])
    means = np.array([row["mean"] for row, _ in raw])
    se = arr.std(1, ddof=1)
    assert (se > 0).all()
    critical = np.quantile(np.max(abs((arr - means[:, None]) / se[:, None]), 0), 0.95)
    rows = []
    for (row, _), sd in zip(raw, se):
        mu = row["mean"]
        sign = np.sign(mu)
        low, high = mu - critical * sd, mu + critical * sd
        supported = (low > 0 or high < 0) and min(
            row[k] * sign for k in ("first", "second", "P1")
        ) > 0
        supported &= sum(row[k] * sign > 0 for k in c["targets"]) >= 2
        if row["metric"] != "ic":
            supported &= abs(mu) > rules["threshold_bp"]
        if row["metric"] == "selection":
            supported &= (
                feasible.loc[
                    feasible.pair.eq(f"O0_C{row['size']}-O0_A192"), "moved"
                ].max()
                <= rules["max_recenter"]
            )
        rows.append(
            dict(
                **row,
                critical=critical,
                sim_low=low,
                sim_high=high,
                decision=int(sign) if supported else 0,
            )
        )
    return pd.DataFrame(rows)


def diagnostics(c, d, keys, names, scores, coef, expo, save):
    """Separate raw channel prediction from full-score implied premium."""
    z = d["z"][36:]
    y = d["y"][36:]
    centered = y - y.mean(1, keepdims=True)
    info = []
    pricing = []
    for j, tag in enumerate(["CSI", "C", "D"]):
        f = expo[:, :, j]
        unit = f / (f * f).sum(1, keepdims=True)
        actual = (centered * unit).sum(1)
        pricing.append(actual * 1.0e4)
        for i, (n, reg, model) in enumerate(keys):
            pred = np.einsum("tpi,ti->pt", scores[:, i], unit)
            for goal, ix in calendar(c):
                info.append(
                    dict(
                        name=names[i],
                        size=n,
                        control=reg,
                        model=model,
                        target=goal,
                        axis=tag,
                        pearson=corr(pred[ix], actual).mean(),
                        spearman=corr(rank(pred[ix]), rank(actual)).mean(),
                        accuracy=(pred[ix] * actual > 0).mean(),
                    )
                )
    save("implied.csv", pd.DataFrame(info))
    rows = []
    for i, (n, reg, model) in enumerate(keys):
        if model == "Proj":
            continue
        basis = list(range(10)) if model == "O0" else [0, 9]
        # For Beta-only the target is a two-column projection, not a partial ten-axis slope.
        real = (np.linalg.pinv(z[:, :, basis]) @ centered[:, :, None])[:, :, 0]
        for j, h in enumerate(basis):
            pred = coef[i][:, :, h]
            for target, ix in calendar(c):
                rows.append(
                    dict(
                        name=names[i],
                        size=n,
                        control=reg,
                        model=model,
                        target=target,
                        axis=c["feature_set"][h],
                        pearson=corr(pred[ix], real[:, j]).mean(),
                        spearman=corr(rank(pred[ix]), rank(real[:, j])).mean(),
                        accuracy=(pred[ix] * real[:, j] > 0).mean(),
                    )
                )
    save("styles.csv", pd.DataFrame(rows))
    return np.stack(pricing)


def account(picks, ratio, y, expo, cov, budget, realized, rich=True):
    """Replay drift from the previous month. Keep full basket weights separate from TE scaling."""
    w = np.zeros((*picks.shape[:2], 30))
    np.put_along_axis(w, picks, 0.2, axis=2)
    assert (w.sum(2) == 1.0).all() and (ratio > 0).all() and (ratio <= 1.0).all()
    active = (w - 1 / 30) * ratio[:, :, None]
    weight = active + 1 / 30
    te = np.sqrt(12 * np.einsum("tpi,tij,tpj->pt", active, cov, active))
    if budget is not None:
        assert abs(te - budget).max() < 1.0e-10
    gross, turn = accounts(weight, y)
    after = weight * (1 + y[:, None])
    before = np.zeros_like(weight)
    before[1:] = after[:-1] / after[:-1].sum(2, keepdims=True)
    assert abs(after.sum(2).T - 1 - gross).max() < 1.0e-11
    assert abs(abs(before - weight).sum(2).T - turn).max() < 1.0e-11
    payoff = lambda x: np.einsum("tpi,ti->pt", active, x)
    b = dict(
        beta=payoff(expo[:, :, 0]),
        gross=gross * 1.0e4,
        turn=turn,
        cost=-turn * 10,
        te=te,
        sleeve=ratio.T,
        hits=np.einsum("tpi,ti->pt", w, top_weights(y)) * 25,
        hhi=np.sum(weight**2, axis=2).T,
    )
    for rate in (0, 10, 20, 50):
        b["net" + str(rate)] = gross * 1.0e4 - turn * rate
    if rich:
        b.update({k: payoff(x) * 1.0e4 for k, x in realized.items()})
        b.update(C=payoff(expo[:, :, 1]), D=payoff(expo[:, :, 2]))
        b["beta_joint"] = b["common"] + b["difference"]
        b["eight_joint"] = b["others"] + b["liquidity"]
        np.testing.assert_allclose(
            b["net10"] - y.mean(1) * 1.0e4,
            b["beta_joint"] + b["eight_joint"] + b["residual"] + b["cost"],
            rtol=0,
            atol=1.0e-7,
        )
    return b, weight


def describe(c, d, stats, route, idx, key, n, reg, m, b, prices):
    rows = []
    y = d["y"][36:]
    for goal, ix in calendar(c):
        vals = {k: a[ix].mean() for k, a in b.items()}
        for j, label in enumerate(("beta", "C", "D")):
            pos = b[label][ix]
            fixed = pos.mean() * prices[j].mean()
            vals[label + "_static"] = fixed
            vals[label + "_timing"] = (pos * prices[j]).mean() - fixed
        vals["abs_beta"] = abs(b["beta"][ix]).mean()
        vals["net_dispersion"] = b["net10"][ix].mean(1).std(ddof=1)
        vals["excess"] = vals["net10"] - y.mean() * 1.0e4
        vals["icir"] = np.mean(b["ic"][ix].mean(1) / b["ic"][ix].std(1))
        rows.append(
            dict(
                name=key, size=n, control=reg, model=m, target=goal, route=route, **vals
            )
        )
    return rows


def analyze(
    c, d, keys, names, pairs, codes, scores, coef, ex, cov, budget, matched, save
):
    months = d["months"][36:]
    y = d["y"][36:]
    bench = y.mean(1)
    stats = Inference(c, months)
    pricing = diagnostics(c, d, keys, names, scores, coef, ex, save)
    real = decomposition(d, ex[:, :, 1:])
    paths = pd.MultiIndex.from_product(
        [c["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    tags = paths.iloc[::64, :2].reset_index(drop=True)
    cases, paired, feasibility, comp, rows, summary_rows = {}, {}, [], [], [], []
    panel, frequency, perfs, annual, regimes = [], [], [], [], []
    for k, route in enumerate(["P0", "P1"]):
        picks, ratio, meta = matched[k]
        level = budget if k else None
        for i, (n, reg, m) in enumerate(keys):
            b, weights = account(picks[:, i], ratio[:, i], y, ex, cov, level, real)
            np.testing.assert_allclose(
                weights,
                1 / 30 + (top_weights(scores[:, i]) - 1 / 30) * ratio[:, i, :, None],
                atol=1.0e-12,
            )
            b["ic"] = corr(rank(scores[:, i]), rank(y)[:, None]).T
            b["style_ic"] = corr(rank(scores[:, i]), rank(y - d["res"][36:])[:, None]).T
            b["regret"] = (top_weights(y) * y).sum(1) * 1.0e4 - np.einsum(
                "tpi,ti->pt", top_weights(scores[:, i]), y
            ) * 1.0e4
            cases[route, i] = b
            panel.append(
                paths.assign(
                    route=route, name=names[i], **{a: x.ravel() for a, x in b.items()}
                )
            )
            summary_rows.extend(
                describe(c, d, stats, route, i, names[i], n, reg, m, b, pricing)
            )
            frequency.append(
                pd.DataFrame(
                    dict(
                        name=names[i],
                        route=route,
                        industry=d["ids"],
                        picked=(top_weights(scores[:, i]) > 0).mean((0, 1)),
                        weight=weights.mean((0, 1)),
                    )
                )
            )
            for fee in c["costs_bps"]:
                net = b["net" + str(fee)] * 1.0e-4
                perfs.append(
                    tags.assign(
                        route=route,
                        name=names[i],
                        bps=fee,
                        cash=0.0,
                        **summary(net, bench),
                    )
                )
            for year in sorted({x[:4] for x in months}):
                mask = np.array([x[:4] == year for x in months])
                annual.append(
                    tags.assign(
                        name=names[i],
                        route=route,
                        year=year,
                        n=mask.sum(),
                        benchmark=np.prod(1 + bench[mask]) - 1,
                        growth=np.prod(1 + b["net10"][:, mask] * 1.0e-4, axis=1) - 1,
                    )
                )
            for label, mask in [
                ("positive", pricing[0] > 0),
                ("nonpositive", pricing[0] <= 0),
            ]:
                regimes.append(
                    dict(
                        name=names[i],
                        route=route,
                        label=label,
                        months=mask.sum(),
                        net10=b["net10"][:, mask].mean(),
                        beta=b["beta"][:, mask].mean(),
                        ic=b["ic"][:, mask].mean(),
                    )
                )
        print(
            route,
            "base ledgers verified. Checking",
            len(pairs),
            "matched pairs.",
            flush=True,
        )
        controls = []
        for h, (a, j) in enumerate(pairs):
            x, y0 = cases[route, a], cases[route, j]
            t = len(names) + 2 * h
            left, _ = account(picks[:, t], ratio[:, t], y, ex, cov, level, {}, False)
            right, _ = account(
                picks[:, t + 1], ratio[:, t + 1], y, ex, cov, level, {}, False
            )
            info = meta[:, h].transpose(1, 0, 2)
            np.testing.assert_allclose(
                (x["beta"] + y0["beta"]) / 2, info[:, :, 1], atol=1.0e-10
            )
            gap = abs(left["beta"] - right["beta"])
            assert gap.max() <= 0.0100000001 and info[:, :, 0].min() > 0
            feasibility.append(
                dict(
                    route=route,
                    pair=codes[h],
                    moved=(abs(info[:, :, 2]) > 1.0e-12).mean(),
                    median=np.median(info[:, :, 0]),
                    one=(info[:, :, 0] == 1).mean(),
                    gap=gap.mean(),
                    max_gap=gap.max(),
                )
            )
            paired[route, a, j] = left["net10"] - right["net10"]
            logs = {
                f"{side}_{col}": b[col].ravel()
                for side, b in [("a", left), ("b", right)]
                for col in ["net10", "turn", "beta", "te", "sleeve", "gross", "hits"]
            }
            controls.append(
                paths.assign(
                    pair=codes[h],
                    count=info[:, :, 0].ravel(),
                    shift=info[:, :, 2].ravel(),
                    **logs,
                )
            )
            for level_name, one, two in [("B0", x, y0), ("B3", left, right)]:
                diff = {key: val - two[key] for key, val in one.items()}
                iu, iv = (a, j) if level_name == "B0" else (t, t + 1)
                common = (
                    (picks[:, iu, :, :, None] == picks[:, iv, :, None, :]).sum((2, 3)).T
                )
                for goal, ix in calendar(c):
                    meta_row = dict(
                        pair=codes[h], kind=level_name, route=route, target=goal
                    )
                    rows.append(
                        dict(
                            **meta_row,
                            overlap=common[ix].mean(),
                            **stats.statistics(diff["net10"][ix], goal == "ALL"),
                            **{col: v[ix].mean() for col, v in diff.items()},
                        )
                    )
                    if goal == "ALL":
                        comp.append(
                            pd.DataFrame(
                                {col: v.mean(0) for col, v in diff.items()}
                            ).assign(origin=months, **meta_row)
                        )
        save("matched_" + route + ".parquet", pd.concat(controls, ignore_index=True))
    feas = pd.DataFrame(feasibility)
    primary = headline(c, stats, cases, keys, paired, feas, pricing[0])
    save("monthly.parquet", pd.concat(panel, ignore_index=True))
    save("annual.parquet", pd.concat(annual, ignore_index=True))
    save("accounts.parquet", pd.concat(perfs, ignore_index=True))
    save("frequency.csv", pd.concat(frequency, ignore_index=True))
    save("regimes.csv", pd.DataFrame(regimes))
    save("profile.csv", pd.DataFrame(summary_rows))
    save("feasibility.csv", feas)
    save("contrasts.csv", pd.DataFrame(rows))
    save("paired.parquet", pd.concat(comp, ignore_index=True))
    save("primary.csv", primary)
    return cases, primary, feas
