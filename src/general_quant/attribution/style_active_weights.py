"""Paired monthly evidence for fixed active score weights on archived GP signals."""

import numpy as np
import pandas as pd
from .style_axis_expansion import Inference, calendar
from .style_beta_matching import decomposition
from .style_family_losses import corr, rank, summary
from .style_gp_scale import account
from .style_gp_sources import covpay


def register_effects(stats, series):
    """Test economic differences of whole portfolios, including the four-account interaction."""
    for name in ("O0", "ZCA"):
        prefix = name + "734."

        def delta(tag):
            return series[prefix + tag] - series[prefix + "base"]

        both = delta("B1.25V0.75")
        b, v = delta("B1.25"), delta("V0.75")
        for key, change in [
            ("B0.75", delta("B0.75")),
            ("B1.25", b),
            ("V0.75", v),
            ("joint", both),
            ("joint_minus_B", both - b),
            ("interaction", both - b - v),
        ]:
            stats.register("primary", prefix + key, *change)
    for left, right in [
        ("O0734.base", "O0734.Proj"),
        ("O0734.Proj", "Beta734.base"),
        ("ZCA734.base", "O0734.base"),
        ("ZCA734.base", "ZCA734.Proj"),
        ("O0734.base", "O0192.base"),
    ]:
        stats.register(
            "diagnostic", left + "-" + right, *(series[left] - series[right])
        )
    for key, pair in series.items():
        group, tag = key.split(".", 1)
        if tag != "base":
            stats.register(group, key, *(pair - series[group + ".base"]))


def evaluate(c, d, ex, cov, ref, names, picks, scale, correlations, old, save):
    months = d["months"][36:]
    y = d["y"][36:]
    benchmark = y.mean(1)
    phys = ex[:, :, 0]
    np.testing.assert_allclose(
        phys / phys.std(1, keepdims=True), d["z"][36:, :, 9], atol=1.0e-11
    )
    price = (phys * y).sum(1) / (phys * phys).sum(1) * 1.0e4
    realized = decomposition(d, ex[:, :, 1:])
    stats = Inference(c, months)
    target = pd.MultiIndex.from_product(
        [c["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    tags = target.iloc[::64, :2].reset_index(drop=True)
    monthly, annual, perf, checks, detail, freq, series, paired = (
        [],
        [],
        [],
        [],
        [],
        [],
        {},
        [],
    )
    anchors = {}
    paths = pd.MultiIndex.from_frame(target)
    for j, name in enumerate(names):
        group, tag = name.split(".", 1)
        anchor = (
            group
            if group.startswith(("O0", "ZCA"))
            else ("O0192" if group == "X192" else "O0" + group[4:])
        ) + ".base"
        ix0 = names.index(anchor)
        repeat = (picks[j, ..., None] == picks[ix0, :, :, None, :]).sum((2, 3)).T
        raw = picks[j]
        series[name] = []
        for rt, route in enumerate(("P0", "P1")):
            frac = scale[j] if rt else np.ones((64, 72))
            a, w = account(raw, frac, y, ex, cov, ref if rt else None, realized)
            a["ic"] = correlations[j][0]
            a["overlap"] = repeat
            a["market"] = np.einsum("tpi,ti->pt", w - 1 / 30, d["z"][36:, :, 0])
            np.testing.assert_allclose(w.sum(2), 1.0, rtol=0, atol=1.0e-12)
            assert w.min() >= -1.0e-12
            after = w * (1 + y[:, None])
            before = np.zeros_like(after)
            before[1:] = after[:-1] / after[:-1].sum(2, keepdims=True)
            net = (after.sum(2) - 1) * 1.0e4 - 10 * abs(before - w).sum(2)
            err = abs(net.T - a["net10"]).max()
            assert err < 1.0e-7
            parity = np.nan
            if rt == 0 and name in old:
                refp = old[name].set_index(["target", "draw", "origin"]).loc[paths]
                parity = max(
                    abs(refp[k].to_numpy() - a[k].ravel()).max()
                    for k in ["net10", "gross", "beta", "turn", "ic", "te", "hits"]
                )
                assert parity < 1.0e-7
            checks.append(
                dict(
                    route=route,
                    name=name,
                    rows=net.size,
                    old_error=parity,
                    te_error=abs(a["te"] - ref).max() if rt else 0.0,
                    net_error=err,
                )
            )
            if name == anchor:
                anchors[route, name] = a
            base = anchors[route, anchor]
            delta = a["net10"] - base["net10"]
            series[name].append(a["net10"])
            paired.append(
                pd.DataFrame(
                    dict(
                        name=name,
                        anchor=anchor,
                        route=route,
                        origin=months,
                        net10=a["net10"].mean(0),
                        delta=delta.mean(0),
                        beta=a["beta"].mean(0),
                        timing_price=price,
                        ic=a["ic"].mean(0),
                        hits=a["hits"].mean(0),
                        repeat=repeat.mean(0),
                    )
                )
            )
            for goal, ix in calendar(c):
                info = stats.statistics(delta[ix], goal == "ALL")
                info.update({k: a[k][ix].mean() for k in a})
                ic = a["ic"][ix]
                info.update(
                    active_csi=abs(a["beta"][ix] - base["beta"][ix]).mean(),
                    icir=(ic.mean(1) / ic.std(1)).mean(),
                    positive_ic=(ic > 0).mean(),
                    correlation=correlations[j][1][ix].mean(),
                    change=(repeat[ix] < 5).mean(),
                    timing=covpay(a["beta"][ix], price),
                    dtiming=covpay(a["beta"][ix] - base["beta"][ix], price),
                )
                detail.append(
                    dict(route=route, name=name, anchor=anchor, target=goal, **info)
                )
            pure = np.zeros_like(w)
            np.put_along_axis(pure, raw, 1.0, axis=2)
            freq.append(
                pd.DataFrame(
                    dict(
                        route=route,
                        name=name,
                        industry=d["ids"],
                        picked=pure.mean((0, 1)),
                        weight=w.mean((0, 1)),
                    )
                )
            )
            monthly.append(
                target.assign(
                    name=name, route=route, **{k: v.ravel() for k, v in a.items()}
                )
            )
            for cost in c["costs_bps"]:
                perf.append(
                    tags.assign(
                        name=name,
                        route=route,
                        cash=0.0,
                        bps=cost,
                        **summary(a["net" + str(cost)] * 1.0e-4, benchmark),
                    )
                )
            for yr in sorted({s[:4] for s in months}):
                mask = np.array([s[:4] == yr for s in months])
                annual.append(
                    tags.assign(
                        name=name,
                        route=route,
                        year=yr,
                        months=mask.sum(),
                        growth=np.prod(1 + a["net10"][:, mask] * 1.0e-4, axis=1) - 1,
                        benchmark=np.prod(1 + benchmark[mask]) - 1,
                    )
                )
        series[name] = np.stack(series[name])
    register_effects(stats, series)
    result = stats.finalize()
    margin = c["aw"]["acceptance"]["margin_bp"]
    result["decision"] = np.where(abs(result["mean"]) > margin, result.supported, 0)
    primary = result.query("family=='primary'")
    diagnostic = result.query("family=='diagnostic'")
    assert len(primary) == 12 and len(diagnostic) == 5
    save("primary.csv", primary)
    save("diagnostic.csv", diagnostic)
    save("grid.csv", result[~result.family.isin(["primary", "diagnostic"])])
    save("checks.csv", pd.DataFrame(checks))
    save("detail.csv", pd.DataFrame(detail))
    save("paired.csv", pd.concat(paired, ignore_index=True))
    save("frequency.csv", pd.concat(freq, ignore_index=True))
    for file, items in [("accounts", perf), ("annual", annual), ("monthly", monthly)]:
        save(file + ".parquet", pd.concat(items, ignore_index=True))
    return dict(
        arms=len(names),
        monthly_records=sum(a["rows"] for a in checks),
        max_net_error=max(a["net_error"] for a in checks),
        max_TE_error=max(a["te_error"] for a in checks),
        legacy_checked=int(pd.DataFrame(checks).old_error.notna().sum()) * 72 * 64,
        tests=len(primary),
        positive=int((primary.decision > 0).sum()),
        negative=int((primary.decision < 0).sum()),
        exploratory=len(result) - 17,
    )


def score_statistics(scores, z, response):
    unit = z / (z * z).sum(1, keepdims=True)
    pred = np.einsum("tpi,ti->pt", scores, unit)
    return corr(rank(scores), rank(response)[:, None]).T, corr(
        pred, (unit * response).sum(1)
    )
