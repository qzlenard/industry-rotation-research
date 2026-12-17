"""Read frozen rank/field books and compare contemporaneous selections on one risk budget."""

import numpy as np
import pandas as pd

from .style_family_losses import summary, corr, rank
from .style_opportunity import top_weights
from .style_axis_expansion import Inference, calendar
from .style_gp_scale import account, describe, timing, distribution
from .style_beta_matching import decomposition


def contrasts(names):
    control = ["E24-S", "E24-J", "E24-L24", "F24-J", "F4-J"]
    details = [
        "J-S",
        "L24-J",
        "F24-E24",
        "F4-F24",
        "ZE-J",
        "ZE-ZL",
        "ZE-E24",
        "RE24-RJ",
        "RE24-RL24",
        "RF24-RJ",
        "RF4-RJ",
        "A0-S",
        "B0-S",
    ]
    for n in (2, 4, 8, 12):
        details.extend([f"E{n}-S", f"E{n}-J", f"E{n}-L{n}"])
    fields = []
    for k in range(10, 16):
        fields.extend([f"A{k}-A0", f"B{k}-B0"])
        details.extend(
            [
                f"A{k}-S",
                f"B{k}-S",
                f"C{k}-J",
                f"D{k}-J",
                f"MA{k}-MA0",
                f"MB{k}-MB0",
                f"MC{k}-L24",
                f"MD{k}-L24",
            ]
        )
    codes = control + fields + details
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate comparison")
    return (
        codes,
        [tuple(names.index(x) for x in text.split("-")) for text in codes],
        dict(ensemble=control, fields=fields),
    )


def forecast_tables(c, d, scores, names, coef, ex, save):
    """Raw O0 predictions use joint slopes. Only implied directions are meaningful after ranking."""
    z = d["z"][36:]
    y = d["y"][36:]
    centered = y - y.mean(1, keepdims=True)
    prices = []
    items = []
    style = []
    for j, key in enumerate(["CSI", "C", "D"]):
        axis = ex[:, :, j]
        unit = axis / np.sum(axis**2, axis=1, keepdims=True)
        actual = np.sum(unit * centered, axis=1)
        prices.append(actual * 1.0e4)
        predictions = np.einsum("tmpi,ti->mpt", scores, unit)
        for i, name in enumerate(names):
            r = corr(predictions[i], actual)
            rho = corr(rank(predictions[i]), rank(actual))
            for target, ix in calendar(c):
                items.append(
                    dict(
                        name=name,
                        axis=key,
                        target=target,
                        pearson=r[ix].mean(),
                        spearman=rho[ix].mean(),
                        accuracy=(predictions[i, ix] * actual > 0).mean(),
                    )
                )
    real = np.einsum("tki,ti->tk", np.linalg.pinv(z), centered)
    for name, pred in coef.items():
        np.testing.assert_allclose(
            scores[:, names.index(name)],
            np.einsum("tnk,ptk->tpn", z, pred),
            atol=2.0e-10,
        )
        for j, k in enumerate(c["feature_set"]):
            x, y0 = pred[:, :, j], real[:, j]
            r = corr(x, y0)
            rho = corr(rank(x), rank(y0))
            for target, ix in calendar(c):
                style.append(
                    dict(
                        name=name,
                        axis=k,
                        target=target,
                        pearson=r[ix].mean(),
                        spearman=rho[ix].mean(),
                        accuracy=(x[ix] * y0 > 0).mean(),
                        mse=((x[ix] - y0) ** 2).mean(),
                    )
                )
    save("implied.csv", pd.DataFrame(items))
    save("styles.csv", pd.DataFrame(style))
    return np.stack(prices)


def confirm(stats, groups, series, feas, margin):
    """Same calendars for the entire predeclared family; no independent draw assumption."""
    for family, codes in groups.items():
        for code in codes:
            for kind in ("B0", "B3"):
                stats.register(
                    family,
                    code + "_" + kind,
                    series["P0", code, kind],
                    series["P1", code, kind],
                )
    out = stats.finalize()
    out[["pair", "kind"]] = out.name.str.rsplit("_", n=1, expand=True)
    moved = feas.groupby("pair").moved.max()
    out["max_moved"] = np.where(out.kind == "B3", out.pair.map(moved), 0.0)
    out["decision"] = np.where(
        (out["mean"].abs() > margin) & (out.max_moved < 0.05), out.supported, 0
    )
    out["noninfer"] = (out.sim_low > -margin) & (out.max_moved < 0.05)
    out["equivalent"] = out.noninfer & (out.sim_high < margin)
    out["single_noninfer"] = (out.low > -margin) & (out.max_moved < 0.05)
    out["single_equivalent"] = out.single_noninfer & (out.high < margin)
    assert out.groupby("family").size().to_dict() == {"ensemble": 10, "fields": 24}
    return out


def deltas(
    stats,
    months,
    pricing,
    route,
    code,
    kind,
    left,
    right,
    pa,
    pb,
    c,
    rows,
    by_month,
    series,
):
    diff = {k: x - right[k] for k, x in left.items()}
    series[route, code, kind] = diff["net10"]
    overlap = (pa[:, :, :, None] == pb[:, :, None, :]).sum((2, 3)).T
    for target, ix in calendar(c):
        b = diff["net10"][ix]
        info = dict(route=route, pair=code, kind=kind, target=target)
        interval = stats.statistics(b, target == "ALL")
        distinct = np.unique(b.reshape(-1, 24, 64).transpose(1, 0, 2), axis=0).shape[0]
        # Distinct monthly histories only; repeated aggregate paths do not add trials.
        if distinct == 1:
            interval["draws"] = np.nan
        pos = diff["beta"][ix]
        fixed = pos.mean() * pricing[0].mean()
        cov = (pos * pricing[0]).mean() - fixed
        record = dict(
            **info,
            **interval,
            **{k: x[ix].mean() for k, x in diff.items()},
            overlap=overlap[ix].mean(),
            distinct=distinct,
            static=fixed,
            timing=cov,
        )
        if target == "ALL":
            samples = {"timing": timing(pos, pricing[0], stats.w[6])}
            if "ic" in diff:
                samples["ic"] = stats.w[6] @ diff["ic"].mean(0)
            for key, reps in samples.items():
                record.update({key + "_" + k: v for k, v in distribution(reps).items()})
            by_month.append(
                pd.DataFrame({k: x.mean(0) for k, x in diff.items()}).assign(
                    **info,
                    origin=months,
                    overlap=overlap.mean(0),
                    left=left["net10"].mean(0),
                    right=right["net10"].mean(0),
                )
            )
        rows.append(record)


def assess(c, d, names, scores, coef, ex, cov, budget, matched, save):
    codes, pairs, families = contrasts(names)
    months = d["months"][36:]
    y = d["y"][36:]
    bench = y.mean(1)
    stats = Inference(c, months)
    pricing = forecast_tables(c, d, scores, names, coef, ex, save)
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
            profile.extend(
                describe(
                    c,
                    d,
                    stats,
                    route,
                    i,
                    name,
                    c["probe"]["matrix"]["sizes"][name],
                    "C",
                    "O0" if name in coef else "ensemble_or_rank",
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
                    )
                )
        print(
            "Evaluating", route, "with", len(codes), "matched comparisons", flush=True
        )
        controls = []
        for h, (i, j) in enumerate(pairs):
            code = codes[h]
            start = len(names) + 2 * h
            sides = []
            for k in (start, start + 1):
                a, _ = account(picks[:, k], fraction[:, k], y, ex, cov, lev, real)
                sides.append(a)
            x, z = sides
            mid = (cases[i]["beta"] + cases[j]["beta"]) / 2
            m = meta[:, h].transpose(1, 0, 2)
            np.testing.assert_allclose(mid, m[:, :, 1], atol=1.0e-11, rtol=0)
            center = mid + m[:, :, 2]
            gap = abs(x["beta"] - z["beta"])
            assert m[:, :, 0].min() > 0 and gap.max() < 0.0100000001
            for side in sides:
                assert abs(side["beta"] - center).max() < 0.0050000001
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
    feasibility = pd.DataFrame(feasibility)
    primary = confirm(
        stats, families, series, feasibility, c["probe"]["acceptance"]["margin_bp"]
    )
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
        ("primary", primary),
        ("profile", profile),
    ]:
        save(k + ".csv", pd.DataFrame(info))
    return primary, feasibility
