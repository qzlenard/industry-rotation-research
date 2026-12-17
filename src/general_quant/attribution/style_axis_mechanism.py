"""Paired axis diagnostics. Only completed forecasts enter these decompositions."""

from itertools import permutations
import numpy as np
import pandas as pd
from general_quant.models.style_alignment import blocks
from .style_family_losses import corr
from .style_beta_axes import simultaneous


def selections(score, original):
    """score and original are path x month x industry."""
    order = np.argsort(-score, axis=2, kind="stable")
    rank = order.argsort(axis=2)
    base = np.argsort(-original, axis=2, kind="stable").argsort(axis=2)
    same = (rank < 5) & (base < 5)
    inside = np.where(base < 5, score, np.inf).min(2)
    outside = np.where(base >= 5, score, -np.inf).max(2)
    margin = inside - outside
    hit = same.sum(2)
    if np.any((margin > 0) & (hit != 5)) or np.any((margin < 0) & (hit == 5)):
        raise ArithmeticError("top-five margin")
    left = np.where((base < 5) & ~same, base, 30)
    right = np.where((rank < 5) & ~same, rank, 30)
    p, t, slot = np.where(np.arange(5) < (5 - hit)[..., None])
    out = np.argsort(left, axis=2)[p, t, slot]
    new = np.argsort(right, axis=2)[p, t, slot]
    swaps = dict(
        p=p,
        t=t,
        slot=slot + 1,
        removed=out,
        added=new,
        original_gap=original[p, t, out] - original[p, t, new],
        revised_gap=score[p, t, out] - score[p, t, new],
        delta_out=score[p, t, out] - original[p, t, out],
        delta_in=score[p, t, new] - original[p, t, new],
    )
    assert (swaps["original_gap"] >= 0).all() and (swaps["revised_gap"] <= 0).all()
    measures = dict(
        mse=np.mean((score - original) ** 2, 2),
        rank=corr(rank, base),
        same=(hit == 5).astype(float),
        overlap=hit.astype(float),
        margin=margin,
        ties=(margin == 0).astype(float),
        cos=corr(score, original),
    )
    return measures, swaps


def panel(meta, score, pred, months, books, c):
    names = list(meta.variant.unique())
    base = score[:, :72].transpose(1, 0, 2)
    variables = {}
    monthly, changes, fac = [], [], []
    for j, name in enumerate(names):
        sel = slice(j * 72, (j + 1) * 72)
        val = score[:, sel].transpose(1, 0, 2)
        m, chg = selections(val, base)
        p, t = chg.pop("p"), chg.pop("t")
        if len(p):
            changes.append(pd.DataFrame(dict(path=j * 72 + p, origin=months[t], **chg)))
        # The raw predictors are already expressed in the original ten-column frame.
        forecast = pred[sel]
        for goal, ix in subsets(c):
            a, b = forecast[ix], pred[:72][ix]
            rho = corr(a.transpose(0, 2, 1), b.transpose(0, 2, 1))
            for k, style in enumerate(c["feature_set"]):
                fac.append(
                    dict(
                        variant=name,
                        target=goal,
                        style=style,
                        rho=rho[:, k].mean(),
                        sign_flip=(a[:, :, k] * b[:, :, k] < 0).mean(),
                        rmse=np.sqrt(((a[:, :, k] - b[:, :, k]) ** 2).mean()),
                        amplitude=abs(a[:, :, k]).mean(),
                        relative_amp=abs(a[:, :, k]).mean() / abs(b[:, :, k]).mean(),
                    )
                )
        m["flip"] = (forecast * pred[:72] < 0).mean(2)
        monthly.append(
            pd.DataFrame(
                dict(
                    path=np.repeat(np.arange(j * 72, (j + 1) * 72), 64),
                    origin=np.tile(months, 72),
                    **{k: a.ravel() for k, a in m.items()},
                )
            )
        )
        for name2, (_, v) in books.items():
            m[name2] = v["net10"][sel] * 1.0e4
            if name2 == "P0":
                for col in [
                    "ic",
                    "overlap",
                    "factor",
                    "residual",
                    "traded",
                    "abs_beta",
                    "style_ic",
                    "net0",
                    "net20",
                    "net50",
                ]:
                    m["hits" if col == "overlap" else col] = v[col][sel] * (
                        1.0e4
                        if col.startswith("net") or col in ("factor", "residual")
                        else 1
                    )
        variables[name] = m
    return (
        variables,
        pd.concat(monthly, ignore_index=True),
        pd.concat(changes, ignore_index=True),
        pd.DataFrame(fac),
    )


def subsets(c):
    return [(k, slice(24 * j, 24 * j + 24)) for j, k in enumerate(c["targets"])] + [
        ("ALL", slice(None))
    ]


def block_weights(c, length=6):
    idx = blocks(64, length, c["bootstrap"], c["seed"])
    count = np.zeros((len(idx), 64))
    np.add.at(count, (np.arange(len(idx))[:, None], idx), 1.0)
    return count / 64


def interval(rep):
    low, q25, med, q75, hi = np.quantile(rep, [0.025, 0.25, 0.5, 0.75, 0.975])
    return dict(
        low=low, q25=q25, median=med, q75=q75, high=hi, gt_zero=(rep > 0).mean()
    )


def primary(variables, c):
    # Test paired reductions in MSE. Divide only after averaging months and paths.
    rows, series = [], []
    w = block_weights(c)
    for tag in c["matrix"]["axes"]:
        for key in c["primary"]:
            base = variables[tag + "_mask15"]["mse"]
            trial = variables[tag + "_" + key]["mse"]
            x, y = base.mean(0), trial.mean(0)
            delta = x - y
            series.append(delta)
            rows.append(
                dict(
                    basis=tag,
                    case=key,
                    baseline=x.mean(),
                    mse=y.mean(),
                    gain=delta.mean(),
                    recovery=delta.mean() / x.mean(),
                    first=delta[:32].mean(),
                    second=delta[32:].mean(),
                    pools=int(
                        ((base - trial).reshape(3, 24, 64).mean((0, 2)) > 0).sum()
                    ),
                    targets=int(
                        ((base - trial).reshape(3, 24, 64).mean((1, 2)) > 0).sum()
                    ),
                    **interval((w @ delta) / (w @ x)),
                )
            )
    df = pd.DataFrame(rows)
    lo, hi, critical = simultaneous(np.stack(series), c)
    df["sim_gain_low"], df["sim_gain_high"], df["critical"] = lo, hi, critical
    df["supported"] = (df[["sim_gain_low", "first", "second"]].min(axis=1) > 0) & (
        df.targets >= 2
    )
    return df


def shapley(values):
    """values[mask, metric, month]. Increasing masks switch from O0 to the native refit."""
    if len(values) != 16:
        raise ValueError("four switches required")
    changes = np.zeros((24, 4, *values.shape[1:]))
    for j, order in enumerate(permutations(range(4))):
        prior = 0
        for k in order:
            after = prior | (1 << k)
            changes[j, k] = values[after] - values[prior]
            prior = after
    avg = changes.mean(0)
    np.testing.assert_allclose(avg.sum(0), values[-1] - values[0], rtol=0.0, atol=1e-10)
    return avg, changes.mean(-1).min(0), changes.mean(-1).max(0)


def decomposition(variables, c):
    w = block_weights(c)
    records = []
    for tag in c["matrix"]["axes"]:
        keys = ["O0"] + [tag + "_mask" + str(j) for j in range(1, 16)]
        for goal, ix in subsets(c):
            names = [
                "mse",
                "same",
                "overlap",
                "rank",
                "ic",
                "hits",
                "P0",
                "P1",
                "factor",
                "residual",
                "margin",
                "flip",
            ]
            values = np.stack(
                [[variables[k][f][ix].mean(0) for f in names] for k in keys]
            )
            avg, minimum, maximum = shapley(values)
            base = values[0].mean(1)
            total = values[-1].mean(1) - base
            reps = (w @ avg.reshape(-1, 64).T).T.reshape(4, len(names), -1)
            for j, key in enumerate(c["matrix"]["switches"]):
                for h, metric in enumerate(names):
                    records.append(
                        dict(
                            basis=tag,
                            target=goal,
                            metric=metric,
                            switch=key,
                            total=total[h],
                            contribution=avg[j, h].mean(),
                            order_min=minimum[j, h],
                            order_max=maximum[j, h],
                            share=avg[j, h].mean() / total[h]
                            if abs(total[h]) > 1.0e-13
                            else np.nan,
                            **interval(reps[j, h]),
                        )
                    )
    return pd.DataFrame(records)


def contrast_spec(tag):
    prefix = tag + "_"
    old = "X3" if tag == "CD" else "X10"
    n = prefix + "mask15"
    spec = {}

    def add(key, *terms):
        spec[key] = [
            s if s in ("O0", "X3", "X7old", "X10") else prefix + s for s in terms
        ]

    add("native_minus_O0", "mask15", "O0")
    add("rerank_diag", "mask15", "mask14")
    add("rerank_full", "full", "linfull")
    add("cross_rank", "full", "mask15")
    add("cross_linear", "linfull", "mask14")
    add("interaction", "full", "mask15", "linfull", "mask14")
    add("raw_cross", "rawfull", "rawdiag")
    add("cross_O0", old, "O0")
    add("cross_back", "backfull", "mask1")
    add("interaction_back", "backfull", "mask1", old, "O0")
    add("raw_vs_rank", "rawfull", "full")
    add("linear_vs_raw", "linfull", "rawfull")
    add("width_vs_full", "width", "full")
    add("metric_vs_native", "metric", "mask15")
    add("metric_vs_full", "densemetric", "full")
    add("project_vs_native", "project", "mask15")
    add("projection_vs_inverse", "project", "mask1")
    add("refit_vs_frozen", "project", "projected")
    add("backfit_vs_frozen", "mask1", "inverse")
    add("intercept_at_native", "mask15", "mask11")
    add("temp_at_native", "mask15", "mask7")
    add("coord_at_native", "mask15", "mask13")
    add("rank_coord_interaction", "mask15", "mask14", "mask13", "mask12")
    if tag == "CD":
        add("cross_after_K4", "X6", "K4")
        add("calibrate_cross", "X6", "full")
        add("flow", "X7", "full")
        add("flow_old", "X7old", "X3")
    return spec


def effects(variables, c):
    out = []
    for tag in c["matrix"]["axes"]:
        for name, keys in contrast_spec(tag).items():
            signs = [1.0, -1.0, -1.0, 1.0][: len(keys)]
            for goal, ix in subsets(c):
                for metric in [
                    "mse",
                    "overlap",
                    "same",
                    "rank",
                    "margin",
                    "ic",
                    "hits",
                    "P0",
                    "P1",
                    "abs_beta",
                    "flip",
                ]:
                    diff = sum(
                        variables[k][metric][ix] * s for k, s in zip(keys, signs)
                    )
                    x = diff.mean(0)
                    out.append(
                        (
                            dict(
                                basis=tag,
                                comparison=name,
                                target=goal,
                                metric=metric,
                                mean=x.mean(),
                                first=x[:32].mean(),
                                second=x[32:].mean(),
                                wins=int((x > 1e-10).sum()),
                                pools=int(
                                    (
                                        diff.reshape(-1, 24, 64).mean((0, 2)) > 1e-10
                                    ).sum()
                                ),
                            ),
                            x,
                        )
                    )
    w = block_weights(c)
    results = []
    for j in range(0, len(out), 80):
        chunk = out[j : j + 80]
        reps = np.stack([x for _, x in chunk]) @ w.T
        for (row, _), v in zip(chunk, reps):
            results.append(dict(**row, **interval(v)))
    return pd.DataFrame(results)


def summaries(variables, months, y, c):
    rows, tracks, periods = [], [], []
    w = block_weights(c)
    o = variables["O0"]
    segments = {
        "first": np.arange(64) < 32,
        "second": np.arange(64) >= 32,
        "up": y.mean(1) > 0,
        "other": y.mean(1) <= 0,
    }
    years = np.array([s[:4] for s in months])
    segments.update({year: years == year for year in sorted(set(years))})
    for name, m in variables.items():
        for target, ix in subsets(c):
            a = {k: v[ix].mean(0) for k, v in m.items()}
            tag = name.split("_")[0]
            ref = variables[tag + "_mask15"] if tag in c["matrix"]["axes"] else None
            ratio = {}
            if ref:
                baseline = ref["mse"][ix].mean(0)
                ratio = dict(
                    recovery=1 - a["mse"].mean() / baseline.mean(),
                    **interval(1 - (w @ a["mse"]) / (w @ baseline)),
                )
            rows.append(
                dict(
                    variant=name,
                    target=target,
                    **{k: v.mean() for k, v in a.items()},
                    **ratio,
                )
            )
            diff = {
                k: a[k] - o[k][ix].mean(0)
                for k in [
                    "P0",
                    "P1",
                    "factor",
                    "residual",
                    "traded",
                    "net0",
                    "net20",
                    "net50",
                    "ic",
                    "hits",
                    "abs_beta",
                ]
            }
            np.testing.assert_allclose(
                diff["P0"],
                diff["factor"] + diff["residual"] - 10 * diff["traded"],
                atol=1e-9,
            )
            tracks.append(
                pd.DataFrame(dict(variant=name, target=target, origin=months, **diff))
            )
            for seg, where in segments.items():
                if where.any():
                    periods.append(
                        dict(
                            variant=name,
                            target=target,
                            period=seg,
                            months=int(where.sum()),
                            **{k: v[where].mean() for k, v in diff.items()},
                        )
                    )
    return (
        pd.DataFrame(rows),
        pd.concat(tracks, ignore_index=True),
        pd.DataFrame(periods),
    )
