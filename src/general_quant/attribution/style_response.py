"""Paired diagnostics for frozen S2 age and regularization comparisons."""

import numpy as np
import pandas as pd
from .style_family_losses import corr, rank
from .style_opportunity import top_weights
from general_quant.models.style_alignment import blocks


def pair_spec(cfg, n):
    main = cfg["targets"]
    for obj in main + ["ALL"]:
        for a in ["D1", "Wide", "Old"] + (
            ["H0", "HR", "STATE_EW", "STATE_EWR", "STATE_SmoothR"]
            if n == cfg["size"]
            else []
        ):
            yield "static_check", obj, a, "M0", "shared", ""
    for obj in main + cfg["extra"] + ["ALL"]:
        for a, b in [
            ("Wide", "Old"),
            ("Wide", "D1"),
            ("Old", "D1"),
            ("EDF", "D1"),
            ("Wide", "EDF"),
        ]:
            yield "ridge", obj, a, b, obj, ""
        if obj not in ("ALL", "L2"):
            for method in cfg["matrix"]["ridge"]:
                yield "objective", obj, method, method, "L2", ""
    if n != cfg["size"]:
        return
    for obj in main + ["ALL"]:
        for a, b in [
            ("H0", "D1"),
            ("MA", "D1"),
            ("HMA", "H0"),
            ("HR", "H0"),
            ("HR", "Wide"),
        ]:
            yield "smoothing", obj, a, b, obj, ""
        for family in cfg["branches"]:

            def pref(k):
                return (
                    k
                    if k in ("D1", "H0", "HMA", "HR", "Wide", "MA")
                    else family + "_" + k
                )

            for pair in (
                "EW-D1 EW-H0 EW-HMA EW-MA EW-Smooth Smooth-H0 Smooth-HMA SmoothR-HR "
                "SmoothR-Smooth EWR-EW EWR-HR EWR-SmoothR EWR-Wide EWR-MA "
                "h1-H0 h2-H0 h3-H0 EW-h1 EW-h2 EW-h3"
            ).split():
                a, b = pair.split("-")
                yield "smoothing", obj, pref(a), pref(b), obj, family
            for pair in (
                "A-EW B-EW C-EW D-EW B-A C-A C-B D-C D-B CR-C CR-EWR "
                "shared-EW specific-EW C-specific C-shared A-shared "
                "A-D1 B-D1 C-D1 D-D1 CR-Wide CR-HR"
            ).split():
                a, b = pair.split("-")
                yield "bandwidth", obj, pref(a), pref(b), obj, family
        for case in ["Smooth", "EW", "EWR", "A", "B", "C", "D", "CR"]:
            yield "sources", obj, "STATE_" + case, "GP_" + case, obj, ""


def summarize_pairs(meta, values, months, cfg, n, route):
    fields = [
        "net10",
        "net0",
        "net20",
        "net50",
        "ic",
        "style_ic",
        "overlap",
        "direction",
        "mse",
        "regret",
        "factor",
        "residual",
        "traded",
        "te",
        "sleeve",
    ] + ["pnl_" + k for k in cfg["feature_set"]]
    # Keep the entire time path and draw axis until after matching the two accounts.
    by = {
        (case, obj): part.sort_values("draw").index.to_numpy()
        for (case, obj), part in meta.groupby(["case", "target"])
    }
    for (case, _), idx in by.items():
        np.testing.assert_array_equal(
            meta.draw.to_numpy()[idx], [-1] if case == "M0" else np.arange(cfg["draws"])
        )
    panel = np.stack([values[k] for k in fields], axis=-1)
    facts, rows, monthly, draws = [], [], [], []

    def get(case, obj):
        if obj == "ALL":
            return np.mean(
                [panel[by[case, target]] for target in cfg["targets"]], axis=0
            )
        return panel[by[case, obj]]

    for stage, obj, a, b, ref, family in pair_spec(cfg, n):
        delta = get(a, obj) - get(b, ref)
        row = delta.mean(0)
        d = delta[:, :, 0].mean(1) * 1e4
        x = row[:, 0] * 1e4
        assert np.isfinite(row).all()
        np.testing.assert_allclose(
            x, 1e4 * (row[:, 10] + row[:, 11] - 0.001 * row[:, 12]), atol=1.0e-8
        )
        cut = np.sort(x)
        r12 = np.lib.stride_tricks.sliding_window_view(x, 12).mean(1)
        name = obj + "-L2@" + a if stage == "objective" else a + "-" + b
        facts.append(
            dict(
                stage=stage,
                route=route,
                n=n,
                branch=family,
                target=obj,
                comparison=name,
                lhs=a,
                rhs=b,
                rhs_target=ref,
            )
        )
        months_up = (x > 1e-9).sum()
        detail = dict(
            mean_bp=x.mean(),
            month_up=months_up,
            month_down=(x < -1e-9).sum(),
            groups_up=(d > 1e-9).sum(),
            q25=np.quantile(x, 0.25),
            median=np.median(x),
            q75=np.quantile(x, 0.75),
            sd=x.std(ddof=1),
            best=x.max(),
            worst=x.min(),
            best_month=months[x.argmax()],
            worst_month=months[x.argmin()],
            first=x[:32].mean(),
            second=x[32:].mean(),
            skip3=x[3:].mean(),
            ex_best=cut[:-1].mean(),
            drop5=cut[:-5].mean(),
            trim5=cut[5:-5].mean(),
            roll12up=(r12 > 1e-9).sum(),
            cost_bp=-10 * row[:, 12].mean(),
        )
        for year in range(2021, 2027):
            mask = np.array([s.startswith(str(year)) for s in months])
            detail[f"y{year}"] = x[mask].mean()
            detail[f"ex{year}"] = x[~mask].mean()
        rows.append(dict(**detail, **dict(zip(fields, row.mean(0)))))
        monthly.append(row)
        draws.append(d)
    label = pd.DataFrame(facts)
    assert not label.duplicated(["stage", "n", "route", "target", "comparison"]).any()
    f = pd.concat([label, pd.DataFrame(rows)], axis=1)
    daily = np.stack(monthly)
    mf = label.loc[label.index.repeat(len(months))].reset_index(drop=True)
    mf["origin"] = np.tile(months, len(f))
    month = pd.concat(
        [mf, pd.DataFrame(daily.reshape(-1, len(fields)), columns=fields)], axis=1
    )
    per_draw = pd.concat(
        [
            label,
            pd.DataFrame(
                draws, columns=["draw_" + str(i) for i in range(cfg["draws"])]
            ),
        ],
        axis=1,
    )
    return f, month, per_draw, daily[:, :, 0] * 1e4


def block_evidence(meta, values, cfg):
    n = values.shape[1]
    mini = []
    for block in cfg["blocks"]:
        idx = blocks(n, block, cfg["bootstrap"], cfg["seed"])
        count = np.zeros((len(idx), n))
        np.add.at(count, (np.arange(len(idx))[:, None], idx), 1.0)
        reps = (count / n) @ values.T
        np.testing.assert_allclose(reps[:, 0], values[0][idx].mean(1), atol=1e-10)
        for quant in [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]:
            meta["q" + str(int(quant * 1000)).zfill(3) + "_" + str(block)] = (
                np.quantile(reps, quant, axis=0)
            )
        for bp in (0, 10, 20, 30, 50):
            meta["gt" + str(bp) + "_" + str(block)] = (reps > bp + 1.0e-9).mean(0)
        for j in np.flatnonzero(meta.target.eq("ALL") & meta.n.eq(cfg["size"])):
            ticks = np.floor(reps[:, j]).astype(int)
            i, count = np.unique(ticks, return_counts=True)
            mini.append(
                pd.DataFrame(
                    dict(
                        left_bp=i,
                        count=count,
                        block=block,
                        comparison=meta.comparison.iat[j],
                        route=meta.route.iat[j],
                    )
                )
            )
    return pd.concat(mini, ignore_index=True) if mini else pd.DataFrame()


def decisions(summary, cfg):
    records = []
    for stage in ("ridge", "smoothing", "bandwidth"):
        for pair in cfg["acceptance"][stage]:
            a, b = pair.split("-")
            if stage != "ridge":
                a = "STATE_" + a
                if b not in ("HMA", "H0", "HR"):
                    b = "STATE_" + b
            match = summary[
                (summary.comparison == a + "-" + b) & (summary.n == cfg["size"])
            ]
            p = match[(match.route == "P0") & (match.target == "ALL")].iloc[0]
            p1 = match[(match.route == "P1") & (match.target == "ALL")].mean_bp.item()
            count = (
                match.loc[
                    (match.route == "P0") & match.target.isin(cfg["targets"]), "mean_bp"
                ]
                > 0
            ).sum()
            ok = min(p.q025_6, p["first"], p.second, p.net20, p1) > 0 and count >= 2
            records.append(
                dict(
                    stage=stage,
                    comparison=p.comparison,
                    mean=p.mean_bp,
                    q025=p.q025_6,
                    q975=p.q975_6,
                    positive=p.gt0_6,
                    gt20=p.gt20_6,
                    positive_targets=count,
                    p1=p1,
                    first=p["first"],
                    second=p.second,
                    net20=p.net20 * 1e4,
                    passed=bool(ok),
                )
            )
    return pd.DataFrame(records)


def age_diagnostics(meta, pred, z, b, cfg):
    metrics = []
    base = meta[(meta.n == cfg["size"]) & meta.target.isin(cfg["targets"])]
    for family in cfg["branches"]:
        for target in cfg["targets"]:
            keys = ["H0"] + [family + "_h" + str(i) for i in (1, 2, 3)]

            def one(key):
                rows = base[
                    (base["case"] == key) & (base.target == target)
                ].sort_values("draw")
                return pred[rows.path].transpose(0, 2, 1)

            a = np.stack([one(k) for k in keys])
            err = a - b.T
            scores = np.einsum("hpkt,tik->hpti", a, z)
            ranks = rank(scores)
            w = top_weights(scores)
            for i, j in zip(*np.triu_indices(4, 1)):
                rho = corr(a[i], a[j])
                e = corr(err[i], err[j])
                sr = corr(ranks[i], ranks[j])
                ov = (w[i] * w[j]).sum(-1) * 25
                # Average across draws, never stack them as independent time points.
                for k, style in enumerate(cfg["feature_set"]):
                    metrics.append(
                        dict(
                            branch=family,
                            target=target,
                            h=i,
                            l=j,
                            style=style,
                            prediction_corr=np.nanmean(rho[:, k]),
                            error_corr=np.nanmean(e[:, k]),
                            rank_corr=sr.mean(),
                            overlap=ov.mean(),
                            error_ratio=(
                                err.mean(0)[:, k].var(-1) / err[:, :, k].var(-1).mean(0)
                            ).mean(),
                        )
                    )
    return pd.DataFrame(metrics)
