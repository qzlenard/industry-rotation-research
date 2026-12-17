"""Paired D8 comparisons and realized one-axis diagnostics for finished portfolios."""

import numpy as np
import pandas as pd
from .style_axis_expansion import Inference, calendar
from .style_beta_matching import contrast, gap_row
from .style_family_losses import corr, rank


def timing_terms(exposure, payoff):
    x, y = np.broadcast_arrays(exposure, payoff)
    static = x.mean(-1) * y.mean(-1)
    dynamic = ((x - x.mean(-1, keepdims=True)) * (y - y.mean(-1, keepdims=True))).mean(
        -1
    )
    np.testing.assert_allclose(
        static + dynamic, (x * y).mean(-1), rtol=0.0, atol=1.0e-9
    )
    return static, dynamic


def profiles(c, d, cases, scores, exposure, save):
    """Measure the effective score, allocation and returns in common units per axis."""
    months = d["months"][36:]
    y = d["y"][36:]
    active = (y - y.mean(1, keepdims=True)) * 1.0e4
    models = c["b"]["matrix"]["models"]
    calendar_rows = pd.MultiIndex.from_product(
        [c["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    timed, logs, overview, regimes = [], [], [], []
    for j, key in enumerate(("beta", "C", "D")):
        axis = exposure[:, :, j]
        vec = axis / np.sum(axis**2, axis=1, keepdims=True)
        realized = (active * vec).sum(1)
        for h, model in enumerate(models):
            forecast = np.einsum("tpi,ti->pt", scores[:, h], vec)
            for route in c["b"]["matrix"]["routes"]:
                book = cases[route, model][0]
                pos = book[key]
                fixed, change = timing_terms(pos, realized)
                logs.append(
                    calendar_rows.assign(
                        model=model,
                        route=route,
                        axis=key,
                        forecast=forecast.ravel(),
                        realized=np.tile(realized, 72),
                        exposure=pos.ravel(),
                        pnl=(pos * realized).ravel(),
                    )
                )
                for target, ix in calendar(c):
                    timed.append(
                        dict(
                            model=model,
                            route=route,
                            axis=key,
                            target=target,
                            pearson=corr(forecast[ix], realized).mean(),
                            spearman=corr(rank(forecast[ix]), rank(realized)).mean(),
                            accuracy=(forecast[ix] * realized > 0).mean(),
                            position_corr=corr(pos[ix], realized).mean(),
                            exposure=pos[ix].mean(),
                            abs_position=abs(pos[ix]).mean(),
                            static=fixed[ix].mean(),
                            timing=change[ix].mean(),
                            total=(pos[ix] * realized).mean(),
                        )
                    )
                if j != 0:
                    continue
                net = book["net10"]
                for label, mask in [
                    ("positive", realized > 0),
                    ("nonpositive", realized <= 0),
                ]:
                    regimes.append(
                        dict(
                            model=model,
                            route=route,
                            realized_beta_price=label,
                            n=mask.sum(),
                            net=net[:, mask].mean(),
                            beta=pos[:, mask].mean(),
                            ic=book["ic"][:, mask].mean(),
                            excess=(net[:, mask] - y.mean(1)[mask] * 1.0e4).mean(),
                        )
                    )
                for target, ix in calendar(c):
                    row = {k: a[ix].mean() for k, a in book.items()}
                    beta_joint = row["common"] + row["difference"]
                    other = row["liquidity"] + row["others"]
                    excess = row["net10"] - y.mean() * 1.0e4
                    assert (
                        abs(excess - beta_joint - other - row["residual"] - row["cost"])
                        < 1.0e-7
                    )
                    overview.append(
                        dict(
                            model=model,
                            route=route,
                            target=target,
                            excess=excess,
                            beta_joint=beta_joint,
                            eight_joint=other,
                            **row,
                        )
                    )
    save("effective.parquet", pd.concat(logs, ignore_index=True))
    save("profile.csv", pd.DataFrame(overview))
    save("timing.csv", pd.DataFrame(timed))
    save("regime.csv", pd.DataFrame(regimes))


def comparisons(c, d, cases, facts, save):
    cfg = c["b"]
    mat, rules = cfg["matrix"], cfg["acceptance"]
    months = d["months"][36:]
    stat = Inference(c, months)
    grouped = {(rt, key): g for (rt, key), g in facts.groupby(["route", "key"])}
    gaps, rows, logs, checks, base = [], [], [], [], {}
    for a, b in mat["pairs"]:
        pair = a + "-" + b
        for kind in ("B0", "B3_mid", "B4_mid"):
            name = pair + "_" + kind
            va, vb = (a, b) if kind == "B0" else (name + "_A", name + "_B")
            nets = {}
            for route in mat["routes"]:
                diff = contrast(cases[route, va][0], cases[route, vb][0])
                gap = gap_row(
                    cases, name, a, b, va, vb, route, grouped.get((route, name))
                )
                gaps.append(gap)
                if kind == "B0":
                    base[route, pair] = diff["net10"]
                else:
                    for label, tol in zip(("beta", "C", "D"), mat["half_width"]):
                        if label == "beta" or kind == "B4_mid":
                            assert gap[label + "_max"] <= 2 * tol + 1.0e-10
                diff["beta_joint"] = diff["common"] + diff["difference"]
                diff["eight_joint"] = diff["liquidity"] + diff["others"]
                nets[route] = diff["net10"]
                checks.append(
                    abs(
                        diff["net10"]
                        - diff["beta_joint"]
                        - diff["eight_joint"]
                        - diff["residual"]
                        - diff["cost"]
                    ).max()
                )
                for target, ix in calendar(c):
                    stamp = dict(pair=pair, kind=kind, route=route, target=target)
                    rows.append(
                        dict(
                            **stamp,
                            **stat.statistics(nets[route][ix], target == "ALL"),
                            **{k: x[ix].mean() for k, x in diff.items()},
                        )
                    )
                    if target == "ALL":
                        logs.append(
                            pd.DataFrame(
                                {k: x.mean(0) for k, x in diff.items()}
                            ).assign(origin=months, **stamp)
                        )
            if kind != "B4_mid":
                stat.register("D8", name, nets["P0"], nets["P1"])
    for route in mat["routes"]:
        chain = sum(
            base[route, k] for k in ("Fixed-Beta", "Leg-Fixed", "Proj-Leg", "O0-Proj")
        )
        checks.append(abs(base[route, "O0-Beta"] - chain).max())
    assert max(checks) < rules["maximum_accounting_error_bp"]
    gaps = pd.DataFrame(gaps)
    primary = stat.finalize()
    assert len(primary) == rules["family"]

    def verdict(row):
        feasible = row["name"].endswith("_B0") or (
            gaps.loc[gaps.key == row["name"], "recenter"].max()
            <= rules["maximum_mid_recenter_rate"]
        )
        return int(feasible and abs(row["mean"]) > rules["threshold_bp"]) * int(
            row["supported"]
        )

    primary["decision"] = primary.apply(verdict, axis=1)
    save("primary.csv", primary)
    save("gaps.csv", gaps)
    save("contrasts.csv", pd.DataFrame(rows))
    save("paired.parquet", pd.concat(logs, ignore_index=True))
    return dict(
        paired_closure_bp=float(max(checks)),
        tests=len(primary),
        supported=primary[primary.decision > 0].name.tolist(),
        adverse=primary[primary.decision < 0].name.tolist(),
        recentered_B3=float(gaps[gaps.key.str.endswith("_B3_mid")].recenter.max()),
        maximum_beta_gap=float(gaps[~gaps.key.str.endswith("_B0")].beta_max.max()),
    )
