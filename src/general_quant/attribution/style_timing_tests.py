"""Pair monthly differences, then aggregate dependent draws before resampling time."""

import numpy as np
import pandas as pd
from general_quant.models.style_alignment import blocks
from .style_gp_pooling import inference


def contrasts(cases, lags):
    """A contrast is a zero-sum linear combination, not a new simulated account."""
    out = {}

    def compare(a, b):
        if a in cases and b in cases:
            out[a + "-" + b] = {a: 1.0, b: -1.0}

    for a, b in [
        ("D1", "D0a"),
        ("D1", "D0b"),
        ("D1", "D0v"),
        ("D0b", "D0a"),
        ("D0b", "D3A"),
        ("D3C", "D3A"),
        ("D1", "D3C"),
    ]:
        compare(a, b)
    if "D3A" in cases:
        out["interaction"] = {"D1": 1.0, "D0b": -1.0, "D3C": -1.0, "D3A": 1.0}
    for h in lags:
        a, b = "D2a" + str(h), "D2b" + str(h)
        compare("D1", a)
        compare("D1", b)
        compare(b, a)
    if len(lags) > 1:
        for prefix, name in [("D2a", "D1-stale"), ("D2b", "D1-oldGP")]:
            if prefix + "1" in cases:
                out[name] = {
                    "D1": 1.0,
                    **{prefix + str(i): -1 / len(lags) for i in lags},
                }
    return out


def paired(data, months, lags, cfg, *, comparisons=None):
    targets = cfg["targets"]
    n, groups = len(months), cfg["draws"]
    fields = [
        "net0",
        "net10",
        "net20",
        "net50",
        "factor",
        "residual",
        "traded",
        "ic",
        "style_ic",
        "overlap",
        "regret",
        "direction",
        "mse",
        "te",
        "sleeve",
    ]
    fields += ["pnl_" + k for k in cfg["feature_set"]]
    resamples = {k: blocks(n, k, cfg["bootstrap"], cfg["seed"]) for k in cfg["blocks"]}
    years = sorted(set(s[:4] for s in months))
    rows, detail, stats, sens = [], [], [], []
    for route, (meta, values) in data.items():
        lookup = {}
        for case, frame in meta.groupby("case"):
            names = []
            for target in targets:
                part = frame[frame.target.isin([target, "shared"])].sort_values("draw")
                if len(part) == 1:
                    names.extend([part.index[0]] * groups)
                else:
                    np.testing.assert_array_equal(
                        part.draw.to_numpy(), np.arange(groups)
                    )
                    names.extend(part.index.to_list())
            lookup[case] = np.array(names)
        panel = np.stack([values[k] for k in fields], axis=-1)
        terms_by_name = contrasts(lookup, lags) if comparisons is None else comparisons
        for name, terms in terms_by_name.items():
            if (
                not terms
                or not set(terms).issubset(lookup)
                or not np.isclose(sum(terms.values()), 0.0, rtol=0.0, atol=1.0e-12)
            ):
                raise ValueError(f"Invalid matched comparison: {name}")
            base = dict(window=meta.window.iloc[0], route=route, comparison=name)
            diff = sum(panel[lookup[k]] * w for k, w in terms.items())
            np.testing.assert_allclose(
                diff[:, :, 1],
                diff[:, :, 4] + diff[:, :, 5] - 0.001 * diff[:, :, 6],
                rtol=0,
                atol=2e-11,
            )
            d = diff.reshape(len(targets), groups, n, -1)
            collapsed = d.mean(axis=1)
            draw = d.mean(axis=2)
            for j, target in enumerate(targets + ["ALL"]):
                per = collapsed.mean(0) if target == "ALL" else collapsed[j]
                bydraw = draw.mean(0) if target == "ALL" else draw[j]
                keys = {**base, "target": target}
                rows.append(
                    pd.DataFrame(per, columns=fields).assign(origin=months, **keys)
                )
                detail.append(
                    pd.DataFrame(bydraw, columns=fields).assign(
                        draw=np.arange(groups), **keys
                    )
                )
                x = per[:, 1]
                row = dict(
                    **keys,
                    n=n,
                    groups_up=int(np.sum(bydraw[:, 1] > 1e-12)),
                    months_up=int(np.sum(x > 1e-12)),
                    first=x[: n // 2].mean(),
                    second=x[n // 2 :].mean(),
                    best=months[x.argmax()],
                    worst=months[x.argmin()],
                    ex_best=(x.sum() - x.max()) / (n - 1),
                    cost_effect=-0.001 * per[:, 6].mean(),
                    **dict(zip(fields, per.mean(0))),
                )
                for length, idx in resamples.items():
                    ci = inference(x, idx)
                    row["lo" + str(length)] = ci["lower"]
                    row["hi" + str(length)] = ci["upper"]
                masks = {
                    year: np.array([v.startswith(year) for v in months])
                    for year in years
                }
                for year, mask in masks.items():
                    row["ex" + year] = x[~mask].mean()
                row["ex202106"] = (
                    x[months != "2021-06"].mean() if "2021-06" in months else np.nan
                )
                stats.append(row)
                for year, mask in masks.items():
                    sens.append(
                        dict(
                            **keys,
                            kind="year",
                            period=year,
                            count=int(mask.sum()),
                            inside=x[mask].mean(),
                            outside=x[~mask].mean(),
                        )
                    )
                for t, mo in enumerate(months):
                    sens.append(
                        dict(
                            **keys,
                            kind="month",
                            period=mo,
                            count=1,
                            inside=x[t],
                            outside=(x.sum() - x[t]) / (n - 1),
                        )
                    )
    return dict(
        paired_monthly=pd.concat(rows, ignore_index=True),
        paired_draws=pd.concat(detail, ignore_index=True),
        comparisons=pd.DataFrame(stats),
        robustness=pd.DataFrame(sens),
    )


def decide(table, phase):
    keep = table.route.eq("P0") & table.comparison.isin(
        ["D1-D0b", "D1-stale", "D1-D0v", "D1-oldGP"]
    )
    q = (
        table[keep]
        .set_index(["comparison", "target"], verify_integrity=True)
        .sort_index()
    )
    checks = []
    for name in ["D1-D0b", "D1-stale"]:
        x = q.loc[(name, "ALL")]
        target_count = int((q.loc[name].drop(index="ALL").net10 > 0).sum())
        ok = x.lo6 > 0 and target_count >= 2 and min(x["first"], x.second, x.net20) > 0
        sensitive = min(x.ex_best, x.ex2023, x.ex2024) <= 0
        checks.append(
            dict(
                test=name,
                passed=bool(ok),
                lower=x.lo6,
                mean=x.net10,
                targets_positive=target_count,
                concentrated=bool(sensitive),
            )
        )
    validated = q.at[("D1-D0v", "ALL"), "net10"]
    checks.append(
        dict(test="static_validation", passed=bool(validated > 0), mean=validated)
    )
    actual = phase[(phase["shift"] == 0) & (phase.target == "ALL")].iloc[0]
    raw = q.at[("D1-oldGP", "ALL"), "net10"]
    timing = bool(actual.rho_rank <= 3 and actual.gross_edge_rank <= 3 and raw > 0)
    econ = all(item["passed"] for item in checks)
    fragile = any(item.get("concentrated", False) for item in checks)
    checks.append(
        dict(
            test="date_diagnostics",
            passed=timing,
            mean=raw,
            style_rank=actual.rho_rank,
            industry_rank=actual.gross_edge_rank,
        )
    )
    return pd.DataFrame(checks), dict(
        economic_support=econ,
        timing_support=timing,
        concentrated=fragile,
        promotion=False,
    )
