"""Post-hoc multiplicity audit of a predeclared score grid and direct comparisons."""

import numpy as np
import pandas as pd
from .style_beta_axes import simultaneous
from .style_response import block_evidence


def grid_audit(paired, c):
    x = paired.query(
        "target=='ALL' and route=='P0' and comparison.str.startswith('grid_')",
        engine="python",
    )
    x = x.pivot(index="comparison", columns="origin", values="net10") * 1e4
    if x.shape != (54, 64):
        raise ValueError("incomplete grid")
    low, high, z = simultaneous(x.to_numpy(), c)
    return pd.DataFrame(
        dict(comparison=x.index, mean_bp=x.mean(axis=1), low=low, high=high, critical=z)
    ).reset_index(drop=True)


def direct(books, meta, months, c):
    """Compare against O0 itself. The observed O3 C curve prompted this follow-up."""
    rows, samples = [], []
    names = [
        "O3_C_3",
        "O3_C_4",
        "O3_pair_3",
        "O3_refit",
        "O3_post",
        "O3_D_3",
        "abs1110",
        "abs1100",
        "O3",
    ]
    for route, data in books.items():
        paths = meta[meta.variant == "O0"]
        for key in names:
            sub = meta[meta.variant == key]
            assert np.array_equal(
                paths[["target", "draw"]].values, sub[["target", "draw"]].values
            )
            for k in c["targets"] + ["ALL"]:
                use = (
                    (paths.target == k).values
                    if k != "ALL"
                    else np.ones(len(paths), bool)
                )
                series = (
                    data[sub.path.values[use]] - data[paths.path.values[use]]
                ).mean(axis=0) * 1e4
                rows.append(
                    dict(
                        comparison=key + "_minus_O0",
                        route=route,
                        target=k,
                        n=c["size"],
                        mean_bp=series.mean(),
                        median=np.median(series),
                        wins=int((series > 1e-9).sum()),
                        early=series[:32].mean(),
                        late=series[32:].mean(),
                        no5=np.sort(series)[:-5].mean(),
                    )
                )
                samples.append(series)
    out = pd.DataFrame(rows)
    x = np.stack(samples)
    block_evidence(out, x, c)
    joint = out.query("target=='ALL' and route=='P0'").index
    a, b, z = simultaneous(x[joint], c)
    out.loc[joint, "joint_low"] = a
    out.loc[joint, "joint_high"] = b
    return out, pd.DataFrame(x, columns=months).join(
        out[["comparison", "route", "target"]]
    )


def robustness(months, y, paired):
    """Realized EW30 sign is for evaluation only. Use no regimes to select or trade."""
    values = paired.query("target=='ALL'").copy()
    signs = dict(zip(months, np.where(y.mean(1) > 0, "EW30_up", "EW30_flat_or_down")))
    values["state"] = values.origin.map(signs)
    values["year"] = values.origin.str[:4]
    out = []
    for col in ["state", "year"]:
        g = (
            values.groupby(["route", "comparison", col])["net10"]
            .agg(["size", "mean", "median"])
            .reset_index()
        )
        g = g.rename(columns={col: "period"})
        g["group"] = col
        g["mean_bp"] = g["mean"] * 1e4
        out.append(g)
    return pd.concat(out, ignore_index=True)


def components(paired, summary):
    names = [
        "C_up",
        "D_up",
        "up",
        "gap",
        "amp",
        "rel_amp",
        "direction",
        "rest",
        "refit_up",
    ]
    a = (
        paired.query("target=='ALL' and route=='P0'").pivot(
            index="origin", columns="comparison", values="net10"
        )
        * 1e4
    )
    t = summary.query("target=='ALL' and route=='P0'").set_index("comparison")
    rows = []
    for k in names:
        v = t.loc[k]
        ix = a[k].nlargest(5)
        rows.append(
            dict(
                component=k,
                beta_bp=v.beta_pair_bp,
                other_bp=v.factor * 1e4 - v.beta_pair_bp,
                residual_bp=v.residual * 1e4,
                cost_bp=v.cost_bp,
                net_bp=v.mean_bp,
                no_top5=v.no5,
                top5=",".join(ix.index),
                top_sum=ix.sum(),
                point_pct=v.mean_bp / t.loc["gap", "mean_bp"] * 100,
            )
        )
        np.testing.assert_allclose(
            v.factor * 1e4 + v.residual * 1e4 + v.cost_bp, v.mean_bp, atol=1e-9
        )
    return pd.DataFrame(rows)
