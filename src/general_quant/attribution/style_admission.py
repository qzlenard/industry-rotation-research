"""Family-wise inference and diagnostics on completed GP admission decisions."""

import numpy as np
import pandas as pd


def contrasts(cases):
    pairs = [(a, b) for a in cases for b in ("J1", "J0") if a != b]
    pairs.extend(
        [
            ("J2C", "J2B"),
            ("J2C", "J2H"),
            ("J2C", "J2N"),
            ("J3", "J2C"),
            ("J5", "J4"),
            ("J6", "J4"),
            ("J9", "J4"),
            ("J10", "J4"),
            ("J11", "J4"),
            ("J10", "J9"),
            ("J10", "J11"),
            ("J9", "J6"),
            ("J13", "J4"),
            ("J14", "J4"),
            ("J15", "J4"),
            ("J14", "J13"),
            ("lineage", "J5"),
            ("competition", "J6"),
            ("pca", "J9"),
            ("trim", "J9"),
            ("projection", "residual"),
            ("novelty", "residual"),
        ]
    )
    for n in (9, 10, 11):
        pairs.append(("old" + str(n), "J" + str(n)))
        for cap in (2, 4, 8, 16):
            a = f"J{n}_{cap}"
            pairs.extend([(a, "J4"), (a, f"J{n}")])
    pairs.extend((k, "J10") for k in ("gamma25", "gamma75", "gamma100"))
    return list(dict.fromkeys((a, b) for a, b in pairs if a in cases and b in cases))


def joint(tab, draws, primary, base):
    ids = tab.index[
        (tab.metric == "net10") & tab.case.isin(primary) & (tab.base == base)
    ]
    if len(ids) == 0:
        return []
    p = tab.loc[ids]
    paths = np.array(
        [draws[(r.case, r.base, r.model, r.route)] for r in p.itertuples()]
    )
    sd = paths.std(1, ddof=1)
    dev = np.abs(paths - p.delta.to_numpy()[:, None])
    critical = np.quantile(
        np.divide(
            dev, sd[:, None], out=np.zeros_like(dev), where=sd[:, None] > 1.0e-10
        ).max(0),
        0.95,
    )
    tab.loc[ids, "joint_low"] = p.delta - critical * sd
    tab.loc[ids, "joint_high"] = p.delta + critical * sd
    passed = []
    for name, g in tab.loc[ids].groupby("case"):
        if (
            len(g) == 4
            and (g[["joint_low", "first", "second"]] > 0).all().all()
            and ((g[["L2", "U", "L3"]] > 0).sum(axis=1) >= 2).all()
            and (g.loc[g.route == "P0", "delta"] > 5).all()
        ):
            passed.append(name)
    return passed


def overlap(selections, keys, months):
    rows = []
    yr = np.array([int(m[:4]) for m in months])
    for a, b in keys:
        for model in ("O0", "ZCA"):
            l, r = selections[a, model], selections[b, model]
            hits = (l[:, :, :, None] == r[:, :, None, :]).sum((2, 3))
            for year in [0, *np.unique(yr)]:
                month = hits if year == 0 else hits[yr == year]
                rows.append(
                    (
                        a,
                        b,
                        model,
                        year,
                        month.mean(),
                        (month == 5).mean(),
                        (month <= 3).mean(),
                    )
                )
    return pd.DataFrame(
        rows,
        columns="case base model year common identical two_or_more_changed".split(),
    )
