"""Paired calendar inference and coordinate diagnostics for two style axes."""

import numpy as np
import pandas as pd
from general_quant.models.style_alignment import blocks
from .style_family_losses import corr
from .style_response import block_evidence
from .style_channels import FIELDS


def contrasts(variants):
    for bg in ["EW", "H0"]:

        def item(a, b, k=bg):
            return [((k, a), 1), ((k, b), -1)]

        for name in variants:
            if name != "O0":
                yield "level", bg + "_" + name, item(name, "O0")
        for a, b in [
            ("O1", "onlyX"),
            ("O2", "onlyY"),
            ("O3", "onlyC"),
            ("O3", "onlyD"),
            ("O3", "O3zeroD"),
            ("O3", "O3freezeD"),
            ("O3raw", "O3"),
            ("O3temp", "O3"),
            ("O3raw", "O7_3"),
            ("O2", "O1"),
        ]:
            yield "direction", bg + "_" + a + "-" + b, item(a, b)
        for j in "1234":
            base = "O" + j
            inp = "O5_" + j
            label = "O6_" + j
            for partial in [inp, label]:
                yield (
                    "conditional",
                    bg + "_" + base + "-" + partial,
                    item(base, partial),
                )
            yield "cross", bg + "_interaction" + j, item(base, inp) + item("O0", label)
            if j != "4":
                yield "gate", bg + "_O7_" + j + "-" + base, item("O7_" + j, base)
    for name in variants:
        pair = [(("EW", name), 1), (("H0", name), -1)]
        yield "age", "EW-H0_" + name, pair
        if name != "O0":
            yield (
                "age_delta",
                "EW-H0_" + name + "_change",
                pair + [(("EW", "O0"), -1), (("H0", "O0"), 1)],
            )


def simultaneous(values, config):
    """Joint two-sided basic intervals; shared draws preserve dependence."""
    idx = blocks(values.shape[1], 6, config["bootstrap"], config["seed"])
    reps = np.stack([v[idx].mean(1) for v in values], axis=1)
    mu = values.mean(1)
    sd = reps.std(0, ddof=1)
    if (sd <= 0).any():
        raise ValueError("constant comparison")
    critical = np.quantile(np.max(abs((reps - mu) / sd), axis=1), 0.95)
    return mu - critical * sd, mu + critical * sd, critical


def analyze(lookup, months, c, route, variants):
    rows, tracks, groups = [], [], []
    for family, code, terms in contrasts(variants):
        delta = sum(lookup[route, k] * coef for k, coef in terms)
        np.testing.assert_allclose(
            delta[..., 0],
            delta[..., 4] + delta[..., 5] - 0.001 * delta[..., 6],
            rtol=0,
            atol=1.0e-11,
        )
        for key, m in zip(c["targets"] + ["ALL"], [*delta, delta.mean(0)]):
            rec = dict(
                family=family, comparison=code, route=route, target=key, n=c["size"]
            )
            a = m.mean(0)
            x = a[:, 0] * 1.0e4
            s = np.sort(x)
            d = m[:, :, 0].mean(1) * 1.0e4
            groups.append(dict(**rec, **{f"d{i}": v for i, v in enumerate(d)}))
            row = dict(
                **rec,
                mean_bp=x.mean(),
                median=np.median(x),
                sd=x.std(ddof=1),
                q25=np.quantile(x, 0.25),
                q75=np.quantile(x, 0.75),
                wins=int((x > 1.0e-9).sum()),
                losses=int((x < -1.0e-9).sum()),
                groups=int((d > 1.0e-9).sum()),
                first=x[:32].mean(),
                second=x[32:].mean(),
                worst=x.min(),
                best=x.max(),
                no5=s[:-5].mean(),
                trim5=s[5:-5].mean(),
                cost_bp=-10 * a[:, 6].mean(),
                beta_pair=(a[:, len(FIELDS)] + a[:, -1]).mean() * 1.0e4,
            )
            for year in range(2021, 2027):
                take = np.array([mo.startswith(str(year)) for mo in months])
                row["y" + str(year)] = x[take].mean()
                row["ex" + str(year)] = x[~take].mean()
            row.update(
                dict(zip(FIELDS + ["pnl_" + v for v in c["feature_set"]], a.mean(0)))
            )
            rows.append(row)
            tracks.append(a)
    tab = pd.DataFrame(rows)
    assert not tab.duplicated(["comparison", "target"]).any()
    tracks = np.stack(tracks)
    frags, hist = [], []
    for i in range(0, len(tab), 120):
        fragment = tab.iloc[i : i + 120].copy()
        hist.append(block_evidence(fragment, tracks[i : i + 120, :, 0] * 1.0e4, c))
        frags.append(fragment)
    desc = tab[["family", "comparison", "route", "target"]]
    paired = desc.loc[desc.index.repeat(len(months))].reset_index(drop=True)
    paired["origin"] = np.tile(months, len(tab))
    paired = pd.concat(
        [
            paired,
            pd.DataFrame(
                tracks.reshape(-1, tracks.shape[-1]),
                columns=FIELDS + ["pnl_" + v for v in c["feature_set"]],
            ),
        ],
        axis=1,
    )
    return dict(
        comparisons=pd.concat(frags, ignore_index=True),
        paired=paired,
        by_draw=pd.DataFrame(groups),
        histogram=pd.concat(hist, ignore_index=True),
    )


def decisions(summary, paired, c):
    main = ["EW_" + k for k in c["acceptance"]["primary"]]
    filt = paired.query("route=='P0' and target=='ALL'")
    a = (
        filt.pivot(index="comparison", columns="origin", values="net10")
        .loc[main]
        .to_numpy()
        * 1e4
    )
    lo, hi, z = simultaneous(a, c)
    rows = []
    for j, k in enumerate(main):
        s = summary[summary.comparison == k]
        v = s.query("route=='P0' and target=='ALL'").iloc[0]
        p = s.query("route=='P1' and target=='ALL'").mean_bp.item()
        n = int((s.query("route=='P0' and target!='ALL'").mean_bp > 0).sum())
        ok = min(lo[j], p, v.net20, v["first"], v.second) > 0 and n >= 2
        rows.append(
            dict(
                comparison=k,
                mean_bp=v.mean_bp,
                low=v.q025_6,
                high=v.q975_6,
                simultaneous_low=lo[j],
                simultaneous_high=hi[j],
                critical=z,
                first=v["first"],
                second=v.second,
                positive=v.gt0_6,
                above20=v.gt20_6,
                p1=p,
                net20=v.net20 * 1e4,
                positive_targets=n,
                passed=bool(ok),
            )
        )
    return pd.DataFrame(rows)


def directions(index, forecast, truth, transform, train_sd):
    # Same two coordinate systems for all paths, plus realized and forecast cross-correlations.
    output = []
    for lab, coef in transform.items():
        p = np.einsum("tij,ptj->pti", coef, forecast[:, :, [0, 9]])
        y = np.einsum("tij,tj->ti", coef, truth[:, [0, 9]])
        for j, axis in enumerate(lab):
            q = p[..., j]
            r = y[:, j]
            output.append(
                index[["path", "draw", "variant", "background", "target"]].assign(
                    axis=axis,
                    time_ic=corr(q, r),
                    hit=(q * r > 0).mean(1),
                    real_std=r.std(),
                    pred_std=q.std(1),
                    pred_mean=q.mean(1),
                    real_mean=r.mean(),
                    label_corr=corr(y[:, 0], y[:, 1]),
                    prediction_corr=corr(p[:, :, 0], p[:, :, 1]),
                    relative_mse=(((q - r) / train_sd[axis]) ** 2).mean(1),
                )
            )
    return pd.concat(output, ignore_index=True)
