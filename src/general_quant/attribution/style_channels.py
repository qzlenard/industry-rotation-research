"""Common-clock comparisons for risk projection, beta limits and scale selection."""

import numpy as np
import pandas as pd
from .style_family_losses import corr, rank
from .style_timing import account_panel
from .style_opportunity import top_weights
from .style_response import block_evidence


def constrained_book(
    meta, pred, score, forced, z, y, b, res, sd, months, ids, cov, limit, cfg, physical
):
    # Preserve original scores for all rank diagnostics. Only the top-five ordering sent to the
    # accounting engine changes. Within each selected basket ties use the original order.
    subj = meta.copy()
    subj.loc[subj.setting.eq("base"), "case"] = "D1"
    order = score.copy()
    used = forced.sum(2) > 0
    assert np.array_equal(
        used, np.broadcast_to(meta.setting.isin(["control", "both_cap"]), used.shape)
    )
    order[used] += (1.0 + np.ptp(order[used], axis=1, keepdims=True)) * (
        forced[used] > 0
    )
    w = top_weights(order)
    np.testing.assert_allclose(w[used], forced[used], atol=1e-12)
    risk = (w * (physical - physical.mean(1, keepdims=True))[:, None]).sum(2).T
    if used.any():
        assert abs(risk[used.T]).max() <= cfg["beta_cap"] + 1.0e-12
    books, out = account_panel(
        subj, pred, order, z, y, b, res, sd, months, ids, cov, limit, cfg
    )
    books.pop("P1_check")
    mapped = meta.set_index("path")["case"]
    ic = corr(rank(score), rank(y)[:, None]).T
    sic = corr(rank(score), rank(y - res)[:, None]).T
    changed = 1.0 - (w * top_weights(score)).sum(2).T * 5
    for k in ("monthly", "accounts", "yearly"):
        out[k] = out[k].query("route!='P1_check'").reset_index(drop=True)
    for k in ("monthly", "accounts", "yearly", "paths", "styles"):
        f = out[k]
        f["case"] = f.path.map(mapped)
        assert f["case"].notna().all()
    acc = out["accounts"]
    acc["rank_ic"] = acc.path.map(pd.Series(ic.mean(1), index=meta.path))
    month = out["monthly"]
    for route, (frame, v) in books.items():
        np.testing.assert_array_equal(frame.path, meta.path)
        frame["case"] = frame.path.map(mapped)
        v.update(
            ic=ic,
            style_ic=sic,
            raw_beta=risk,
            beta=risk * v["sleeve"],
            abs_beta=abs(risk) * v["sleeve"],
            changed=changed,
            adjusted=(changed > 1.0e-10).astype(float),
        )
        ix = month.route == route
        np.testing.assert_array_equal(
            month.loc[ix, "path"], np.repeat(frame.path, len(months))
        )
        for key in [
            "ic",
            "style_ic",
            "beta",
            "abs_beta",
            "raw_beta",
            "changed",
            "adjusted",
        ]:
            month.loc[ix, key] = v[key].ravel()
    return books, out


def contrasts(cfg):
    specs = []

    def add(family, name, positive, negative, ref=None):
        terms = [(positive, 1.0), (negative, -1.0)]
        if ref:
            terms.extend([(ref[0], -1.0), (ref[1], 1.0)])
        specs.append((family, name, terms))

    settings = ["freeze" + str(i) for i in range(10)] + [
        "drop" + str(i) for i in range(10)
    ]
    settings += [
        "freeze_pair",
        "drop_pair",
        "zero_pair",
        "only_beta",
        "static",
        "freeze_common",
        "freeze_diff",
        "control",
        "both_cap",
        "rotate",
        "common",
        "difference",
    ]
    for bg in cfg["backgrounds"] + ["C"]:
        options = (
            settings
            if bg != "C"
            else ["freeze_pair", "freeze_common", "freeze_diff", "only_beta"]
        )
        for key in options:
            add("within", bg + "_" + key, (bg, key), (bg, "base"))
        if bg == "C":
            continue
        for a, b in [
            ("base", "static"),
            ("only_beta", "static"),
            ("freeze_pair", "static"),
            ("control", "drop9"),
            ("control", "both_cap"),
            ("drop9", "drop0"),
            ("drop_pair", "zero_pair"),
            ("difference", "common"),
            ("rotate", "common"),
            ("rotate", "difference"),
            ("both_cap", "drop9"),
        ]:
            add("control", bg + "_" + a + "-" + b, (bg, a), (bg, b))
        add(
            "interaction",
            bg + "_beta_interaction",
            (bg, "base"),
            (bg, "freeze_pair"),
            ((bg, "only_beta"), (bg, "static")),
        )
    for bg in ["H0", "D1", "Old", "C"]:
        for key in ["base"] + (
            settings
            if bg != "C"
            else ["freeze_pair", "freeze_common", "freeze_diff", "only_beta"]
        ):
            add("age", "EW-" + bg + "_" + key, ("EW", key), (bg, key))
            if key != "base":
                add(
                    "change",
                    "EW-" + bg + "_" + key + "_change",
                    ("EW", key),
                    (bg, key),
                    (("EW", "base"), (bg, "base")),
                )
    for bg in ["D1", "H0", "EW"]:
        for key in [
            "raw",
            "standardized",
            "temperature",
            "rank_ic",
            "cutoff",
            "regret",
        ] + (["per_age"] if bg == "EW" else []):
            add("scale", bg + "_" + key + "-fixed", (bg, key), (bg, "base"))
            if key != "raw":
                add("scale", bg + "_" + key + "-raw", (bg, key), (bg, "raw"))
    for key in ["raw", "standardized", "temperature", "rank_ic", "cutoff", "regret"]:
        add("scale", "EW-H0_" + key, ("EW", key), ("H0", key))
    assert len(set(a[1] for a in specs)) == len(specs)
    return specs


FIELDS = [
    "net10",
    "net0",
    "net20",
    "net50",
    "factor",
    "residual",
    "traded",
    "ic",
    "style_ic",
    "overlap",
    "regret",
    "te",
    "sleeve",
    "abs_beta",
    "beta",
    "adjusted",
    "changed",
]


def compare(lookup, months, c, route):
    rows, tracks, draw_rows, parts = [], [], [], []
    for family, code, terms in contrasts(c):
        mat = sum(lookup[route, k] * coef for k, coef in terms)
        # target by draw by month by statistic
        np.testing.assert_allclose(
            mat[..., 0],
            mat[..., 4] + mat[..., 5] - 0.001 * mat[..., 6],
            atol=3.0e-11,
            rtol=0,
        )
        for key, m in zip(c["targets"] + ["ALL"], [*mat, mat.mean(0)]):
            rec = dict(
                family=family, comparison=code, route=route, target=key, n=c["size"]
            )
            a = m.mean(0)
            x = a[:, 0] * 1.0e4
            s = np.sort(x)
            draw = m[:, :, 0].mean(1) * 1.0e4
            draw_rows.append(dict(**rec, **{f"d{i}": v for i, v in enumerate(draw)}))
            row = dict(
                **rec,
                mean_bp=x.mean(),
                median=np.median(x),
                sd=x.std(ddof=1),
                q25=np.quantile(x, 0.25),
                q75=np.quantile(x, 0.75),
                wins=int((x > 1.0e-9).sum()),
                losses=int((x < -1.0e-9).sum()),
                groups=int((draw > 1.0e-9).sum()),
                first=x[:32].mean(),
                second=x[32:].mean(),
                worst=x.min(),
                best=x.max(),
                no5=s[:-5].mean(),
                trim5=s[5:-5].mean(),
                beta_pair=(a[:, len(FIELDS)] + a[:, -1]).mean() * 1.0e4,
                cost_bp=-10 * a[:, 6].mean(),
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
    tracks = np.stack(tracks)
    groups = []
    for i in range(0, len(tab), 120):
        frag = tab.iloc[i : i + 120].copy()
        h = block_evidence(frag, tracks[i : i + 120, :, 0] * 1.0e4, c)
        groups.append(frag)
        if len(h):
            parts.append(h)
    lab = tab[["family", "comparison", "route", "target"]]
    paired = lab.loc[lab.index.repeat(len(months))].reset_index(drop=True)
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
        comparisons=pd.concat(groups, ignore_index=True),
        paired=paired,
        by_draw=pd.DataFrame(draw_rows),
        histogram=pd.concat(parts, ignore_index=True),
    )


def decisions(tab):
    primary = {
        "independence": ["EW-H0_freeze_pair", "EW-H0_drop_pair"],
        "index_control": ["EW_control-drop9", "EW_control-both_cap"],
        "calibration": ["EW_standardized-raw", "EW_standardized-fixed"],
    }
    results = []
    for group, keys in primary.items():
        for name in keys:
            f = tab[tab.comparison == name]
            ins = f[f.route == "P0"]
            r = ins[ins.target == "ALL"].iloc[0]
            p1 = f[(f.target == "ALL") & (f.route == "P1")].mean_bp.item()
            count = (ins[ins.target != "ALL"].mean_bp > 1.0e-9).sum()
            ok = min(r.q025_6, r["first"], r.second, r.net20, p1) > 0 and count >= 2
            results.append(
                dict(
                    test=group,
                    comparison=name,
                    mean=r.mean_bp,
                    low=r.q025_6,
                    high=r.q975_6,
                    p1=p1,
                    positive=r.gt0_6,
                    above20=r.gt20_6,
                    first=r["first"],
                    second=r.second,
                    net20=r.net20 * 1.0e4,
                    count=count,
                    passed=bool(ok),
                )
            )
    return pd.DataFrame(results)
