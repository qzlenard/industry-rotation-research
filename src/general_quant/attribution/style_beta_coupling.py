"""Matched effects for separable interventions in joint ordinal risk forecasting."""

import numpy as np
import pandas as pd
from general_quant.models.style_alignment import blocks
from general_quant.models.style_beta_weight import axes
from .style_beta_axes import simultaneous
from .style_channels import FIELDS
from .style_response import block_evidence


def contrasts(c, variants):
    labels = {}

    def add(key, x, y):
        if key in labels or x not in variants or y not in variants:
            raise ValueError((key, x, y))
        labels[key] = {x: 1.0, y: -1.0}

    add("gap", "O0", "O3")
    add("temp0", "Xtemp", "O0")
    add("temp3", "Ctemp", "O3")
    add("risk_gap", "Xrisk", "Crisk")
    add("eff_gap", "Xstar", "Cstar")
    for tag in ("risk", "eff", "star", "bridge"):
        for prefix, base in [("X", "O0"), ("C", "O3")]:
            add(prefix + tag + "_effect", prefix + tag, base)
    add("eff_T0", "O0", "Ceff")
    add("eff_T3", "Xeff", "O3")
    add("commonT0", "O0", "Ctemp")
    add("commonT3", "Xtemp", "O3")
    for k in c["matrix"]["shocks"] + ["C15", "C2", "C4", "Cpost", "Cdyn"]:
        add(k + "_gain", k, "O0" if k.startswith("X") else "O3")
    for label, k in [("K4_axis", "K4axis"), ("K4_pair", "K4pair"), ("K5_edf", "K5")]:
        add(label, k, "O3")
    for k in c["matrix"]["conditional"] + ["Xtemp", "Ctemp"]:
        ref = "O0" if k.startswith("X") else "O3"
        for suffix, x, y in [
            ("onlyB", k + "_S1", ref),
            ("onlyR", k + "_S2", ref),
            ("comp", k + "_S2b", k + "_S1"),
            ("feedback", k, k + "_S2b"),
            ("joint", k, k + "_S1"),
            ("total", k, ref),
            ("fixedB", k + "_R", ref),
            ("fixedR", k + "_B", ref),
            ("newB", k, k + "_B"),
            ("newR", k, k + "_R"),
        ]:
            add(k + "_" + suffix, x, y)
        labels[k + "_ShapB"] = {k + "_B": 0.5, ref: -0.5, k: 0.5, k + "_R": -0.5}
        labels[k + "_ShapR"] = {k + "_R": 0.5, ref: -0.5, k: 0.5, k + "_B": -0.5}
    for k in [
        "Cn",
        "C15",
        "C2",
        "C4",
        "Cpost",
        "Cdyn",
        "K4axis",
        "K4pair",
        "K5",
        "CnDn",
    ]:
        add(k + "_vsO0", k, "O0")
    add("learning_vs_post", "Cn", "Cpost")
    add("learning_vs_dyn", "Cn", "Cdyn")
    return labels


def analyze(data, months, c, route):
    effects = contrasts(c, list(data))
    cols = FIELDS + ["pnl_" + k for k in c["feature_set"]]
    records, tracks, draws = [], [], []
    for label, terms in effects.items():
        d = sum(data[k] * v for k, v in terms.items())
        np.testing.assert_allclose(
            d[..., 0], d[..., 4] + d[..., 5] - 0.001 * d[..., 6], atol=2e-11, rtol=0
        )
        for goal, a in zip(c["targets"] + ["ALL"], [*d, d.mean(0)]):
            rec = dict(comparison=label, route=route, target=goal, n=c["size"])
            g = a.mean(0)
            x = g[:, 0] * 1e4
            s = np.sort(x)
            v = a[..., 0].mean(1) * 1e4
            tracks.append(g)
            draws.append(
                dict(**rec, **{"d" + str(i): item for i, item in enumerate(v)})
            )
            records.append(
                dict(
                    **rec,
                    mean_bp=x.mean(),
                    first=x[:32].mean(),
                    second=x[32:].mean(),
                    wins=int((x > 1e-9).sum()),
                    losses=int((x < -1e-9).sum()),
                    no5=s[:-5].mean(),
                    median=np.median(x),
                    groups=int((v > 1e-9).sum()),
                    worst=s[0],
                    best=s[-1],
                    beta_pair_bp=1.0e4 * (g[:, len(FIELDS)] + g[:, -1]).mean(),
                    cost_bp=-10 * g[:, 6].mean(),
                    **dict(zip(cols, g.mean(0))),
                )
            )
    table = pd.DataFrame(records)
    raw = np.stack(tracks)
    pieces, hist = [], []
    for i in range(0, len(table), 96):
        h = table.iloc[i : i + 96].copy()
        hist.append(block_evidence(h, raw[i : i + 96, :, 0] * 1e4, c))
        pieces.append(h)
    desc = table[["comparison", "route", "target"]]
    paired = desc.loc[desc.index.repeat(len(months))].reset_index(drop=True)
    paired["origin"] = np.tile(months, len(table))
    paired = pd.concat(
        [paired, pd.DataFrame(raw.reshape(-1, len(cols)), columns=cols)], axis=1
    )
    panel = paired.pivot(
        index="comparison", columns=["target", "origin"], values="net10"
    )
    for k in c["matrix"]["conditional"] + ["Xtemp", "Ctemp"]:
        for terms in [
            ["onlyB", "comp", "feedback"],
            ["ShapB", "ShapR"],
            ["onlyB", "joint"],
        ]:
            np.testing.assert_allclose(
                panel.loc[[k + "_" + s for s in terms]].sum(axis=0),
                panel.loc[k + "_total"],
                atol=2e-12,
                rtol=0,
            )
    return dict(
        comparisons=pd.concat(pieces, ignore_index=True),
        histogram=pd.concat(hist, ignore_index=True),
        by_draw=pd.DataFrame(draws),
        paired=paired,
    )


def gates(df, paired, c):
    keys = c["acceptance"]["primary"]
    a = (
        paired.query("route=='P0' and target=='ALL'")
        .pivot(index="comparison", columns="origin", values="net10")
        .loc[keys]
        .to_numpy()
        * 1.0e4
    )
    lo, hi, z = simultaneous(a, c)
    base = (
        df.query("target=='ALL' and route=='P0'")
        .set_index("comparison")
        .loc[keys]
        .copy()
    )
    base["p1"] = (
        df.query("target=='ALL' and route=='P1'")
        .set_index("comparison")
        .loc[keys]
        .mean_bp
    )
    base["sim_low"], base["sim_high"], base["critical"] = lo, hi, z
    base["positive_targets"] = (
        df.query("route=='P0' and target!='ALL' and mean_bp>0")
        .groupby("comparison")
        .size()
        .reindex(keys, fill_value=0)
    )
    base["passed"] = (
        base[["p1", "sim_low", "first", "second", "net20"]].min(axis=1) > 0
    ) & (base.positive_targets >= 2)
    return base.reset_index()


def influence(p, z, center, names, c):
    """Use one common coordinate basis for all contribution diagnostics."""
    labels = c["feature_set"][1:9]
    a, d = axes(z)
    groups = [(k, slice(24 * i, 24 * i + 24)) for i, k in enumerate(c["targets"])] + [
        ("ALL", slice(None))
    ]

    def panel(v):
        b = v[..., 0, None] * z[None, :, :, 0] + v[..., 9, None] * z[None, :, :, 9]
        other = np.einsum("ptk,tik->pti", v[..., 1:9], z[..., 1:9])
        return b, other

    old = [panel(p[k]) for k in ["O0", "O3"]]
    strength, details, pairs = [], [], []
    cos = lambda v, w: np.mean(v * w, axis=-1) / (v.std(-1) * w.std(-1))
    for k in names:
        v = p[k]
        b, r = panel(v)
        terms = {"beta": b}
        for j, tag in enumerate(labels, 1):
            terms[tag] = v[..., j, None] * z[None, :, :, j]
        for goal, idx in groups:
            block = v[idx, ..., 1:9]
            common = (v[idx, :, 0] + v[idx, :, 9]) * a
            diff = (v[idx, :, 0] - v[idx, :, 9]) * d
            strength.append(
                dict(
                    variant=k,
                    target=goal,
                    amplitude=b[idx].std(-1).mean() * 1.0e4,
                    C=abs(common).mean() * 1e4,
                    D=abs(diff).mean() * 1e4,
                    rest=r[idx].std(-1).mean() * 1.0e4,
                    cos0=cos(old[0][1][idx], r[idx]).mean(),
                    cos3=cos(old[1][1][idx], r[idx]).mean(),
                    beta_cos0=cos(old[0][0][idx], b[idx]).mean(),
                    beta_cos3=cos(old[1][0][idx], b[idx]).mean(),
                )
            )
            for j, label in enumerate(labels):
                u = block[..., j]
                details.append(
                    dict(
                        variant=k,
                        target=goal,
                        style=label,
                        amplitude=abs(u).mean() * 1.0e4,
                        dynamic=abs(u - center[j]).mean() * 1.0e4,
                        early=abs(u[:, :32]).mean() * 1e4,
                        late=abs(u[:, 32:]).mean() * 1e4,
                        share=(abs(u) / abs(block).sum(axis=2)).mean(),
                        flip0=(u * p["O0"][idx, :, j + 1] < 0).mean(),
                        flip3=(u * p["O3"][idx, :, j + 1] < 0).mean(),
                    )
                )
            for left, right in c["matrix"]["pairs"]:
                x, y = terms[left][idx], terms[right][idx]
                rho = cos(x, y)
                pairs.append(
                    dict(
                        variant=k,
                        target=goal,
                        left=left,
                        right=right,
                        mean_cos=rho.mean(),
                        negative=(rho < 0).mean(),
                        covariance=(x * y).mean() * 1.0e8,
                        first=rho[:, :32].mean(),
                        second=rho[:, 32:].mean(),
                    )
                )
    return pd.DataFrame(strength), pd.DataFrame(details), pd.DataFrame(pairs)


def response(p, z, c):
    """Positive magnitudes can rise simultaneously even when score changes cancel."""
    records, samples = [], []
    names = ["X9", "CnDn", "Cn", "Xtemp", "Ctemp"]
    for k in names:
        origin = p["O0" if k.startswith("X") else "O3"]
        new = p[k]
        lead = p[k + "_S1"]
        shift = p[k + "_S2b"]
        db = (lead - origin)[..., [0, 9]]
        beta = np.einsum("ptk,tik->pti", db, z[:, :, [0, 9]])
        for j, lab in enumerate(c["feature_set"][1:9], 1):
            base = origin[..., j]
            change = (shift - origin)[..., j, None] * z[None, :, :, j]
            signed_cov = (change * beta).mean(-1)
            for goal, idx in [
                (v, slice(24 * i, 24 * i + 24)) for i, v in enumerate(c["targets"])
            ] + [("ALL", slice(None))]:
                x = (abs(shift[idx, :, j]) - abs(base[idx])).mean(axis=0) * 1e4
                y = (abs(new[idx, :, j]) - abs(base[idx])).mean(axis=0) * 1e4
                den = abs(base[idx]).mean() * 1e4
                rec = dict(
                    shock=k,
                    style=lab,
                    target=goal,
                    base=den,
                    conditional=x.mean(),
                    joint=y.mean(),
                    conditional_pct=100 * x.mean() / den,
                    joint_pct=100 * y.mean() / den,
                    first=x[:32].mean(),
                    second=x[32:].mean(),
                    higher=(x > 0).sum(),
                    offset_pct=-100 * signed_cov[idx].mean() / np.mean(beta[idx] ** 2),
                    opposing=(signed_cov[idx] < 0).mean(),
                )
                records.append(rec)
                samples.append(x)
    df = pd.DataFrame(records)
    s = np.stack(samples)
    bi = blocks(64, 6, c["bootstrap"], c["seed"])
    hits = np.zeros((len(bi), 64))
    np.add.at(hits, (np.arange(len(bi))[:, None], bi), 1.0)
    rep = (hits / 64) @ s.T
    df["low"], df["q25"], df["mid"], df["q75"], df["high"] = np.quantile(
        rep, [0.025, 0.25, 0.5, 0.75, 0.975], axis=0
    )
    df["gt_zero"] = (rep > 0).mean(axis=0)
    ix = df[(df.target == "ALL") & df.shock.isin(["CnDn", "X9", "Cn"])].index
    df.loc[ix, "sim_low"], df.loc[ix, "sim_high"], _ = simultaneous(s[ix], c)
    return df


def stress(months, y, paired):
    states = dict(zip(months, np.where(y.mean(axis=1) > 0, "up", "other")))
    a = paired[paired.target == "ALL"].copy()
    a["market"] = a.origin.map(states)
    a["year"] = a.origin.str[:4]
    rows = []
    for k in ["market", "year"]:
        g = (
            a.groupby(["comparison", "route", k])
            .net10.agg(["size", "mean", "median"])
            .reset_index()
        )
        g["period_type"] = k
        g["mean_bp"] = g["mean"] * 1.0e4
        rows.append(g.rename(columns={k: "period"}))
    return pd.concat(rows, ignore_index=True)
