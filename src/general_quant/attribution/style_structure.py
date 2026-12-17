"""Paired structural ablations and transfer across frozen GP subsets."""

import numpy as np
import pandas as pd
from general_quant.attribution.style_gp_pooling import ic, inference
from general_quant.attribution.style_opportunity import top_weights
from general_quant.backtest.style_sleeves import ledger
from general_quant.backtest.metrics import (
    annual_return,
    annual_vol,
    max_drawdown,
    sharpe,
    sortino,
    information_ratio,
)
from general_quant.models.style_alignment import fdr


def measurements(s, top, w, raw, physical, te, ratio, months, rates):
    row = ledger(w, raw, rates)
    row["origin"] = months
    row["te"] = te
    row["sleeve"] = ratio
    row["beta"] = (w * (physical - physical.mean(1, keepdims=True))).sum(1)
    row["ic"] = ic(s, raw)
    best = top_weights(raw)
    row["overlap"] = (top * best).sum(1) * 25
    row["equal"] = raw.mean(1)
    row["oracle"] = (raw * best).sum(1) - row.equal
    row["hhi"] = (w * w).sum(1)
    return row


def account(v, base, rate):
    r = v[f"net{rate}"]
    nav = pd.Series(np.r_[1.0, (1 + r).cumprod()])
    dd = max_drawdown(nav)
    diff = r - base
    return dict(
        bps=rate,
        annual=annual_return(r),
        vol=annual_vol(r),
        drawdown=dd,
        sharpe=sharpe(r),
        sortino=sortino(r),
        calmar=annual_return(r) / abs(dd) if dd else np.nan,
        ir=information_ratio(r, base),
        ic=v.ic.mean(),
        icir=v.ic.mean() / v.ic.std(),
        overlap=v.overlap.mean(),
        capture=(v.gross - v.equal).sum() / v.oracle.sum(),
        predicted_te=v.te.mean(),
        realized_te=annual_vol(v.gross - v.equal),
        abs_beta=v.beta.abs().mean(),
        max_beta=v.beta.abs().max(),
        beta_rms=np.sqrt((v.beta**2).mean()),
        traded=v.traded.mean(),
        net=r.mean(),
        mean_sleeve=v.sleeve.mean(),
        cost=(v.gross - r).mean(),
        win=(r > 0).mean(),
        worst=r.min(),
        worst_year=((1 + r).groupby(v.origin.str[:4]).prod() - 1).min(),
        hhi=v.hhi.mean(),
        worst12=diff.rolling(12).mean().min(),
        worst24=diff.rolling(24).mean().min(),
    )


def summarize(data, rates, boot):
    rows, yearly, tests = [], [], []
    for route, g in data.groupby("route"):
        book = {m: v.reset_index(drop=True) for m, v in g.groupby("model")}
        base = book["G0_R0"]
        for m, v in book.items():
            for rate in rates:
                rows.append(
                    dict(model=m, route=route, **account(v, base[f"net{rate}"], rate))
                )
            for yr, t in v.groupby(v.origin.str[:4]):
                yearly.append(
                    dict(
                        model=m,
                        route=route,
                        year=yr,
                        n=len(t),
                        net=(1 + t.net10).prod() - 1,
                        ic=t.ic.mean(),
                        gain=(t.net10 - base.loc[t.index, "net10"]).mean(),
                    )
                )
            if m == "G0_R0":
                continue
            for ref in ["G0_R0", "R1", "Both"] if m == "R4" else ["G0_R0"]:
                ctrl = book[ref]
                for rate in rates:
                    key = f"net{rate}"
                    diff = v[key] - ctrl[key]
                    icdiff = v.ic - ctrl.ic
                    effect = inference(icdiff, boot)
                    tests.append(
                        dict(
                            model=m,
                            route=route,
                            ref=ref,
                            bps=rate,
                            **inference(diff, boot),
                            no2024=diff[~v.origin.str.startswith("2024")].mean(),
                            wins=(diff > 1e-12).sum(),
                            first=diff.iloc[:32].mean(),
                            second=diff.iloc[32:].mean(),
                            ties=(abs(diff) <= 1e-12).sum(),
                            style=(v["style"] - ctrl["style"]).mean(),
                            residual=(v.residual - ctrl.residual).mean(),
                            cost=(diff - v.gross + ctrl.gross).mean(),
                            ic_gap=effect["mean"],
                            ic_lower=effect["lower"],
                            ic_upper=effect["upper"],
                        )
                    )
    p = pd.DataFrame(tests)
    sel = (p.route == "matched") & (p.bps == 10)
    assert sel.sum() == 14
    p.loc[sel, "q14"] = fdr(p.loc[sel, "p"])
    return pd.DataFrame(rows), pd.DataFrame(yearly), p


def pool_summary(monthly):
    rows = []
    for (run, kind, n, m), v in monthly.groupby(["pool", "kind", "size", "model"]):
        rows.append(
            dict(
                pool=run,
                kind=kind,
                size=n,
                model=m,
                ic=v.ic.mean(),
                overlap=v.overlap.mean(),
                top5=annual_return(v.pure),
                matched=annual_return(v.net10),
                net=v.net10.mean(),
                beta=v.beta.abs().mean(),
                te=v.te.mean(),
                turnover=v.traded.mean(),
                ex24=v.loc[~v.origin.str.startswith("2024"), "net10"].mean(),
            )
        )
    met = pd.DataFrame(rows)
    summary = []
    for set_name, sub in [("disjoint7", met[met.pool < 7]), ("all24", met)]:
        for (kind, n), v in sub.groupby(["kind", "size"]):
            panels = {
                k: v.pivot(index="pool", columns="model", values=k)
                for k in ["ic", "matched", "net", "top5", "beta", "ex24"]
            }
            t = panels["net"]
            for key in t:
                refs = ["L0", "L3"] if kind == "loss" else ["G0_R0", "R1", "Both"]
                for ref in refs:
                    diff = t[key] - t[ref]
                    ann = panels["matched"][key]
                    summary.append(
                        dict(
                            sample=set_name,
                            kind=kind,
                            size=n,
                            model=key,
                            ref=ref,
                            count=len(ann),
                            ic=panels["ic"][key].median(),
                            matched=ann.median(),
                            top5=panels["top5"][key].median(),
                            annual_min=ann.min(),
                            annual_max=ann.max(),
                            beta=panels["beta"][key].median(),
                            first=(ann == panels["matched"].max(axis=1)).sum(),
                            median_gap=diff.median(),
                            wins=(diff > 1e-12).sum(),
                            ic_wins=(
                                panels["ic"][key] > panels["ic"][ref] + 1e-12
                            ).sum(),
                            ex24=(
                                panels["ex24"][key] > panels["ex24"][ref] + 1e-12
                            ).sum(),
                        )
                    )
    return met, pd.DataFrame(summary)


def decisions(p, transfer):
    lookup = p.set_index(["route", "model", "ref", "bps"])
    cross = transfer.query("sample=='disjoint7' and kind=='structure'").set_index(
        ["model", "ref"]
    )
    rows = []
    for r in p.query("route=='matched' and bps==10").itertuples():
        k = (r.model, r.ref)
        rep = int(cross.at[k, "wins"]) if k in cross.index else None
        rows.append(
            dict(
                model=r.model,
                ref=r.ref,
                positive=r.mean > 0,
                first=r.first > 0,
                second=r.second > 0,
                ex24=r.no2024 > 0,
                pure=lookup.at[("top5", *k, 10), "mean"] > 0,
                net20=lookup.at[("matched", *k, 20), "mean"] > 0,
                ci=r.lower > 0,
                bh=r.q14 <= 0.1,
                external_wins=rep,
                external_pass=rep is not None and rep >= 4,
            )
        )
    frame = pd.DataFrame(rows)
    frame["advance"] = frame.drop(columns=["model", "ref", "external_wins"]).all(axis=1)
    return frame
