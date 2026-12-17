"""Paired diagnostics of style predictions, rankings and allocation outcomes."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from general_quant.models.style_alignment import fdr
from general_quant.attribution.style_opportunity import top_weights
from general_quant.backtest.metrics import (
    annual_return,
    annual_vol,
    max_drawdown,
    sharpe,
    sortino,
    information_ratio,
)


def inference(y, boot):
    y = np.asarray(y)
    avg = y.mean()
    draws = y[boot].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = (1 + (draws - avg >= avg).sum()) / (len(boot) + 1)
    return dict(mean=avg, lower=lo, upper=hi, p=p)


def ic(a, b):
    def unit(x):
        v = rankdata(x, axis=1)
        v -= v.mean(axis=1, keepdims=True)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    return (unit(a) * unit(b)).sum(1)


def corr(x, y):
    return (
        np.corrcoef(x, y)[0, 1] if np.std(x) > 1e-13 and np.std(y) > 1e-13 else np.nan
    )


def prediction_layers(pred, names, b, sd, y, z, months, boot):
    actual = (z @ b[..., None])[..., 0]
    err = {m: (v - b) ** 2 for m, v in pred.items()}
    styles, series, stats = [], {}, []
    best = top_weights(y)
    oracle = (best * y).sum(1) - y.mean(1)
    for m, p in pred.items():
        score = (z @ p[..., None])[..., 0]
        w = top_weights(score)
        monthly = pd.DataFrame(
            dict(
                origin=months,
                model=m,
                loss=(err[m] / sd**2).mean(1),
                projected_mse=((score - actual) ** 2).mean(1),
                rank_ic=ic(score, y),
                style_ic=ic(score, actual),
                overlap=(w * best).sum(1) * 25,
                oracle=oracle,
                active=(w * y).sum(1) - y.mean(1),
            )
        )
        series[m] = monthly
        stats.append(
            dict(
                model=m,
                loss=monthly.loss.mean(),
                gain0=1 - monthly.loss.mean() / series["M0"].loss.mean(),
                projected_mse=monthly.projected_mse.mean(),
                ic=monthly.rank_ic.mean(),
                icir=monthly.rank_ic.mean() / monthly.rank_ic.std(ddof=0),
                style_ic=monthly.style_ic.mean(),
                overlap=monthly.overlap.mean(),
                capture=monthly.active.sum() / oracle.sum(),
                gross_active=monthly.active.mean(),
            )
        )
        for j, k in enumerate(names):
            styles.append(
                dict(
                    model=m,
                    style=k,
                    mse=err[m][:, j].mean(),
                    gain0=1 - err[m][:, j].sum() / err["M0"][:, j].sum(),
                    gain3=1 - err[m][:, j].sum() / err["M3"][:, j].sum(),
                    hit=(p[:, j] * b[:, j] > 0).mean(),
                    r=corr(p[:, j], b[:, j]),
                    **inference((err["M3"][:, j] - err[m][:, j]) / sd[j] ** 2, boot),
                )
            )
    s = pd.DataFrame(styles)
    keep = s.model.isin(["M4", "M5"])
    s.loc[keep, "q20"] = fdr(s.loc[keep, "p"])
    return s, series, pd.DataFrame(stats)


def results(monthly, series, rates, boot):
    accounts, pairs, years, links, bridge = [], [], [], [], []
    for route, group in monthly.groupby("route"):
        paths = {m: v.set_index("origin") for m, v in group.groupby("model")}
        dates = paths["M0"].index
        yr = dates.str[:4]
        for m, v in paths.items():
            for rate in rates:
                key = f"net{rate}"
                r = v[key]
                base = paths["EW"][key]
                dd = max_drawdown(pd.Series(np.r_[1.0, (1 + r).cumprod()]))
                delta = r - base
                accounts.append(
                    dict(
                        route=route,
                        model=m,
                        bps=rate,
                        annual=annual_return(r),
                        vol=annual_vol(r),
                        drawdown=dd,
                        sharpe=sharpe(r),
                        sortino=sortino(r),
                        calmar=annual_return(r) / abs(dd) if dd else np.nan,
                        ir=information_ratio(r, base),
                        annual_gap=annual_return(r) - annual_return(base),
                        realized_te=annual_vol(v.gross - paths["EW"].gross),
                        predicted_te=v.te.mean(),
                        sleeve=v.sleeve.mean(),
                        traded=v.traded.mean(),
                        cost=(v.gross - r).mean(),
                        mean=r.mean(),
                        win=(r > 0).mean(),
                        active_win=(delta > 0).mean(),
                        worst=r.min(),
                        worst_year=((1 + r).groupby(yr).prod() - 1).min(),
                        worst12=delta.rolling(12).mean().min(),
                        worst24=delta.rolling(24).mean().min(),
                        concentration=v.hhi.mean(),
                        style=v["style"].mean(),
                        residual=v.residual.mean(),
                    )
                )
            if m == "EW":
                continue
            for year, sub in v.groupby(yr):
                mask = yr == year
                years.append(
                    dict(
                        route=route,
                        model=m,
                        year=year,
                        n=len(sub),
                        net=(1 + sub.net10).prod() - 1,
                        gap3=(sub.net10 - paths["M3"].loc[mask, "net10"]).mean(),
                        rank_ic=series[m].loc[mask, "rank_ic"].mean(),
                        loss=series[m].loc[mask, "loss"].mean(),
                    )
                )
            if m not in ("M3", "M4", "M5"):
                continue
            for ref, ctrl in paths.items():
                if ref == m or ref in ("M4", "M5") and m != "M5":
                    continue
                for rate in rates:
                    diff = v[f"net{rate}"] - ctrl[f"net{rate}"]
                    pairs.append(
                        dict(
                            route=route,
                            model=m,
                            ref=ref,
                            bps=rate,
                            **inference(diff, boot),
                            no2024=diff[yr != "2024"].mean(),
                            first=diff.iloc[:32].mean(),
                            second=diff.iloc[32:].mean(),
                            wins=(diff > 1e-12).sum(),
                            ties=(abs(diff) <= 1e-12).sum(),
                            style=(v["style"] - ctrl["style"]).mean(),
                            residual=(v.residual - ctrl.residual).mean(),
                            fee=(diff - v.gross + ctrl.gross).mean(),
                        )
                    )
    p = pd.DataFrame(pairs)
    primary = (p.route == "matched") & (p.ref == "M3") & (p.bps == 10)
    p.loc[primary, "q2"] = fdr(p.loc[primary, "p"])
    assert primary.sum() == 2
    idx = monthly.set_index(["route", "model", "origin"]).sort_index()

    def net(route, m):
        return idx.loc[(route, m), "net10"].to_numpy()

    for m in ("M4", "M5"):
        a, d = series[m], series["M3"]
        s = pd.DataFrame(
            dict(
                origin=a.origin,
                model=m,
                loss_gain=d.loss - a.loss,
                projected_gain=d.projected_mse - a.projected_mse,
                ic_gain=a.rank_ic - d.rank_ic,
                overlap_gain=a.overlap - d.overlap,
                top5=net("top5", m) - net("top5", "M3"),
                matched=net("matched", m) - net("matched", "M3"),
            )
        )
        links.append(s)
        for left, right in [
            ("loss_gain", "ic_gain"),
            ("loss_gain", "matched"),
            ("projected_gain", "ic_gain"),
            ("ic_gain", "top5"),
            ("ic_gain", "matched"),
            ("overlap_gain", "matched"),
            ("top5", "matched"),
        ]:
            x = s[left].to_numpy()
            y = s[right].to_numpy()
            pos = x > 1e-12
            bridge.append(
                dict(
                    model=m,
                    x=left,
                    y=right,
                    **inference(x, boot),
                    rho=corr(rankdata(x), rankdata(y)),
                    improved=pos.sum(),
                    both=(pos & (y > 1e-12)).sum(),
                    y_if_improved=y[pos].mean() if pos.any() else np.nan,
                    y_other=y[~pos].mean() if not pos.all() else np.nan,
                )
            )
    return dict(
        accounts=pd.DataFrame(accounts),
        pairs=p,
        years=pd.DataFrame(years),
        links=pd.concat(links, ignore_index=True),
        bridge=pd.DataFrame(bridge),
    )


def gates(layers, pairs):
    a = layers.set_index("model")
    p = pairs.query("route=='matched' and bps==10").set_index(["model", "ref"])
    checks = []
    for m in ("M4", "M5"):
        r = p.loc[(m, "M3")]
        comp = pairs[(pairs.model == m) & (pairs.ref == "M3")].set_index(
            ["route", "bps"]
        )
        checks.append(
            dict(
                model=m,
                loss=a.at[m, "loss"] < a.at["M3", "loss"],
                rank=a.at[m, "ic"] > a.at["M3", "ic"],
                net10=r["mean"] > 0,
                net20=comp.at[("matched", 20), "mean"] > 0,
                top5=comp.at[("top5", 10), "mean"] > 0,
                ex2024=r.no2024 > 0,
                first=r["first"] > 0,
                second=r["second"] > 0,
                beats_controls=all(
                    p.at[(m, k), "mean"] > 0 for k in ("M0", "M1", "M2")
                ),
                ci=r.lower > 0,
                bh=r.q2 <= 0.1,
            )
        )
    out = pd.DataFrame(checks)
    out["advance"] = out.drop(columns="model").all(axis=1)
    return out
