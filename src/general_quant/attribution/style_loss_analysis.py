"""Dependence of inputs, paired outcomes and GP fitness transfer."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from general_quant.models.style_alignment import fdr
from general_quant.attribution.style_gp_pooling import inference
from general_quant.models.style_losses import LOSSES


def dependence(sig, state, z, b, names, ix, cut):
    pairs, groups = [], []

    def describe(label, phase, panel, keys, style="all"):
        left, right = np.triu_indices(len(keys), 1)
        entries = panel[:, left, right]
        mean = entries.mean(0)
        if not np.isfinite(mean).all():
            raise ValueError("undefined correlation")
        groups.append(
            dict(
                lens=label,
                phase=phase,
                style=style,
                abs_of_mean=abs(mean).mean(),
                mean_abs=abs(entries).mean(),
                n=len(mean),
                above70=(abs(mean) >= 0.7).sum(),
                maximum=abs(mean).max(),
                effective_dimensions=np.mean(len(keys) ** 2 / (panel**2).sum((1, 2))),
            )
        )
        av = abs(entries).mean(0)
        for p, (i, j) in enumerate(zip(left, right)):
            pairs.append(
                dict(
                    lens=label,
                    phase=phase,
                    style=style,
                    left=keys[i],
                    right=keys[j],
                    correlation=mean[p],
                    mean_abs=av[p],
                    fraction70=(abs(entries[:, p]) >= 0.7).mean(),
                )
            )

    gp = np.array(
        [pd.DataFrame(x.T).corr(method="spearman", min_periods=15).values for x in sig]
    )
    risk = z.transpose(0, 2, 1) @ z / z.shape[1]
    ids = list(range(sig.shape[1]))
    for phase, sl in (
        ("all", np.arange(len(z))),
        ("train", ix),
        ("eval", np.arange(cut, len(z))),
    ):
        describe("GP_rank", phase, gp[sl], ids)
        describe("style_return", phase, np.corrcoef(b[sl].T)[None], names)
        for size in (9, 10):
            describe(f"exposure{size}", phase, risk[sl, :size, :size], names[:size])
            groups[-1]["median_condition"] = np.median(np.linalg.cond(z[sl, :, :size]))
        for j, k in enumerate(names):
            describe(
                "GP_alignment", phase, np.corrcoef(state[sl, :, j].T)[None], ids, k
            )
    return pd.DataFrame(pairs), pd.DataFrame(groups)


def transfer(full, dropped):
    ref = pd.DataFrame(full).set_index(["model", "fold"])
    data = pd.DataFrame(dropped)
    metrics = ["quality", "ic", "gross", "net"]
    targets = ref.loc[
        pd.MultiIndex.from_frame(data[["model", "fold"]]), metrics
    ].to_numpy()
    data[metrics] = targets - data[metrics].to_numpy()
    rows = []
    for k, g in data.groupby("model"):
        early = g[g.fold != "eval"].groupby("gp")[metrics].mean()
        late = g[g.fold == "eval"].set_index("gp").sort_index()
        for x in metrics:
            for y in metrics:
                rows.append(
                    dict(
                        model=k,
                        early=x,
                        late=y,
                        rho=spearmanr(early[x], late[y]).statistic,
                        same_sign=(early[x] * late[y] > 0).sum(),
                        positive=(late[y] > 0).sum(),
                    )
                )
    return data, pd.DataFrame(rows)


def compare(monthly, series, rates, boot):
    rows, checks, gates = [], [], []
    for route, frame in monthly.groupby("route"):
        book = {m: s.set_index("origin") for m, s in frame.groupby("model")}
        for k in LOSSES:
            for ref in ("L0", "M0", "M1", "M3", "EW"):
                if k == ref:
                    continue
                a, b = book[k], book[ref]
                for rate in rates:
                    delta = a[f"net{rate}"] - b[f"net{rate}"]
                    out = inference(delta, boot)
                    rows.append(
                        dict(
                            route=route,
                            model=k,
                            ref=ref,
                            bps=rate,
                            **out,
                            no2024=delta[~delta.index.str.startswith("2024")].mean(),
                            first=delta.iloc[:32].mean(),
                            second=delta.iloc[32:].mean(),
                            wins=(delta > 1e-12).sum(),
                            style=(a["style"] - b["style"]).mean(),
                            residual=(a.residual - b.residual).mean(),
                            fee=(delta - a.gross + b.gross).mean(),
                        )
                    )
    pairs = pd.DataFrame(rows)
    sel = (pairs.route == "matched") & (pairs.ref == "L0") & (pairs.bps == 10)
    assert sel.sum() == 4
    pairs.loc[sel, "q4"] = fdr(pairs.loc[sel, "p"])
    p = pairs.set_index(["route", "model", "ref", "bps"])
    for k in LOSSES[1:]:
        for metric in ("rank_ic", "overlap", "loss", "projected_mse"):
            x = series[k][metric] - series["L0"][metric]
            checks.append(
                dict(
                    model=k,
                    metric=metric,
                    **inference(-x if metric in ("loss", "projected_mse") else x, boot),
                )
            )
        main = p.loc[("matched", k, "L0", 10)]
        gates.append(
            dict(
                model=k,
                ic=series[k].rank_ic.mean() > series["L0"].rank_ic.mean(),
                top5=p.at[("top5", k, "L0", 10), "mean"] > 0,
                net10=main["mean"] > 0,
                net20=p.at[("matched", k, "L0", 20), "mean"] > 0,
                ex24=main.no2024 > 0,
                first=main["first"] > 0,
                second=main["second"] > 0,
                beats_M3=p.at[("matched", k, "M3", 10), "mean"] > 0,
                lower=main.lower > 0,
                bh=main.q4 <= 0.1,
            )
        )
    decision = pd.DataFrame(gates)
    decision["advance"] = decision.drop(columns="model").all(axis=1)
    effects = pd.DataFrame(checks)
    effects["q4"] = effects.groupby("metric").p.transform(lambda x: fdr(x.to_numpy()))
    return pairs, decision, effects
