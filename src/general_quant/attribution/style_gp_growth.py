"""Paired time-series evidence for previously fitted sector forecasts."""

import numpy as np
import pandas as pd
from .style_window_w0_w7 import contrast_stats, sample_weights, linear, kernel
from .style_weight_separation import describe


def paired(left, right, market, style, weights):
    delta = {k: left[k] - right[k] for k in left}
    np.testing.assert_allclose(
        delta["net10"],
        sum(delta[k] for k in ("beta_joint", "eight_joint", "residual", "cost")),
        rtol=0,
        atol=1.0e-7,
    )
    raw = delta["net10"]
    out = {}
    for key in (
        "net10",
        "net0",
        "net20",
        "net50",
        "ic",
        "hits",
        "beta_joint",
        "eight_joint",
        "residual",
        "cost",
        "market",
        "style",
    ):
        if key in ("market", "style"):
            price = market if key == "market" else style
            b = delta["beta"]
            h = kernel(b * price, b, price)
            v, samples = contrast_stats(h, weights[6])
        else:
            y = delta[key]
            z = y.mean(0)
            sims = weights[6] @ z
            n = len(z)
            v = dict(
                delta=z.mean(),
                first=z[: n // 2].mean(),
                second=z[n // 2 :].mean(),
                exclude_best=np.sort(z)[:-5].mean(),
                **describe(sims),
            )
            samples = sims
        if key == "net10":
            for l in [3, 12]:
                a = describe(weights[l] @ z)
                v.update({q + str(l): a[q] for q in ("low", "high", "gt0")})
            v.update(
                {
                    q: r.mean()
                    for q, r in zip(["L2", "U", "L3"], np.split(raw, 3, axis=0))
                }
            )
            v.update(
                months_positive=int((z > 1.0e-10).sum()),
                paths_positive=(raw.mean(1) > 1.0e-10).mean(),
                without_2025=np.r_[z[:60], z[72:]].mean(),
            )
            draw = samples
        out[key] = v
    return out, draw


def simultaneous(df, draws, margin):
    ids = df.index[(df.case == "Y2") & (df.base == "Y1") & (df.metric == "net10")]
    assert len(ids) == len(draws) == 4
    s = np.asarray(draws)
    sd = s.std(1, ddof=1)
    z = abs(s - df.loc[ids, "delta"].to_numpy()[:, None])
    crit = np.quantile(
        np.divide(
            z, sd[:, None], out=np.zeros_like(z), where=sd[:, None] > 1.0e-10
        ).max(0),
        0.95,
    )
    df.loc[ids, "joint_low"] = df.loc[ids, "delta"] - sd * crit
    df.loc[ids, "joint_high"] = df.loc[ids, "delta"] + sd * crit
    p = df.loc[ids]
    return bool(
        (p[["joint_low", "first", "second"]] > 0).all().all()
        and ((p[["L2", "U", "L3"]] > 0).sum(axis=1) >= 2).all()
        and (p.loc[p.route == "P0", "delta"] > margin).all()
    )
