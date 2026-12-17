"""Verify fitted axes in original parameter space, without solving another model."""

import numpy as np
import pandas as pd
from general_quant.models.style_axis_mechanism import (
    TR,
    coordinates,
    rank_inputs,
    prepare,
    mv,
)
from general_quant.models.style_beta_axes import labels
from general_quant.models.style_family_losses import Pairs
from .style_beta_axes import simultaneous


def grams(x, group):
    features = x.transpose(2, 0, 1)
    mat = features @ features[:, TR].transpose(0, 2, 1)
    if group:
        mat[group] = mat[group].sum(0)
    return mat


def audit_fit(signal, state, z, y, ref, weights, targets, ages):
    if len(y) != 35:
        raise ValueError("Only settled training outcomes")
    setups = {
        "O0": (state, z, None, [], list(range(10))),
        "X3": (state, z, None, [0, 9], [0, 9]),
        "X10": (state, z, None, list(range(10)), list(range(10))),
    }
    for tag, q, m, a, axes in coordinates(z):
        native, proj, _ = rank_inputs(signal, state, z, q, axes)
        setups[tag + "_mask15"] = (native, q, m, [], axes)
        setups[tag + "_full"] = (native, q, m, axes, axes)
        setups[tag + "_project"] = (proj, z, None, [], axes)
    if set(weights) != set(setups):
        raise ValueError("verification roster")
    out = []
    for case, (states, basis, m, group, axes) in setups.items():
        b = labels(basis, y)[TR]
        mu, sd = b.mean(0), b.std(0)
        obj = Pairs(b, basis[TR], y[TR], sd)
        pred = []
        for age in ages:
            x = prepare(states, age)
            old = grams(prepare(state, age), [])[axes, 36:]
            k = grams(x, group)
            new = k[axes, 36:]
            measure = (
                (old * new).sum((1, 2))
                / np.linalg.norm(old, axis=(1, 2))
                / np.linalg.norm(new, axis=(1, 2))
            )
            ratio = np.linalg.norm(new, axis=(1, 2)) / np.linalg.norm(old, axis=(1, 2))
            coef = weights[case][age]
            fore = mu + sd * np.einsum("kti,jik->jtk", k, coef)
            # Direct score from explicit GP coefficients and first-order residual.
            for j, target in enumerate(targets):
                value, g = obj.value(target, fore[j, TR])
                grad = 0.0
                error = 0.0
                for axis in range(10):
                    use = group if axis in group else [axis]
                    design = x[:, :, use].reshape(len(x), -1)
                    theta = coef[j, :, axis] @ design[TR]
                    trial = design[TR].T @ (sd[axis] * g[:, axis]) + 2 * theta / 10
                    grad = max(grad, np.max(abs(trial)))
                    manual = mu[axis] + sd[axis] * (design @ theta)
                    error = max(error, abs(fore[j, :, axis] - manual).max())
                out.append(
                    dict(
                        variant=case,
                        target=target,
                        age=age,
                        gradient=grad,
                        explicit=error,
                        cosine=measure.mean(),
                        strength_ratio=ratio.mean(),
                        training_loss=value,
                    )
                )
            pred.append(fore if m is None else mv(m, fore))
        p = np.mean(pred, axis=0)[:, 36:]
        score = mv(z[36:], p)
        orig = mv(z[36:], ref[case])
        if not np.array_equal(score.argsort(2), orig.argsort(2)):
            raise ValueError("different orders")
        for row in out[-len(ages) * len(targets) :]:
            row["error"] = abs(p - ref[case]).max()
    return out


def revenue(paired, table, paths, c):
    records = []
    base = table.merge(
        paths[["path", "draw", "variant"]], on="path", validate="many_to_one"
    )
    for route in ["P0", "P1"]:
        a = (
            paired[paired.target == "ALL"]
            .pivot(index="variant", columns="origin", values=route)
            .drop(index="O0")
        )
        assert len(a) == 93
        lo, hi, crit = simultaneous(a.to_numpy(), c)
        f = base[base.route == route].copy()
        f["pair"] = f.pnl_market_beta + f.pnl_physical_beta
        d = f.groupby(["variant", "draw"]).net10.mean().unstack()
        n = (d.sub(d.loc["O0"]) > 0).sum(axis=1)
        m = f.groupby("variant")[
            ["net0", "net10", "net20", "net50", "pair", "factor", "residual", "traded"]
        ].mean()
        m = m.sub(m.loc["O0"]) * 1e4
        for k, (name, row) in enumerate(a.iterrows()):
            v = m.loc[name]
            assert (
                abs(row.mean() - v.net10) < 1.0e-8
                and abs(v.factor + v.residual - 0.001 * v.traded - v.net10) < 1e-8
            )
            records.append(
                dict(
                    variant=name,
                    route=route,
                    mean_bp=row.mean(),
                    sim_low=lo[k],
                    sim_high=hi[k],
                    critical=crit,
                    draws=int(n.loc[name]),
                    wins=int((row > 0).sum()),
                    no5=np.sort(row)[:-5].mean(),
                    first=row.iloc[:32].mean(),
                    second=row.iloc[32:].mean(),
                    before2026=row.iloc[:60].mean(),
                    pair=v.pair,
                    eight=v.factor - v.pair,
                    residual=v.residual,
                    cost=-0.001 * v.traded,
                    net0=v.net0,
                    net20=v.net20,
                    net50=v.net50,
                )
            )
    return pd.DataFrame(records)
