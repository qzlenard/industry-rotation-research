"""Training-only risk basis interventions and fold score calibration."""

import numpy as np
from scipy.stats import rankdata
from .style_family_losses import Fit
from .style_bandwidth import panels_for, oof_grid, grid_loss
from .style_delay import historical_state
from .style_alignment import alignment
from general_quant.attribution.style_opportunity import projection


def axes(z):
    """Map common and difference coordinates to the original standardized betas."""
    pair = z[:, :, [0, -1]]
    basis = np.array([[1.0, 1.0], [1.0, -1.0]])
    s = (pair @ basis).std(axis=1)
    if np.min(s) < 1.0e-8:
        raise ValueError("unidentified beta pair")
    matrix = basis[None] / s[:, None, :]
    rot = pair @ matrix
    np.testing.assert_allclose((rot[:, :, 0] * rot[:, :, 1]).mean(1), 0.0, atol=1.0e-10)
    return rot, matrix


def interventions(p, mean):
    """Hold non-treated coordinates, scaling and slopes fixed."""
    delta = p - mean
    out = {}
    for j in range(len(mean)):
        temp = p.copy()
        temp[..., j] = mean[j]
        out[f"freeze{j}"] = temp
    pair = p.copy()
    pair[..., [0, -1]] = mean[[0, -1]]
    out["freeze_pair"] = pair
    out["static"] = np.broadcast_to(mean, p.shape)
    out["only_beta"] = mean + (p - pair)
    out["zero_pair"] = pair.copy()
    out["zero_pair"][..., [0, -1]] = 0.0
    common = delta[..., [0, -1]].mean(-1, keepdims=True)
    out["freeze_common"] = p.copy()
    out["freeze_common"][..., [0, -1]] -= common
    out["freeze_diff"] = pair.copy()
    out["freeze_diff"][..., [0, -1]] += common
    np.testing.assert_allclose(
        out["freeze_common"] + out["freeze_diff"], p + pair, atol=1.0e-12
    )
    return out


def make_bases(g, x, z, y):
    """For a reduced model, reproject only settled labels. Exposure states include no y."""
    rot, matrix = axes(z)
    er = alignment(g, rot)
    for label, drop in [(f"drop{j}", [j]) for j in range(10)] + [("drop_pair", [0, 9])]:
        keep = np.delete(np.arange(10), drop)
        m = np.broadcast_to(np.eye(10)[:, keep], (len(z), 10, len(keep)))
        u = z[:, :, keep]
        yield label, x[:, :, keep], u, projection(u[: len(y)], y)[1], m
    for name, use in [("rotate", [0, 1]), ("common", [0]), ("difference", [1])]:
        v = np.concatenate((z[:, :, 1:9], rot[:, :, use]), axis=-1)
        state = np.concatenate((x[:, :, 1:9], er[:, :, use]), axis=-1)
        m = np.zeros((len(z), 10, 8 + len(use)))
        m[:, 1:9, :8] = np.eye(8)
        m[:, [0, -1], 8:] = matrix[:, :, use]
        np.testing.assert_allclose(z @ m, v, atol=1.0e-12)
        yield name, state, v, projection(v[: len(y)], y)[1], m


def refit_basis(x, b, z, y, tr, folds, c):
    keys = c["targets"]
    grid = c["grid"][:3]
    v, info = oof_grid(x, b, z, y, folds, 0, keys, grid)
    loss = grid_loss(v, panels_for(b, z, y, folds, 0))
    stats = []
    fit = Fit(x, b, z, y, tr)

    def solve(f, key, lam):
        p, _, s = f.solve(key, lam)
        stats.append(s["grad"])
        return p[36:]

    d1, old, chosen = [], [], []
    for key, row in zip(keys, loss):
        p = solve(fit, key, 1.0)
        d1.append(p)
        lam = grid[row.argmin()]
        old.append(p if lam == 1 else solve(fit, key, lam))
        chosen.append(lam)
    experts = []
    for h in range(4):
        f = Fit(historical_state(None, z, x, h, "STATE"), b, z, y, tr[tr >= 3])
        experts.append(np.stack([solve(f, key, 1.0) for key in keys]))
    return (
        {
            "D1": np.stack(d1),
            "Old": np.stack(old),
            "H0": experts[0],
            "EW": np.mean(experts, axis=0),
        },
        chosen,
        info,
        max(stats),
    )


def objectives(pred, z, y, temps, folds, panels):
    """Evaluate the same frozen out-of-fold scores at alternative scales."""
    cols = ["raw", "standardized", "rank_ic", "cutoff", "regret"]
    result = []
    for p, (_, va), panel in zip(pred, folds, panels):
        s = np.einsum("tik,tk->ti", z[va], p)
        truth = y[va]
        scores = s / panel.temp

        def loss(score):
            margin = panel.sign * (score[:, panel.i] - score[:, panel.j])
            v = (panel.weights["L2"] + panel.weights["L3"]) * 0.5
            return (v * np.logaddexp(0.0, -margin)).sum()

        std = np.maximum(1.0e-12, s.std(axis=1, keepdims=True))
        pr = rankdata(-s, axis=1, method="ordinal")
        real = rankdata(-truth, axis=1, method="ordinal")
        edge = (pr >= 4) & (pr <= 7)
        i, j = panel.i, panel.j
        cross = ((real[:, i] <= 5) != (real[:, j] <= 5)) & (edge[:, i] | edge[:, j])
        mistakes = (pr[:, i] - pr[:, j]) * (real[:, i] - real[:, j]) < 0
        hit = ((mistakes & cross).sum(1) / cross.sum(1)).mean()
        regret = ((truth * ((real <= 5).astype(float) - (pr <= 5))).sum(1) / 5).mean()
        # ranks are ordinal to match tie handling in the five-industry selection.
        neg_ic = (
            6 * ((pr - real) ** 2).sum(1) / (s.shape[1] * (s.shape[1] ** 2 - 1)) - 1
        ).mean()
        result.append(
            [loss(scores), loss(s / std), neg_ic, hit, regret]
            + [loss(scores / t) for t in temps]
        )
    arr = np.mean(result, axis=0)
    k = arr[len(cols) :].argmin()
    return dict(
        **dict(zip(cols, arr)),
        temperature=arr[len(cols) + k],
        temp=temps[k],
        **{"T" + str(t): v for t, v in zip(temps, arr[len(cols) :])},
    )


def calibrate(x, b, z, y, tr, folds, c):
    keys, grid = c["targets"], c["grid"]
    live, valid, diags = {}, {}, []
    hpred, hvalid, age = [], [], []
    for h in [-1, 0, 1, 2, 3]:
        offset = 0 if h < 0 else 3
        state = historical_state(None, z, x, max(h, 0), "STATE")
        oof, info = oof_grid(state, b, z, y, folds, offset, keys, grid)
        panels = panels_for(b, z, y, folds, offset)
        fit = Fit(state, b, z, y, tr[tr >= offset])
        outputs = []
        for key in keys:
            sols = [fit.solve(key, lam) for lam in grid]
            outputs.append(np.stack([p[36:] for p, _, _ in sols]))
            diags.extend(
                dict(age=h, target=key, penalty=s["penalty"], grad=s["grad"])
                for _, _, s in sols
            )
        if h in (-1, 0):
            label = "D1" if h < 0 else "H0"
            live[label], valid[label] = np.stack(outputs), oof
        if h >= 0:
            hpred.append(np.stack(outputs))
            hvalid.append(oof)
            age.append(grid_loss(oof, panels).argmin(axis=1))
    live["EW"] = np.mean(hpred, axis=0)
    valid["EW"] = np.mean(hvalid, axis=0)
    out, rows, choices = {}, {}, {}
    for bg, v in valid.items():
        panels = panels_for(b, z, y, folds, 0 if bg == "D1" else 3)
        values = {}
        for i, key in enumerate(keys):
            records = [
                objectives(one, z, y, c["temperatures"], folds, panels) for one in v[i]
            ]
            for lam, record in zip(grid, records):
                rows[bg, key, lam] = record
            for field in (
                "raw",
                "standardized",
                "temperature",
                "rank_ic",
                "cutoff",
                "regret",
            ):
                j = np.argmin([r[field] for r in records])
                values.setdefault(field, []).append(live[bg][i, j])
                choices[bg, field, key] = dict(
                    lam=grid[j],
                    temp=records[j]["temp"] if field == "temperature" else 1.0,
                )
        for name, p in values.items():
            out[bg, name] = np.stack(p)
        for j, lam in enumerate(grid):
            out[bg, "fix" + str(lam)] = live[bg][:, j]
    out["EW", "per_age"] = np.mean(
        [a[np.arange(len(keys)), j] for a, j in zip(hpred, age)], axis=0
    )
    for i, key in enumerate(keys):
        choices["EW", "per_age", key] = {f"h{h}": grid[age[h][i]] for h in range(4)}
    return out, rows, choices, diags
