"""Fit style-specific mixtures of one-period predictions from different input ages."""

import numpy as np
from scipy.optimize import minimize

from .style_alignment import alignment
from .style_family_losses import Fit, Pairs, design


def historical_state(signal, z, state, age, kind):
    """No wrapping. GP remeasures the old signal against today's style exposure."""
    if kind not in ("GP", "STATE") or not 0 <= age < len(z):
        raise ValueError("invalid delay")
    if age == 0:
        return state
    result = np.full_like(state, np.nan, dtype=float)
    result[age:] = (
        state[:-age] if kind == "STATE" else alignment(signal[:-age], z[age:])
    )
    return result


def exposure_features(z):
    """Exposure-only state by style. Changes use strictly historical references."""
    fields = [
        z,
        z.transpose(0, 2, 1) @ z / z.shape[1],
        np.quantile(z, [0.75], axis=1).transpose(1, 0, 2)
        - np.quantile(z, [0.25], axis=1).transpose(1, 0, 2),
    ]
    for h in (1, 3):
        x = np.full_like(z, np.nan)
        x[h:] = z[h:] - z[:-h]
        fields.append(x)
    return np.concatenate(fields, axis=1)


def estimate(state, b, z, y, train, targets, penalty):
    """Fit with the existing single-horizon estimator and its training-only scaling."""
    fit = Fit(state, b, z, y, train)
    solutions = [fit.solve(obj, penalty) for obj in targets]
    pred, weights, stats = zip(*solutions)
    return np.stack(pred), np.stack(weights), stats


def substitute_inputs(reference, alternate, b, train, weights):
    """Hold all scaling, selection, intercepts and GP slopes fixed."""
    x, _ = design(np.concatenate([reference[train], alternate]), np.arange(len(train)))
    return b[train].mean(0) + b[train].std(0) * np.einsum(
        "tpk,mpk->mtk", x[len(train) :], weights
    )


def mix_loss(flat, folds, objective, shared, shrink_current, shrink_specific):
    """Value and analytic gradient on rows of a product of simplexes."""
    k, h = folds[0][0].shape[1:]
    w = np.broadcast_to(flat.reshape(-1, h), (k, h))
    mean = w.mean(axis=0)
    delta = mean.copy()
    delta[0] -= 1
    dev = w - mean
    value = shrink_current * (delta @ delta) + shrink_specific * np.sum(dev**2) / k
    grad = 2 * (shrink_current * delta + shrink_specific * dev) / k
    for pred, panel in folds:
        loss, d = panel.value(objective, np.einsum("tkh,kh->tk", pred, w))
        value += loss / len(folds)
        grad += np.einsum("tk,tkh->kh", d, pred) / len(folds)
    return value, grad.sum(axis=0) if shared else grad.ravel()


def fit_mix(folds, objective, shared, shrink_current, shrink_specific):
    """Constrained convex combination. The dual gap bounds optimization error."""
    k, h = folds[0][0].shape[1:]
    if min(shrink_current, shrink_specific) <= 0 or not all(
        np.isfinite(p).all() and p.shape[1:] == (k, h) for p, _ in folds
    ):
        raise ValueError("invalid validation forecasts or penalty")
    n = 1 if shared else k
    start = np.zeros((n, h))
    start[:, 0] = 1.0
    matrix = np.repeat(np.eye(n), h, axis=1)
    args = (folds, objective, shared, shrink_current, shrink_specific)
    res = minimize(
        mix_loss,
        start.ravel(),
        args=args,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * start.size,
        constraints={
            "type": "eq",
            "fun": lambda x: matrix @ x - 1.0,
            "jac": lambda x: matrix,
        },
        options={"ftol": 1.0e-13, "maxiter": 500},
    )
    if not res.success or np.max(np.abs(matrix @ res.x - 1)) > 1.0e-9:
        raise ArithmeticError(res.message)
    raw = np.maximum(res.x.reshape(n, h), 0.0)
    raw /= raw.sum(1, keepdims=True)
    val, g = mix_loss(raw.ravel(), *args)
    gap = float((raw * g.reshape(n, h)).sum() - g.reshape(n, h).min(1).sum())
    if (
        not np.isfinite(val + gap)
        or gap > 3.0e-6
        or val > mix_loss(start.ravel(), *args)[0] + 1.0e-9
    ):
        raise ArithmeticError(f"lag weights have not converged: {gap}")
    return np.broadcast_to(raw, (k, h)).copy(), float(val), gap


def train_experts(states, b, z, y, train, folds, cut, targets, penalty):
    """Each delayed input is re-fit to the same next month, even at positive ages."""
    hmax = len(states) - 1
    used = train[train >= hmax]
    if used.max() >= cut - 1 or len(used) < 3:
        raise ValueError("unsettled final training period")
    models, predictions, valid, checks = [], [], [], []
    for h, x in enumerate(states):
        fv = []
        for j, (past, test) in enumerate(folds):
            inside = past[past >= hmax]
            if (
                len(inside) < 3
                or inside.max() >= test.min() - 1
                or not set(test).issubset(used)
                or not set(inside).issubset(used)
            ):
                raise ValueError("invalid supervised-data boundary")
            p, _, stats = estimate(x, b, z, y, inside, targets, penalty)
            fv.append(p[:, test])
            checks.extend(
                dict(fold=j, lag=h, target=obj, n=len(inside), gradient=stat["grad"])
                for obj, stat in zip(targets, stats)
            )
        p, w, stats = estimate(x, b, z, y, used, targets, penalty)
        checks.extend(
            dict(fold=-1, lag=h, target=obj, n=len(used), gradient=stat["grad"])
            for obj, stat in zip(targets, stats)
        )
        models.append(w)
        predictions.append(p[:, cut:])
        valid.append(np.concatenate(fv, axis=1))
    return (
        np.stack(predictions, axis=-1),
        np.stack(valid, axis=-1),
        np.stack(models, axis=-1),
        checks,
    )


def learn_delays(states, b, z, y, train, folds, cut, cfg):
    targets = cfg["targets"]
    live, oof, models, checks = train_experts(
        states, b, z, y, train, folds, cut, targets, cfg["penalty"]
    )
    hmax = len(states) - 1
    panels = []
    for past, test in folds:
        inside = past[past >= hmax]
        panels.append(Pairs(b[test], z[test], y[test], b[inside].std(0)))
    weights, preds, logs = {}, {}, []
    for shared, key in [(True, "shared"), (False, "specific")]:
        w = []
        for m, obj in enumerate(targets):
            portions = np.split(oof[m], np.cumsum([len(ev) for _, ev in folds])[:-1])
            weights_m, val, gap = fit_mix(
                list(zip(portions, panels)),
                obj,
                shared,
                cfg["shrink_current"],
                cfg["shrink_specific"],
            )
            logs.append(dict(target=obj, model=key, loss=val, gap=gap))
            w.append(weights_m)
        weights[key] = np.stack(w)
        preds[key] = np.einsum("mtkh,mkh->mtk", live, weights[key])
    if any(
        logs[i + len(targets)]["loss"] > logs[i]["loss"] + 1e-8
        for i in range(len(targets))
    ):
        raise ArithmeticError("nested validation objective")
    preds["equal"] = live.mean(axis=-1)
    for h in range(hmax + 1):
        preds[f"h{h}"] = live[..., h]
    return preds, weights, logs, models, oof, checks
