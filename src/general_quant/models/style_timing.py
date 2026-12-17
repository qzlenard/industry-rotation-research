"""Fixed-direction controls and frozen GP-state substitutions for industry scores."""

import numpy as np
from scipy.optimize import minimize
from .style_alignment import alignment
from .style_family_losses import Fit, Pairs, design


def constant_fit(b, z, y, train, objective, penalty):
    """Learn a single regularized ten-dimensional direction around the train mean."""
    mu, sd = b[train].mean(0), b[train].std(0)
    panel = Pairs(b[train], z[train], y[train], sd)

    def value(a):
        pred = np.broadcast_to(mu + sd * a, b[train].shape)
        loss, grad = panel.value(objective, pred)
        return (
            loss + penalty * np.mean(a**2),
            sd * grad.sum(0) + 2 * penalty * a / a.size,
        )

    result = minimize(
        value,
        np.zeros_like(sd),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1500, ftol=1e-15, gtol=1e-10, maxls=60),
    )
    error = float(np.max(np.abs(result.jac)))
    if not np.isfinite(result.fun) or not error <= 2e-7:
        raise ArithmeticError((objective, penalty, result.message, error))
    return mu + sd * result.x, error


def static_controls(b, z, y, train, folds, config):
    """All groups share these controls. Validation costs only use each fold's train scales."""
    static, details, validation = {}, [], []
    for objective in config["targets"]:
        costs = {}
        for penalty in config["static_grid"]:
            fold_losses = []
            for inside, test in folds:
                if max(inside) >= min(test) - 1 or not set(test) <= set(train):
                    raise ValueError("invalid static training clock")
                coef, error = constant_fit(b, z, y, inside, objective, penalty)
                p = Pairs(b[test], z[test], y[test], b[inside].std(0))
                loss = p.value(objective, np.broadcast_to(coef, b[test].shape))[0]
                fold_losses.append(loss)
                validation.append(
                    dict(
                        target=objective,
                        penalty=penalty,
                        train_n=len(inside),
                        last_train=int(max(inside)),
                        start=int(min(test)),
                        end=int(max(test)),
                        loss=loss,
                        gradient=error,
                    )
                )
            costs[penalty] = float(np.mean(fold_losses))
        chosen = min(costs, key=lambda k: (costs[k], -k))
        for code, penalty in [("D0b", config["penalty"]), ("D0v", chosen)]:
            coef, error = constant_fit(b, z, y, train, objective, penalty)
            static[code, objective] = coef
            details.append(
                dict(
                    case=code,
                    target=objective,
                    penalty=penalty,
                    gradient=error,
                    validation=costs[penalty],
                    **dict(zip(config["feature_set"], coef)),
                )
            )
    return static, details, validation


def lagged_inputs(signal, z, positions, lag):
    """Only the GP raw signal moves. Exposures come from the decision date."""
    if lag < 0 or min(positions) < lag or max(positions) >= len(z):
        raise ValueError("lag exceeds support")
    return alignment(signal[positions - lag], z[positions])


def recover(task):
    """Recreate the original slopes and evaluate GP-only lags, without updating parameters."""
    draw, signal, state, z, b, y, train, cut, objectives, penalty, lags = task
    fit = Fit(state, b, z, y, train)
    forecasts, weights, gradients = [], [], []
    for obj in objectives:
        p, w, diag = fit.solve(obj, penalty)
        forecasts.append(p[cut:])
        weights.append(w)
        gradients.append(diag["grad"])
    weights = np.stack(weights)
    results, missing = {}, {}
    for h in (0, *lags):
        pos = np.arange(cut + h, len(z))
        raw = lagged_inputs(signal, z, pos, h)
        if h == 0:
            np.testing.assert_allclose(
                raw, state[pos], rtol=0, atol=1e-12, equal_nan=True
            )
        missing[h] = int((~np.isfinite(raw)).sum())
        joined = np.concatenate([state[train], raw], axis=0)
        values, _ = design(joined, np.arange(len(train)))
        results[h] = fit.ref + fit.sd * np.einsum(
            "tpk,mpk->mtk", values[len(train) :], weights
        )
    forecasts = np.stack(forecasts)
    np.testing.assert_allclose(results[0], forecasts, rtol=0, atol=1e-10)
    return draw, weights, forecasts, results, gradients, missing


def substitute(pred, stale_raw, start, lag, raw_only=False):
    """Index the held-out clock explicitly. Never wrap an out-of-support trading lag."""
    if not 0 <= lag <= start < pred.shape[1]:
        raise ValueError("source must be a current or earlier forward month")
    if raw_only:
        x = stale_raw[lag][:, start - lag :]
    else:
        x = pred[:, start - lag : pred.shape[1] - lag]
    if x.shape != pred[:, start:].shape:
        raise ValueError("stale panel length")
    return x


def score_matrix(z, coeff, mean_z, fixed):
    """Time x path x industry scores. Fixed Z changes only the final projection."""
    scores = np.einsum("ptk,tik->tpi", coeff, z)
    scores[:, fixed] = np.einsum("ptk,ik->tpi", coeff[fixed], mean_z)
    return scores
