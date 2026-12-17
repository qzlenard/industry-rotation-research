"""Second-stage multipliers trained exclusively on available forward predictions."""

import numpy as np
from .style_weight_frontier import INPUTS, decide
from .style_weight_objective import selection_scores, select_rho
from .style_weight_losses import contrast, lagged_premia, fit, predict


def ridge_scores(x, net, test, grid, names):
    mu = x.mean((0, 1))
    sd = x.std((0, 1))
    if sd.min() <= 1.0e-12:
        raise ValueError("no input variation")
    train = np.clip((x - mu) / sd, -2.5, 2.5)
    center = train.mean((0, 1))
    y = contrast(net, grid.index(1.0)).reshape(-1, len(grid))
    base = y.mean(0)
    scores = []
    for h in names:
        ix = INPUTS[h]
        z = (train - center)[:, :, ix].reshape(len(y), -1)
        coef = np.linalg.solve(z.T @ z + len(z) * np.eye(len(ix)), z.T @ (y - base))
        scores.append((np.clip((test - mu) / sd, -2.5, 2.5) - center)[:, :, ix] @ coef)
    return np.stack(scores, axis=1), base


def releases(ix, ready, cutoffs, t, limit):
    """Only earlier, settled, externally generated forecasts may update a policy."""
    use = ix[(ix < t) & (ready[ix] <= cutoffs[t])]
    if limit:
        use = use[-limit:]
    if len(use) < 16 or use[-1] >= t or np.any(ready[use] > cutoffs[t]):
        raise ValueError("missing or immature forward forecasts")
    return use


def candidate_actions(x, net, ready, cutoff, grid, names, rho):
    first = len(x) - 8
    actions = []
    for i in range(first, len(x)):
        idx = np.flatnonzero((ready <= cutoff[i]) & (np.arange(len(x)) < i))
        scores, base = ridge_scores(x[idx], net[idx], x[i : i + 1], grid, names)
        actions.append(
            decide(scores[0, :, None] + np.array(rho)[None, :, None, None] * base, grid)
        )
    return np.stack(actions)


def infer(x, net, qx, ready, cutoff, actual, fixed, actions, reopened, trans, mat):
    grid = mat["multipliers"]
    names = mat["inputs"]
    levels = mat["rho"]
    validation = selection_scores(actions, actual, fixed)
    rho = select_rho(validation, levels, "timing")
    score, base = ridge_scores(x, net, qx, grid, names)
    chosen = decide(score + rho[None, :, None, None] * base, grid)
    prior, n = lagged_premia(ready, cutoff)
    mask = n > 0
    delta = contrast(net, grid.index(1.0))
    history = np.einsum("ts,spk->tpk", prior, delta)
    params = dict(ridge=1.0, temperature=1.0, clip=2.5, fee=10)
    p = fit(x[mask], delta[mask], history[mask], reopened, trans, names, params)
    alt, prob = predict(p, qx, grid, params)
    return (
        np.stack([chosen, alt[:, :, 0], alt[:, :, 1]], axis=1),
        rho,
        validation["timing"],
        p["diagnostics"],
    )
