"""Upper labels come from strictly released J0 out-of-sample months."""

import numpy as np
from .style_channels import axes
from .style_weight_frontier import resultant

BETA = [0, 9]


def signals(ages, z):
    if ages.shape[1:] != (len(z), 4, 10):
        raise ValueError("unaligned forward forecasts")
    q = axes(z)[0]
    plane = q.transpose(0, 2, 1) @ z / z.shape[1]
    vote = np.einsum("tik,ptlk->tpli", plane, ages)
    direction = vote.mean(2)
    disagreement = 1.0 - resultant(vote)
    magnitude = np.linalg.norm(direction, axis=-1)
    return np.concatenate(
        [direction, disagreement[:, :, None], magnitude[:, :, None]], axis=2
    )


def objective_values(pred, truth, grid):
    """Negative squared target errors with the neutral multiplier subtracted."""
    error = (
        pred[:, :, None, :] * np.array(grid)[None, None, :, None]
        - truth[:, None, None, :]
    )
    score = -np.mean(error**2, axis=3)
    return score - score[:, :, grid.index(1.0) : grid.index(1.0) + 1]


def action_fit(x, targets, history, t, grid, ridge=1.0):
    train = x[history]
    mu = train.mean((0, 1))
    sd = np.maximum(train.std((0, 1)), 1.0e-12)
    z = np.clip((train - mu) / sd, -2.5, 2.5)
    center = z.mean((0, 1))
    q = np.clip((x[t] - mu) / sd, -2.5, 2.5) - center
    Z = (z - center).reshape(-1, x.shape[2])
    operator = np.linalg.solve(Z.T @ Z + len(Z) * ridge * np.eye(Z.shape[1]), Z.T)
    betas = {}
    for name, a in targets.items():
        y = a[history].reshape(len(Z), len(grid))
        base = y.mean(0)
        b = operator @ (y - base)
        betas[name] = (base, b)
    order = np.argsort(np.abs(np.asarray(grid) - 1.0), kind="stable")
    out = {}
    trace = {}
    for name, (avg, b) in betas.items():
        intercept = np.zeros_like(avg) if name == "T" or name.startswith("Own") else avg
        pred = q @ b + intercept
        out[name] = order[np.argmax(pred[:, order], axis=1)]
        trace[name] = np.vstack(
            [
                mu[:, None] * np.ones((1, len(grid))),
                sd[:, None] * np.ones((1, len(grid))),
                center[:, None] * np.ones((1, len(grid))),
                avg[None],
                intercept[None],
                b,
            ]
        )
    return out, trace


def policy(x, targets, ready, decision, grid, start=24):
    plan = []
    clock = []
    params = []
    for t in range(start, len(x)):
        hist = np.flatnonzero((np.arange(len(x)) < t) & (ready <= decision[t]))
        if (
            len(hist) < 16
            or hist[-1] != t - 2
            or not np.isfinite(x[np.r_[hist, t]]).all()
        ):
            raise ValueError("bad policy clock")
        act, trace = action_fit(x, targets, hist, t, grid)
        clock.append((t, hist[-1], len(hist), ready[hist[-1]], decision[t]))
        plan.append(act)
        params.append(trace)
    return (
        {name: np.stack([q[name] for q in plan]) for name in targets},
        clock,
        {name: np.stack([q[name] for q in params]) for name in targets},
    )
