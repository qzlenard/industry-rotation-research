"""Payoffs from what can be held, without using future returns for a current decision."""

import numpy as np


def reward(achieved, truth, grid):
    if (
        achieved.ndim != 4
        or achieved.shape[2:] != (len(grid), 10)
        or truth.shape != (len(achieved), 10)
    ):
        raise ValueError("wrong exposure axes")
    error = (achieved - truth[:, None, None, :]) ** 2
    j = grid.index(1.0)
    out = {}
    for name, parts in [("B", error[:, :, :, [0, 9]]), ("All", error)]:
        value = -parts.mean(3)
        out[name] = value - value[:, :, j : j + 1]
        out["Own" + name] = out[name]
    return out


def objective_errors(achieved, truth, plan, grid):
    t, p = np.indices(plan.shape)
    gap = (achieved - truth[:, None, None, :]) ** 2
    cols = {}
    for name, parts in [("B", gap[:, :, :, [0, 9]]), ("All", gap)]:
        err = parts.mean(3)
        for tag, mat in [
            ("base", err[:, :, grid.index(1.0)]),
            ("ideal", err[:, :, 0]),
            ("actual", err[t, p, plan]),
            ("lower_bound", err.min(2)),
        ]:
            cols[name + "_" + tag] = float(np.sqrt(mat.mean()))
    return cols
