"""Convex loss comparisons under one fixed linear style forecast design."""

import os
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

LOSSES = ("L0", "L1", "L2", "L3", "L4")


class LossPanel:
    """Each time point has equal weight, including in the spread-weighted loss."""

    def __init__(self, b, z, y, sd):
        self.b, self.z, self.sd = b, z, sd
        self.temp = np.linalg.norm(sd)
        self.n, size = y.shape
        i, j = np.triu_indices(size, 1)
        spread = y[:, i] - y[:, j]
        self.i, self.j = i, j
        self.sign = np.sign(spread)
        high = rankdata(-y, axis=1, method="ordinal") <= 5
        self.weights = {}
        for key, raw in (
            ("L2", abs(self.sign)),
            ("L3", abs(spread) * (high[:, i] != high[:, j])),
        ):
            if np.any(raw.sum(1) == 0):
                raise ValueError("no informative training pairs")
            self.weights[key] = raw / raw.sum(1, keepdims=True) / (self.n * np.log(2))

    def value(self, key, pred):
        if key == "L4":
            a, x = self.value("L0", pred)
            b, y = self.value("L3", pred)
            return (a + b) / 2, (x + y) / 2
        if key == "L0":
            err = (pred - self.b) / self.sd
            return np.mean(err**2), 2 * err / self.sd / err.size
        if key == "L1":
            err = np.einsum("tnk,tk->tn", self.z, pred - self.b) / self.temp
            return np.mean(err**2), 2 * np.einsum(
                "tnk,tn->tk", self.z, err
            ) / err.size / self.temp
        scores = np.einsum("tnk,tk->tn", self.z, pred) / self.temp
        margin = self.sign * (scores[:, self.i] - scores[:, self.j])
        w = self.weights[key]
        v = (w * np.logaddexp(0, -margin)).sum()
        d = -self.sign * w * expit(-margin)
        offset = np.arange(self.n)[:, None] * scores.shape[1]
        grad = np.bincount((self.i + offset).ravel(), d.ravel(), minlength=scores.size)
        grad -= np.bincount((self.j + offset).ravel(), d.ravel(), minlength=scores.size)
        return v, np.einsum(
            "tnk,tn->tk", self.z, grad.reshape(scores.shape)
        ) / self.temp


def estimate(u, b, z, y, ix, ev, penalty=1.0):
    """Training draws no values outside ix. Only the forecast uses the state at ev."""
    sd, ref = b[ix].std(0), b[ix].mean(0)
    if sd.min() <= 0:
        raise ValueError("constant style")
    panel = LossPanel(b[ix], z[ix], y[ix], sd)
    x = u[ix] * sd
    k = len(sd)

    def solve(theta):
        beta = theta.reshape(-1, k)
        prediction = ref + (x * beta).sum(1)
        val, grad = panel.value(key, prediction)
        penalty_value = penalty * (beta**2).sum() / k
        g = (x * grad[:, None, :]).sum(0) + 2 * penalty * beta / k
        return val + penalty_value, g.ravel()

    output = {}
    for key in LOSSES:
        ans = minimize(
            solve,
            np.zeros(u.shape[1] * k),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=1000, ftol=1e-15, gtol=1e-10, maxls=50),
        )
        beta = ans.x.reshape(-1, k)
        grad = float(abs(ans.jac).max())
        if not ans.success or not grad < 2e-7:
            raise ValueError(f"{key} gradient {grad} {ans.message}")
        prediction = ref + sd * (u[ev] * beta).sum(1)
        output[key] = (prediction, beta, grad, ans.nit, ans.fun)
    return output


def fold_metrics(data, drop=None):
    from general_quant.models.style_gp_pooling import standardize
    from general_quant.attribution.style_opportunity import top_weights
    from general_quant.attribution.style_gp_pooling import ic
    from general_quant.backtest.style_sleeves import ledger

    state, b, z, y, folds, penalty = data
    if drop is not None:
        state = np.delete(state, drop, axis=1)
    rows = []
    for label, ix, ev in folds:
        u = standardize(state, ix)[0]
        fitted = estimate(u, b, z, y, ix, ev, penalty)
        score_panel = LossPanel(b[ev], z[ev], y[ev], b[ix].std(0))
        for key, (pred, _, grad, _, _) in fitted.items():
            scores = np.einsum("tnk,tk->tn", z[ev], pred)
            v = ledger(top_weights(scores), y[ev], [10])
            rows.append(
                dict(
                    gp=drop,
                    fold=label,
                    model=key,
                    quality=-score_panel.value(key, pred)[0],
                    ic=ic(scores, y[ev]).mean(),
                    gross=v.gross.mean(),
                    net=v.net10.mean(),
                    grad=grad,
                )
            )
    return rows


def initialize(barrier):
    global _ready
    _ready = barrier


def remove_gp(args):
    _ready.wait(timeout=180)
    data, j = args
    return os.getpid(), fold_metrics(data, j)
