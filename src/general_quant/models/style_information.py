"""Pairwise industry forecasts and independent style diagnostics at constant local slope EDF."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from .style_family_losses import Pairs
from .style_direct_comparison import ranked_design, fit_increment
from .style_axis_mechanism import prepare, TR
from .style_axis_expansion import StateBank
from .style_beta_axes import labels
from .style_gp_scale import compact, solve, match
from general_quant.factors.genetic_mining.paired_proposals import unit_ranks


def standalone(x, b, df):
    """Regularize each single-style forecasting problem on training eigenvalues."""
    if len(b) != len(TR) or x.ndim != 3:
        raise ValueError("matured label slice required")
    a = x[TR].transpose(2, 0, 1)
    eig, v = np.linalg.eigh(a @ a.transpose(0, 2, 1))
    eig = np.maximum(eig, 0)
    if np.any((eig > 1e-9).sum(1) <= df):
        raise ValueError("insufficient style rank")
    penalty = np.array(
        [
            np.exp(brentq(lambda u: (row / (row + np.exp(u))).sum() - df, -24, 24))
            for row in eig
        ]
    )
    h = (eig / (eig + penalty[:, None])).sum(1)
    assert abs(h - df).max() < 1.0e-7
    rhs = (b - b.mean(0)).T[..., None]
    w = a.transpose(0, 2, 1) @ (
        v @ ((v.transpose(0, 2, 1) @ rhs) / (eig + penalty[:, None])[..., None])
    )
    return b.mean(0) + np.einsum("tpk,kp->tk", x, w[..., 0]), penalty


def direct_fit(x, y, goal, target):
    """Exact local df = trace of the penalized pairwise likelihood influence."""
    a = x[TR]
    zero = np.zeros_like(y)
    panel = Pairs(np.zeros((len(TR), 1)), a[:, :, :1], y, np.ones(1))
    diff = a[:, panel.i] - a[:, panel.j]
    cache = {}

    def solve_at(u):
        if u not in cache:
            lam = np.exp(u)
            slope, (grad, loss, steps) = fit_increment(a, zero, y, goal, lam)
            prob = expit(diff @ slope)
            h = diff.reshape(-1, a.shape[-1])
            val = (panel.weights[goal] * prob * (1 - prob)).ravel()
            eig = np.maximum(0, np.linalg.eigvalsh(h.T @ (val[:, None] * h)))
            edf = (eig / (eig + 2 * lam)).sum()
            cache[u] = (
                slope,
                dict(grad=grad, objective=loss, steps=steps, edf=edf, penalty=lam),
            )
        return cache[u][1]["edf"] - target

    lo = 0.0
    while solve_at(lo) < 0 and lo > -16:
        lo -= 2
    hi = 0.0
    while solve_at(hi) > 0 and hi < 16:
        hi += 2
    if solve_at(lo) * solve_at(hi) > 0:
        raise ArithmeticError(
            ("direct df unavailable", goal, lo, hi, solve_at(lo), solve_at(hi))
        )
    key = brentq(solve_at, lo, hi, xtol=2.0e-5)
    return cache[key]


def fit_pair(signal, z, settled, mat):
    if (
        signal.shape != (100, 24, 30)
        or z.shape != (100, 30, 10)
        or settled.shape != (35, 30)
    ):
        raise ValueError("expected fixed panel, no test labels")
    b = labels(z, settled)[TR]
    sd = b.std(0)
    scale = np.linalg.norm(sd)
    ok = np.any(unit_ranks(signal) != 0, axis=2)
    bank = StateBank(signal, np.where(ok[:, :, None], 1.0, np.nan))
    state = bank.state(z)
    goals = mat["losses"]
    ages = mat["ages"]
    target = mat["edf"]
    scores = np.zeros((2, len(goals), 64, 30))
    coef = np.zeros((len(goals), 64, 10))
    risk = np.zeros((64, 10))
    history = []
    direct = []
    style = []
    ridge = []
    for age in ages:
        x = prepare(state, age)
        pred, reg = standalone(x, b, mat["style_only_edf"])
        ridge.append(reg)
        risk += pred[36:] / len(ages)
        dx, _, norm = ranked_design(bank, state, z, sd, age)
        obj, root = compact(x, z, settled)
        for k, goal in enumerate(goals):
            w, detail = direct_fit(dx, settled[TR], goal, target)
            direct.append(w)
            scores[0, k] += (dx[36:] @ w) * scale / len(ages)
            price = 0.1
            base = solve(obj, goal, price)
            (values, v, info), found, _ = match(
                obj, goal, base, price, target, mat["tolerance"]
            )
            if not found:
                raise ArithmeticError("style df unavailable")
            theta = np.einsum("kij,jk->ik", root, v)
            style.append(theta)
            native_slope = np.einsum("tpk,tk->pk", x[TR], theta)
            np.testing.assert_allclose(
                b.mean(0) + sd * np.einsum("tpk,pk->tk", x, native_slope),
                values,
                atol=1.0e-8,
                rtol=1.0e-7,
            )
            coef[k] += values[36:] / len(ages)
            for method, row in [("Direct", detail), ("Style", info)]:
                if abs(row["edf"] - target) > mat["tolerance"]:
                    raise ArithmeticError("edf mismatch")
                history.append(
                    dict(
                        model=method,
                        loss=goal,
                        age=age,
                        edf=row["edf"],
                        grad=row["grad"],
                        lambda_per_slope=row["penalty"]
                        / (10 if method == "Style" else 1),
                        active=int(np.any(x[TR] != 0, axis=0).all(1).sum()),
                        direct_scale=norm,
                    )
                )
    scores[1] = np.einsum("tnk,htk->htn", z[36:], coef)
    return (
        scores,
        coef,
        risk,
        history,
        np.stack(direct),
        np.stack(style),
        np.stack(ridge),
    )
