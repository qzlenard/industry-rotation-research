"""Fixed linear GP industry rankers and nested two-Beta score restrictions."""

import numpy as np
from scipy.optimize import minimize
from .style_axis_expansion import Forecast
from .style_axis_mechanism import TR, CompactFit, factorize, prepare
from .style_beta_axes import labels
from .style_family_losses import Pairs

BETA = [0, 9]
REST = list(range(1, 9))


def ranked_design(bank, state, z, sd, age):
    """Match the mean training row energy of the standardized multi-axis design."""
    x = prepare(state, age)
    enabled = np.any(x[TR] != 0, axis=0).all(1)
    # StateBank supplies the exact same visibility and tie masks as the rank inputs.
    direct = np.zeros((len(state), z.shape[1], state.shape[1]))
    for mask, t, p, _, _, g in bank.groups:
        rows = t + age < len(state)
        inds = np.flatnonzero(mask)
        direct[(t[rows] + age)[:, None], inds, p[rows, None]] = g[rows]
    direct[:, :, ~enabled] = 0
    energy = (
        (np.sum(x[TR] ** 2, axis=1) * np.mean(z[TR] ** 2, axis=1) * sd**2).sum(1).mean()
    )
    scale = np.sqrt(energy / (np.mean((direct[TR] ** 2).sum(2)) * (sd @ sd)))
    direct *= scale
    residual = direct - z @ (np.linalg.pinv(z, rcond=1.0e-12) @ direct)
    if (
        not np.isfinite(direct).all()
        or abs(z.transpose(0, 2, 1) @ residual).max() > 1.0e-9
    ):
        raise ArithmeticError("invalid orthogonal complement")
    return direct, residual, scale


def fit_increment(x, base, y, goal, strength):
    """Add the given fixed offset as a last column whose coefficient stays one."""
    if (
        len(y) != len(TR)
        or x.shape[:2] != y.shape
        or base.shape != y.shape
        or strength <= 0
    ):
        raise ValueError("invalid fit inputs")
    h = np.concatenate((x, base[:, :, None]), axis=2)
    panel = Pairs(np.zeros((len(y), h.shape[2])), h, y, np.ones(h.shape[2]))
    panel.temp = 1.0

    def objective(w):
        p = np.broadcast_to(np.r_[w, 1.0], panel.b.shape)
        loss, g = panel.value(goal, p)
        return loss + strength * (w @ w), g[:, :-1].sum(0) + 2 * strength * w

    result = minimize(
        objective,
        np.zeros(x.shape[2]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1500, ftol=1.0e-15, gtol=1.0e-10, maxls=60),
    )
    grad = float(np.max(abs(result.jac)))
    if not np.isfinite(grad) or grad > 2.0e-7:
        raise ArithmeticError((goal, grad, result.message))
    return result.x, (grad, result.fun, result.nit)


def score(z, coef):
    return np.einsum("tnk,ahtk->ahtn", z, coef)


def fit_pool(z, settled, signal, state, cfg):
    """Only the 35 settled labels may enter. The first three are lag warmup."""
    goals, ages, strength = cfg["targets"], cfg["ages"], cfg["per_slope"]
    obj = Forecast(z, settled, signal, state, goals, ages, strength)
    zb, sb = z[:, :, BETA], state[:, :, BETA]
    extra = state[:, :, REST]
    o0, temp = obj.fit("O0", z, state)
    beta, tb = obj.fit("Beta", zb, sb)
    aux, _ = obj.fit("Aux", zb, sb, temp=tb, aux=extra, rescale=True)
    wide, _ = obj.fit("Wide", zb, sb, temp=tb, aux=extra)
    eight, _ = obj.fit("Eight", z[:, :, REST], extra)
    joint = labels(z, settled)[TR]
    mu, sd = joint.mean(0), joint.std(0)
    np.testing.assert_allclose(temp, np.linalg.norm(sd))
    initial = np.broadcast_to(mu[BETA], (len(z), 2))
    fixed = np.empty_like(beta)
    base = score(z, o0)
    raw = dict(
        O0=base,
        Beta=score(zb, beta),
        Aux=score(zb, aux),
        Wide=score(zb, wide),
        Eight=score(z[:, :, REST], eight),
        Leg=score(zb, o0[..., BETA]),
    )
    proj = zb @ np.linalg.pinv(zb, rcond=1.0e-12)
    raw["Proj"] = np.einsum("tij,ahtj->ahti", proj, base)
    raw["Hybrid"], raw["Direct"] = base.copy(), np.empty_like(base)
    params = dict(obj.params)
    params["Fixed"] = np.empty((len(ages), len(goals), len(TR), 2))
    for key in ("Direct", "Hybrid"):
        params[key] = np.empty((len(ages), len(goals), state.shape[1]))
    params["scale"] = np.empty(len(ages))
    for j, age in enumerate(ages):
        reduced, root = factorize(prepare(sb, age))
        estimator = CompactFit(reduced, zb, settled, initial, temp, np.diag(sd[BETA]))
        direct, residual, scale = ranked_design(obj.bank, state, z, sd, age)
        params["scale"][j] = scale
        for h, goal in enumerate(goals):
            p, w, info = estimator.solve(goal, strength * 2)
            fixed[j, h] = initial + p * sd[BETA]
            params["Fixed"][j, h] = np.einsum("kij,jk->ik", root, w)
            obj.log.append(
                (
                    "Fixed",
                    goal,
                    age,
                    2,
                    0,
                    info["grad"],
                    info["objective"],
                    info["steps"],
                    temp,
                )
            )
            for key, design in (("Direct", direct), ("Hybrid", residual)):
                offset = (
                    base[j, h, TR] / temp
                    if key == "Hybrid"
                    else np.zeros_like(settled[TR])
                )
                slope, diagnostics = fit_increment(
                    design[TR], offset, settled[TR], goal, strength
                )
                params[key][j, h] = slope
                adj = (design @ slope) * temp
                raw[key][j, h] = adj if key == "Direct" else base[j, h] + adj
                obj.log.append((key, goal, age, 1, 0, *diagnostics, temp))
    raw["Fixed"] = score(zb, fixed)
    result = np.stack([raw[key].mean(0)[:, 36:] for key in cfg["matrix"]["models"]])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite forecast")
    return result, params, obj.log
