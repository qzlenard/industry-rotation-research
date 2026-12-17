"""Matched-complexity rank regressions and input placebos for monthly style scores."""

import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.linalg.lapack import dpotri
from scipy.special import expit
from .style_axis_mechanism import TR, prepare
from .style_axis_expansion import StateBank
from .style_beta_axes import labels
from .style_family_losses import Pairs
from general_quant.factors.genetic_mining.paired_proposals import unit_ranks


def stream(seed, arm, draw):
    return np.random.default_rng([seed, int(arm[1:]), draw])


def generate(seed, arm, draw, panel=None):
    rng = stream(seed, arm, draw)
    shape = (100, 24, 30)
    if arm == "J1":
        return rng.standard_normal(shape)
    if arm == "J2":
        return rng.permuted(np.broadcast_to(np.arange(30.0), shape), axis=-1)
    if arm not in ("J3", "J4") or panel is None or panel.shape != shape:
        raise ValueError("invalid permutation")
    maps = np.stack([rng.permutation(30) for _ in range(100 if arm == "J3" else 1)])
    return np.take_along_axis(panel, maps[:, None, :], axis=-1)


def inputs(signal, z):
    ok = np.any(unit_ranks(signal) != 0, axis=2)
    return StateBank(signal, np.where(ok[:, :, None], 1.0, np.nan)).state(z)


def objective(z, y):
    if z.shape != (100, 30, 10) or y.shape != (35, 30) or not np.isfinite(y).all():
        raise ValueError("only the fixed, matured label window may enter training")
    b = labels(z, y)[TR]
    sd = b.std(0)
    pair = Pairs(b, z[TR], y[TR], sd)
    d = (pair.z[:, pair.i] - pair.z[:, pair.j]) * (sd / pair.temp)
    d *= pair.sign[:, :, None]
    blocks = {}
    for key in ("L2", "U", "L3"):
        w = pair.weights[key]
        k = w > 0
        # Tied returns carry no gradient. Keep all pairs if counts are uneven.
        if not np.all(k.sum(1) == k.sum(1)[0]):
            k[:] = True
        blocks[key] = (
            np.ascontiguousarray(d[k].reshape(len(TR), -1, 10)),
            w[k].reshape(len(TR), -1),
        )
    return b.mean(0), sd, blocks


def newton(x, block, offset, price, initial):
    """Primal slope Hessian in (style, feature) order, EDF from inverse trace."""
    d, w = block
    n, p, k = x.shape
    a = np.ascontiguousarray(x.transpose(2, 0, 1))
    beta = initial.copy()
    for it in range(18):
        pred = offset + np.einsum("ktp,kp->tk", a, beta)
        prob = expit(-np.einsum("tnk,tk->tn", d, pred))
        g = np.einsum("tnk,tn->tk", d, -w * prob)
        grad = np.einsum("ktp,tk->kp", a, g) + 2 * price * beta
        curvature = d.transpose(0, 2, 1) @ (d * (w * prob * (1 - prob))[:, :, None])
        h = a[:, None].transpose(0, 1, 3, 2) @ (
            a[None, :] * curvature.transpose(1, 2, 0)[:, :, :, None]
        )
        h = h.transpose(0, 2, 1, 3).reshape(k * p, k * p)
        h.flat[:: p * k + 1] += 2 * price
        fact = cholesky(h, lower=True, check_finite=False)
        err = float(np.abs(grad).max())
        if err < 2.0e-9:
            inv, code = dpotri(fact, lower=1, overwrite_c=1)
            if code:
                raise ArithmeticError(code)
            return beta, float(k * p - 2 * price * inv.trace()), err, it + 1
        beta -= cho_solve((fact, True), grad.ravel(), check_finite=False).reshape(k, p)
    raise ArithmeticError("slope convergence")


def calibrated(x, block, offset, edf, tol):
    """Refit at every root step. On exit recompute the trace at the converged solution."""
    v = np.zeros((x.shape[-1], x.shape[1]))
    prev = None
    u = np.log(0.36)
    steps = 0
    for _ in range(16):
        price = float(np.exp(u))
        v, df, err, it = newton(x, block, offset, price, v)
        steps += it
        gap = df - edf
        if abs(gap) < min(tol, 1.0e-5):
            return v.T, (price, df, err, steps)
        slope = (
            -0.75 * edf
            if prev is None or u == prev[0]
            else (gap - prev[1]) / (u - prev[0])
        )
        prev = (u, gap)
        u -= np.clip(gap / min(-0.05 * edf, slope), -1.0, 1.0)
    raise ArithmeticError("penalty convergence")


def train_states(state, objective_data, m, no_prior=False):
    mu, sd, blocks = objective_data
    prior = np.zeros_like(mu) if no_prior else mu
    paths = np.zeros((3, 100, 10))
    weights = []
    records = []
    for age in m["ages"]:
        x = prepare(state, age)
        for h, key in enumerate(m["losses"]):
            beta, info = calibrated(
                x[TR], blocks[key], prior / sd, m["edf"], m["tolerance"]
            )
            paths[h] += (prior + sd * np.einsum("tpk,pk->tk", x, beta)) / len(m["ages"])
            weights.append(beta)
            records.append((age, key, *info))
    return paths, np.stack(weights), records


def reconstruct(signal, z, obj, m, compressed):
    """Expand original training-time dual weights and replay all scores."""
    mu, sd, _ = obj
    state = inputs(signal, z)
    native = []
    pred = np.zeros((3, 100, 10))
    for j, age in enumerate(m["ages"]):
        x = prepare(state, age)
        for h in range(3):
            coef = np.einsum("tpk,tk->pk", x[TR], compressed[3 * j + h])
            native.append(coef)
            pred[h] += (mu + sd * np.einsum("tpk,pk->tk", x, coef)) / 4
    return pred, np.stack(native)
