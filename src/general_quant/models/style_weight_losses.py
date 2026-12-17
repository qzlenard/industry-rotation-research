"""Fit causal contrasts and direct pathwise net timing with settled training rows only."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from .style_weight_frontier import INPUTS, decide


def lagged_premia(available, cutoff):
    """Causal weights for the benchmark of each training target, including warm-up rows."""
    a, c = (
        np.asarray(available, dtype="datetime64[ns]"),
        np.asarray(cutoff, dtype="datetime64[ns]"),
    )
    if a.shape != c.shape or a.ndim != 1 or np.isnat(a).any() or np.isnat(c).any():
        raise ValueError("invalid maturity dates")
    if (a <= c).any() or (np.diff(c) <= np.timedelta64(0, "D")).any():
        raise ValueError("need future returns and increasing origins")
    ok = np.tril(a[None, :] <= c[:, None], -1)
    return ok / np.maximum(ok.sum(1, keepdims=True), 1), ok.sum(1)


def contrast(net, anchor):
    return net - net[..., [anchor]]


def soft_value(q, fixed, transition, fee):
    """Expected net gain over a time-constant frequency mix and its probability gradient.

    Inputs are time x path x arm (transition has a previous and a current arm).
    Changes in position are calculated relative to the prior post-return allocation.
    """
    if q.shape != fixed.shape or transition.shape != (*q.shape, q.shape[-1]):
        raise ValueError("unaligned timing arrays")
    if not np.allclose(transition[0], 1.0, rtol=0, atol=1.0e-12):
        raise ValueError("both ledgers must open from cash")
    centered = fixed - fixed.mean(0)
    diag = transition[1:].diagonal(axis1=2, axis2=3)
    extra = np.einsum("tpi,tpij->tpj", q[:-1], transition[1:]) - diag
    value = ((q * centered).sum() - fee * (q[1:] * extra).sum()) / np.prod(q.shape[:2])
    grad = centered.copy()
    grad[1:] -= fee * extra
    grad[:-1] -= fee * np.einsum("tpj,tpij->tpi", q[1:], transition[1:])
    return value, grad / np.prod(q.shape[:2])


def criterion(b, z, fixed, transition, fee, scale, ridge, temperature):
    if scale <= 0 or temperature <= 0 or ridge <= 0:
        raise ValueError("invalid normalization")
    coef = b.reshape(z.shape[-1], -1)
    q = softmax(z @ coef / temperature, axis=-1)
    value, grad = soft_value(q, fixed, transition, fee)
    direction = q * (grad - (q * grad).sum(-1, keepdims=True))
    db = np.einsum("tpi,tpk->ik", z, direction).ravel() / temperature
    return -value / scale + 0.5 * ridge * (b @ b), -db / scale + ridge * b


def fit(train, relative, mean, fixed, transitions, inputs, spec):
    """The caller must give only matured labels, training states and reset training ledgers."""
    t, p, d = train.shape
    if (
        t < 3
        or fixed.shape[:2] != (t, p)
        or relative.shape != fixed.shape
        or mean.shape != fixed.shape
        or not all(
            np.isfinite(a).all() for a in (train, relative, mean, fixed, transitions)
        )
    ):
        raise ValueError("invalid training block")
    mu, sd = train.mean((0, 1)), train.std((0, 1))
    if sd.min() < 1.0e-12:
        raise ValueError("constant input")
    clipped = np.clip((train - mu) / sd, -spec["clip"], spec["clip"])
    center = clipped.mean((0, 1))
    k = fixed.shape[-1]
    ridge = spec["ridge"]
    scale = np.sqrt(np.mean((relative - relative.mean(0)) ** 2))
    slopes = np.zeros((len(inputs), 3, d, k))
    base = np.zeros((len(inputs), 3, k))
    diagnostics = []
    for i, h in enumerate(inputs):
        cols = INPUTS[h]
        z = (clipped - center)[:, :, cols]
        design = z.reshape(t * p, -1)
        for r, y in ((0, relative - mean), (2, relative)):
            base[i, r] = y.mean((0, 1))
            yy = (y - base[i, r]).reshape(t * p, k)
            slopes[i, r, cols] = np.linalg.solve(
                design.T @ design + t * p * ridge * np.eye(len(cols)), design.T @ yy
            )
        opt = minimize(
            criterion,
            np.zeros(len(cols) * k),
            args=(
                z,
                fixed,
                transitions,
                spec["fee"],
                scale,
                ridge,
                spec["temperature"],
            ),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1.0e-10, "ftol": 1.0e-14, "maxiter": 300},
        )
        if not opt.success or np.max(abs(opt.jac)) > 1.0e-6:
            # Retry line search at machine precision without changing the loss or the gate.
            args = (
                z,
                fixed,
                transitions,
                spec["fee"],
                scale,
                ridge,
                spec["temperature"],
            )
            trial = minimize(
                criterion,
                opt.x,
                args=args,
                method="L-BFGS-B",
                jac=True,
                options={
                    "gtol": 1.0e-10,
                    "ftol": 1.0e-14,
                    "maxiter": 300,
                    "maxls": 100,
                },
            )
            if (
                not trial.success
                or not np.isfinite(trial.fun)
                or not np.isfinite(trial.jac).all()
                or trial.fun > opt.fun + 1.0e-13
                or np.max(abs(trial.jac)) > 1.0e-6
            ):
                raise ArithmeticError(
                    f"{trial.message} gradient={np.max(abs(trial.jac)):.3g}"
                )
            opt = trial
        slopes[i, 1, cols] = opt.x.reshape(len(cols), k)
        diagnostics.append((opt.nit, np.max(abs(opt.jac)), scale, -opt.fun))
    return dict(
        mu=mu,
        sd=sd,
        center=center,
        slopes=slopes,
        base=base,
        diagnostics=np.array(diagnostics),
    )


def predict(train_result, next_x, grid, spec):
    """Hard choices [time,input,method,path], plus C probabilities."""
    if not np.isfinite(next_x).all() or next_x.min() < 0 or next_x.max() > 1:
        raise ValueError("invalid agreement signal")
    z = np.clip(
        (next_x - train_result["mu"]) / train_result["sd"], -spec["clip"], spec["clip"]
    )
    logits = np.einsum(
        "tpd,hrdk->thrpk", z - train_result["center"], train_result["slopes"]
    )
    logits += train_result["base"][None, :, :, None, :]
    return decide(logits, grid), softmax(logits[:, :, 1] / spec["temperature"], axis=-1)


def switch(scores, actions, fixed):
    """Choose once per signal at the training boundary. Include the zero-timing fixed account."""
    if scores.shape != (actions.shape[1], 2) or not np.isfinite(scores).all():
        raise ValueError("invalid validation results")
    gate = np.argmax(np.column_stack((np.zeros(len(scores)), scores)), axis=1)
    options = np.concatenate(
        (np.full_like(actions[:, :, :1], fixed), actions[:, :, :2]), axis=2
    )
    return gate, options[:, np.arange(len(gate)), gate]
