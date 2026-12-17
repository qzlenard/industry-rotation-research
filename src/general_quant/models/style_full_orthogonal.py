"""Train-only diagonal calibrations and observational reachability in two orthogonal bases."""

import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from .style_alignment import alignment
from .style_delay import historical_state
from .style_beta_axes import labels
from .style_beta_coupling import whiten
from .style_family_losses import Fit


def bases(z):
    q, t = whiten(z)
    u, r = np.linalg.qr(z, mode="reduced")
    signs = np.sign(r.diagonal(axis1=1, axis2=2))
    n = z.shape[1]
    pair = {
        "ZCA": (q, t),
        "QR": (u * signs[:, None] * np.sqrt(n), r * signs[:, :, None] / np.sqrt(n)),
    }
    for a, b in pair.values():
        np.testing.assert_allclose(a @ b, z, atol=1.0e-11, rtol=0)
        np.testing.assert_allclose(
            a.transpose(0, 2, 1) @ a / n,
            np.broadcast_to(np.eye(10), b.shape),
            atol=1.0e-11,
            rtol=0,
        )
    return pair


def fit_basis(u, state, returns, targets, ages):
    tr = np.arange(3, 35)
    if len(returns) != 35:
        raise ValueError("use only settled returns")
    b = labels(u, returns)
    experts = []
    slopes = []
    grads = []
    for age in ages:
        fit = Fit(historical_state(None, u, state, age, "STATE"), b, u, returns, tr)
        solved = [fit.solve(tag, 1.0) for tag in targets]
        experts.append(np.stack([v[0] for v in solved]))
        slopes.append(np.stack([v[1] for v in solved]))
        grads.extend(v[2]["grad"] for v in solved)
    return np.stack(experts, axis=-1).mean(-1), np.stack(slopes), max(grads)


def calibrate(teacher, own, original):
    x = own[:, 3:35]
    y = teacher[:, 3:35]
    f = original[:, 3:35]

    def least_squares(a):
        den = (a * a).sum(axis=1)
        if not np.isfinite(den).all() or den.min() < 1e-14:
            raise ValueError("no calibration information")
        return (y * a).sum(axis=1) / den

    w = least_squares(x)
    return dict(
        unit=np.ones_like(w),
        positive=np.maximum(w, 0.0),
        signed=w,
        amplitude=abs(y).mean(axis=1) / abs(x).mean(axis=1),
        original_diagonal=np.maximum(least_squares(f), 0.0),
    )


def attainable(q, raw, order, full):
    """Ex-post sign-cone feasibility only. No returns. Normalize sum of absolute exposures to one."""
    idx = np.flatnonzero(raw != 0.0)
    if not len(idx):
        return -1.0
    sorted_q = q[order][:, idx] * np.sign(raw[idx])
    delta = (
        sorted_q[:-1] - sorted_q[1:]
        if full
        else (sorted_q[:5, None, :] - sorted_q[None, 5:, :]).reshape(-1, len(idx))
    )
    # A_i x >= h for each strict target pair. Maximize h on the simplex.
    g = np.column_stack([-delta, np.ones(len(delta))])
    cost = np.r_[np.zeros(len(idx)), -1.0]
    eq = np.r_[np.ones(len(idx)), 0.0][None]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*",
            category=OptimizeWarning,
        )
        opt = linprog(
            cost,
            A_ub=g,
            b_ub=np.zeros(len(delta)),
            A_eq=eq,
            b_eq=[1.0],
            bounds=[(0, None)] * len(idx) + [(None, None)],
            method="highs-ds",
            options=dict(
                threads=1,
                dual_feasibility_tolerance=1e-9,
                primal_feasibility_tolerance=1e-9,
            ),
        )
    if not opt.success:
        raise ArithmeticError(opt.message)
    diff = delta @ opt.x[:-1]
    if abs(diff.min() - opt.x[-1]) > 2e-8 or abs(opt.x[:-1].sum() - 1) > 1e-8:
        raise ArithmeticError("invalid maximum margin")
    return float(diff.min())


def endpoints(z, orig, tag, u, t, h, targets, threshold):
    """Return score equivalence and LP diagnostics separately from the estimated multipliers."""
    teacher = np.einsum("tij,ptj->pti", t, orig)
    old = np.einsum("tij,ptj->pti", z, orig)
    check = np.einsum("tij,ptj->pti", u, teacher)
    order = (-old).argsort(axis=2, kind="stable")
    np.testing.assert_allclose(old, check, atol=1.0e-10, rtol=0)
    np.testing.assert_array_equal(
        order[:, 36:], (-check[:, 36:]).argsort(axis=2, kind="stable")
    )
    w = calibrate(teacher, h, orig)
    coeff = {}
    weights = []
    rows = []
    for k, mul in w.items():
        base = orig if k == "original_diagonal" else h
        v = base * mul[:, None]
        coeff[tag + "_" + k] = np.einsum(
            "tij,ptj->pti", np.linalg.inv(t[36:]), v[:, 36:]
        )
        for j, target in enumerate(targets):
            weights.append(
                dict(
                    basis=tag,
                    method=k,
                    target=target,
                    train_sse=np.sum((v[j, 3:35] - teacher[j, 3:35]) ** 2),
                    **{"axis_" + str(a): val for a, val in enumerate(mul[j])},
                )
            )
    for j, target in enumerate(targets):
        for i in range(36, len(z)):
            dest = teacher[j, i]
            a = h[j, i]
            if np.any(abs(a) < 1e-14):
                raise ArithmeticError("undefined signed ratio")
            mismatch = dest * a < 0
            signed = dest / a
            residual = u[i] @ np.where(mismatch, 0.0, dest) - old[j, i]
            m = attainable(u[i], a, order[j, i], False)
            n = attainable(u[i], a, order[j, i], True)
            if n > threshold and m <= threshold:
                raise ArithmeticError("strict ranks imply strict top five")
            rows.append(
                dict(
                    basis=tag,
                    target=target,
                    time=i - 36,
                    full_error=abs(check[j, i] - old[j, i]).max(),
                    sign_disagreements=int(mismatch.sum()),
                    positive_exact=not mismatch.any(),
                    original_positive_exact=not (orig[j, i] * dest < 0).any(),
                    projected_rmse=np.sqrt(np.mean(residual**2)),
                    five_margin=m,
                    rank_margin=n,
                    possible_top5=m > threshold,
                    possible_rank=n > threshold,
                    borderline_top5=abs(m) <= threshold,
                    borderline_rank=abs(n) <= threshold,
                    max_abs_ratio=abs(signed).max(),
                    signed_error=abs(u[i] @ (signed * a) - old[j, i]).max(),
                )
            )
    return coeff, weights, rows


def study(signal, state, z, y, targets, ages, threshold):
    base, w, err = fit_basis(z, state, y, targets, ages)
    pred, slopes = {"O0": base[:, 36:]}, {"O0": w}
    weights, records = [], []
    # Explicitly rotate O0 exposures and forecasts by the same eigenvectors.
    # The diagonal square-root scaling is valid only after both rotations.
    gram = z.transpose(0, 2, 1) @ z / z.shape[1]
    g, v = np.linalg.eigh(gram)
    u = (z @ v) / np.sqrt(g[:, None])
    orig = np.einsum("tij,ptj->pti", z, base)
    rotated = np.einsum("tji,ptj->pti", v, base) * np.sqrt(g)
    result = np.einsum("tij,ptj->pti", u, rotated)
    matrix_error = abs(result - orig).max()
    assert matrix_error < 1e-10
    np.testing.assert_array_equal(
        result[:, 36:].argsort(axis=2), orig[:, 36:].argsort(axis=2)
    )
    for tag, (u, t) in bases(z).items():
        h, slopes[tag], e = fit_basis(u, alignment(signal, u), y, targets, ages)
        err = max(err, e)
        params, w, rows = endpoints(z, base, tag, u, t, h, targets, threshold)
        weights.extend(w)
        records.extend(rows)
        pred.update(params)
    return pred, slopes, weights, records, err, matrix_error
