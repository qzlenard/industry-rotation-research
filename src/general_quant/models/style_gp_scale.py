"""Nested GP family rankers. All optimization and complexity estimates use settled rows."""

import numpy as np
from scipy.optimize import brentq
from .style_axis_mechanism import CompactFit, TR, factorize, prepare
from .style_beta_axes import labels


def geometry(x):
    """Participation rank, maximum share and mean absolute off-diagonal correlation."""
    a = x[TR].transpose(2, 0, 1)
    active = np.count_nonzero(np.linalg.norm(a, axis=1) > 1.0e-12, axis=1)
    if active.min() < 2:
        raise ValueError("too few non-constant GP states")
    eig = np.linalg.eigvalsh(a @ a.transpose(0, 2, 1) / len(TR))
    tr = eig.sum(1)
    np.testing.assert_allclose(tr, active, rtol=0, atol=1.0e-8)
    corr = np.array(
        [(abs(q.T @ q / len(TR)).sum() - n) / (n * (n - 1)) for q, n in zip(a, active)]
    )
    return np.stack([active, tr**2 / (eig * eig).sum(1), eig[:, -1] / tr, corr], 1)


def compact(x, basis, y):
    if y.shape != (35, 30) or not np.isfinite(y).all():
        raise ValueError("35 matured label months only")
    native = labels(basis, y)[TR]
    sd = native.std(0)
    intercept = np.broadcast_to(native.mean(0), (len(basis), basis.shape[2]))
    coords, root = factorize(x)
    obj = CompactFit(coords, basis, y, intercept, np.linalg.norm(sd), np.diag(sd))
    a = obj.x.transpose(2, 0, 1)
    obj.gram = a @ a.transpose(0, 2, 1)
    return obj, root


def solve(obj, key, price, start=None):
    p, w, info = obj.solve(key, price * obj.k, edf=True, start=start)
    return (p + obj.offset) @ obj.scale.T, w, info


def match(obj, key, base, price, target, tol):
    """Calibrate around the normalized-input fit. Every root evaluates a refitted Hessian."""
    cache = {0.0: base}

    def delta(u):
        if u not in cache:
            nearest = min(cache, key=lambda v: abs(v - u))
            cache[u] = solve(obj, key, price * np.exp(u), cache[nearest][1])
        return cache[u][2]["edf"] - target

    d = delta(0.0)
    if abs(d) < 0.001:
        return base, True, 1
    sign = np.sign(d)
    for v in [0.6, 1.5, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]:
        b = v * sign
        if delta(b) * d <= 0:
            u = brentq(delta, min(0.0, b), max(0.0, b), xtol=0.00002)
            if abs(delta(u)) > tol:
                raise ArithmeticError("EDF convergence")
            return cache[u], True, len(cache)
    return cache[min(cache, key=lambda v: abs(delta(v)))], False, len(cache)


def fit_draw(z, settled, state, mat):
    if (
        settled.shape != (35, 30)
        or z.shape != (100, 30, 10)
        or state.shape != (100, 734, 10)
    ):
        raise ValueError("unexpected panel or unfinished labels")
    sizes, goals = mat["sizes"], mat["targets"]
    ages = mat["ages"]
    specs = [(n, kind) for n in sizes for kind in mat["controls"]]
    out = np.zeros((len(specs), 3, len(goals), 64, 30))
    coef = np.zeros((len(specs), 2, len(goals), 64, 10))
    params = np.zeros((len(specs), 4, 3, 32, 12))
    rows, geometry_rows = [], []
    beta = [0, 9]
    pair = z[36:][:, :, beta]
    projection = pair @ np.linalg.pinv(pair)
    for j, age in enumerate(ages):
        x = prepare(state, age)
        targets = {}
        for n in [192] + [k for k in sizes if k != 192]:
            g = geometry(x[:, :n])
            geometry_rows.extend((age, n, h, *row) for h, row in enumerate(g))
            for i, axes in enumerate([list(range(10)), beta]):
                obj, root = compact(x[:, :n, axes], z[:, :, axes], settled)
                price = mat["per_slope"]
                for h, key in enumerate(goals):
                    a = solve(obj, key, price)
                    if n == 192:
                        targets[i, h] = a[2]["edf"]
                    target = targets[i, h]
                    if n == 192:
                        b, c, attained, it = a, a, True, 0
                    else:
                        b = solve(obj, key, price * n / 192, a[1])
                        c, attained, it = match(
                            obj, key, b, price * n / 192, target, mat["edf_tolerance"]
                        )
                    for kind, (values, w, info) in zip(mat["controls"], [a, b, c]):
                        idx = specs.index((n, kind))
                        coef[idx, i, h][:, axes] += values[36:] / 4
                        params[
                            idx, j, h, :, slice(0, 10) if i == 0 else slice(10, 12)
                        ] = w
                        theta = np.einsum("kij,jk->ik", root, w)
                        energy = np.sum(theta * theta, axis=1)
                        mean_weight = float(np.sum(energy**2) / np.sum(energy) ** 2)
                        rows.append(
                            (
                                n,
                                kind,
                                mat["models"][i],
                                key,
                                age,
                                info["penalty"] / obj.k,
                                info["edf"],
                                target,
                                info["grad"],
                                info["objective"],
                                info["steps"],
                                mean_weight,
                                it if kind == "C" else 0,
                                attained if kind == "C" else True,
                            )
                        )
    out[:, :2] = np.einsum("tnk,sghtk->sghtn", z[36:], coef)
    out[:, 2] = np.einsum("tij,shtj->shti", projection, out[:, 0])
    if not np.isfinite(out).all():
        raise ArithmeticError("invalid forecast")
    return out, coef, params, rows, geometry_rows
