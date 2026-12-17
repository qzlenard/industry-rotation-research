"""Contemporaneous dual-beta interventions and attainable one-swap exposure tracking."""

import numpy as np
from .style_weight_frontier import scores, grid_ids

BETA = [0, 9]


def exposure(ids, z):
    if ids.shape[0] != len(z):
        raise ValueError("unaligned months")
    t = np.arange(len(z)).reshape((len(z),) + (1,) * (ids.ndim - 1))
    return (z - z.mean(axis=1, keepdims=True))[t, ids].mean(-2)


def closest_swap(base, z, grid, score):
    """Enumerate the unchanged basket and each 1-for-1 swap. Score breaks distance ties."""
    if base.shape[1:] != (5,) or score.shape != (len(base), 30) or z.shape != (30, 10):
        raise ValueError("not a 30 to 5 basket")
    z = z - z.mean(0)
    p = len(base)
    r = np.arange(p)
    pool = np.ones((p, 30), bool)
    np.put_along_axis(pool, base, False, axis=1)
    new = np.nonzero(pool)[1].reshape(p, 25)
    start = z[base].mean(1)
    diff = ((z[new][:, None, :, :] - z[base][:, :, None, :]) / 5).reshape(p, 125, 10)
    delta = np.zeros_like(start)
    delta[:, BETA] = start[:, BETA]
    advantage = (
        score[r[:, None], new][:, None, :] - score[r[:, None], base][:, :, None]
    ).reshape(p, 125)
    improvement = np.concatenate([np.zeros((p, 1)), advantage], axis=1)
    changes = np.concatenate([np.zeros((p, 1, 10)), diff], axis=1)
    result = []
    for k in grid:
        distance = np.sum((changes - (k - 1) * delta[:, None]) ** 2, axis=-1)
        ix = np.argmax(
            np.where(
                distance <= distance.min(1, keepdims=True) + 1.0e-13,
                improvement,
                -np.inf,
            ),
            axis=1,
        )
        pick = base.copy()
        use = r[ix > 0]
        pick[use, (ix[use] - 1) // 25] = new[use, (ix[use] - 1) % 25]
        result.append(np.sort(pick, axis=1))
    return np.stack(result, axis=1)


def menus(coef, z, grid):
    a, span = scores(coef, z)
    score = np.einsum("ptk,tik->tpi", coef, z)
    pure = np.einsum("ptk,tik->tpi", coef[:, :, BETA], z[:, :, BETA])
    g = z.transpose(0, 2, 1) @ z / z.shape[1]
    m = np.einsum("tpi,tik->tpk", score, z) / z.shape[1]
    recovered = np.linalg.solve(g, m.transpose(0, 2, 1))
    reverse = (z @ recovered).transpose(0, 2, 1)
    np.testing.assert_allclose(reverse, score, atol=1.0e-10, rtol=0)
    base = np.sort(np.argsort(-score, axis=2, kind="stable")[:, :, :5], axis=2).astype(
        "uint8"
    )
    np.testing.assert_array_equal(
        base, np.sort(np.argsort(-reverse, axis=2, kind="stable")[:, :, :5], axis=2)
    )
    beta = np.zeros_like(m)
    beta[:, :, BETA] = m[:, :, BETA]
    adjusted = (z @ np.linalg.solve(g, beta.transpose(0, 2, 1))).transpose(0, 2, 1)
    np.testing.assert_allclose(adjusted @ z / 30, beta, rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(
        (span @ z / 30)[:, :, BETA], beta[:, :, BETA], atol=1.0e-10
    )
    parts = dict(F=pure, M=adjusted, A=span, P=np.zeros_like(span))
    baskets = {
        name: grid_ids(score - component, component, grid)
        for name, component in parts.items()
        if name != "P"
    }
    baskets["P"] = np.stack(
        [closest_swap(v, x, grid, s) for v, x, s in zip(base, z, score)]
    )
    constraints = np.zeros((len(z), coef.shape[0], len(grid), 10))
    h = exposure(base, z)
    constraints[:] = h[:, :, None]
    constraints[:, :, :, BETA] *= np.array(grid)[None, None, :, None]
    diag = []
    for name, ids in baskets.items():
        np.testing.assert_array_equal(ids[:, :, grid.index(1.0)], base)
        q = exposure(ids, z)
        for j, k in enumerate(grid):
            error = q[:, :, j] - constraints[:, :, j]
            residual = q[:, :, j] - h
            hits = (ids[:, :, j, :, None] == base[:, :, None, :]).sum((2, 3))
            denominator = (h[:, :, BETA] ** 2).sum()
            slope = (q[:, :, j, BETA] * h[:, :, BETA]).sum() / denominator
            diag.append(
                dict(
                    place=name,
                    k=k,
                    common=float(hits.mean()),
                    same=float((hits == 5).mean()),
                    beta_ratio=float(slope),
                    beta_rmse=float(np.mean(error[:, :, BETA] ** 2) ** 0.5),
                    other_rmse=float(np.mean(error[:, :, 1:9] ** 2) ** 0.5),
                    exposure_rmse=float(np.mean(error**2) ** 0.5),
                    change=float(np.mean(residual**2) ** 0.5),
                )
            )
    return score, parts, baskets, diag, float(abs(score - reverse).max())


def chosen(base, component, pool, grid, instructions):
    t, p = np.indices(instructions.shape)
    return pool[t, p, instructions], base + component * (
        np.asarray(grid)[instructions] - 1
    )[:, :, None]
