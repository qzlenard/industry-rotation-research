"""Age kernels and ranking objectives on training-only alignment forecasts."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import rankdata

from .style_family_losses import Fit, Pairs


def lag_fit(x, b, z, y, ix, prior=None):
    """Extend the existing training panel. Realized ranks enter label weights only."""
    fit = Fit(x, b, z, y, ix)
    if prior is None:
        return fit
    panel = fit.panel
    w = panel.weights
    for n in (25, 50, 75):
        w[f"Mix{n}"] = (1 - n / 100) * w["L2"] + n / 100 * w["U"]
    i, j = panel.i, panel.j
    cross = w["U"] > 0
    gap = np.abs(y[ix][:, i] - y[ix][:, j])
    cap = np.nanquantile(np.where(cross, gap, np.nan), 0.90, axis=1, keepdims=True)
    raw = dict(Root=np.sqrt(gap) * cross, Cap90=np.minimum(gap, cap) * cross)
    for name, ranks in [
        ("EdgePre", prior[ix]),
        ("EdgeY", rankdata(-y[ix], axis=1, method="ordinal")),
    ]:
        near = (ranks >= 4) & (ranks <= 7)
        raw[name] = raw["Root"] * (1.0 + (near[:, i] | near[:, j]))
    for key, v in raw.items():
        w[key] = v / v.sum(axis=1, keepdims=True) / (panel.n * np.log(2))
    return fit


def earlier_ranks(z, b, history):
    out = np.zeros(z.shape[:2])
    for t, settled in enumerate(history):
        if len(settled):
            if max(settled) >= t - 1:
                raise ValueError("edge control includes immature label")
            out[t] = rankdata(-(z[t] @ b[settled].mean(0)), method="ordinal")
    return out


def selection_loss(panel, p):
    return (panel.value("L2", p)[0] + panel.value("L3", p)[0]) / 2


def panels_for(b, z, y, folds, offset):
    panels = []
    for tr, va in folds:
        ix = tr[tr >= offset]
        if max(ix) >= min(va) - 1:
            raise ValueError("immature labels")
        panels.append(Pairs(b[va], z[va], y[va], b[ix].std(0)))
    return panels


def oof_grid(x, b, z, y, folds, offset, targets, grid, prior=None):
    preds, details = [], []
    panels = panels_for(b, z, y, folds, offset)
    for (tr, va), panel in zip(folds, panels):
        fit = lag_fit(x, b, z, y, tr[tr >= offset], prior)
        block = np.empty((len(targets), len(grid), len(va), z.shape[2]))
        for m, key in enumerate(targets):
            for j, lam in enumerate(grid):
                p, _, s = fit.solve(key, lam)
                block[m, j] = p[va]
                details.append(
                    dict(
                        target=key,
                        start=va[0],
                        penalty=lam,
                        validation=selection_loss(panel, p[va]),
                        grad=s["grad"],
                    )
                )
        preds.append(block)
    return np.stack(preds, axis=2), details


def grid_loss(a, panels):
    return np.array(
        [
            [
                np.mean([selection_loss(p, v) for p, v in zip(panels, folds)])
                for folds in target
            ]
            for target in a
        ]
    )


def moving_forecasts(live, warmup):
    if len(warmup) != 3 or not np.isfinite(warmup).all():
        raise ValueError("require three as-of warmup dates")
    return np.lib.stride_tricks.sliding_window_view(
        np.concatenate((warmup, live)), 4, axis=0
    ).mean(-1)


def kernel(theta, mode, k, width):
    """Unit-box parameterization for both centers and log widths."""
    a = 1 if mode == "A" else k
    s = np.broadcast_to(theta[:a], (k,))
    r = np.broadcast_to(theta[a:], (k,))
    scale = np.log(width[1] / width[0])
    sigma = width[0] * np.exp(scale * r)
    diff = np.arange(4)[None, :] - 3 * s[:, None]
    q = diff / sigma[:, None] ** 2
    w = softmax(-0.5 * q * diff, axis=1)
    return w, s, r, sigma, 3 * q, scale * q * diff


def age_loss(theta, mode, folds, key, width, shrink):
    k = folds[0][0].shape[1]
    w, s, r, _, dc, dr = kernel(theta, mode, k, width)
    g = np.zeros_like(w)
    val = 0.0
    for pred, panel in folds:
        cost, d = panel.value(key, np.einsum("tkh,kh->tk", pred, w))
        val += cost / len(folds)
        g += np.einsum("tk,tkh->kh", d, pred) / len(folds)
    u = w * (g - (w * g).sum(1, keepdims=True))
    gs, gr = (u * dc).sum(1), (u * dr).sum(1)
    if mode in ("C", "D"):
        val += shrink * s.var()
        gs += (2 * shrink / k) * (s - s.mean())
    if mode == "D":
        val += shrink * r.var()
        gr += (2 * shrink / k) * (r - r.mean())
    return val, np.r_[gs.sum() if mode == "A" else gs, gr if mode == "D" else gr.sum()]


def fit_kernels(folds, key, width, shrink, modes="ABCD"):
    k = folds[0][0].shape[1]
    if not 0 < width[0] < width[1] or not all(
        x.shape[1:] == (k, 4) and np.isfinite(x).all() for x, _ in folds
    ):
        raise ValueError("four aligned finite forecasts required")
    result = {}
    shared = np.array([0.5, 0.55])
    for mode in modes:
        if mode == "A":
            starts = [shared, [0.0, 0.35], [1.0, 0.35], [0.5, 1.0]]
        else:
            n = k if mode == "D" else 1
            starts = [
                np.r_[np.full(k, m), np.full(n, r)] for m, r in (shared, (0.5, 0.6))
            ]
            if mode == "D" and "C" in result:
                prev = result["C"][3]
                starts.append(np.r_[prev[:k], np.repeat(prev[-1], k)])
        args = mode, folds, key, width, shrink
        runs = [
            minimize(
                age_loss,
                x,
                args=args,
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * len(x),
                options=dict(maxiter=900, gtol=5e-9, ftol=1e-14, maxls=50),
            )
            for x in starts
        ]
        best = min(runs, key=lambda obj: obj.fun)
        gap = abs(best.x - np.clip(best.x - best.jac, 0, 1)).max()
        if not np.isfinite(gap + best.fun) or gap > 2e-5:
            raise ArithmeticError((mode, key, gap, best.message))
        if mode == "A":
            shared = best.x
        w, s, r, sigma, _, _ = kernel(best.x, mode, k, width)
        np.testing.assert_allclose(w.sum(1), 1.0, rtol=0, atol=1.0e-12)
        info = dict(
            loss=best.fun,
            gap=gap,
            starts=len(runs),
            spread=np.ptp([obj.fun for obj in runs]),
            optimizer_ok=bool(best.success),
            unpenalized=age_loss(best.x, mode, folds, key, width, 0.0)[0],
        )
        result[mode] = w, np.stack((3 * s, sigma), axis=1), info, best.x
    return result
