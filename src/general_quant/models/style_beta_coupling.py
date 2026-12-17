"""Controlled re-fits for separable ridge penalties in coupled ranking models."""

from copy import copy
import numpy as np
from .style_family_losses import Fit, Pairs
from .style_alignment import alignment
from .style_delay import historical_state
from .style_beta_weight import training_scale, axes, assemble


class _Offset:
    """Use the original pairwise loss with the held columns' dynamic contribution."""

    def __init__(self, panel, delta):
        self.panel = panel
        self.delta = delta

    def value(self, key, pred):
        return self.panel.value(key, pred + self.delta)

    def curvature(self, key, pred):
        return self.panel.curvature(key, pred + self.delta)


def conditional(fit, key, lam, temp, tr, anchor=None, frozen=()):
    """Whiten the free weights. Frozen columns have zero derivative in the free design."""
    if temp <= 0 or min(lam) <= 0 or not np.isfinite(lam).all():
        raise ValueError("positive scales required")
    obj = copy(fit)
    scales = 1 / np.sqrt(np.array(lam, dtype=float))
    hold = np.zeros((fit.x.shape[1], fit.k))
    idx = list(frozen)
    if idx:
        hold[:, idx] = anchor[:, idx]
        scales[idx] = 0.0
    delta = fit.sd * np.einsum("tpk,pk->tk", fit.u, hold)
    obj.sd = fit.sd * scales
    panel = copy(fit.panel)
    panel.temp = temp
    panel.sd = obj.sd
    obj.panel = _Offset(panel, delta[tr])
    p, w, info = obj.solve(key, 1.0)
    w = w * scales + hold
    pred = p + delta
    np.testing.assert_allclose(
        pred, fit.ref + fit.sd * np.einsum("tpk,pk->tk", fit.u, w), atol=1e-12, rtol=0
    )
    # Independent optimality check in the original parameterization, on free columns only.
    val, g = panel.value(key, pred[tr])
    grad = np.einsum("tpk,tk->pk", fit.x, g * fit.sd) + 2 * lam * w / fit.k
    grad[:, idx] = 0.0
    residual = abs(grad).max()
    if not np.isfinite(residual) or residual > 1.0e-6:
        raise ArithmeticError("constrained gradient")
    info.update(original_grad=residual, objective=val + np.sum(lam * w * w) / fit.k)
    return pred, w, info


def whiten(z):
    """Contemporaneous symmetric whitening and the exact inverse coefficient map."""
    h, v = np.linalg.eigh(np.swapaxes(z, 1, 2) @ z / z.shape[1])
    if not np.isfinite(h).all() or h.min() < 1e-10:
        raise ValueError("nonidentified ten-dimensional risk span")
    root = (v * np.sqrt(h[:, None])) @ v.transpose(0, 2, 1)
    inv = (v / np.sqrt(h[:, None])) @ v.transpose(0, 2, 1)
    q = z @ inv
    np.testing.assert_allclose(
        q.transpose(0, 2, 1) @ q / z.shape[1],
        np.broadcast_to(np.eye(z.shape[2]), root.shape),
        atol=2e-11,
        rtol=0,
    )
    return q, root


def transport(fit, key, w, u, m, tr, y):
    """Re-express the entire fitted function, including input and regularizer."""
    # V = W L^(-T) for a single invertible train-only map L. Output coordinates
    # still change monthly. The penalty is trace(V L^T L V^T), not ||V||².
    a = fit.panel
    L = m[tr].mean(0)
    v = np.linalg.solve(L, w.T).T
    recovered = v @ L.T
    q = L.T @ L
    orig = fit.ref + fit.sd * np.einsum("tpk,pk->tk", fit.x, w)
    score = fit.ref + fit.sd * np.einsum("tpk,pk->tk", fit.x, recovered)
    inv = np.linalg.inv(m[tr])
    native = np.einsum("tij,tj->ti", inv, score)
    new = Pairs(a.b, u[tr], y[tr], fit.sd)
    new.temp = a.temp
    v0, g0 = a.value(key, orig)
    v1, g1 = new.value(key, native)
    g1 = np.einsum("tij,ti->tj", inv, g1)
    grad0 = np.einsum("tpk,tk->pk", fit.x, g0 * fit.sd) + 2 * w / fit.k
    grad1 = np.einsum("tpk,tk->pk", fit.x, g1 * fit.sd) @ L + 2 * v @ q / fit.k
    dval = abs((v0 + (w * w).sum() / fit.k) - (v1 + (v * (v @ q)).sum() / fit.k))
    dgrad = abs(grad0 @ L - grad1).max()
    if max(dval, dgrad) > 1e-10:
        raise ArithmeticError("penalty transformation")
    return dval, dgrad, ((v * v).sum() - (w * w).sum()) / fit.k


def jobs_for(basis, pair, rest, t0, t3, star, ratio, c):
    """Yield label, ten penalties, temperature, run conditional checks."""
    orig = t0 if basis == "O0" else t3
    opp = t3 if basis == "O0" else t0
    prefix = "X" if basis == "O0" else "C"
    yield prefix + "temp", np.ones(10), opp, True
    yield prefix + "risk", np.ones(10), star, False
    for tag, target in [("eff", opp), ("star", star)]:
        lam = np.ones(10)
        lam[rest] = (target / orig) ** 2
        yield prefix + tag, lam, orig, False
    for tag in c["shocks"]:
        if tag[0] != prefix:
            continue
        factors = {
            "X9": (9, 9),
            "Xn": (1 / 9, 1 / 9),
            "Cn": (1 / 9, 1),
            "C9": (9, 1),
            "CnDn": (1 / 9, 1 / 9),
            "CnDp": (1 / 9, 9),
            "C1Dn": (1, 1 / 9),
            "C1Dp": (1, 9),
            "CpDn": (9, 1 / 9),
            "CpDp": (9, 9),
        }
        lam = np.ones(10)
        lam[pair] = factors[tag]
        yield tag, lam, orig, tag in c["conditional"]
    if prefix == "C":
        for tag, penalty in zip(["C15", "C2", "C4"], c["extra_common"], strict=True):
            lam = np.ones(10)
            lam[pair[0]] = penalty
            yield tag, lam, orig, False
    lam = np.ones(10)
    lam[pair] = ratio ** (2 if prefix == "X" else -2)
    yield prefix + "bridge", lam, orig, False


def calibrated(p0, p3, z, tr):
    """Fit positive rescalings on the 32 in-sample EW forecasts, before evaluation."""
    a, d = axes(z)

    def dirs(p):
        return np.stack(
            ((p[..., 0] + p[..., 9]) * a, (p[..., 0] - p[..., 9]) * d), axis=-1
        )

    x, y = dirs(p0), dirs(p3)
    scale = abs(x[:, tr]).mean(1) / abs(y[:, tr]).mean(1)
    ratio = np.linalg.norm(x[:, tr], axis=2).mean(1) / np.linalg.norm(
        y[:, tr], axis=2
    ).mean(1)
    if not np.isfinite(scale).all() or np.min(scale) <= 0:
        raise ValueError("unidentified scale")
    diag = assemble(z, y * scale[:, None], p3)
    pair = assemble(z, y * ratio[:, None, None], p3)
    np.testing.assert_allclose(
        abs(dirs(diag)[:, tr]).mean(1), abs(x[:, tr]).mean(1), atol=1e-12
    )
    np.testing.assert_allclose(
        np.linalg.norm(dirs(pair)[:, tr], axis=2).mean(1),
        np.linalg.norm(x[:, tr], axis=2).mean(1),
        atol=1e-12,
    )
    return diag, pair, scale, ratio


def fit_draw(signal, state, z, returns, targets, ages, config):
    bases, q = training_scale(z, returns)
    tr = np.arange(3, 35)
    t0, t3 = [np.linalg.norm(parts[3][tr].std(0)) for parts in bases.values()]
    star = []
    for name, (u, m, pair, b, _) in bases.items():
        fitted = np.einsum("tnk,tk->tn", u[tr], b[tr])
        star.append(np.sqrt(np.mean(fitted**2)))
    np.testing.assert_allclose(star[0], star[1], atol=1e-12, rtol=0)
    pred, coef, records, tests, refs = {}, {}, [], [], {}
    for name, (u, m, pair, b, _) in bases.items():
        v = state.copy()
        if name == "O3":
            v[:, :, [0, 9]] = alignment(signal, u[:, :, pair])
            v = v[:, :, [1, 2, 3, 4, 5, 6, 7, 8, 0, 9]]
        rest = [k for k in range(10) if k not in pair]
        np.testing.assert_allclose(
            b[:, rest], bases["O0"][3][:, 1:9], atol=1e-11, rtol=0
        )
        for a, h in enumerate(ages):
            fit = Fit(historical_state(None, u, v, h, "STATE"), b, u, returns, tr)
            for j, key in enumerate(targets):

                def save(tag, sol, lam, T):
                    p, w, info = sol
                    if tag not in pred:
                        pred[tag] = np.zeros((len(targets), len(z), 10))
                        coef[tag] = np.empty((len(ages), len(targets), *w.shape))
                    pred[tag][j] += np.einsum("tij,tj->ti", m, p) / len(ages)
                    coef[tag][a, j] = w
                    records.append(
                        dict(
                            basis=name,
                            case=tag,
                            target=key,
                            age=h,
                            temp=T,
                            star=star[0],
                            lambda_1=lam[pair[0]],
                            lambda_2=lam[pair[1]],
                            lambda_rest=lam[rest[0]],
                            grad=info["grad"],
                            edf=info["edf"],
                            original_grad=info.get("original_grad", info["grad"]),
                            objective=info["objective"],
                            steps=info["steps"],
                        )
                    )

                prior = fit.solve(key, 1.0, edf=True)
                save(name, prior, np.ones(10), fit.panel.temp)
                if name == "O0":
                    refs[a, key] = prior[-1]["edf"]
                    ua, ma = bases["O3"][:2]
                    val, g, pen = transport(fit, key, prior[1], ua, ma, tr, returns)
                    tests.append(
                        dict(
                            age=h,
                            target=key,
                            value_error=val,
                            grad_error=g,
                            naive_penalty_delta=pen,
                        )
                    )
                else:
                    sol = fit.match(key, prior, refs[a, key])
                    if abs(sol[-1]["edf"] - refs[a, key]) > 0.003:
                        raise ArithmeticError("unmatched EDF")
                    save("K5", sol, np.full(10, sol[-1]["penalty"]), fit.panel.temp)
                for tag, lam, T, conditional_test in jobs_for(
                    name, pair, rest, t0, t3, star[0], q, config
                ):
                    full = conditional(fit, key, lam, T, tr)
                    save(tag, full, lam, T)
                    if conditional_test:
                        one = conditional(fit, key, lam, T, tr, prior[1], rest)
                        save(tag + "_S1", one, lam, T)
                        two = conditional(fit, key, lam, T, tr, prior[1], pair)
                        save(tag + "_S2", two, lam, T)
                        response = conditional(fit, key, lam, T, tr, one[1], pair)
                        save(tag + "_S2b", response, lam, T)
                        np.testing.assert_allclose(
                            one[0][:, rest], prior[0][:, rest], atol=1e-12
                        )
                        np.testing.assert_allclose(
                            response[0][:, pair], one[0][:, pair], atol=1e-12
                        )
                        if T == fit.panel.temp:
                            np.testing.assert_allclose(
                                two[0], prior[0], atol=1e-7, rtol=0
                            )
    axis, radial, scales, ratio = calibrated(pred["O0"], pred["O3"], z, tr)
    pred.update(K4axis=axis, K4pair=radial)
    cal = [
        dict(target=k, c=scales[i, 0], d=scales[i, 1], pair=ratio[i])
        for i, k in enumerate(targets)
    ]
    for k in list(config["conditional"]) + ["Xtemp", "Ctemp"]:
        orig = pred["O0" if k.startswith("X") else "O3"]
        for suffix, subset in [("B", [0, 9]), ("R", list(range(1, 9)))]:
            copy_pred = orig.copy()
            copy_pred[..., subset] = pred[k][..., subset]
            pred[k + "_" + suffix] = copy_pred
    # Frozen positive multiplier and dynamic-only common uplift controls.
    center = bases["O3"][3][tr].mean(0)[8]
    a, d = axes(z)
    p3 = pred["O3"]
    common = (p3[..., 0] + p3[..., 9]) * a
    diff = (p3[..., 0] - p3[..., 9]) * d
    for k, out in [("Cpost", 3 * common), ("Cdyn", center + 3 * (common - center))]:
        pred[k] = assemble(z, np.stack([out, diff], axis=2), p3)
    if any(not np.isfinite(p[:, 36:]).all() for p in pred.values()):
        raise ArithmeticError("invalid forecasts")
    return {k: p[:, 36:] for k, p in pred.items()}, coef, records, tests, cal
