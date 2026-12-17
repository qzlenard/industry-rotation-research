"""Training-only loss ablations, including matched local effective degrees of freedom."""

import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import expit
from scipy.stats import rankdata
from general_quant.models.style_losses import LossPanel, LOSSES


def design(state, ix):
    v = state[ix]
    count = np.isfinite(v).sum(0)
    mean = np.nansum(v, axis=0) / np.maximum(count, 1)
    x = np.nan_to_num(state - mean)
    sd = x[ix].std(0)
    keep = (count >= np.ceil(0.8 * len(ix))) & (sd > 1e-12)
    return x / np.where(keep, sd, 1) * keep, keep


class Pairs(LossPanel):
    def __init__(self, b, z, y, sd):
        super().__init__(b, z, y, sd)
        top = rankdata(-y, axis=1, method="ordinal") <= 5
        for key, v in [
            ("U", abs(self.sign) * (top[:, self.i] != top[:, self.j])),
            ("W", abs(y[:, self.i] - y[:, self.j])),
        ]:
            self.weights[key] = v / v.sum(1, keepdims=True) / (self.n * np.log(2))

    def curvature(self, key, p):
        # Per-date Hessian with respect to the standardized style forecast.
        n, k = self.b.shape
        d = self.z * self.sd / self.temp
        if key == "L0":
            return np.tile(2 * np.eye(k) / (n * k), (n, 1, 1))
        if key == "L1":
            return 2 * (d.transpose(0, 2, 1) @ d) / (n * d.shape[1])
        if key == "L4":
            return (self.curvature("L0", p) + self.curvature("L3", p)) / 2
        score = np.einsum("tij,tj->ti", self.z, p) / self.temp
        prob = expit(self.sign * (score[:, self.i] - score[:, self.j]))
        weight = self.weights[key] * prob * (1 - prob)
        h = d[:, self.i] - d[:, self.j]
        return h.transpose(0, 2, 1) @ (h * weight[:, :, None])


class Fit:
    def __init__(self, state, b, z, y, ix, components=None):
        u, keep = design(state, ix)
        if components:
            # Per-style unwhitened principal components, train-only rotation.
            train = u[ix].transpose(2, 0, 1)
            axes = np.linalg.svd(train, full_matrices=False)[2][:, :components]
            u = np.einsum("tpk,kcp->tck", u, axes)
        self.active = int(keep.all(1).sum())
        self.u = u
        self.x = u[ix]
        self.ref = b[ix].mean(0)
        self.sd = b[ix].std(0)
        self.panel = Pairs(b[ix], z[ix], y[ix], self.sd)
        self.k = len(self.sd)
        xt = self.x.transpose(2, 0, 1)
        self.gram = xt @ xt.transpose(0, 2, 1)

    def edf(self, key, theta, penalty):
        pred = self.ref + self.sd * np.einsum("tpk,pk->tk", self.x, theta)
        val, vec = np.linalg.eigh(self.panel.curvature(key, pred))
        root = vec * np.sqrt(np.maximum(val, 0))[:, None, :]
        # Spectrum of H^(1/2) X X' H^(1/2), no large parameter-space inverse.
        small = np.einsum("tki,kts,skj->tisj", root, self.gram, root, optimize=True)
        eig = np.maximum(np.linalg.eigvalsh(small.reshape(len(pred) * self.k, -1)), 0)
        return np.sum(eig / (eig + 2 * penalty / self.k))

    def solve(self, key, penalty=1.0, edf=False, start=None):
        def loss(theta):
            w = theta.reshape(-1, self.k)
            pred = self.ref + self.sd * np.einsum("tpk,pk->tk", self.x, w)
            val, grad = self.panel.value(key, pred)
            g = np.einsum("tpk,tk->pk", self.x, grad * self.sd)
            return val + penalty * np.sum(w * w) / self.k, (
                g + 2 * penalty * w / self.k
            ).ravel()

        w0 = np.zeros(self.x.shape[1] * self.k) if start is None else start.ravel()
        a = minimize(
            loss,
            w0,
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=1500, ftol=1e-15, gtol=1e-10, maxls=60),
        )
        grad = float(abs(a.jac).max())
        # A flat objective can trigger function-value termination ahead of
        # the gradient criterion. Polish the same convex objective with CG.
        if grad > 1.0e-7:
            from scipy.sparse.linalg import LinearOperator, cg

            for _ in range(3):
                w = a.x.reshape(-1, self.k)
                train = self.ref + self.sd * np.einsum("tpk,pk->tk", self.x, w)
                curvature = self.panel.curvature(key, train)

                def hessian(v):
                    dx = np.einsum("tpk,pk->tk", self.x, v.reshape(-1, self.k))
                    dv = np.einsum("tkl,tl->tk", curvature, dx)
                    return (
                        np.einsum("tpk,tk->pk", self.x, dv).ravel()
                        + 2 * penalty * v / self.k
                    )

                op = LinearOperator((a.x.size, a.x.size), matvec=hessian, dtype=float)
                step, info = cg(op, a.jac, rtol=1e-9, atol=1e-13)
                if info:
                    raise ArithmeticError("Hessian solve failed")
                a.x -= step
                a.fun, a.jac = loss(a.x)
                grad = float(abs(a.jac).max())
                if grad < 1.0e-8:
                    break
        if not np.isfinite(grad) or grad > 2e-7:
            raise ArithmeticError((key, penalty, grad, a.message))
        w = a.x.reshape(-1, self.k)
        p = self.ref + self.sd * np.einsum("tpk,pk->tk", self.u, w)
        return (
            p,
            w,
            dict(
                penalty=penalty,
                grad=grad,
                steps=a.nit,
                objective=a.fun,
                active=self.active,
                edf=self.edf(key, w, penalty) if edf else np.nan,
            ),
        )

    def match(self, key, prior, target):
        solutions = {0.0: prior}

        def gap(loglam):
            if loglam not in solutions:
                near = min(solutions, key=lambda k: abs(k - loglam))
                solutions[loglam] = self.solve(
                    key, np.exp(loglam), True, solutions[near][1]
                )
            return solutions[loglam][-1]["edf"] - target

        if abs(gap(0.0)) < 0.001:
            return prior
        side = np.sign(gap(0.0))
        edge = side
        while gap(0.0) * gap(edge) > 0:
            edge += side
            if abs(edge) > 12:
                raise ValueError("cannot bracket EDF")
        lo, hi = sorted((edge - side, edge))
        r = brentq(gap, lo, hi, xtol=2e-5)
        if abs(gap(r)) > 0.003:
            raise ValueError("EDF tolerance")
        return solutions[r]


def evaluate(state, b, z, y, ix, folds, grid, extra):
    fit = Fit(state, b, z, y, ix)
    base = {m: fit.solve(m, edf=extra) for m in LOSSES}
    out = {("A0", m): v for m, v in base.items()}
    checks = []
    if extra:
        target = base["L2"][-1]["edf"]
        reduced = Fit(state, b, z, y, ix, 8)
        for m in LOSSES:
            out["A1", m] = fit.match(m, base[m], target)
            out["A4", m] = reduced.solve(m, edf=True)
        for m in ("W", "U"):
            out["A5", m] = fit.solve(m)
        costs = np.zeros((len(LOSSES), len(grid)))
        for train, valid in folds:
            assert max(train) + 1 < min(valid) and set(valid) <= set(ix)
            inner = Fit(state, b, z, y, train)
            panel = Pairs(b[valid], z[valid], y[valid], inner.sd)
            for j, m in enumerate(LOSSES):
                for q, l in enumerate(grid):
                    pred, _, s = inner.solve(m, l)
                    v = pred[valid]
                    cost = (panel.value("L2", v)[0] + panel.value("L3", v)[0]) / 2
                    costs[j, q] += cost
                    checks.append(
                        dict(
                            model=m,
                            start=int(valid[0]),
                            penalty=l,
                            validation=cost,
                            grad=s["grad"],
                        )
                    )
        for j, m in enumerate(LOSSES):
            lam = grid[costs[j].argmin()]
            out["A2", m] = base[m] if lam == 1 else fit.solve(m, lam, True)
    return out, checks
