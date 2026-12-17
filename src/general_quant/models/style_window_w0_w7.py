"""Time-varying universe and row-space ridge fitting for date-aligned style windows."""

import numpy as np
from scipy.linalg.lapack import dpotrf, dtrtri
from scipy.optimize import minimize, brentq
from scipy.special import expit
from scipy.stats import rankdata

from .style_family_losses import design
from .style_weight_frontier import resultant

TARGETS = ("L2", "U", "L3")


def eligible_window(ready, cut, first, limit=None):
    ok = np.flatnonzero((ready <= cut) & (np.arange(len(ready)) >= first))
    if len(ok) < 3 or ok[0] != first or not np.all(np.diff(ok) == 1):
        raise ValueError("missing settled rows")
    return ok[-limit:] if limit else ok


def pair_data(y, z, active, scale, key):
    """Per-month ordinal loss. Omit an ineligible industry before ranking or weighting."""
    t, n = y.shape
    if not np.isfinite(y[active]).all() or (active.sum(1) < 6).any():
        raise ValueError("unavailable eligible return")
    y = np.where(active, y, 0.0)
    i, j = np.triu_indices(n, 1)
    gap = y[:, i] - y[:, j]
    top = rankdata(np.where(active, -y, np.inf), axis=1, method="ordinal") <= 5
    use = active[:, i] & active[:, j] & (gap != 0.0)
    if key in ("U", "L3"):
        use &= top[:, i] != top[:, j]
    elif key != "L2":
        raise ValueError("target")
    weights = use * abs(gap) if key == "L3" else use.astype(float)
    if (weights.sum(1) <= 0).any():
        raise ValueError("uninformative date")
    weights /= weights.sum(1, keepdims=True) * t * np.log(2)
    # Keep a dense padded rectangle for the 29/30 transition.
    w = use.sum(1).max()
    columns = np.argsort(~use, axis=1, kind="stable")[:, :w]
    r = np.arange(t)[:, None]
    signed = np.sign(gap[r, columns])
    a = np.where(active[:, :, None], z, 0.0) / np.linalg.norm(scale)
    d = (a[r, i[columns]] - a[r, j[columns]]) * signed[:, :, None]
    return np.ascontiguousarray(d), weights[r, columns]


def edf(gram, h, lam):
    # tr[B(B+cI)^(-1)] computed by triangular inversion on the observation space.
    e, v = np.linalg.eigh(h)
    root = v * np.sqrt(np.maximum(e, 0))[:, None, :]
    k = len(gram)
    n = k * len(root)
    mat = np.einsum("tki,kts,skj->tisj", root, gram, root, optimize=True).reshape(n, n)
    c = 2 * lam / k
    mat.flat[:: n + 1] += c
    low, info = dpotrf(np.asfortranarray(mat), lower=1, overwrite_a=True, clean=1)
    if info:
        raise ArithmeticError("nonpositive ridge")
    inv, info = dtrtri(low, lower=1, overwrite_c=True)
    if info:
        raise ArithmeticError("inverse")
    return n - c * np.einsum("ij,ij->", inv, inv)


class WindowFit:
    """Identical standardized ridge objective to Fit, compressed to the training row span."""

    def __init__(self, u):
        self.x = np.ascontiguousarray(u.transpose(2, 0, 1))
        self.gram = self.x @ self.x.transpose(0, 2, 1)
        vals, v = np.linalg.eigh(self.gram)
        eig = np.where(vals > np.maximum(1.0e-14, vals[:, -1:] * 1.0e-13), vals, 0.0)
        self.axes = v * np.sqrt(eig)[:, None, :]
        self.inverse = (
            v
            * np.divide(1.0, np.sqrt(eig), out=np.zeros_like(eig), where=eig > 0)[
                :, None, :
            ]
        )

    def single(self, panel, ref, sd, lam, warm=None):
        d, weight = panel
        n, k = len(d), len(sd)
        axes = self.axes

        def evaluate(v, details=False):
            w = v.reshape(k, n)
            pred = ref + sd * np.einsum("kts,ks->tk", axes, w)
            margin = (d @ pred[:, :, None])[:, :, 0]
            if details:
                prob = expit(-margin)
                curv = weight * prob * (1 - prob)
                scaled = d * sd
                h = scaled.transpose(0, 2, 1) @ (scaled * curv[:, :, None])
                return edf(self.gram, h, lam)
            if margin.min() < -600:
                loss = np.sum(weight * np.logaddexp(0, -margin))
                grad = -weight * expit(-margin)
            else:
                ex = np.exp(-margin)
                loss = np.sum(weight * np.log1p(ex))
                grad = -weight * ex / (1 + ex)
            g = (grad[:, None, :] @ d)[:, 0] * sd
            dv = np.einsum("kts,tk->ks", axes, g).ravel()
            return loss + lam / k * (v @ v), dv + (2 * lam / k) * v

        start = np.zeros(n * k) if warm is None else warm
        opt = minimize(
            evaluate,
            start,
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=1200, gtol=2e-9, ftol=1.0e-15, maxls=50),
        )
        err = abs(opt.jac).max()
        if err > 2e-8:
            # Polish the same convex objective after floating-point function stagnation.
            from scipy.sparse.linalg import LinearOperator, cg

            for _ in range(3):
                pred = ref + sd * np.einsum("kts,ks->tk", axes, opt.x.reshape(k, n))
                probs = expit(-(d @ pred[:, :, None])[:, :, 0])
                scaled = d * sd
                cov = scaled.transpose(0, 2, 1) @ (
                    scaled * (weight * probs * (1 - probs))[:, :, None]
                )

                def multiply(vec):
                    p = np.einsum("kts,ks->tk", axes, vec.reshape(k, n))
                    g = np.einsum("tij,tj->ti", cov, p)
                    return (
                        np.einsum("kts,tk->ks", axes, g).ravel() + (2 * lam / k) * vec
                    )

                op = LinearOperator((n * k, n * k), matvec=multiply, dtype=np.float64)
                step, info = cg(op, opt.jac, rtol=1.0e-8, atol=1.0e-13)
                if info:
                    raise ArithmeticError("window polishing")
                opt.x -= step
                opt.fun, opt.jac = evaluate(opt.x)
                err = abs(opt.jac).max()
                if err < 2e-8:
                    break
        if not np.isfinite(err) or err > 2e-7:
            raise ArithmeticError((lam, err, opt.message))
        return opt.x, float(evaluate(opt.x, True)), float(err)

    def match(self, panel, ref, sd, initial, target):
        history = {}

        def score(loglam):
            if loglam not in history:
                start = (
                    history[min(history, key=lambda k: abs(k - loglam))][0]
                    if history
                    else None
                )
                history[loglam] = self.single(panel, ref, sd, np.exp(loglam), start)
            return history[loglam][1] - target

        a = np.log(initial)
        fa = score(a)
        prev = fprev = None
        for step in range(7):
            if abs(fa) < 0.0018:
                break
            if not step:
                b = a + np.clip(fa / max(1.0, target * 0.48), -1.0, 1.0)
            else:
                diff = fa - fprev
                b = (
                    a + np.clip(fa * (prev - a) / diff, -1.0, 1.0)
                    if abs(diff) > 1.0e-9
                    else a + np.sign(fa) * 0.02
                )
            prev, fprev = a, fa
            a = b
            fa = score(a)
        if abs(fa) > 0.003:
            a = brentq(score, np.log(initial) - 6, np.log(initial) + 6, xtol=1.0e-6)
        w, dof, err = history[a]
        if abs(dof - target) > 0.003:
            raise ArithmeticError((dof, target))
        return self.restore(w, sd), np.exp(a), dof, err, len(history)

    def restore(self, w, sd):
        theta = self.inverse @ w.reshape(len(sd), -1, 1)
        return (self.x.transpose(0, 2, 1) @ theta)[:, :, 0].T * sd


def block(states, z, settled, b, eligible, train, test, anchor, refs, last):
    if train[0] < 3 or train[-1] != len(settled) - 1 or test[0] <= train[-1] + 1:
        raise ValueError("no label gap")
    n = len(test)
    score = np.zeros((2, 3, n, 4, 10))
    vote = np.zeros((2, 3, n, states.shape[2], 2))
    plane = (
        np.linalg.qr(z[test][:, :, [0, 9]], mode="reduced")[0].transpose(0, 2, 1)
        @ z[test]
    )
    ref = b[train].mean(0)
    sd = b[train].std(0)
    panels = [
        pair_data(settled[train], z[train], eligible[train], sd, t) for t in TARGETS
    ]
    logs = []
    for lag in range(4):
        ix = np.r_[train, test] - lag
        for j, state in enumerate(states):
            u, _ = design(state[ix], np.arange(len(train)))
            if j == 0 and refs is None:
                short = WindowFit(u[: len(train), :anchor])
                reference = [short.single(panel, ref, sd, 1.0)[1] for panel in panels]
            obj = WindowFit(u[: len(train)])
            for h, panel in enumerate(panels):
                goal = reference[h] if refs is None else refs[lag, h]
                lam = last.get((lag, j, h), states.shape[2] / anchor)
                slopes, penalty, df, err, calls = obj.match(panel, ref, sd, lam, goal)
                last[lag, j, h] = penalty
                parts = u[len(train) :] * slopes
                score[j, h, :, lag] = ref + parts.sum(1)
                vote[j, h] += (parts @ plane.transpose(0, 2, 1)) / 4
                logs.append((j, h, lag, penalty, df, goal, err, calls))
    vectors = np.einsum("tdk,ahtlk->ahtld", plane, score)
    np.testing.assert_allclose(
        vote.sum(-2),
        np.einsum("tdk,ahtk->ahtd", plane, score.mean(-2) - ref),
        atol=1.0e-9,
        rtol=0,
    )
    sig = np.stack(
        (1 - resultant(vectors), resultant(vote), resultant(vote, True)), axis=-1
    )
    return score, sig, logs
