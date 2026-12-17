"""Industry style bases and nested expansions. Fits accept only settled labels."""

from itertools import combinations, permutations
import numpy as np
from scipy.stats import rankdata
from .style_axis_mechanism import TR, CompactFit, factorize, prepare
from .style_beta_axes import labels
from .style_beta_coupling import whiten


def residual_axes(q, extra, sequential=False):
    """Return conditional columns on the common 30-industry inner product."""
    n = q.shape[1]
    r = extra - q @ (q.transpose(0, 2, 1) @ extra / n)
    if sequential:
        v, u = np.linalg.qr(r, mode="reduced")
        norm = u.diagonal(axis1=1, axis2=2)
        if np.min(abs(norm)) < 1e-6:
            raise ValueError("degenerate residual")
        v = v * np.sign(norm)[:, None] * np.sqrt(n)
    else:
        v, _ = whiten(r)
    extended = np.concatenate((q, v), axis=2)
    if (
        abs(
            extended.transpose(0, 2, 1) @ extended / n - np.eye(extended.shape[2])
        ).max()
        > 1e-10
    ):
        raise ValueError("orthogonality")
    return v, (r * r).mean(1)


def balanced_orders(seed, count):
    rng = np.random.default_rng(seed)
    start = np.arange(10)
    orders = []
    for _ in range(count):
        orders.extend(tuple(int(j) for j in np.roll(start, i)) for i in range(10))
        start = rng.permutation(10)
    if len(orders) != len(set(orders)):
        raise ValueError("duplicate order")
    return orders


def permutations_n(matrix, seed):
    for key, orders in [
        ("J5", permutations(matrix["five"])),
        ("J10", balanced_orders(seed, matrix["ten_rotations"])),
    ]:
        for j, order in enumerate(orders):
            yield key + f"_{j:03d}", order


def complement(case):
    return [i for i in range(10) if i not in case]


class StateBank:
    """Group equal GP availability patterns. All ranks are contemporaneous."""

    def __init__(self, signal, old):
        self.shape = signal.shape[:2]
        ok = np.isfinite(old).all(2)
        if not np.array_equal(ok, np.isfinite(old).any(2)):
            raise ValueError("inconsistent historical state masks")
        u, v = np.unique(np.isfinite(signal[ok]), axis=0, return_inverse=True)
        a, b = np.where(ok)
        self.groups = []
        for i, mask in enumerate(u):
            t, p = a[v.ravel() == i], b[v.ravel() == i]
            ts, ids = np.unique(t, return_inverse=True)
            g = self.ranked(signal[t, p][:, mask, None])[:, :, 0]
            self.groups.append((mask, t, p, ts, ids, g))

    @staticmethod
    def ranked(v):
        a = rankdata(v, axis=1)
        a -= a.mean(1, keepdims=True)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def state(self, z, project=None):
        result = np.full((*self.shape, z.shape[-1]), np.nan)
        for mask, t, p, ts, ids, g in self.groups:
            q = self.ranked(z[ts][:, mask])
            if project is not None:
                h = self.ranked(project[ts][:, mask])
                q = q @ (np.linalg.pinv(q, rcond=1e-12) @ h)
            result[t, p] = np.einsum("bi,bik->bk", g, q[ids])
        return result


class Forecast:
    def __init__(self, z, y, signal, state, targets, ages, strength):
        if y.shape != (35, 30) or z.shape != (100, 30, 10) or not np.isfinite(y).all():
            raise ValueError("35 settled label rows only")
        self.z, self.y, self.state = z, y, state
        self.targets, self.ages, self.strength = targets, ages, strength
        self.bank = StateBank(signal, state)
        np.testing.assert_allclose(
            self.bank.state(z), state, rtol=0, atol=1e-12, equal_nan=True
        )
        self.pin = np.linalg.pinv(z, rcond=1e-12)
        self.pred, self.params, self.log, self.checks = {}, {}, [], []
        self.sequence = []
        self.full, _ = whiten(z)

    def fit(
        self,
        key,
        basis,
        state,
        temp=None,
        frozen=None,
        calibrate=False,
        aux=None,
        rescale=False,
    ):
        """Return age x loss x month x native coefficient. Frozen axes have zero free slope."""
        targets, ages = self.targets, self.ages
        k = basis.shape[-1]
        b = labels(basis, self.y)[TR]
        mu, sd = b.mean(0), b.std(0)
        if sd.min() <= 1e-12:
            raise ValueError("zero scale")
        if temp is None:
            temp = np.linalg.norm(sd)
        raw = np.broadcast_to(mu, (100, k))
        preds, pars = [], []
        fixed = 0 if frozen is None else frozen.shape[-1]
        for j, age in enumerate(ages):
            if not calibrate:
                x = prepare(state, age)
                if aux is not None:
                    ax = prepare(aux, age)
                    more = np.repeat(ax.reshape(100, -1, 1), k, axis=2)
                    x = np.concatenate((x, more), axis=1)
                    if rescale:
                        x /= np.sqrt(1 + ax.shape[-1])
                coord, root = factorize(x)
                if fixed:
                    coord[:, :, :fixed] = 0.0
            pp, aa = [], []
            for h, goal in enumerate(targets):
                base = raw.copy()
                if fixed:
                    base[:, :fixed] = frozen[j, h]
                if calibrate:
                    coord = base[:, None, :]
                scale = np.eye(k) if calibrate else np.diag(sd)
                if h == 0 or fixed:
                    obj = CompactFit(coord, basis, self.y, base, temp, scale)
                p, w, info = obj.solve(goal, self.strength * k)
                p = base + p @ scale.T
                if fixed and not calibrate:
                    np.testing.assert_allclose(
                        p[:, :fixed], base[:, :fixed], atol=1e-12, rtol=0
                    )
                if calibrate:
                    rep = np.zeros((32, k))
                    rep[0] = w[0]
                else:
                    rep = np.einsum("kij,jk->ik", root, w)
                pp.append(p)
                aa.append(np.pad(rep, ((0, 0), (0, 10 - k))))
                self.log.append(
                    (
                        key,
                        goal,
                        age,
                        k,
                        fixed,
                        info["grad"],
                        info["objective"],
                        info["steps"],
                        temp,
                    )
                )
            preds.append(np.stack(pp))
            pars.append(np.stack(aa))
        full = np.stack(preds)
        if key in self.pred:
            raise ValueError("duplicate key")
        self.params[key] = np.stack(pars)
        self.pred[key] = np.einsum(
            "tki,bti->btk", self.pin[36:] @ basis[36:], full.mean(0)[:, 36:]
        )
        return full, temp

    def verify(self, tag, old, ex, full):
        w = old.mean(0)[:, 36:]
        k = w.shape[-1]
        score = np.einsum("tnk,ptk->ptn", ex[36:, :, :k], w)
        aug = np.pad(w, ((0, 0), (0, 0), (0, 10 - k)))
        zero = np.einsum("tnk,ptk->ptn", ex[36:], aug)
        q = full[36:]
        synced = np.einsum("tnk,ptk->ptn", q, np.einsum("tnk,ptn->ptk", q, score) / 30)
        naive = np.einsum("tnk,ptk->ptn", q, aug)
        rank = lambda u: np.argsort(-u, axis=-1, kind="stable").argsort(axis=-1)
        order = rank(score)
        err = max(abs(zero - score).max(), abs(synced - score).max())
        if (
            err >= 1e-10
            or not np.array_equal(rank(zero), order)
            or not np.array_equal(rank(synced), order)
        ):
            raise ArithmeticError("failed N1")
        self.checks.append(
            (
                tag,
                err,
                len(w) * 64,
                float(((order < 5) == (rank(naive) < 5)).all(2).mean()),
            )
        )

    def main(self, omitted):
        z = self.z
        q = self.full
        self.fit("O0", z, self.state)
        self.fit("ZCA", q, self.bank.state(q))
        self.fit("project", z, self.bank.state(q, z))
        for case, add in omitted.items():
            keep = complement(add)
            v = z[:, :, keep]
            u, _ = whiten(v)
            new, _ = residual_axes(u, z[:, :, add])
            states = self.bank.state(new)
            self.fit(case + "P0", v, self.bank.state(u, v))
            for arm, basis, so in [
                ("R", v, self.state[:, :, keep]),
                ("W", u, self.bank.state(u)),
            ]:
                tag = case + arm
                old, temp = self.fit(tag + "0", basis, so)
                ex = np.concatenate((basis, new), axis=2)
                self.verify(tag, old, ex, q[:, :, keep + add])
                st = np.concatenate((so, states), axis=2)
                self.fit(tag + "2", ex, st, temp, old)
                self.fit(tag + "3", basis, so, temp, aux=self.state[:, :, add])
                self.fit(
                    tag + "3s", basis, so, temp, aux=self.state[:, :, add], rescale=True
                )
                self.fit(tag + "4", basis, so, temp, old, calibrate=True)
                self.fit(tag + "5", ex, st, temp)

    def order_pairs(self):
        for i, j in combinations(range(10), 2):
            kept = complement([i, j])
            u, _ = whiten(self.z[:, :, kept])
            so = self.bank.state(u)
            base, temp = self.fit(f"B_{i}{j}", u, so)
            for a, b in ((i, j), (j, i)):
                v, _ = residual_axes(u, self.z[:, :, [a, b]], True)
                ex = np.concatenate((u, v), axis=2)
                st = np.concatenate((so, self.bank.state(v)), axis=2)
                step, _ = self.fit(f"M_{a}{b}", ex[:, :, :9], st[:, :, :9], temp, base)
                self.fit(f"S_{a}{b}", ex, st, temp, step)
                self.fit(f"J_{a}{b}", ex, st, temp)
                self.sequence.extend(
                    [(f"{mode}_{a}{b}", mode, str(a) + str(b)) for mode in ["S", "J"]]
                )
                fixed_score = self.pred["O0"]
                original = np.einsum("tij,ptj->pti", self.z[36:], fixed_score)
                back = np.einsum(
                    "tij,ptj->pti",
                    ex[36:],
                    np.einsum("tij,pti->ptj", ex[36:], original) / 30,
                )
                err = abs(original - back).max()
                assert err < 1e-10
                np.testing.assert_array_equal(
                    np.argsort(original, 2), np.argsort(back, 2)
                )
                self.checks.append((f"J_{a}{b}", err, len(original) * 64, 1.0))

    def more(self, matrix, seed):
        for key, order in permutations_n(matrix, seed):
            keep = complement(order)
            if keep:
                old, _ = whiten(self.z[:, :, keep])
                temp = np.linalg.norm(labels(old, self.y)[TR].std(0))
            else:
                old = self.z[:, :, :0]
                temp = np.linalg.norm(labels(self.full, self.y)[TR].std(0))
            new, _ = residual_axes(old, self.z[:, :, order], True)
            ex = np.concatenate((old, new), axis=2)
            self.fit(key, ex, self.bank.state(ex), temp)
            self.sequence.append((key, key.split("_")[0], "".join(map(str, order))))
            if not keep:
                perm, _ = whiten(self.z[:, :, order])
                np.testing.assert_allclose(
                    perm, self.full[:, :, order], atol=2e-11, rtol=0
                )


def run_pool(signal, state, z, y, targets, ages, matrix, seed, short=False):
    item = Forecast(z, y, signal, state, targets, ages, matrix["slope_penalty"])
    item.main(matrix["omitted"])
    if not short:
        item.order_pairs()
        item.more(matrix, seed)
    return item.pred, item.params, item.log, item.checks, item.sequence
