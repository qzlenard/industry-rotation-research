"""Equal-weight five-industry selection with shared ex-ante exposure targets."""

import numpy as np
from scipy.spatial import cKDTree
from .beta_sleeve import baskets

TOL = 1.0e-10


def basket_risk(ids, cov):
    """Annual active volatility against the equal-weight index for every basket."""
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
        raise ValueError("invalid covariance")
    v = cov - cov.mean(0) - cov.mean(1)[:, None] + cov.mean()
    total = sum(v[i, i] for i in ids.T)
    for j, u in enumerate(ids.T):
        for k in range(j):
            total += 2 * v[u, ids[:, k]]
    if total.min() <= 1.0e-13:
        raise ValueError("nonpositive active variance")
    return np.sqrt(12 * total) / 5


class ExposureSet:
    """Exact range search. Only a missing midpoint is allowed to move."""

    def __init__(self, matrix, eligible, widths):
        self.ids = np.flatnonzero(eligible)
        if len(self.ids) == 0 or min(widths) <= 0:
            raise ValueError("no admissible portfolios or invalid widths")
        self.width = np.asarray(widths)
        self.grid = matrix[self.ids, : len(widths)] / self.width
        if len(widths) == 1:
            self.order = self.grid[:, 0].argsort(kind="stable")
            self.sorted = self.grid[self.order, 0]
            self.tree = None
        else:
            self.tree = cKDTree(self.grid, leafsize=48)

    def query(self, target):
        u = np.asarray(target[: len(self.width)]) / self.width

        def find(x):
            if self.tree is not None:
                return np.asarray(
                    self.tree.query_ball_point(x, 1 + TOL, p=np.inf), dtype=int
                )
            a = np.searchsorted(self.sorted, x[0] - (1 + TOL))
            b = np.searchsorted(self.sorted, x[0] + (1 + TOL), side="right")
            return self.order[a:b]

        hits = find(u)
        delta = np.zeros(3)
        if not len(hits):
            j = np.abs(self.grid - u).max(1).argmin()
            delta[: len(u)] = (self.grid[j] - u) * self.width
            hits = find(self.grid[j])
        return self.ids[hits], delta


def best(scores, combos, allowed):
    """Break exact score ties by the lexicographically smallest basket."""
    q = combos[allowed]
    sums = sum(scores[col] for col in q.T)
    return allowed[sums == sums.max()].min()


def select_month(scores, exposure, covariance, prior, matrix):
    """No outcome data. Return B0 and both sides of all controlled comparisons."""
    models = matrix["models"]
    m, paths, n = scores.shape
    if (
        m != len(models)
        or n < 6
        or exposure.shape != (n, 3)
        or prior <= 0
        or not np.isfinite(scores).all()
        or not np.isfinite(exposure).all()
    ):
        raise ValueError("invalid signal month")
    ids = baskets(n)
    k = 5
    te = basket_risk(ids, covariance)
    raw = sum(exposure[col] for col in ids.T) / k
    ranked = np.argsort(-scores, axis=-1, kind="stable")
    if (np.diff(np.take_along_axis(scores, ranked, axis=-1), axis=-1) == 0).any():
        raise ValueError("ambiguous score ties in B0")
    chosen = np.sort(ranked[:, :, :k], axis=2)
    code = np.power(n, np.arange(4, -1, -1, dtype=np.int64))
    origin = np.searchsorted(ids @ code, chosen @ code)
    np.testing.assert_array_equal(ids[origin], chosen)
    cap = min(float(prior), te[origin].min())
    answer = []
    for route in matrix["routes"]:
        pure = route == "P0"
        valid = np.ones(len(te), dtype=bool) if pure else te >= cap - 1.0e-13
        fraction = np.ones(len(te)) if pure else np.minimum(1.0, cap / te)
        expo = raw * fraction[:, None]
        picks = list(origin)
        details = []
        for method, dims in [("B3", 1), ("B4", 3)]:
            universe = ExposureSet(expo, valid, matrix["half_width"][:dims])
            for l, r in matrix["pairs"]:
                i, j = models.index(l), models.index(r)
                left, right = expo[origin[i]], expo[origin[j]]
                refs = {"left": left, "right": right, "mid": (left + right) / 2}
                for anchor in matrix["anchors"]:
                    targets = refs[anchor]
                    win = np.empty((2, paths), dtype=int)
                    counts = np.empty(paths, dtype=int)
                    move = np.empty((paths, 3))
                    for p, target in enumerate(targets):
                        allowed, move[p] = universe.query(target)
                        counts[p] = len(allowed)
                        win[0, p] = best(scores[i, p], ids, allowed)
                        win[1, p] = best(scores[j, p], ids, allowed)
                    if anchor != "mid":
                        assert not np.any(move)
                        side = int(anchor == "right")
                        np.testing.assert_array_equal(win[side], origin[[i, j][side]])
                    error = np.abs(expo[win] - (targets + move)[None])
                    assert np.all(error[:, :, :dims] <= universe.width + 1.0e-11)
                    picks.extend(win)
                    details.append(
                        np.column_stack([counts, targets, move, error.max(0)])
                    )
        picks = np.stack(picks)
        answer.append(
            (
                ids[picks].astype("uint8"),
                fraction[picks],
                np.stack(details),
                int(valid.sum()),
            )
        )
    return cap, answer
