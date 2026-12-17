"""Deterministic top-down family selection. Slot IDs refer to the archived first-vintage dictionary."""

import numpy as np
from .style_admission_geometry import undirected

PARTS = {
    "intake": ["J2B", "J2C", "J2N", "J2H", "J3", "J4", "J5", "J6"],
    "state": ["J13", "J14", "J15"],
    "family": ["J9", "J10", "J11", "trim", "pca", "competition", "lineage"],
    "extra": [
        "novelty",
        "residual",
        "projection",
        "gamma25",
        "gamma75",
        "gamma100",
        "old9",
        "old10",
        "old11",
    ],
    "caps": [f"J{j}_{n}" for n in (2, 4, 8, 16) for j in (9, 10, 11)],
}


def subset(group, priority, limit=1):
    eligible = np.where(group >= 0)[0]
    ids = eligible[np.lexsort((priority[eligible], group[eligible]))]
    k = group[ids]
    first = np.r_[True, k[1:] != k[:-1]]
    pos = np.arange(len(ids))
    return ids[(pos - np.maximum.accumulate(pos * first)) < limit]


def incremental(g, prior, fresh, eligible, priority):
    blocked = np.zeros(len(eligible), bool)
    blocked[prior] = True
    blocked[g[prior].indices] = True
    new = []
    for i in fresh[np.argsort(priority[fresh])]:
        if eligible[i] and not blocked[i]:
            new.append(i)
            blocked[g.indices[g.indptr[i] : g.indptr[i + 1]]] = True
    return np.r_[prior, np.array(new, dtype=int)]


def inherited(previous, current):
    # Split a parent's mass among its children. Cap each merged child at one vote.
    w = np.ones(len(current))
    if previous is not None:
        v = current[: len(previous)]
        ok = (v >= 0) & (previous >= 0)
        shared = np.unique(np.column_stack([previous[ok], v[ok]]), axis=0)
        a, b = shared.T
        x = np.bincount(b, weights=1 / np.bincount(a)[a], minlength=len(current))
        w[x > 0] = np.minimum(1.0, x[x > 0])
    return np.sqrt(w[current.clip(0)])


def annual_lists(data, birth, old, seed):
    reps = {}
    initial = [r[birth[r] <= 2017] for r in old]
    add = [[] for _ in range(24)]
    present = [[] for _ in range(24)]
    drop = [[] for _ in range(24)]
    retained = [np.empty(0, int) for _ in range(24)]
    for year in range(2020, 2027):
        ok = data[f"ok{year}"]
        raw = data[f"raw{year}"]
        n = len(ok)
        g = undirected(n, [data[f"{k}{year}"] for k in ("row", "col", "corr")])
        fresh = np.flatnonzero(birth == year - 2)
        assert fresh.max() < n
        for draw in range(24):
            rng = np.random.default_rng([seed, year, draw, 4])
            u = rng.random(n)
            base = old[draw][birth[old[draw]] <= year - 2]
            add[draw].extend(data[f"extra{year}"][draw])
            present[draw].extend(data[f"held{year}"][draw])
            drop[draw].extend(data[f"remove{year}"][draw])
            a = np.array(add[draw])
            h = np.array(present[draw])
            b = np.r_[base[~np.isin(base, drop[draw])], a]
            assert len(b) == len(base) == len(np.unique(b))
            initial[draw] = incremental(g, initial[draw], fresh, ok, u)
            stable = u.copy()
            stable[retained[draw]] -= 1.0
            retained[draw] = subset(raw, stable)
            one = subset(raw, u)
            if year == 2020:
                np.testing.assert_array_equal(retained[draw], one)
            cases = dict(
                J2B=b,
                J2C=np.r_[base, a],
                J2N=np.r_[base, a[~h]],
                J2H=np.r_[base, a[h]],
                J3=initial[draw],
                J4=one,
                J5=retained[draw],
                J6=data[f"center{year}"],
                J13=subset(data[f"joint{year}"], u),
                J15=subset(data[f"both{year}"], u),
                Y2=base,
            )
            for k in range(10):
                cases[f"axis{k}"] = subset(data[f"axis{k}{year}"], u)
            for cap in [2, 4, 8, 16]:
                cases[f"cap{cap}"] = subset(raw, u, cap)
            for arm, arr in cases.items():
                assert len(arr) == len(np.unique(arr)) and birth[arr].max() <= year - 2
                reps[f"{arm}_{year}_{draw}"] = np.array(arr, dtype=np.int32)
    return reps
