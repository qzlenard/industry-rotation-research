"""Long-only basket proposals independent of the forward labels."""

import numpy as np


def five(s):
    return np.sort(np.argsort(-s, axis=1, kind="stable")[:, :5], axis=1)


def proposals(h, m, res, seed):
    if h.shape != m.shape or h.shape != res.shape or h.shape[1] != 30:
        raise ValueError("misaligned score")
    n = len(h)
    i = np.arange(n)
    oh = np.argsort(-h, axis=1, kind="stable")
    om = np.argsort(-m, axis=1, kind="stable")
    base = oh[:, :5]
    match = base[:, :, None] == om[:, None, :5]
    good = match.sum((1, 2)) < 5
    j = 4 - np.argmax(~match.any(2)[:, ::-1], axis=1)
    k = np.argmax(~match.any(1), axis=1)
    old = base[i, j]
    new = np.where(good, om[i, k], old)
    swap = base.copy()
    swap[i, j] = new
    delta = lambda v: v[i, new] - v[i, old]
    features = np.stack([delta(h), delta(m), delta(res), 5 - match.sum((1, 2))], axis=1)
    gen = np.random.default_rng(seed)
    random = base.copy()
    random[i, gen.integers(3, 5, n)] = oh[i, gen.integers(5, 10, n)]
    candidates = oh[:, 3:8]
    rank = np.argsort(-(h + res)[i[:, None], candidates], axis=1, kind="stable")
    revised = oh.copy()
    revised[:, 3:8] = np.take_along_axis(candidates, rank, axis=1)
    score = h.copy()
    score[i[:, None], revised] = h[i[:, None], oh]
    np.testing.assert_array_equal(five(score), np.sort(revised[:, :5], axis=1))
    return (
        np.sort(base, axis=1),
        np.sort(swap, axis=1),
        np.sort(random, axis=1),
        good,
        features,
        score,
    )
