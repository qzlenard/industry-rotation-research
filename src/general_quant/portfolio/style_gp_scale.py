"""Matched market Beta comparisons for multiple simultaneous GP breadth paths."""

import numpy as np
from .beta_sleeve import baskets
from .style_beta_matching import best, ExposureSet, basket_risk


def match_month(scores, beta, cov, prior, pairs, width):
    """Only contemporaneous scores, raw active Beta and settled covariance enter."""
    m, p, n = scores.shape
    if (
        beta.shape != (n,)
        or not np.isfinite(scores).all()
        or not np.isfinite(beta).all()
        or prior <= 0
    ):
        raise ValueError("invalid month")
    ids = baskets(n)
    te = basket_risk(ids, cov)
    base = sum(beta[h] for h in ids.T) / 5
    order = np.argsort(-scores, axis=2, kind="stable")
    if (np.diff(np.take_along_axis(scores, order, axis=2), axis=2) == 0).any():
        raise ValueError("ambiguous scores")
    pure = np.sort(order[:, :, :5], axis=2)
    code = np.power(n, np.arange(4, -1, -1, dtype=np.int64))
    orig = np.searchsorted(ids @ code, pure @ code)
    np.testing.assert_array_equal(ids[orig], pure)
    budget = min(float(prior), float(te[orig].min()))
    groups = []
    for mix in (False, True):
        ok = te >= budget - 1.0e-13 if mix else np.ones(len(ids), bool)
        scale = np.minimum(1.0, budget / te) if mix else np.ones(len(ids))
        exposure = base * scale
        allowed = ExposureSet(exposure[:, None], ok, [width])
        index = np.empty((len(pairs), 2, p), dtype=int)
        records = np.empty((len(pairs), p, 4))
        for h, (i, j) in enumerate(pairs):
            mid = (exposure[orig[i]] + exposure[orig[j]]) / 2
            for k, center in enumerate(mid):
                valid, delta = allowed.query([center])
                index[h, 0, k] = best(scores[i, k], ids, valid)
                index[h, 1, k] = best(scores[j, k], ids, valid)
                records[h, k, :3] = len(valid), center, delta[0]
            err = abs(exposure[index[h]] - (mid + records[h, :, 2])).max(0)
            assert err.max() <= width + 1.0e-10
            records[h, :, 3] = err
        pos = np.concatenate([orig, index.reshape(-1, p)])
        groups.append((ids[pos].astype("uint8"), scale[pos], records))
    return budget, groups
