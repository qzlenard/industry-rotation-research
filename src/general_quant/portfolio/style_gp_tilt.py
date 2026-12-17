"""Choose five names under two fixed, jointly binding exposure bands."""

import numpy as np
from .beta_sleeve import baskets
from .style_beta_matching import best, ExposureSet, basket_risk


def select(scores, features, cov, prior, widths, overlay_count):
    n, paths, assets = scores.shape
    if not np.isfinite(scores).all() or prior <= 0 or features.shape != (assets, 2):
        raise ValueError("Invalid inputs")
    ids = baskets(assets)
    te = basket_risk(ids, cov)
    levels = sum(features[h] for h in ids.T) / 5
    top = np.sort(np.argsort(-scores, axis=2, kind="stable")[:, :, :5], axis=2)
    code = assets ** np.arange(4, -1, -1, dtype=np.int64)
    origin = np.searchsorted(ids @ code, top @ code)
    np.testing.assert_array_equal(ids[origin], top)
    budget = min(float(prior), float(te[origin].min()))
    results = []
    for mix in (False, True):
        ok = (te >= budget - 1.0e-13) if mix else np.ones(len(te), bool)
        scale = np.minimum(1.0, budget / te) if mix else np.ones_like(te)
        expo = levels * scale[:, None]
        permitted = ExposureSet(expo, ok, widths)
        chosen = np.zeros((overlay_count, paths), dtype=int)
        count = np.zeros(paths, dtype=int)
        anchors = expo[origin[0]]
        for j, level in enumerate(anchors):
            pool, move = permitted.query(level)
            assert not np.any(move) and origin[0, j] in pool
            count[j] = len(pool)
            for h in range(overlay_count):
                chosen[h, j] = best(scores[2 + h, j], ids, pool)
        assert np.all(abs(expo[chosen] - anchors) <= np.asarray(widths) + 1.0e-10)
        allix = np.concatenate([origin, chosen])
        results.append((ids[allix].astype("uint8"), scale[allix], count))
    return budget, results
