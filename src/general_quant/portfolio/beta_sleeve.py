"""Exact equal-weight five-industry optimization under an active beta cap."""

from itertools import combinations
from functools import lru_cache
import numpy as np
from general_quant.attribution.style_opportunity import top_weights


@lru_cache(maxsize=2)
def baskets(n):
    return np.array(list(combinations(range(n), 5)), dtype=np.int16)


def capped_five(scores, beta, cap):
    if scores.shape != beta.shape or not np.isfinite(beta).all() or cap < 0:
        raise ValueError("invalid beta cap inputs")
    base = top_weights(scores)
    active = beta - beta.mean(1, keepdims=True)
    combos = baskets(scores.shape[1])
    for i in np.flatnonzero(abs((base * active).sum(1)) > cap):

        def total(x, ids):
            return sum(x[col] for col in ids.T)

        feasible = combos[abs(total(active[i], combos)) <= 5 * cap]
        if not len(feasible):
            raise ValueError("cannot match beta with five industries")
        best = feasible[total(scores[i], feasible).argmax()]
        base[i] = 0
        base[i, best] = 0.2
    if (abs((base * active).sum(1)) > cap + 1e-12).any():
        raise ValueError("beta cap violation")
    return base


def common_budget(w, cov, ceiling):
    from general_quant.portfolio.style_budget import match_active

    _, _, initial, _ = match_active(w, cov)
    target = np.minimum(ceiling, initial.min(1))
    ratio = target[:, None] / initial
    base = 1 / w.shape[-1]
    mixed = base + (w - base) * ratio[..., None]
    check = np.sqrt(12 * np.einsum("tmi,tij,tmj->tm", mixed - base, cov, mixed - base))
    np.testing.assert_allclose(
        check, target[:, None] * np.ones_like(ratio), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(mixed.sum(2), 1)
    assert mixed.min() >= -1e-12 and ratio.max() <= 1.0
    return mixed, ratio, initial, check
