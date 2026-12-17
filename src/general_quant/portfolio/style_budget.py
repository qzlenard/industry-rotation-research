"""Long-only top-five sleeves scaled towards an equal-weight benchmark."""

import numpy as np


def match_active(weights, covariance):
    """Weights [date, model, industry], monthly covariance [date, industry, industry]."""
    base = 1 / weights.shape[-1]
    diff = weights - base
    var = np.einsum("tmi,tij,tmj->tm", diff, covariance, diff)
    if not np.all(np.isfinite(var) & (var > 1e-15)):
        raise ValueError("degenerate active risk")
    raw = np.sqrt(12 * var)
    scale = raw.min(axis=1, keepdims=True) / raw
    target = base + scale[..., None] * diff
    risk = np.sqrt(
        12 * np.einsum("tmi,tij,tmj->tm", target - base, covariance, target - base)
    )
    np.testing.assert_allclose(risk, scale * raw, atol=1e-12)
    np.testing.assert_allclose(target.sum(axis=-1), 1)
    if target.min() < -1e-12 or scale.max() > 1:
        raise ValueError("long-only limit")
    return target, scale, raw, risk
