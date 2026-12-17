"""Deterministic calendar decomposition of the cross-draw mean rank IC."""

import numpy as np
from scipy.stats import rankdata


def unit(v):
    rank = rankdata(v, axis=-1)
    rank -= rank.mean(-1, keepdims=True)
    norm = np.linalg.norm(rank, axis=-1, keepdims=True)
    if np.min(norm) < 1.0e-12:
        raise ValueError("constant rank")
    return rank / norm


def profile(score, labels):
    r = unit(score)
    consensus = r.mean(0)
    length = np.linalg.norm(consensus, axis=1)
    if length.min() < 1.0e-12:
        raise ValueError("undefined consensus")
    align = (consensus * unit(labels)).sum(1) / length
    np.testing.assert_allclose(
        length * align, (r * unit(labels)).sum(2).mean(0), rtol=0, atol=1.0e-12
    )
    return length, align


def split_agreement(current, anchor):
    a, c = current
    ref, prior = anchor
    diff = a * c - ref * prior
    agreement = (a - ref) * (c + prior) * 0.5
    alignment = (c - prior) * (a + ref) * 0.5
    np.testing.assert_allclose(diff, agreement + alignment, rtol=0, atol=1.0e-12)
    return dict(
        length=a,
        alignment=c,
        ic=a * c,
        change=diff,
        agreement_effect=agreement,
        alignment_effect=alignment,
    )
