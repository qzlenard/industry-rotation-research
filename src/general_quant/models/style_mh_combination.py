"""Fixed pooling of equally penalized marginal-return and winner-exposure targets."""

import numpy as np
from .style_weight_objects import dual, loss_labels
from .style_gp_growth import standardize

BETA = [0, 9]


def combine_labels(m, h, scale):
    if m.shape != h.shape or m.shape[-1] != 10 or scale <= 0:
        raise ValueError("expected ten aligned directions")
    winner = scale * h
    joint = winner.copy()
    joint[..., BETA] = m[..., BETA]
    reverse = m.copy()
    reverse[..., BETA] = winner[..., BETA]
    return np.stack([m, winner, 0.5 * (m + winner), joint, reverse])


def fit_targets(states, slots, years, panel, train, test, refs):
    """One metric and penalty per path. Only the response changes across five right hand sides."""
    if test[0] - train[-1] != 2 or years.max() > 2017 or train[0] != 3:
        raise ValueError("incorrect label embargo or GP vintage")
    n = len(train)
    b = panel["b"][train]
    avg, sd = b.mean(0), b.std(0)
    g, m, h, c = loss_labels(
        panel["z"][train], b, panel["y"][train], panel["eligible"][train]
    )
    rhs = combine_labels(m, h, c) - g @ avg
    out = np.empty((5, 2, 3, len(test), 4, 10))
    diagnostics = np.empty((2, 3, 4, 3))
    for a in range(2):
        for j in range(4):
            raw = states[a, (np.r_[train, test] - j)[:, None], slots]
            x, keep = standardize(raw, train, years, True)
            u = np.ascontiguousarray((x * sd).transpose(2, 0, 1))
            design = u[:, :n]
            delta, penalty, edf = dual(
                design @ design.transpose(0, 2, 1),
                u[:, n:] @ design.transpose(0, 2, 1),
                g,
                rhs,
                refs[a, :, j],
            )
            out[:, a, :, :, j] = avg + delta.transpose(1, 0, 2, 3)
            diagnostics[a, :, j] = np.column_stack(
                [penalty, edf, np.repeat(keep.all(1).sum(), 3)]
            )
    return out, diagnostics, c


def projected(m, h, z):
    """Express P_beta s_M + (I-P_beta) s_H in the original coefficient coordinates."""
    if (
        m.shape != h.shape
        or m.ndim != 5
        or m.shape[2:] != (len(z), 4, 10)
        or z.shape[1:] != (30, 10)
    ):
        raise ValueError("unaligned forecast grid")
    pair = z[:, :, BETA]
    if np.linalg.matrix_rank(pair).min() != 2:
        raise ValueError("degenerate Beta span")
    projection = np.linalg.pinv(pair) @ z
    change = np.einsum("tjk,aptlk->aptlj", projection, m - h)
    left = h.copy()
    right = m.copy()
    left[..., BETA] += change
    right[..., BETA] -= change
    return left, right
