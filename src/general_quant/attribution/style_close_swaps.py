"""Historical incremental costs and frequency-matched randomizations of proposal dates."""

import numpy as np
from general_quant.portfolio.style_weight_frontier import positions


def swap_label(base, proposed, y):
    w = positions(base, 1.0)
    q = positions(proposed, 1.0)
    after = w * (1 + y)
    prior = np.zeros_like(w)
    prior[1:] = after[:-1] / after[:-1].sum(1, keepdims=True)
    return np.sum((q - w) * y, axis=1) * 1.0e4 - 10 * (
        abs(q - prior).sum(1) - abs(w - prior).sum(1)
    )


def timing_null(base, swap, y, possible, actions, priority):
    """Matched count, eligible dates only, reprice drift for every simulated action sequence."""
    states = np.stack([base, swap])
    realised = states * (1 + y[None])
    drift = realised / realised.sum(2, keepdims=True)
    before = np.zeros_like(drift)
    before[:, 1:] = drift[:, :-1]
    gross = np.einsum("rti,ti->rt", states, y) * 1.0e4
    payoff = gross[None] - 10 * abs(states[None] - before[:, None]).sum(-1)
    order = np.argsort(np.where(possible[None], priority, 2.0), axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    plan = np.vstack([actions, rank < int(actions.sum())]).astype(int)
    assert (plan.sum(1) == actions.sum()).all() and not plan[:, ~possible].any()
    lag = np.zeros_like(plan)
    lag[:, 1:] = plan[:, :-1]
    price = payoff[lag, plan, np.arange(len(y))]
    return price.mean(1)
