"""Build a label-free GP snapshot and a reproducible artificial market.

Industry identifiers, shocks and signal fields are entirely synthetic.
The calendar is a sequence of weekdays, not an exchange calendar.
"""

import numpy as np
import pandas as pd
from general_quant.factors.genetic_mining.panel import PanelSnapshot
from general_quant.factors.genetic_mining.terminals import RAW_TERMINALS
from general_quant.factors.genetic_mining.paired_proposals import (
    distinct,
    evaluate_nodes,
    fitness,
    paired_search,
    proposals,
    unit_ranks,
)

TERMS = "open high low close preclose daily_return overnight_return intraday_return amplitude volume turnover turnover_free_float amount".split()


def standard(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def market(seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", "2026-06-02").as_unit("ns")
    month = pd.period_range("2012-01", periods=172, freq="M")
    ix = dates.searchsorted(month.to_timestamp(how="end"), side="right") - 1
    n = len(dates)
    beta = rng.uniform(0.55, 1.45, 30)
    size = rng.normal(size=30)
    shock = rng.normal(0.00015, 0.008, (n, 1))
    logret = shock * beta + rng.normal(0, 0.012, (n, 30))
    close = 100 * np.exp(np.cumsum(logret, axis=0))
    pre = np.vstack([np.full(30, 100.0), close[:-1]])
    op = pre * np.exp(0.2 * logret + rng.normal(0, 0.003, close.shape))
    hi = np.maximum(op, close) * np.exp(abs(rng.normal(0, 0.005, close.shape)))
    lo = np.minimum(op, close) * np.exp(-abs(rng.normal(0, 0.005, close.shape)))
    turn = np.exp(-4 + rng.normal(0, 0.4, close.shape) + 10 * abs(logret))
    volume = 1e6 * turn * np.exp(size)
    raw = dict(
        open=op,
        high=hi,
        low=lo,
        close=close,
        preclose=pre,
        daily_return=close / pre - 1,
        overnight_return=op / pre - 1,
        intraday_return=close / op - 1,
        amplitude=(hi - lo) / pre,
        volume=volume,
        turnover=turn,
        turnover_free_float=turn * 1.25,
        amount=close * volume,
    )
    # Realization starts after the signal and ends at the following execution.
    end = np.r_[ix[1:] + 1, dates.searchsorted("2026-06-01")]
    y = close[end] / close[ix + 1] - 1
    t = ix[72:]
    phys = beta + rng.normal(0, 0.06, (100, 30))
    variance = np.stack([logret[j - 59 : j + 1].std(axis=0) for j in t])
    z = standard(
        np.stack(
            [
                beta + rng.normal(0, 0.1, phys.shape),
                close[t] / close[t - 120] - 1,
                1 - close[t] / close[t - 20],
                variance,
                turn[t],
                *rng.normal(size=(3, 100, 30)),
                size + rng.normal(0, 0.1, phys.shape),
                phys,
            ],
            axis=2,
        )
    )
    meta = dict(
        z=z,
        physical=phys,
        returns=y[72:],
        decision=dates.values[t],
        execution=dates.values[t + 1],
        available=dates.values[end[72:]],
        feature_asof=dates.values[t],
        discovery_end=dates.values[end[69]],
    )
    if not end[69] < ix[72] or len(t) != 100:
        raise ValueError("invalid discovery calendar")
    return dates.values, ix, raw, y[:70], meta


def snapshot(dates, ix, raw, length):
    stop = ix[length - 1] + 1
    shape = length, 30
    return PanelSnapshot(
        snapshot_id="synthetic",
        dates=dates[:stop],
        industries=tuple(f"I{i:02}" for i in range(30)),
        signal_indices=ix[:length],
        daily_values={k: raw[k][:stop] for k in TERMS},
        global_values={},
        eligibility=np.ones(shape, bool),
        forward_returns=np.full(shape, np.nan),
        return_available_at=np.full(shape, np.datetime64("NaT", "ns")),
        terminal_specs={k: RAW_TERMINALS[k] for k in sorted(TERMS)},
        lineage={},
    )


def build_demo(protocol):
    dates, ix, raw, y, meta = market(protocol["market_seed"])
    discovery = snapshot(dates, ix, raw, 70)
    terms = discovery.terminal_specs
    cfg = protocol["search"]
    seed = protocol["search_seed"]
    # Same initial population and same number of evaluated proposals on both sides.
    idx = np.arange(70)
    selected, history = paired_search(discovery, terms, seed, idx, y, cfg, 24)
    _, pool = proposals(discovery, terms, seed + 11211, cfg, 2500)
    pool = pool[:256]
    values = evaluate_nodes(discovery, pool, idx)
    fit, _, _ = fitness(values, y, cfg["min_ic_months"])
    ok = np.flatnonzero(fit >= 0)
    # C uses only feature availability and diversity, never an ordering by returns.
    for name, order in [
        (
            "C",
            np.flatnonzero(
                (np.abs(unit_ranks(values)).sum(-1) > 0).sum(1) >= cfg["min_ic_months"]
            ),
        ),
        ("D", ok[np.argsort(fit[ok], kind="stable")]),
        ("E", ok[np.argsort(-fit[ok], kind="stable")]),
    ]:
        ids = distinct(values, order, 24, cfg["max_rank_similarity"])
        if len(ids) != 24:
            raise ValueError("too few distinct synthetic expressions")
        selected[name] = [pool[i] for i in ids]
    full = snapshot(dates, ix, raw, len(ix))
    formulas = []
    for name in protocol["banks"]:
        nodes = selected[name]
        for i, node in enumerate(nodes):
            formulas.append(dict(bank=name, slot=i, expression=node.expression))
        values = evaluate_nodes(full, nodes, np.arange(72, 172))
        meta[name] = values.transpose(1, 0, 2).astype(float)
    return meta, formulas, history
