"""Grouped and unconstrained allocation of six binary switches, paired by calendar month."""

from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
from .style_axis_mechanism import block_weights, interval, subsets, selections


def switch_weights():
    """Subsets before each switch, integrating over uniform permutations."""
    six = np.zeros((6, 64))
    grouped = np.zeros_like(six)
    bundles = ((0,), (1, 2, 3), (4,), (5,))
    for k in range(6):
        bit = 1 << k
        for before in range(64):
            if before & bit:
                continue
            w = 1 / (6 * comb(5, before.bit_count()))
            six[k, before] -= w
            six[k, before | bit] += w
            prior = inside = 0
            feasible = True
            for bundle in bundles:
                members = sum(int(bool(before & (1 << v))) for v in bundle)
                if k in bundle:
                    inside = members
                    width = len(bundle)
                elif members == len(bundle):
                    prior += 1
                elif members:
                    feasible = False
            if feasible:
                weight = 1 / (4 * comb(3, prior) * width * comb(width - 1, inside))
                grouped[k, before] -= weight
                grouped[k, before | bit] += weight
    interactions = []
    for i, j in combinations(range(6), 2):
        # Unconditional two-way discrete difference, uniform over the other four switches.
        mask = np.arange(64)
        w = np.where(((mask >> i) & 1) == ((mask >> j) & 1), 1.0, -1.0) / 16
        interactions.append((i, j, w))
    return grouped, six, interactions


def allocate(panel, c, tag, reference):
    """panel names map to [mask, path, month] arrays."""
    group, full, cross = switch_weights()
    w = block_weights(c)
    labels = c["matrix"]["switches"]
    metrics = list(panel)
    effects, interactions, closure = [], [], []
    for goal, ix in subsets(c):
        values = np.stack([v[:, ix].mean(1) for v in panel.values()], axis=1)
        total = values[-1] - values[0]
        for model, weights in [("grouped", group), ("full", full)]:
            d = np.einsum("km,mft->kft", weights, values)
            np.testing.assert_allclose(d.sum(0), total, atol=1e-10, rtol=0)
            for h, key in enumerate(metrics):
                delta = total[h].mean()
                if model == "grouped" and key != "P1":
                    old = reference.loc[(tag, goal, key, "coordinates"), "contribution"]
                    err = abs(d[1:4, h].mean(1).sum() - old)
                    if err > 1e-9:
                        raise AssertionError(("group reconciliation", key, err))
                    closure.append(
                        dict(
                            basis=tag,
                            target=goal,
                            metric=key,
                            coordinate=old,
                            xyz=d[1:4, h].mean(1).sum(),
                            abs_error=err,
                        )
                    )
                for j, label in enumerate(labels):
                    before = np.arange(64)
                    before = before[before & (1 << j) == 0]
                    direct = values[before + (1 << j), h].mean(1) - values[
                        before, h
                    ].mean(1)
                    v = d[j, h]
                    effects.append(
                        dict(
                            basis=tag,
                            target=goal,
                            method=model,
                            switch=label,
                            metric=key,
                            total=delta,
                            contribution=v.mean(),
                            share=v.mean() / delta if abs(delta) > 1.0e-13 else np.nan,
                            first=v[:32].mean(),
                            second=v[32:].mean(),
                            order_min=direct.min(),
                            order_max=direct.max(),
                            positive_edges=int((direct > 0).sum()),
                            at_native=direct[-1],
                            at_original=direct[0],
                            **interval(w @ v),
                        )
                    )
        for i, j, weights in cross:
            d = np.einsum("m,mft->ft", weights, values)
            for h, key in enumerate(metrics):
                row = dict(
                    basis=tag,
                    target=goal,
                    left=labels[i],
                    right=labels[j],
                    metric=key,
                    effect=d[h].mean(),
                    first=d[h, :32].mean(),
                    second=d[h, 32:].mean(),
                )
                if goal == "ALL":
                    row.update(interval(w @ d[h]))
                interactions.append(row)
    return pd.DataFrame(effects), pd.DataFrame(interactions), pd.DataFrame(closure)


def readouts(score, pred, books):
    parts = []
    base = score[:, :72].transpose(1, 0, 2)
    for j in range(64):
        sl = slice(72 * j, 72 * j + 72)
        s = score[:, sl].transpose(1, 0, 2)
        v, _ = selections(s, base)
        v["flip"] = (pred[sl] * pred[:72] < 0).mean(2)
        for route, (_, book) in books.items():
            v[route] = book["net10"][sl] * 1.0e4
            if route == "P0":
                for k in ("ic", "overlap", "factor", "residual"):
                    v["hits" if k == "overlap" else k] = book[k][sl] * (
                        1.0e4 if k in ("factor", "residual") else 1
                    )
        parts.append(v)
    return {
        key: np.stack([v[key] for v in parts])
        for key in (
            "mse",
            "same",
            "overlap",
            "rank",
            "ic",
            "hits",
            "P0",
            "P1",
            "factor",
            "residual",
            "margin",
            "flip",
        )
    }
