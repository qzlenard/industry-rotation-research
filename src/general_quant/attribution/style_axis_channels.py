"""Nested attribution of fixed forecasts. No return label is used to build score components."""

from itertools import permutations
import numpy as np
import pandas as pd
from general_quant.models.style_axis_expansion import complement
from .style_axis_expansion import Inference, calendar


def expand(base, end, z, add):
    """One path. b vectors are in the original financially named basis."""
    keep = complement(add)
    old = z[:, :, keep]
    delta = end - base
    assert abs(base[:, add]).max() < 1.0e-10
    refit = delta.copy()
    refit[:, add] = 0.0
    overlap = np.zeros_like(base)
    overlap[:, keep] = np.einsum(
        "tij,tj->ti", np.linalg.pinv(old) @ z[:, :, add], end[:, add]
    )
    independent = delta - refit - overlap
    unique = (z @ independent[:, :, None])[:, :, 0]
    assert abs(old.transpose(0, 2, 1) @ unique[:, :, None]).max() < 1e-10
    parts = np.stack([refit, overlap, independent])
    switches = np.array([[(mask >> h) & 1 for h in range(3)] for mask in range(8)])
    values = base + np.einsum("mi,itk->mtk", switches, parts)
    np.testing.assert_allclose(values[-1], end, atol=1e-13, rtol=0)
    # Post-hoc linear representation ceiling, without labels or a score fed to accounts.
    design = (old * base[:, None, keep]).reshape(-1, len(keep))
    out = {}
    for tag, change in [
        ("old", refit + overlap),
        ("refit", refit),
        ("overlap", overlap),
    ]:
        y = (z @ change[:, :, None]).ravel()
        coef = np.linalg.lstsq(design, y, rcond=1e-12)[0]
        err = y - design @ coef
        out[tag + "_rss"] = err @ err
        out[tag + "_energy"] = y @ y
    return values, out


def shares(endpoint, grouped):
    orders = [seq for seq in permutations(range(3)) if not grouped or seq[1] != 2]
    assert len(orders) == (4 if grouped else 6)
    values = np.zeros((3, *endpoint.shape[1:]))
    for seq in orders:
        mask = 0
        for k in seq:
            nxt = mask | (1 << k)
            values[k] += (endpoint[nxt] - endpoint[mask]) / len(orders)
            mask = nxt
    assert abs(values.sum(0) - (endpoint[-1] - endpoint[0])).max() < 1e-8
    return values


def allocate(v, ref, c, months):
    stats = Inference(c, months)
    matched = ref[(ref.route == "P0") & (ref.target == "ALL")].set_index(
        ["group", "method", "origin"]
    )
    records = []
    paired = []
    errors = []
    bags = {}
    groups = list(c["matrix"]["omitted"])
    for arm in ["raw", "projected"]:
        for route in ["P0", "P1"]:
            for rule in ["grouped", "flat"]:
                for g in groups + ["TEN"]:
                    if g != "TEN":
                        allv = np.stack([v[f"{g}_{arm}_{k}"][route] for k in range(8)])
                        a, b, ind = shares(allv, rule == "grouped")
                        bag = dict(
                            refit=a,
                            overlap=b,
                            independent=ind,
                            old=a + b,
                            net=allv[7] - allv[0],
                            refit_only=allv[1] - allv[0],
                            overlap_only=allv[2] - allv[0],
                        )
                        bags[g] = bag
                    else:
                        bag = {
                            k: np.mean([bags[j][k] for j in groups if j != "F"], 0)
                            for k in bag
                        }
                    if rule == "grouped" and route == "P0":
                        old = matched.loc[(g, arm, slice(None)), :].sort_index()
                        np.testing.assert_array_equal(
                            old.index.get_level_values(-1), months
                        )
                        for k1, k2 in [
                            ("net", "net"),
                            ("old", "old"),
                            ("independent", "new"),
                        ]:
                            errors.append(
                                abs(old[k2].to_numpy() - bag[k1].mean(0)).max()
                            )
                    for goal, ix in calendar(c):
                        line = dict(
                            group=g, method=arm, route=route, rule=rule, target=goal
                        )
                        for name, x in bag.items():
                            records.append(
                                dict(**line, metric=name, **stats.statistics(x[ix]))
                            )
                        paired.append(
                            pd.DataFrame(
                                {k: x[ix].mean(0) for k, x in bag.items()}
                            ).assign(origin=months, **line)
                        )
    return (
        pd.DataFrame(records),
        pd.concat(paired, ignore_index=True),
        float(max(errors)),
    )
