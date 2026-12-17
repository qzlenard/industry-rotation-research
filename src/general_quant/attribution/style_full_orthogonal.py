"""Evaluate replication of a fixed score ordering, separately from net performance."""

import numpy as np
import pandas as pd
from .style_response import block_evidence
from .style_family_losses import corr


def equivalence(meta, score, rows, books, c):
    names = meta.variant.unique()
    goals = c["targets"]
    out = []
    per_month = []
    tracks = []
    threshold = c["acceptance"]
    order = np.argsort(-score, axis=2, kind="stable")
    rank = np.argsort(order, axis=2)
    for k, tag in enumerate(names):
        sel = slice(72 * k, 72 * (k + 1))
        gap = score[:, sel] - score[:, :72]
        same = np.all(rank[:, sel] == rank[:, :72], axis=2)
        hit = ((rank[:, sel] < 5) & (rank[:, :72] < 5)).sum(axis=2)
        rho = corr(rank[:, sel], rank[:, :72])
        signal = corr(score[:, sel], score[:, :72])
        for goal, ix in [
            (g, slice(24 * i, 24 * i + 24)) for i, g in enumerate(goals)
        ] + [("ALL", slice(None))]:
            for route, (frame, v) in books.items():
                series = (v["net10"][sel][ix] - v["net10"][:72][ix]).mean(axis=0) * 1e4
                out.append(
                    dict(
                        variant=tag,
                        target=goal,
                        route=route,
                        n=c["size"],
                        comparison=tag + "_minus_O0",
                        net_bp=series.mean(),
                        max_error=abs(gap[:, ix]).max(),
                        rmse=np.sqrt(np.mean(gap[:, ix] ** 2)),
                        score_corr=signal[:, ix].mean(),
                        rank_corr=rho[:, ix].mean(),
                        same_order=same[:, ix].mean(),
                        overlap=hit[:, ix].mean(),
                        same_five=(hit[:, ix] == 5).mean(),
                    )
                )
                tracks.append(series)
            per_month.append(
                pd.DataFrame(
                    dict(
                        variant=tag,
                        target=goal,
                        origin=rows,
                        overlap=hit[:, ix].mean(axis=1),
                        same_five=(hit[:, ix] == 5).mean(axis=1),
                        rank=rho[:, ix].mean(axis=1),
                    )
                )
            )
    table = pd.DataFrame(out)
    block_evidence(table, np.stack(tracks), c)
    a = table
    a["exact"] = (a.max_error < threshold["max_error"]) & (a.same_order == 1)
    a["practical"] = (
        (a.same_five >= threshold["same_five"])
        & (a.overlap >= threshold["overlap"])
        & (a.rank_corr >= threshold["rank"])
        & (a.q025_6 >= -threshold["threshold_bp"])
        & (a.q975_6 <= threshold["threshold_bp"])
    )
    return table, pd.concat(per_month, ignore_index=True)
