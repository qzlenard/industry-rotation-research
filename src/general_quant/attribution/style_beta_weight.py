"""Calendar-paired effects of interventions in two predicted style axes."""

from itertools import product, permutations
from collections import defaultdict
import numpy as np
import pandas as pd

from general_quant.models.style_beta_weight import cube_name, grid_name
from .style_beta_axes import simultaneous
from .style_response import block_evidence
from .style_channels import FIELDS


def node(bits, rel):
    if len(bits) == 3:
        bits = (bits[0], *bits)
    if all(bits):
        return "O0"
    if not any(bits):
        return "O3"
    raw = cube_name(bits, rel)
    return {"abs1000": "O3_pair_3", "abs0111": "O0_pair_third"}.get(raw, raw)


def allocation(n, rel=False):
    fields = (
        ["amp", "direction", "rest"]
        if n == 3
        else ["level", "varying", "angle4", "rest4"]
    )
    coeff = {k: defaultdict(float) for k in fields}
    orders = list(permutations(range(n)))
    for order in orders:
        x = [0] * n
        for j in order:
            source = node(x, rel)
            x[j] = 1
            k = fields[j]
            coeff[k][source] -= 1 / len(orders)
            coeff[k][node(x, rel)] += 1 / len(orders)
    return {("rel_" if rel else "") + k: dict(v) for k, v in coeff.items()}


def contrasts(c):
    def diff(a, b):
        return {a: 1.0, b: -1.0}

    specs = dict(
        gap=diff("O0", "O3"),
        up=diff("O3_pair_3", "O3"),
        down=diff("O0", "O0_pair_third"),
        remainder_up=diff("O0", "O3_pair_3"),
        remainder_down=diff("O0_pair_third", "O3"),
        refit_up=diff("O3_refit", "O3"),
        refit_down=diff("O0", "O0_refit"),
        post_up=diff("O3_post", "O3"),
        post_down=diff("O0", "O0_post"),
        learning_up=diff("O3_refit", "O3_post"),
        learning_down=diff("O0_post", "O0_refit"),
        swap_to0=diff("abs0001", "O0"),
        swap_to3=diff("abs1110", "O3"),
        fixed_pair=diff("O0_pair_third", "O3_pair_3"),
        C_up=diff("O3_C_3", "O3"),
        D_up=diff("O3_D_3", "O3"),
        C_down=diff("O0", "O0_C_third"),
        D_down=diff("O0", "O0_D_third"),
    )
    for rel in (False, True):
        prefix = "rel_" if rel else ""
        larger, smaller = node((1, 0, 0), rel), node((0, 1, 1), rel)
        specs.update(
            {
                prefix + "match_up": diff(larger, "O3"),
                prefix + "match_down": diff("O0", smaller),
                prefix + "left_up": diff("O0", larger),
                prefix + "left_down": diff(smaller, "O3"),
            }
        )
        specs.update(allocation(3, rel))
    specs.update(allocation(4))
    for parent, axis, alpha in product(
        c["matrix"]["parents"], c["matrix"]["axes"], c["matrix"]["multiplier"]
    ):
        if alpha != 1:
            k = grid_name(parent, axis, alpha)
            specs["grid_" + k] = diff(k, parent)
    for k in ["amp", "rel_amp", "up", "down"]:
        adj = defaultdict(float, specs[k])
        for name, wt in specs["gap"].items():
            adj[name] -= c["acceptance"]["majority"] * wt
        specs[k + "_over_half"] = dict(adj)
    for k, coef in specs.items():
        if abs(sum(coef.values())) > 1.0e-12:
            raise ArithmeticError(k)
    return specs


def compare(values, months, c, route):
    """Rows are models x draws x months x fields. Keep the sampling unit a month."""
    specs = contrasts(c)
    rows, tracks, draws = [], [], []
    names = FIELDS + ["pnl_" + k for k in c["feature_set"]]
    for name, weights in specs.items():
        data = sum(values[k] * w for k, w in weights.items())
        assert data.shape == (3, 24, 64, len(names))
        np.testing.assert_allclose(
            data[..., 0],
            data[..., 4] + data[..., 5] - 0.001 * data[..., 6],
            atol=1.0e-11,
            rtol=0,
        )
        for key, subset in zip(c["targets"] + ["ALL"], [*data, data.mean(0)]):
            rec = dict(target=key, route=route, comparison=name, n=c["size"])
            diff = subset.mean(0)
            tracks.append(diff)
            by_month = diff[:, 0] * 1e4
            sorted_diff = np.sort(by_month)
            by_draw = subset[..., 0].mean(1) * 1e4
            draws.append(
                dict(**rec, **{"d" + str(j): v for j, v in enumerate(by_draw)})
            )
            row = dict(
                **rec,
                mean_bp=by_month.mean(),
                median=np.median(by_month),
                q25=np.quantile(by_month, 0.25),
                q75=np.quantile(by_month, 0.75),
                wins=int((by_month > 1.0e-9).sum()),
                losses=int((by_month < -1.0e-9).sum()),
                groups=int((by_draw > 1.0e-9).sum()),
                first=by_month[:32].mean(),
                second=by_month[32:].mean(),
                worst=by_month.min(),
                best=by_month.max(),
                no5=sorted_diff[:-5].mean(),
                trimmed=sorted_diff[5:-5].mean(),
                beta_pair_bp=(diff[:, len(FIELDS)] + diff[:, -1]).mean() * 1e4,
                cost_bp=-10 * diff[:, 6].mean(),
            )
            for year in range(2021, 2027):
                ix = np.array([origin.startswith(str(year)) for origin in months])
                row["y" + str(year)] = by_month[ix].mean()
                row["ex" + str(year)] = by_month[~ix].mean()
            row.update(dict(zip(names, diff.mean(0))))
            rows.append(row)
    tracks = np.stack(tracks)
    summary = pd.DataFrame(rows)
    hists, parts = [], []
    for j in range(0, len(rows), 100):
        f = summary.iloc[j : j + 100].copy()
        hists.append(block_evidence(f, tracks[j : j + 100, :, 0] * 1.0e4, c))
        parts.append(f)
    summary = pd.concat(parts, ignore_index=True)
    ids = ["comparison", "target", "route"]
    paired = summary.loc[summary.index.repeat(len(months)), ids].reset_index(drop=True)
    paired["origin"] = np.tile(months, len(summary))
    paired = pd.concat(
        [paired, pd.DataFrame(tracks.reshape(-1, len(names)), columns=names)], axis=1
    )
    for target, g in paired.groupby("target"):
        series = g.pivot(index="comparison", columns="origin", values="net10")
        for keys in (
            ["amp", "direction", "rest"],
            ["rel_amp", "rel_direction", "rel_rest"],
            ["level", "varying", "angle4", "rest4"],
            ["up", "remainder_up"],
            ["down", "remainder_down"],
        ):
            np.testing.assert_allclose(
                series.loc[keys].sum(0), series.loc["gap"], atol=1e-12, rtol=0
            )
    return dict(
        comparisons=summary,
        paired=paired,
        by_draw=pd.DataFrame(draws),
        histogram=pd.concat(hists, ignore_index=True),
    )


def gates(summary, paired, c):
    accept = c["acceptance"]
    main = accept["primary"]
    a = (
        paired.query("route=='P0' and target=='ALL'")
        .pivot(index="comparison", columns="origin", values="net10")
        .loc[main]
        .to_numpy()
        * 1.0e4
    )
    lo, hi, crit = simultaneous(a, c)
    joint = pd.DataFrame(dict(comparison=main, sim_low=lo, sim_high=hi, critical=crit))
    table = summary.query("target=='ALL' and route=='P0'").set_index("comparison")
    p1 = summary.query("target=='ALL' and route=='P1'").set_index("comparison")

    def robust(name):
        v = table.loc[name]
        return bool(min(v["first"], v.second, v.net20, p1.loc[name, "mean_bp"]) > 0)

    eps = accept["equivalence_bp"]
    gap = table.loc["gap", "mean_bp"]
    left = joint[joint.comparison.isin(["remainder_up", "remainder_down"])]
    fixed = gap > 0 and max(abs(left.sim_low).max(), abs(left.sim_high).max()) <= eps
    fixed = bool(
        fixed
        and all(
            robust(k) and table.loc[k + "_over_half", "mean_bp"] >= 0
            for k in ["up", "down"]
        )
    )
    majority = bool(
        gap > 0
        and table.loc["amp_over_half", "q025_6"] > 0
        and robust("amp")
        and table.loc["rel_amp", "mean_bp"] > 0
    )
    return joint.merge(table.reset_index(), on="comparison"), dict(
        fixed_sufficient=fixed,
        amplitude_dominant=majority,
        gap_bp=gap,
        primary_max_stat=crit,
        promotion=False,
    )
