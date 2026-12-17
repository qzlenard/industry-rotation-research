"""Independent replay of holdings and a descriptive projection of existing returns."""

import numpy as np
import pandas as pd


def verify_accounts(v, perf, y, ph, cap):
    """Reconstruct the full wealth ledger month by month rather than using accounts()."""
    beta = v["beta"]
    ids = v["ids"]
    mix = v["ratio"]
    choices = v["combinations"]
    gross = v["gross"]
    net = v["net"]
    turn = v["turn"]
    assert len(perf) == len(net) and np.array_equal(perf.path, np.arange(len(net)))
    assert len(choices) == 142506 and (np.diff(choices, axis=1) > 0).all()
    old = np.zeros((len(net), 30))
    compound = np.ones(len(net))
    err = 0.0
    for t, (r, b) in enumerate(zip(y, ph)):
        w = np.repeat(((1 - mix[t]) / 30)[:, None], 30, axis=1)
        chosen = choices[ids[t]]
        w[np.arange(len(net))[:, None], chosen] += mix[t, :, None] / 5
        traded = np.abs(w - old).sum(1)
        value = w @ (1 + r)
        pnl = value - 1.0 - 0.001 * traded
        compound *= 1 + pnl
        err = max(
            err,
            np.max(abs(traded - turn[:, t])),
            np.max(abs(value - 1 - gross[:, t])),
            np.max(abs(pnl - net[:, t])),
            np.max(abs((w @ b - b.mean()) - beta[t])),
        )
        old = w * (1 + r) / value[:, None]
    if cap is not None:
        err = max(err, np.max(abs(v["te"] - cap[:, None])))
    else:
        assert np.all(mix == 1.0)
    err = max(err, np.max(abs(compound ** (12 / len(y)) - 1 - perf.annual.to_numpy())))
    assert err < 1.0e-10
    return float(err)


def same_cost(y):
    b = y.mean(1)
    drift = (1.0 + y[:-1]) / (1.0 + b[:-1, None]) / 30
    trade = np.r_[1.0, np.abs(drift - 1 / 30).sum(1)]
    return dict(
        equal_gross=float(np.exp(np.log1p(b).mean() * 12) - 1),
        equal_net=float(np.exp(np.log1p(b - 0.001 * trade).mean() * 12) - 1),
    )


def project(v, perf, route, paths, pairs, table, y, ph, month):
    """On the original and reselected holdings, reconcile net with the one-axis cross-sectional slope."""
    x = ph - ph.mean(1, keepdims=True)
    slope = ((y - y.mean(1, keepdims=True)) * x).sum(1) / (x * x).sum(1)
    gross = v["gross"]
    beta = v["beta"].T
    turn = v["turn"]
    net = v["net"]
    ids = v["ids"].T
    baskets = v["combinations"]
    output = []
    history = []
    for row in table[table.route == route].itertuples():
        q = pairs.loc[pairs.pair.eq(row.pair)]
        if row.control == "midpoint":
            f = paths[paths.pair.eq(row.pair)]
            a = f[f.side == "left"].path.to_numpy()
            b = f[f.side == "right"].path.to_numpy()
        else:
            left = paths.index[paths.control.eq(row.control)].to_numpy()
            a = left[q.left]
            b = left[q.right]
        bm = (beta[a] - beta[b]).mean(0)
        explained = bm * slope * 1.0e4
        rest = (gross[a] - gross[b]).mean(0) * 1.0e4 - explained
        cost = (turn[a] - turn[b]).mean(0) * 10.0
        gap = (net[a] - net[b]).mean(0) * 1.0e4
        np.testing.assert_allclose(gap, explained + rest - cost, atol=1.0e-9, rtol=0)
        assert abs(gap.mean() - row.bp) < 1.0e-9
        high = np.argsort(-gap)[:3]
        identity = dict(pair=row.pair, route=route, control=row.control)
        history.append(
            pd.DataFrame(
                dict(
                    **identity,
                    month=month,
                    net=gap,
                    active_beta_gap=bm,
                    slope=slope,
                    projected=explained,
                    other_gross=rest,
                    cost_gap=cost,
                )
            )
        )
        ra, rb = ids[q.left], ids[q.right]
        overlap = []
        for j, r in [(a, ra), (b, rb)]:
            h = baskets[ids[j]][:, :, :, None]
            other = baskets[r][:, :, None, :]
            overlap.append((h == other).sum((2, 3)).mean())
        output.append(
            dict(
                **identity,
                net=gap.mean(),
                projection=explained.mean(),
                beta_average=bm.mean() * slope.mean() * 1.0e4,
                beta_covariance=explained.mean() - bm.mean() * slope.mean() * 1.0e4,
                other_gross=rest.mean(),
                cost_gap=cost.mean(),
                other_net=(rest - cost).mean(),
                left_overlap=overlap[0],
                right_overlap=overlap[1],
                top3=",".join(month[high]),
                ex_best3=np.delete(gap, high).mean(),
                win_months=int((gap > 0).sum()),
            )
        )
    return pd.DataFrame(output), pd.concat(history, ignore_index=True)


def outcome_checks(perf, distribution, equal):
    rows = []
    for r in distribution[distribution.aggregation.eq("all")].itertuples():
        f = perf[
            (perf.route == r.route)
            & (perf.arm == r.source)
            & (perf.control == r.control)
        ]
        assert len(f) == r.paths and abs(f.annual.median() - r.median) < 1.0e-10
        assert (f.annual >= 0.1).sum() == r.n10
        if r.control == "free" or r.arm == "J11":
            seed = f.groupby("draw").annual.median()
            rows.append(
                dict(
                    arm=r.arm,
                    route=r.route,
                    n=len(f),
                    seeds=len(seed),
                    median=f.annual.median(),
                    above_net=int((f.annual > equal["equal_net"]).sum()),
                    above_10=r.n10,
                    seed_ge10=int((seed >= 0.1).sum()),
                    seed_median=seed.median(),
                    seed_sd=seed.std(ddof=0),
                    net_bp=f.net_bp.mean(),
                    turn=f.turn.mean(),
                    max_seed_median=seed.max(),
                    equal_net=equal["equal_net"],
                )
            )
    return pd.DataFrame(rows)
