"""Time-clustered effect estimates, accounting and Monte Carlo distributions."""

import numpy as np
import pandas as pd
from .style_family_losses import accounts, summary, rank, corr
from .style_information import weights, intervals
from general_quant.portfolio.beta_sleeve import baskets


def paired_indices(paths, m):
    groups = {
        k: np.array(g.index).reshape(g.draw.nunique(), -1)
        for k, g in paths.groupby("arm", sort=False)
    }
    parts = []
    for key in m["pairs"]:
        a, b = key.split("-")
        n = max(len(groups[a]), len(groups[b]))
        l = max(groups[a].shape[1], groups[b].shape[1])
        assert l in (1, 3)
        i = np.arange(n)[:, None]
        j = np.arange(l)[None, :]
        side = lambda g: g[i % len(g), j % g.shape[1]].ravel()
        parts.append(
            pd.DataFrame(
                dict(
                    pair=key,
                    left=side(groups[a]),
                    right=side(groups[b]),
                    draw=np.repeat(i.ravel(), l),
                    loss=np.tile(m["losses"] if l > 1 else ["none"], n),
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def routing(paths, pairs):
    parts = [
        paths.assign(control="free", pair="", side=""),
        paths.assign(control="zero", pair="", side=""),
    ]
    for k in ("left", "right"):
        v = paths.iloc[pairs[k].to_numpy()].reset_index(drop=True)
        parts.append(
            v.assign(
                pair=pairs.pair,
                control="midpoint",
                side=k,
                draw=pairs.draw,
                loss=pairs.loss,
            )
        )
    meta = pd.concat(parts, ignore_index=True)
    meta["path"] = np.arange(len(meta))
    return meta


def ledger_batch(y, ph, te_cov, ids, ratio, te, beta, cap):
    n = ids.shape[1]
    allpicks = baskets(30)
    zb = ph - ph.mean(1, keepdims=True)
    tilt = (zb * y).sum(1) / (zb * zb).sum(1)
    truth = rank(-y) <= 5
    truth = truth.astype(float)
    months = len(y)
    pieces = []
    err = 0.0
    for s in range(0, n, 800):
        j = slice(s, min(s + 800, n))
        p = allpicks[ids[:, j]]
        shell = np.zeros((*p.shape[:2], 30))
        np.put_along_axis(shell, p, 0.2, axis=2)
        hit = 5 * np.einsum("tqn,tn->qt", shell, truth)
        active = (shell - 1 / 30) * ratio[:, j, None]
        w = active + 1 / 30
        assert (
            w.min() > -1.0e-12
            and abs(w.sum(2) - 1.0).max() < 1.0e-12
            and (ratio[:, j] <= 1.0).all()
        )
        b = np.einsum("tqn,tn->qt", active, ph)
        np.testing.assert_allclose(b, beta[:, j].T, atol=1.0e-11, rtol=0)
        actual = np.sqrt(12 * ((active @ te_cov) * active).sum(2))
        gap = np.abs(actual - (cap[:, None] if cap is not None else te[:, j])).max()
        err = max(err, float(gap))
        gross, turn = accounts(w, y)
        hhi = (w * w).sum(2).mean(0)
        pieces.append((gross, turn, hit, hhi))
    gross, turn, hit, hhi = [np.concatenate(v) for v in zip(*pieces)]
    assert err < 1.0e-10
    net = gross - 0.001 * turn
    stats = summary(net, y.mean(1))
    stats.update(
        net_bp=net.mean(1) * 1.0e4,
        gross_bp=gross.mean(1) * 1.0e4,
        turn=turn.mean(1),
        hit=hit.mean(1),
        hhi=hhi,
        beta=beta.mean(0),
        abs_beta=abs(beta).mean(0),
        te=te.mean(0),
        sleeve=ratio.mean(0),
        timing_bp=((tilt - tilt.mean())[:, None] * beta).mean(0) * 1.0e4,
    )
    for cost in (0, 10, 20, 50):
        stats["annual_" + str(cost)] = (1 + gross - turn * (cost * 1.0e-4)).prod(1) ** (
            12 / months
        ) - 1
    return pd.DataFrame(stats), dict(net=net, gross=gross, turn=turn, hit=hit), err


def split_detail(net, y, months, regime):
    bench = y.mean(1)
    pieces = []
    for field, bins in [
        ("year", np.array([v[:4] for v in months])),
        ("regime", regime),
    ]:
        for tag in np.unique(bins):
            keep = bins == tag
            pieces.append(
                pd.DataFrame(
                    dict(
                        path=np.arange(len(net)),
                        kind=field,
                        bucket=tag,
                        months=int(keep.sum()),
                        compounded=(1 + net[:, keep]).prod(1) - 1,
                        equal=float((1 + bench[keep]).prod() - 1),
                        bp=1.0e4 * (net[:, keep] - bench[keep]).mean(1),
                    )
                )
            )
    return pd.concat(pieces, ignore_index=True)


def distribution(stats, bench):
    out = []
    for key, f in stats[stats.control != "midpoint"].groupby(
        ["arm", "route", "control"], sort=False
    ):
        for label, g in [
            ("all", f),
            ("seed_median", f.groupby("draw").median(numeric_only=True).reset_index()),
            *list(f.groupby("loss")),
        ]:
            if label == "none":
                continue
            a = g.annual.to_numpy()
            out.append(
                dict(
                    arm="J11" if key[0] == "J1" and key[2] == "zero" else key[0],
                    source=key[0],
                    route=key[1],
                    control=key[2],
                    aggregation=label,
                    paths=len(g),
                    n_positive=int((a > 0).sum()),
                    n_beat=int((a > bench).sum()),
                    n10=int((a >= 0.1).sum()),
                    mean=float(a.mean()),
                    **dict(
                        zip(
                            [
                                "minimum",
                                "p025",
                                "p05",
                                "p25",
                                "median",
                                "p75",
                                "p95",
                                "p975",
                                "maximum",
                            ],
                            np.quantile(
                                a, [0, 0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975, 1]
                            ),
                        )
                    ),
                    **{
                        k: g[k].mean()
                        for k in [
                            "net_bp",
                            "gross_bp",
                            "turn",
                            "hit",
                            "te",
                            "sleeve",
                            "beta",
                            "abs_beta",
                            "timing_bp",
                            "rank_ic",
                            "hhi",
                        ]
                    },
                    **{
                        k: g[k].median()
                        for k in [
                            "dd",
                            "sharpe",
                            "ir",
                            "vol",
                            "annual_0",
                            "annual_20",
                            "annual_50",
                        ]
                    },
                )
            )
    return pd.DataFrame(out)


def effects(m, c, paths, pairs, arrays, stats, months):
    out = []
    daily = []
    seed_table = []
    losses = []
    match = []
    n = len(paths)
    p = len(pairs)
    for r, values in arrays.items():
        ret = values["net"]
        gross = values["gross"]
        b = values["beta"].T
        for control in m["controls"]:
            if control == "midpoint":
                l = 2 * n + np.arange(p)
                h = l + p
            else:
                offset = n if control == "zero" else 0
                l = pairs.left.to_numpy() + offset
                h = pairs.right.to_numpy() + offset
            diff = (ret[l] - ret[h]) * 1.0e4
            dg = (gross[l] - gross[h]) * 1.0e4
            for key, g in pairs.groupby("pair", sort=False):
                idx = g.index.to_numpy()
                d = diff[idx]
                f = dg[idx]
                left, right = l[idx], h[idx]
                days = d.mean(0)
                rows = d.mean(1)
                seed = rows.reshape(g.draw.nunique(), -1).mean(1)
                base = dict(pair=key, route=r, control=control)
                seed_table.append(
                    pd.DataFrame(dict(**base, seed=np.arange(len(seed)), bp=seed))
                )
                raw_left = ret[left]
                raw_right = ret[right]
                seed_avg = seed.reshape(-1, 24).mean(0)
                out.append(
                    dict(
                        **base,
                        replicates=len(seed),
                        positive_seeds=int((seed > 0).sum()),
                        positive_groups=int((seed_avg > 0).sum()),
                        group_sd=seed_avg.std(ddof=1),
                        group_p05=np.quantile(seed_avg, 0.05),
                        group_p95=np.quantile(seed_avg, 0.95),
                        share_positive_months=float((days > 0).mean()),
                        left_annual=stats[r]
                        .annual.to_numpy()[left]
                        .copy()
                        .astype(float)
                        .reshape(-1)
                        .mean(),
                        right_annual=stats[r].annual.to_numpy()[right].mean(),
                        median_left=np.median(stats[r].annual.to_numpy()[left]),
                        median_right=np.median(stats[r].annual.to_numpy()[right]),
                        gap_max=np.abs(b[left] - b[right]).max(),
                        gap_mean=np.abs(b[left] - b[right]).mean(),
                        gross_bp=f.mean(),
                        bp=days.mean(),
                        bp20=(2 * d - f).mean(),
                        bp50=(5 * d - 4 * f).mean(),
                        minus_best_month=np.sort(days)[:-1].mean(),
                        minus_best_three=np.sort(days)[:-3].mean(),
                        **{
                            f"ex_{yr}": days[
                                np.array([u[:4] != yr for u in months])
                            ].mean()
                            for yr in sorted({v[:4] for v in months})
                        },
                    )
                )
                daily.append(
                    pd.DataFrame(
                        dict(
                            **base,
                            month=months,
                            left=raw_left.mean(0),
                            right=raw_right.mean(0),
                            bp=days,
                            gross_bp=f.mean(0),
                        )
                    )
                )
                for name, mask in g.groupby("loss"):
                    losses.append(dict(**base, loss=name, bp=diff[mask.index].mean()))
                if control == "midpoint":
                    mid = values["mid"][:, idx]
                    delta = values["delta"][:, idx]
                    count = values["count"][:, idx]
                    gap = max(
                        abs(b[side].T - mid - delta).max() for side in [left, right]
                    )
                    assert gap <= m["beta_tolerance"] + 1.0e-10
                    match.append(
                        dict(
                            pair=key,
                            route=r,
                            max_single_error=gap,
                            moved=float((abs(delta) > 1.0e-12).mean()),
                            max_shift=abs(delta).max(),
                            min_count=count.min(),
                            median_count=np.median(count),
                            one=float((count == 1).mean()),
                        )
                    )
    tab = pd.DataFrame(out)
    samples = pd.concat(daily, ignore_index=True)
    panel = samples.bp.to_numpy().reshape(len(tab), len(months))
    np.testing.assert_allclose(panel.mean(1), tab.bp)
    a = c["acceptance"]
    primary = (
        tab.pair.isin(a["primary"])
        & tab.control.isin(a["controls"])
        & tab.route.isin(a["accounts"])
    )
    assert primary.sum() == 8
    for k in [a["block"], *a["sensitivity"]]:
        w = weights(len(months), k, a["repetitions"], c["seed"] + k)
        sim = w @ panel.T
        v = intervals(panel.mean(1), sim)
        if k == a["block"]:
            for col in ("low", "q25", "median", "q75", "high", "share_positive"):
                tab[col] = v[col]
            joint = intervals(panel[primary].mean(1), sim[:, primary])
            for col in ["joint_lo", "joint_hi"]:
                tab.loc[primary, col] = joint[col].to_numpy()
        else:
            for col in ["low", "high", "share_positive"]:
                tab[col + str(k)] = v[col]
    tab["primary"] = primary
    tab["passes"] = primary & (tab.joint_lo > 0) & (tab.bp >= a["margin_bp"])
    return dict(
        paired=tab,
        contrasts=samples,
        seed_effects=pd.concat(seed_table, ignore_index=True),
        losses=pd.DataFrame(losses),
        matches=pd.DataFrame(match),
    )
