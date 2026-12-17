"""Accounting for post-fit score projection and active style sensitivity."""

import numpy as np
import pandas as pd
from .style_axis_expansion import Inference, calendar
from .style_beta_matching import decomposition
from .style_family_losses import corr, rank, summary
from .style_gp_scale import account, distribution, timing
from .style_gp_sources import covpay
from .style_opportunity import top_weights


def audit_prior_styles(features, z, y, book, prior):
    """Recover native style contributions for archived C accounts from positions, never from column aliases."""
    z, y = z[36:], y[36:]
    native = np.linalg.pinv(z) @ (y - y.mean(1, keepdims=True))[..., None]
    terms = z * native[:, :, 0][:, None, :] * 1.0e4
    picks, ratio = book["picks"], book["ratio"]
    rows = []
    for rt, route in enumerate(("P0", "P1")):
        for j, name in enumerate(book["names"].tolist()):
            old = prior.loc[(prior.name == name) & (prior.route == route)]
            assert len(old) == 72 * 64
            weight = np.zeros((64, 72, 30))
            np.put_along_axis(weight, picks[rt, :, j], 0.2, axis=-1)
            active = (weight - 1 / 30) * ratio[rt, :, j, :, None]
            amount = np.einsum("tpi,tik->ptk", active, terms)
            np.testing.assert_allclose(
                amount[:, :, features.index("value")].ravel(),
                old.liquidity,
                atol=1.0e-7,
            )
            np.testing.assert_allclose(
                amount[:, :, 1:9].sum(2).ravel(), old.eight_joint, atol=1.0e-7
            )
            rows.append(
                dict(
                    name=name,
                    route=route,
                    prior_liquidity_column=old.liquidity.mean(),
                    **dict(zip(features, amount.mean((0, 1)))),
                )
            )
    return pd.DataFrame(rows)


def report(c, d, ex, cov, ref, names, scores, records, n, save):
    months = d["months"][36:]
    z = d["z"][36:]
    y = d["y"][36:]
    benchmark = y.mean(1)
    phys = ex[:, :, 0]
    np.testing.assert_allclose(
        phys / phys.std(1, keepdims=True), z[:, :, 9], atol=1.0e-11, rtol=0
    )
    unit = phys / (phys * phys).sum(1, keepdims=True)
    price = (unit * y).sum(1) * 1.0e4
    pred = np.einsum("tapi,ti->apt", scores, unit)
    rank_y = rank(y)[:, None]
    stats = Inference(c, months)
    real = decomposition(d, ex[:, :, 1:])
    labels = names + ["Band_" + x for x in names[2 : n + 2]]
    path = pd.MultiIndex.from_product(
        [c["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    tags = path.iloc[::64, :2].reset_index(drop=True)
    log = []
    table = []
    perf = []
    audit = []
    freq = []
    annual = []
    series = {}
    fc = []
    outcome = top_weights(y)
    for rt, (picks, fraction, count) in enumerate(records):
        route = "P" + str(rt)
        controls = []
        for j, name in enumerate(labels):
            band = j >= len(names)
            idx = j if not band else 2 + j - len(names)
            key = names[idx]
            anchor = int(key.startswith("P192"))
            a, w = account(
                picks[:, j], fraction[:, j], y, ex, cov, ref if rt else None, real
            )
            chosen = np.zeros_like(w)
            np.put_along_axis(chosen, picks[:, j], 0.2, axis=2)
            if not band:
                np.testing.assert_allclose(
                    chosen, top_weights(scores[:, j]), rtol=0, atol=1.0e-12
                )
            np.testing.assert_allclose(w.sum(-1), 1.0, rtol=0, atol=1.0e-12)
            market = np.einsum("tpi,ti->pt", w - 1 / 30, z[:, :, 0])
            a.update(
                market=market,
                ic=corr(rank(scores[:, idx]), rank_y).T,
                regret=((outcome * y).sum(1) - np.einsum("tpi,ti->pt", chosen, y))
                * 1.0e4,
            )
            if j < 2:
                controls.append(a)
            base = controls[anchor]
            difference = {k: v - base[k] for k, v in a.items()}
            gap, other = abs(difference["beta"]), abs(difference["market"])
            if band:
                assert gap.max() <= 0.0050000001 and other.max() <= 0.0500000001
            repeat = (
                (picks[:, j, :, :, None] == picks[:, anchor, :, None, :]).sum((2, 3)).T
            )
            series[route, name] = difference["net10"]
            # Independent check on every signal, including post-drift transaction costs.
            post = w * (1 + y[:, None])
            before = np.zeros_like(post)
            before[1:] = post[:-1] / post[:-1].sum(-1, keepdims=True)
            net = (post.sum(2) - 1) * 1.0e4 - abs(before - w).sum(2) * 10
            err = abs(net.T - a["net10"]).max()
            assert err < 1.0e-7
            audit.append(
                dict(
                    name=name,
                    route=route,
                    count=net.size,
                    err=err,
                    beta=gap.max(),
                    market=other.max(),
                    te=abs(a["te"] - ref).max() if rt else 0.0,
                    band=band,
                )
            )
            if rt == 0:
                fc.append(
                    dict(
                        name=name,
                        source=key,
                        base=names[anchor],
                        pearson=corr(pred[idx], price).mean(),
                        max_csi_score=abs(pred[idx] - pred[anchor]).max(),
                        corr=corr(pred[idx], pred[anchor]).mean(),
                    )
                )
            freq.append(
                pd.DataFrame(
                    dict(
                        route=route,
                        name=name,
                        industry=d["ids"],
                        picked=(chosen > 0).mean((0, 1)),
                        weight=w.mean((0, 1)),
                    )
                )
            )
            log.append(
                path.assign(
                    route=route, name=name, **{k: x.ravel() for k, x in a.items()}
                )
            )
            for rate in c["costs_bps"]:
                perf.append(
                    tags.assign(
                        name=name,
                        route=route,
                        cash=0.0,
                        bps=rate,
                        **summary(a["net" + str(rate)] * 1.0e-4, benchmark),
                    )
                )
            for year in sorted(set(m[:4] for m in months)):
                yes = [t[:4] == year for t in months]
                annual.append(
                    tags.assign(
                        route=route,
                        name=name,
                        year=year,
                        months=sum(yes),
                        growth=np.prod(1 + a["net10"][:, yes] * 1.0e-4, axis=1) - 1,
                        benchmark=np.prod(1 + benchmark[yes]) - 1,
                    )
                )
            for target, ix in calendar(c):
                detail = stats.statistics(difference["net10"][ix], target == "ALL")
                detail.update({k: x[ix].mean() for k, x in difference.items()})
                detail.update(
                    timing=covpay(difference["beta"][ix], price),
                    raw_ic=a["ic"][ix].mean(),
                    active_csi=gap[ix].mean(),
                    active_market=other[ix].mean(),
                    overlap=repeat[ix].mean(),
                    change=(repeat[ix] < 5).mean(),
                    own_timing=covpay(a["beta"][ix], price),
                )
                if target == "ALL":
                    sim = timing(difference["beta"], price, stats.w[6])
                    detail.update(
                        {"timing_" + k: v for k, v in distribution(sim).items()}
                    )
                table.append(
                    dict(
                        name=name,
                        route=route,
                        target=target,
                        anchor=names[anchor],
                        **detail,
                    )
                )
    for name in labels[2:]:
        family = (
            name.split(".")[0]
            if "." in name
            else ("hold_" + name[5] if name.startswith("Band_") else name[0])
        )
        stats.register(family, name, series["P0", name], series["P1", name])
    main = stats.finalize()
    assert (
        len(main) == 108
        and sorted(main.groupby("family").size()) == [12] * 6 + [18] * 2
    )
    main["decision"] = np.where(
        abs(main["mean"]) > c["tilt"]["acceptance"]["margin_bp"], main.supported, 0
    )
    for key, items in [("annual", annual), ("accounts", perf), ("monthly", log)]:
        save(key + ".parquet", pd.concat(items, ignore_index=True))
    save("frequency.csv", pd.concat(freq, ignore_index=True))
    for key, items in [("audit", audit), ("contrasts", table), ("forecast", fc)]:
        save(key + ".csv", pd.DataFrame(items))
    save("primary.csv", main)
    return dict(
        total=len(main),
        positive=int((main.decision > 0).sum()),
        negative=int((main.decision < 0).sum()),
        monthly_records=int(sum(a["count"] for a in audit)),
        max_error=float(max(a["err"] for a in audit)),
    )
