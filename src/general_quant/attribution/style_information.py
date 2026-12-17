"""Time-clustered paired estimates for matched information sources."""

import numpy as np
import pandas as pd
from general_quant.models.style_alignment import blocks


def weights(n, length, draws, seed):
    idx = blocks(n, length, draws, seed)
    counts = np.zeros((draws, n))
    np.add.at(counts, (np.arange(draws)[:, None], idx), 1.0 / n)
    return counts


def resampled_corr(f, y, w):
    """Temporal Pearson per path and style within each resampled calendar."""
    # forecast D,T,K; y T,K. Collapse the draw dimension only after correlating.
    n = len(y)
    k = y.shape[-1]
    m = f.shape[0]
    f = f - f.mean(1, keepdims=True)
    f = f / np.maximum(f.std(1, keepdims=True), 1.0e-14)
    y = (y - y.mean(0)) / y.std(0)

    def flat(x):
        return x.transpose(1, 0, 2).reshape(n, -1)

    a, b, c = flat(f), flat(f * f), flat(f * y)
    chunks = []
    for start in range(0, len(w), 1024):
        q = w[start : start + 1024]
        y0 = (q @ y)[:, None, :]
        yv = (q @ (y * y))[:, None, :] - y0 * y0
        mu = (q @ a).reshape(-1, m, k)
        fv = (q @ b).reshape(-1, m, k) - mu * mu
        cross = (q @ c).reshape(-1, m, k) - mu * y0
        r = cross / np.sqrt(np.maximum(yv * fv, 1.0e-24))
        chunks.append(r.mean(1))
    return np.concatenate(chunks)


def intervals(point, draws):
    sd = draws.std(axis=0)
    centered = (draws - point) / np.maximum(sd, 1.0e-14)
    critical = np.quantile(np.max(np.abs(centered), axis=1), 0.95)
    table = pd.DataFrame(
        np.quantile(draws, [0.025, 0.25, 0.50, 0.75, 0.975], axis=0).T,
        columns=["low", "q25", "median", "q75", "high"],
    )
    table["estimate"] = point
    table["share_positive"] = (draws > 0).mean(0)
    table["joint_lo"] = point - critical * sd
    table["joint_hi"] = point + critical * sd
    return table


def test_stats(meta, draws, primary):
    tag = pd.DataFrame(meta)
    point = draws[0]
    out = pd.concat([tag, intervals(point, draws[1:])], axis=1)
    out["primary"] = primary
    for val in [False, True]:
        ix = np.flatnonzero(np.asarray(primary) == val)
        if len(ix):
            q = intervals(point[ix], draws[1:, ix])
            out.loc[ix, ["joint_lo", "joint_hi"]] = q[
                ["joint_lo", "joint_hi"]
            ].to_numpy()
    return out


def predictions(c, independent, coef, real, prior, rolling, names, months, save):
    """Return bootstrapped correlations for the principal calendar and two checks."""
    a = c["acceptance"]
    n = len(real)
    scale = np.mean((real - prior) ** 2, axis=0)
    y = real
    forecasts = list(independent) + [rolling[None]]
    raw = np.stack([np.mean((q - y) ** 2, axis=(0, 1)) for q in forecasts])
    oos = 1 - raw / scale
    all_names = names + ["Trailing"]
    details = []
    blocks_out = {}
    mses = {}
    monthly = []
    raw_pred = []
    for name, q in zip(all_names, forecasts):
        for j in range(len(q)):
            tab = pd.DataFrame(q[j], columns=c["feature_set"])
            tab.insert(0, "month", months)
            raw_pred.append(tab.assign(source=name, draw=j))
        monthly.append(
            pd.DataFrame(q.mean(0), columns=c["feature_set"]).assign(
                source=name, month=months
            )
        )
    monthly.append(
        pd.DataFrame(y, columns=c["feature_set"]).assign(
            source="realized", month=months
        )
    )
    save("forecast_by_draw", pd.concat(raw_pred, ignore_index=True), True)
    save("forecast_monthly", pd.concat(monthly, ignore_index=True))
    for block in [6, 3, 12]:
        w = np.vstack(
            [np.full(n, 1 / n), weights(n, block, a["repetitions"], c["seed"] + block)]
        )
        draws = np.stack(
            [
                resampled_corr(v[:1] if s in ("A", "B") else v, y, w)
                for s, v in zip(all_names, forecasts)
            ],
            axis=1,
        )
        blocks_out[block] = {
            key: draws[:, j, :].mean(1) for j, key in enumerate(all_names)
        }
        if block != 6:
            continue
        arr = draws.reshape(len(w), -1)
        bands = intervals(arr[0], arr[1:])
        for i, (k, v) in enumerate(zip(all_names, forecasts)):
            mse = (v - y) ** 2
            # Compare with a pre-evaluation constant forecast; no test mean in R2.
            r2 = 1 - (w @ mse.mean(0)) / (w @ ((y - prior) ** 2))
            mses[k] = r2.mean(1)
            if i < len(names):
                rp = resampled_corr(
                    coef[i].reshape(-1, n, 10), y, np.full((1, n), 1 / n)
                )[0]
            else:
                rp = draws[0, i]
            for j, sty in enumerate(c["feature_set"]):
                q = v[:, :, j]
                hit = ((q > 0) == (real[:, j] > 0)).mean()
                result = dict(
                    source=k,
                    style=sty,
                    r2=oos[i, j],
                    rank_model_corr=rp[j],
                    sign_hit=hit,
                    cov_bp=1.0e4
                    * (((q > 0) * 2.0 - 1.0) * (real[:, j] - real[:, j].mean())).mean(),
                    **bands.iloc[10 * i + j].to_dict(),
                )
                details.append(result)
    save("style_detail", pd.DataFrame(details))
    base = blocks_out[6]
    avg = np.column_stack(list(base.values()))
    tab = intervals(avg[0], avg[1:])
    tab.insert(0, "source", all_names)
    tab["r2"] = oos.mean(1)
    tab["r2_low"] = [np.quantile(u[1:], 0.025) for u in mses.values()]
    tab["r2_high"] = [np.quantile(u[1:], 0.975) for u in mses.values()]
    tab["industry_model_corr"] = (
        pd.DataFrame(details)
        .groupby("source")
        .rank_model_corr.mean()
        .loc[all_names]
        .to_numpy()
    )
    tab["sign_hit"] = (
        pd.DataFrame(details)
        .groupby("source")
        .sign_hit.mean()
        .loc[all_names]
        .to_numpy()
    )
    tab["positive_styles"] = (bands.estimate.to_numpy().reshape(-1, 10) > 0).sum(1)
    save("style_summary", tab)
    return blocks_out


def paired(c, months, net, stats, save):
    acc = c["acceptance"]
    primary = acc["main"]
    combos = acc["pairs"] + [
        "H-C",
        "H-D",
        "D-Static",
        "Q-Static",
        "F-Static",
        "C-Static",
        "G-Static",
        "R-Static",
        "A-Static",
        "B-Static",
        "D-Trailing",
        "Q-Trailing",
        "F-Trailing",
        "C-Trailing",
        "G-Trailing",
        "D-F",
        "Q-D",
        "F-E",
        "Q-F",
        "D-R",
        "G-F",
        "H-Static",
        "H-Trailing",
        "D-G",
        "E-Static",
    ]
    months = np.asarray(months)
    meta = []
    deltas = []
    for pair in combos:
        l, r = pair.split("-")
        for route in ["P0", "P1"]:
            for model in [
                "Direct",
                "Style",
                "ZeroStyle",
                "ZeroDirect",
                "Gain",
                "ZeroGain",
            ]:
                if r in ("Static", "Trailing") and model not in ("Style", "ZeroStyle"):
                    continue

                def series(name):
                    if "Gain" in model:
                        return (
                            net[name, route, model.replace("Gain", "Style")]
                            - net[name, route, model.replace("Gain", "Direct")]
                        )
                    return net[name, route, model]

                d = series(l) - series(r)
                deltas.append(d)
                meta.append(
                    (
                        pair,
                        route,
                        model,
                        pair in primary and model in ("Style", "ZeroStyle", "Gain"),
                    )
                )
    for name in list(stats[6].keys())[:-1]:
        for route in ["P0", "P1"]:
            g = net[name, route, "Style"] - net[name, route, "Direct"]
            m = net[name, route, "Matched"] - net[name, route, "MatchedDirect"]
            for label, d in [("Gain", g), ("MidGain", m), ("Attenuation", g - m)]:
                deltas.append(d)
                meta.append((name, route, label, False))
    x = 1.0e4 * np.array(deltas).T
    tag = pd.DataFrame(meta, columns=["pair", "route", "metric", "main"])
    tag["first"] = x[:32].mean(0)
    tag["second"] = x[32:].mean(0)
    tag["win"] = (x > 0).mean(0)
    tag["ex2025"] = x[~np.char.startswith(months.astype(str), "2025")].mean(0)
    tag["ex_best"] = (x.sum(0) - x.max(0)) / (len(x) - 1)
    signal_pairs = [key for key in combos if key.split("-")[1] not in ["Static"]]
    extras = pd.DataFrame(
        [
            dict(pair=k, route="IC", metric="Corr", main=k in primary)
            for k in signal_pairs
        ]
    )
    tag = pd.concat([tag, extras], ignore_index=True)
    tables = []
    for block in [6, 3, 12]:
        w = np.vstack(
            [
                np.full(len(x), 1.0 / len(x)),
                weights(len(x), block, acc["repetitions"], c["seed"] + block),
            ]
        )
        delta = np.stack(
            [
                stats[block][k.split("-")[0]] - stats[block][k.split("-")[1]]
                for k in signal_pairs
            ],
            axis=1,
        )
        vals = np.column_stack([w @ x, delta])
        tab = test_stats(tag.to_dict("records"), vals, tag.main)
        tab["block"] = block
        tab["pass_gain"] = (
            (tab.route != "IC")
            & (tab.estimate > acc["margin_bp"])
            & (tab.first > 0)
            & (tab.second > 0)
            & (tab.joint_lo > 0)
        )
        tables.append(tab)
    full = pd.concat(tables, ignore_index=True)
    save("paired", full)
    main = full[full.main & full.block.eq(6)]
    assert len(main) == 28
    save("primary", main)
    return int(main.pass_gain.sum())
