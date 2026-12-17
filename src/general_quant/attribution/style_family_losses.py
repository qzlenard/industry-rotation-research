"""Allocation accounts and paired, time-clustered inference for fixed historical GP samples."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from general_quant.models.style_alignment import blocks, fdr
from general_quant.attribution.style_gp_pooling import inference
from general_quant.attribution.style_opportunity import top_weights
from general_quant.portfolio.beta_sleeve import common_budget
from general_quant.backtest.style_sleeves import ledger


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=abs(b) > 1.0e-14)


def corr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return divide(
        (a * b).sum(-1), np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    )


def rank(a):
    return rankdata(a, axis=-1)


def summary(r, base):
    curve = np.cumprod(1 + r, axis=1)
    ann = curve[:, -1] ** (12 / r.shape[1]) - 1
    dd = (curve / np.maximum(1, np.maximum.accumulate(curve, axis=1)) - 1).min(1)
    vol = r.std(1) * np.sqrt(12)
    diff = r - base
    neg = r < 0
    mu = divide((neg * r).sum(1), neg.sum(1))
    down = np.sqrt(12 * divide((((r - mu[:, None]) * neg) ** 2).sum(1), neg.sum(1)))
    return dict(
        annual=ann,
        active=ann - (np.prod(1 + base) ** (12 / r.shape[1]) - 1),
        vol=vol,
        dd=dd,
        calmar=divide(ann, -dd),
        sharpe=divide(ann, vol),
        sortino=divide(ann, down),
        ir=divide(diff.mean(1) * np.sqrt(12), diff.std(1)),
        win=(r > 0).mean(1),
        worst=r.min(1),
        net=r.mean(1),
        tracking=diff.std(1) * np.sqrt(12),
        **{
            f"worst{k}": np.lib.stride_tricks.sliding_window_view(diff, k, axis=1)
            .mean(2)
            .min(1)
            for k in (12, 24)
        },
    )


def accounts(w, y):
    gross = np.einsum("tpi,ti->pt", w, y)
    traded = np.ones_like(gross)
    before = w[:-1] * (1 + y[:-1, None, :]) / (1 + gross.T[:-1, :, None])
    traded[:, 1:] = abs(w[1:] - before).sum(2).T
    for i in (0, w.shape[1] // 2, w.shape[1] - 1):
        control = ledger(w[:, i], y, [0, 10, 20, 50])
        np.testing.assert_allclose(traded[i], control.traded, atol=1e-13)
        np.testing.assert_allclose(
            gross[i] - traded[i] * 0.001, control.net10, atol=1e-13
        )
    return gross, traded


def results(meta, pred, d, scores, pure, w, te, ratio, c):
    months = d["months"][36:]
    y = d["y"][36:]
    b = d["b"][36:]
    sd = d["b"][:35].std(0)
    p = pred[:, 36:]
    n = len(months)
    best = top_weights(y)
    equal = y.mean(1)
    explained = y - d["res"][36:] - equal[:, None]
    piece = np.einsum("tpi,ti->pt", w, explained)
    rest = np.einsum("tpi,ti->pt", w, d["res"][36:])
    gross, turn = accounts(w, y)
    raw, rawturn = accounts(pure, y)
    np.testing.assert_allclose(piece + rest + equal, gross, atol=2e-12, rtol=0)
    ic = corr(rank(scores), rank(y)[:, None]).T
    overlap = np.einsum("tpi,ti->pt", pure, best) * 25
    smse = ((p - b) / sd) ** 2
    style_ic = corr(rank(scores), rank(explained)[:, None]).T
    hit = p * b > 0
    beta = np.einsum("tpi,ti->pt", w - 1 / 30, d["physical"][36:])
    nets = {f"net{k}": gross - turn * k / 10000 for k in c["costs_bps"]}
    pure_nets = {f"pure{k}": raw - rawturn * k / 10000 for k in c["costs_bps"]}
    monthly = dict(
        ic=ic,
        overlap=overlap,
        style=piece,
        residual=rest,
        beta=beta,
        traded=turn,
        raw_traded=rawturn,
        sleeve=ratio.T,
        style_ic=style_ic,
        mse=smse.mean(2),
        direction=hit.mean(2),
        te=te.T,
        equal=np.broadcast_to(equal, gross.shape),
        hhi=(w * w).sum(2).T,
        **nets,
        **pure_nets,
    )
    paths = meta.path.to_numpy()
    data = pd.DataFrame(
        dict(
            path=np.repeat(paths, n),
            origin=np.tile(months, len(paths)),
            **{k: v.ravel() for k, v in monthly.items()},
        )
    )
    metrics = []
    for route, values, trading in [("pure", raw, rawturn), ("matched", gross, turn)]:
        for rate in c["costs_bps"]:
            v = values - trading * rate / 10000
            bench = equal.copy()
            bench[0] -= rate / 10000
            bench[1:] -= (
                abs((1 + y[:-1]) / (1 + equal[:-1, None]) - 1).mean(1) * rate / 10000
            )
            metrics.append(
                pd.DataFrame(
                    dict(
                        path=paths,
                        route=route,
                        bps=rate,
                        turn=trading.mean(1),
                        cost=trading.mean(1) * rate / 10000,
                        **summary(v, bench),
                    )
                )
            )
    metrics = pd.concat(metrics, ignore_index=True)
    cor = corr(p.transpose(0, 2, 1), b.T)
    stats = pd.DataFrame(
        dict(
            path=np.repeat(paths, 10),
            style=np.tile(c["feature_set"], len(paths)),
            rho=cor.ravel(),
            hit=hit.mean(1).ravel(),
            mse=smse.mean(1).ravel(),
        )
    )
    train_scores = np.einsum("ptk,tik->tpi", pred[:, :35], d["z"][:35])
    training, tc = accounts(top_weights(train_scores), d["y"][:35])
    detail = pd.DataFrame(
        dict(
            path=paths,
            ic=ic.mean(1),
            icir=divide(ic.mean(1), ic.std(1)),
            overlap=overlap.mean(1),
            style_ic=style_ic.mean(1),
            rho=cor.mean(1),
            mse=smse.mean((1, 2)),
            hit=hit.mean((1, 2)),
            abs_beta=abs(beta).mean(1),
            hhi=(w * w).sum(2).mean(0),
            style=piece.mean(1),
            residual=rest.mean(1),
            fit_train_ic=corr(rank(train_scores), rank(d["y"][:35])[:, None]).mean(0),
            fit_train_pure10=np.prod(1 + training - 0.001 * tc, axis=1) ** (12 / 35)
            - 1,
        )
    )
    res = meta.merge(detail, on="path").merge(
        metrics.query('route=="matched" and bps==10'), on="path"
    )
    res["pure"] = metrics.query('route=="pure" and bps==10').annual.to_numpy()
    yearly = []
    for year in np.unique(np.array([v[:4] for v in months])):
        ix = np.array([v.startswith(year) for v in months])
        yearly.append(
            pd.DataFrame(
                dict(
                    path=paths,
                    year=year,
                    months=ix.sum(),
                    ic=ic[:, ix].mean(1),
                    net=np.prod(1 + nets["net10"][:, ix], axis=1) - 1,
                    pure=np.prod(1 + pure_nets["pure10"][:, ix], axis=1) - 1,
                    style=piece[:, ix].mean(1),
                    residual=rest[:, ix].mean(1),
                )
            )
        )
    return dict(
        monthly=data,
        results=res,
        metrics=metrics,
        styles=stats,
        annual=pd.concat(yearly, ignore_index=True),
    )


def contrasts(meta, monthly, pure, cov, ceiling, d, c):
    boot = blocks(64, c["block"], c["bootstrap"], c["seed"])
    keep = np.array([not s.startswith("2024") for s in d["months"][36:]])
    panel = {
        col: monthly.pivot(index="path", columns="origin", values=col)
        for col in (
            "net0",
            "net10",
            "net20",
            "net50",
            "pure10",
            "style",
            "residual",
            "ic",
            "overlap",
            "mse",
            "style_ic",
            "traded",
        )
    }
    paths = {
        key: g.sort_values("draw").path.to_numpy()
        for key, g in meta.groupby(["arm", "n", "design", "model"])
    }
    rows = []

    def pair(label, k, left, right):
        l, r = paths[left], paths[right]
        if len(r) == 1:
            r = np.repeat(r, len(l))
        assert len(l) == len(r) == 24
        dd = {a: v.loc[l].to_numpy() - v.loc[r].to_numpy() for a, v in panel.items()}
        diff = dd["net10"]
        curve = diff.mean(0)
        part = diff[: (3 if k == 192 else 7)]
        rows.append(
            dict(
                comparison=label,
                n=k,
                left="/".join(map(str, left)),
                right="/".join(map(str, right)),
                **inference(curve, boot),
                first=curve[:32].mean(),
                second=curve[32:].mean(),
                no24=curve[keep].mean(),
                wins=(diff.mean(1) > 0).sum(),
                s5_n=len(part),
                s5_wins=(part.mean(1) > 0).sum(),
                s5_mean=part.mean(),
                **{key: a.mean() for key, a in dd.items()},
            )
        )

    for n in c["nested"]:

        def key(m, design="A0", arm="S2"):
            return arm, n, design, m

        for design in ("A0", "A1", "A2", "A4"):
            pair(design, n, key("L3", design), key("L2", design))
            for model in (
                ("L0", "L1", "L2", "L3", "L4") if design == "A0" else ("L2", "L3")
            ):
                if design != "A0":
                    pair(design + "_" + model, n, key(model, design), key(model))
                else:
                    pair(model + "_vs_static", n, key(model), ("static", 0, "A0", "M0"))
        for model in ("L2", "L3"):
            if n <= 48:
                pair(
                    "S3_" + model, n, key(model, arm="S3pass"), key(model, arm="S3fail")
                )
            pair("S4_" + model, n, key(model, arm="S4pass"), key(model, arm="S4fail"))
            if n == 96:
                pair("A3_" + model, n, key(model, arm="A3"), key(model))
        u, v = key("U", "A5"), key("W", "A5")
        for label, left, right in [
            ("U-L2", u, key("L2")),
            ("W-L2", v, key("L2")),
            ("L3-U", key("L3"), u),
            ("L3-W", key("L3"), v),
        ]:
            pair(label, n, left, right)
    tests = pd.DataFrame(rows)
    main = tests.comparison == "A0"
    tests.loc[main, "q"] = fdr(tests.loc[main, "p"])
    tests["advance"] = (
        main
        & (tests.lower > 0)
        & (tests.q < 0.1)
        & (tests[["first", "second", "no24", "pure10", "net20"]] > 0).all(axis=1)
        & (tests.wins > 12)
        & (2 * tests.s5_wins > tests.s5_n)
    )
    # Retrospective completeness screen is never part of a primary risk target.
    sub = meta[
        (meta.arm == "S2")
        & meta.design.isin(["missing", "A0"])
        & meta.model.isin(["L2", "L3"])
    ].copy()
    w, _, _, risk = common_budget(pure[:, sub.path], cov, ceiling)
    gross, turn = accounts(w, d["y"][36:])
    sub["net"] = (gross - 0.001 * turn).mean(1)
    sub["annual"] = (1 + gross - 0.001 * turn).prod(1) ** (12 / 64) - 1
    sub["te"] = risk.mean(0)
    return dict(tests=tests, missing=sub)
