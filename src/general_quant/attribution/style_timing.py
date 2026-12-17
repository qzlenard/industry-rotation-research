"""Multi-window, paired accounts and retrospective phase diagnostics for GP timing."""

import numpy as np
import pandas as pd
from .style_family_losses import accounts, corr, rank, summary
from .style_opportunity import top_weights
from general_quant.backtest.style_sleeves import ledger
from general_quant.portfolio.beta_sleeve import common_budget


def phase_diagnostics(p, z, b, y, control, targets, feature_set):
    """Ex post only. No phase-specific tradeable score, weight or return path is returned."""
    n, t, k = p.shape
    labels = np.repeat(targets, n // len(targets))
    draws = np.tile(np.arange(n // len(targets)), len(targets))
    if len(labels) != n or b.shape != (t, k):
        raise ValueError("unaligned forecast axes")
    phases = []
    for lag in range(t):
        shifted = np.roll(p, lag, axis=1)
        rho = corr(shifted.transpose(0, 2, 1), b.T)
        value = np.einsum(
            "tpi,ti->pt", top_weights(np.einsum("ptk,tik->tpi", shifted, z)), y
        )
        row = pd.DataFrame(rho, columns=feature_set)
        row["coverage"] = row.notna().sum(axis=1)
        row["rho"] = row[feature_set].mean(axis=1)
        row["gross_edge"] = (value - control).mean(1)
        phases.append(row.assign(shift=lag, target=labels, draw=draws))
    detail = pd.concat(phases, ignore_index=True)
    by = detail.groupby(["shift", "target"], as_index=False)[
        ["rho", "gross_edge", "coverage"] + feature_set
    ].mean()
    overall = (
        by.groupby("shift", as_index=False).mean(numeric_only=True).assign(target="ALL")
    )
    full = pd.concat([by, overall], ignore_index=True)
    style = full.drop(columns="rho").melt(
        id_vars=["shift", "target"],
        value_vars=feature_set,
        var_name="style",
        value_name="rho",
    )
    style["rank"] = style.groupby(["target", "style"]).rho.rank(
        method="max", ascending=False
    )
    full = full.drop(columns=feature_set)
    for var in ["rho", "gross_edge"]:
        full[var + "_rank"] = full.groupby("target")[var].rank(
            method="max", ascending=False
        )
        reference = full.loc[full["shift"] != 0].groupby("target")[var].median()
        full[var + "_minus_median"] = full[var] - full.target.map(reference)
    return full, detail, style


def compatibility(p, y, z, cov, book, old, paths, rates):
    """First recover both historical accounts, including their original common budget."""
    scores = np.einsum("ptk,tik->tpi", p, z)
    weights = top_weights(scores)
    pos = pd.Index(book["path"]).get_indexer(paths)
    if (pos < 0).any():
        raise ValueError("no archived holding for a path")
    idx = np.argsort(-scores, axis=-1, kind="stable")[..., :5]
    np.testing.assert_array_equal(idx, book["top"][:, pos])
    np.testing.assert_allclose(book["cov"], cov, rtol=0, atol=1e-12)
    alpha = book["ratio"][:, pos]
    mixed = 1 / 30 + (weights - 1 / 30) * alpha[..., None]
    te = np.sqrt(12 * np.einsum("tpi,tij,tpj->pt", mixed - 1 / 30, cov, mixed - 1 / 30))
    errors = {}

    def check(name, matrix):
        v = old.pivot(index="path", columns="origin", values=name).loc[paths].to_numpy()
        np.testing.assert_allclose(matrix, v, atol=1e-11, rtol=0)
        errors[name] = np.abs(matrix - v).max(axis=1)

    check("te", te)
    check("sleeve", alpha.T)
    for w, prefix, turn in [(weights, "pure", "raw_traded"), (mixed, "net", "traded")]:
        gross, traded = accounts(w, y)
        check(turn, traded)
        for bp in rates:
            check(prefix + str(bp), gross - traded * bp / 10000)
    return pd.DataFrame(
        dict(path=paths, months=len(y), holdings_verified=True, **errors)
    )


def common_sleeves(pure, cov, cap, meta):
    """Never let an extra diagnostic affect the core accounts."""
    core = ~meta["case"].str.startswith(("D0v", "D2b")).to_numpy()
    check = ~core | meta["case"].eq("D1").to_numpy()
    w, ratio, risk, te = common_budget(pure[:, core], cov, cap)
    sw, sr, raw, ste = common_budget(pure[:, check], cov, te[:, 0])
    risk_all = np.zeros(pure.shape[:2])
    risk_all[:, core] = risk
    risk_all[:, check] = raw
    if (
        np.ptp(te, axis=1).max() > 1e-12
        or np.ptp(ste, axis=1).max() > 1e-12
        or (ste[:, 0] > te[:, 0] + 1e-12).any()
    ):
        raise ArithmeticError("common risk target mismatch")
    stats = dict(
        core=te[:, 0],
        check=ste[:, 0],
        cap=cap,
        error=np.ptp(te, axis=1),
        check_error=np.ptp(ste, axis=1),
        paths=int(core.sum()),
        diagnostic_paths=int(check.sum()),
    )
    routes = [
        ("P0", np.ones(len(meta), bool), pure, np.ones_like(risk_all), risk_all),
        ("P1", core, w, ratio, te),
        ("P1_check", check, sw, sr, ste),
    ]
    return routes, stats


def account_panel(meta, pred, score, z, y, b, res, sd, months, ids, cov, cap, cfg):
    """Preserve the trade, scoring and realized-exposure clocks separately."""
    pure = top_weights(score)
    best = top_weights(y)
    base = ledger(np.full_like(y, 1 / y.shape[1]), y, cfg["costs_bps"])
    order = np.argsort(-score, axis=2, kind="stable")
    top = order[:, :, :5].transpose(1, 0, 2)
    actual = rank(-y)
    picked_ranks = np.take_along_axis(
        np.broadcast_to(actual, (len(meta), *y.shape)), top, 2
    )
    overlap = np.einsum("tpi,ti->pt", pure, best) * 25
    new = np.full(overlap.shape, np.nan)
    new[:, 1:] = np.rint(5 - 25 * (pure[1:] * pure[:-1]).sum(2).T)
    missed = (best[:, None, :] * (pure == 0) * y[:, None, :]).sum(2).T
    false = (pure * (best[:, None, :] == 0) * y[:, None, :]).sum(2).T
    keys = ["window", "path", "case", "target", "draw"]
    paths = meta.loc[meta.index.repeat(len(y)), keys].reset_index(drop=True)
    paths["origin"] = np.tile(months, len(meta))
    for j in range(5):
        paths["industry" + str(j + 1)] = ids[top[:, :, j].ravel()]
        paths["realized_rank" + str(j + 1)] = picked_ranks[:, :, j].ravel()
    for j, name in enumerate(cfg["feature_set"]):
        paths[name] = pred[:, :, j].ravel()
    rho = corr(pred.transpose(0, 2, 1), b.T)
    static = np.ptp(pred, axis=1) == 0
    rho[static] = np.nan
    hit = pred * b > 0
    mse = ((pred - b) / sd) ** 2
    styles = meta.loc[meta.index.repeat(b.shape[1]), keys].reset_index(drop=True)
    styles["style"] = np.tile(cfg["feature_set"], len(meta))
    styles["rho"] = rho.ravel()
    styles["hit"] = hit.mean(1).ravel()
    styles["mse"] = mse.mean(1).ravel()
    styles["constant"] = static.ravel()
    common = dict(
        ic=corr(rank(score), rank(y)[:, None]).T,
        overlap=overlap,
        new_industries=new,
        missed=missed,
        false_pick=false,
        regret=missed - false,
        direction=hit.mean(2),
        mse=mse.mean(2),
        style_ic=corr(rank(score), rank(y - res)[:, None]).T,
    )
    routes, budget = common_sleeves(pure, cov, cap, meta)
    rows, metrics, years, data = [], [], [], {}
    for route, mask, w, ratio, risk in routes:
        sel = meta[mask].reset_index(drop=True).assign(route=route)
        gross, traded = accounts(w, y)
        expo = np.einsum("tpi,tik->ptk", w - 1 / y.shape[1], z)
        pieces = expo * b
        rest = np.einsum("tpi,ti->pt", w, res)
        err = gross - y.mean(1) - pieces.sum(2) - rest
        np.testing.assert_allclose(err, 0, atol=1e-11)
        np.testing.assert_allclose(w.sum(2), 1, atol=1e-12)
        if route == "P0":
            np.testing.assert_allclose(
                gross + common["regret"],
                np.sum(best * y, axis=1)[None, :] + np.zeros_like(gross),
                atol=1e-12,
            )
        m = {k: v[mask] for k, v in common.items()}
        m.update(
            gross=gross,
            traded=traded,
            factor=pieces.sum(2),
            residual=rest,
            sleeve=ratio.T,
            te=risk.T,
            raw_te=routes[0][-1][:, mask].T,
            closure=err,
            hhi=(w * w).sum(2).T,
            benchmark=np.broadcast_to(y.mean(1), gross.shape),
        )
        for j, name in enumerate(cfg["feature_set"]):
            m["expo_" + name] = expo[:, :, j]
            m["pnl_" + name] = pieces[:, :, j]
        for bp in cfg["costs_bps"]:
            returns = gross - traded * (bp / 10000)
            m["net" + str(bp)] = returns
            ref = base["net" + str(bp)].to_numpy()
            active = returns - ref
            met = summary(returns, ref)
            for n in (12, 24):
                rolling = np.lib.stride_tricks.sliding_window_view(
                    active, n, axis=1
                ).mean(2)
                m["roll" + str(n) + "_" + str(bp)] = np.pad(
                    rolling, ((0, 0), (n - 1, 0)), constant_values=np.nan
                )
            totals = []
            for year in sorted(set(s[:4] for s in months)):
                ix = np.array([s[:4] == year for s in months])
                ret = np.prod(1 + returns[:, ix], axis=1) - 1
                totals.append(ret)
                years.append(
                    sel.assign(
                        bps=bp,
                        year=year,
                        n=int(ix.sum()),
                        net=ret,
                        active=ret - (np.prod(1 + ref[ix]) - 1),
                        turn=traded[:, ix].mean(1),
                    )
                )
            met.update(
                total=(1 + returns).prod(1) - 1,
                worst_year=np.min(totals, axis=0),
                turn=traded.mean(1),
                cost=traded.mean(1) * bp / 10000,
                cash=0.0,
                concentration=m["hhi"].mean(1),
                rank_ic=m["ic"].mean(1),
                overlap=m["overlap"].mean(1),
                change=m["new_industries"][:, 1:].mean(1),
                te=risk.mean(0),
                sleeve=ratio.mean(0),
                direction=m["direction"].mean(1),
            )
            metrics.append(sel.assign(bps=bp, **met))
        body = sel.loc[sel.index.repeat(len(y))].reset_index(drop=True)
        body["origin"] = np.tile(months, len(sel))
        rows.append(
            pd.concat(
                [body, pd.DataFrame({k: v.ravel() for k, v in m.items()})], axis=1
            )
        )
        data[route] = (sel, m)
    return data, dict(
        monthly=pd.concat(rows, ignore_index=True),
        paths=paths,
        styles=styles,
        accounts=pd.concat(metrics, ignore_index=True),
        yearly=pd.concat(years, ignore_index=True),
        budget=pd.DataFrame(dict(origin=months, window=meta.window.iloc[0], **budget)),
    )
