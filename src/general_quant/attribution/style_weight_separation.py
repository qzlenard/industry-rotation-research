"""Pathwise exact arm controls, trading, and time-clustered inference for A0-A4."""

import numpy as np
import pandas as pd

from general_quant.portfolio.style_weight_frontier import positions
from .style_axis_mechanism import block_weights
from .style_family_losses import accounts, corr, rank, summary
from .style_gp_scale import account


def nested_net(actions, picks, y):
    """Eight training validation months, separate continuous accounts per input and rho."""
    n, h, r, p = actions.shape
    selected = picks[np.arange(n)[:, None, None, None], np.arange(p), actions]
    w = positions(selected.reshape(n, -1, 5), 1.0)
    gross, trade = accounts(w, y)
    return (gross * 1.0e4 - 10 * trade).reshape(h, r, p, n)


def turnover_matrix(weights, y):
    """Return transition costs [path,time,previous arm,current arm]."""
    t, p, k, _ = weights.shape
    out = np.ones((p, t, k, k))
    post = weights[:-1] * (1 + y[:-1, None, None, :])
    post /= post.sum(-1, keepdims=True)
    for i in range(k):
        out[:, 1:, i, :] = (
            abs(weights[1:] - post[:, :, i : i + 1]).sum(-1).transpose(1, 0, 2)
        )
    return out


def shuffled_turn(counts, transition):
    """Exact expected trading under a uniform permutation, without replacement."""
    n = transition.shape[1]
    if n < 2 or not np.all(counts.sum(1) == n):
        raise ValueError("invalid schedule length")
    weights = (
        counts[:, :, None]
        * (counts[:, None, :] - np.eye(counts.shape[1]))
        / (n * (n - 1))
    )
    return np.einsum("pij,ptij->pt", weights, transition)


def timing_matrix(arm, realized, fixed):
    """w @ H @ w is the spread with frequencies re-estimated under calendar weights w."""
    p, t, k = fixed.shape
    one_hot = arm.transpose(1, 0, 2).reshape(t, p * k)
    f = fixed.transpose(1, 0, 2).reshape(t, p * k)
    # Each row pairs its calendar's chosen arm with every column's payoffs.
    # The realized term is linear in w, so it must be broadcast over rows.
    mat = realized.mean(0)[None, :] - (one_hot @ f.T) / p
    return (
        mat
        if abs(mat.sum() / t**2) > 1.0e-11 or np.any(arm != arm[:, :1])
        else np.zeros_like(mat)
    )


def half_diff(arm, realized, fixed, subset):
    freq = arm[:, subset].mean(1)
    return (
        realized[:, subset] - np.einsum("pk,ptk->pt", freq, fixed[:, subset])
    ).mean()


def timing(acc, fixed, actions, transition):
    """Separate economic timing, trading costs, and the legacy same-frequency comparison."""
    arm = np.eye(fixed["gross"].shape[-1])[actions.T]
    cnt = arm.sum(1)
    freq = arm.mean(1)

    def mix(key):
        return np.einsum("pk,ptk->pt", freq, fixed[key])

    def current(key):
        return np.einsum("ptk,ptk->pt", arm, fixed[key])

    np.testing.assert_allclose(current("gross"), acc["gross"], atol=1.0e-8, rtol=0)
    actual = acc["net10"]
    same = mix("net10")
    delta = actual - same
    dynamic = current("net10") - same
    cost = actual - current("net10")
    gross = acc["gross"] - mix("gross")
    trading = (mix("turn") - acc["turn"]) * 10.0
    shuffled = actual - (mix("gross") - 10.0 * shuffled_turn(cnt, transition))
    np.testing.assert_allclose(dynamic + cost, delta, atol=1.0e-8)
    np.testing.assert_allclose(gross + trading, delta, atol=1.0e-8)
    h = timing_matrix(arm, actual, fixed["net10"])
    np.testing.assert_allclose(h.mean(), delta.mean(), atol=1.0e-8)
    # These half-sample contrasts each recompute their own arm frequencies.
    first = half_diff(arm, actual, fixed["net10"], slice(0, 32))
    second = half_diff(arm, actual, fixed["net10"], slice(32, 64))
    no2026 = half_diff(arm, actual, fixed["net10"], slice(0, 60))
    chosen = np.argsort(delta.mean(0), kind="stable")[:-5]
    by_target = delta.reshape(3, 24, 64).mean((1, 2))
    means = dict(
        matched=same.mean(),
        mean=delta.mean(),
        gross_timing=gross.mean(),
        fee_diff=trading.mean(),
        shuffle=shuffled.mean(),
        legacy=dynamic.mean(),
        switch_fee=cost.mean(),
        first=first,
        second=second,
        no2026=no2026,
        no5=half_diff(arm, actual, fixed["net10"], chosen),
        targets=int((by_target > 1.0e-9).sum()),
        L2=by_target[0],
        U=by_target[1],
        L3=by_target[2],
        positive_draws=int((delta.reshape(3, 24, 64).mean((0, 2)) > 1.0e-9).sum()),
        wins=int((delta.mean(0) > 1.0e-9).sum()),
        changed=(np.diff(actions, axis=0) != 0).mean(),
        distinct=(cnt > 0).sum(1).mean(),
        static_paths=int(((cnt > 0).sum(1) == 1).sum()),
    )
    for rate in (0, 10, 20, 50):
        name = "net" + str(rate)
        means["delta" + str(rate)] = (acc[name] - mix(name)).mean()
    residuals = {
        key: (acc[key] - mix(key))
        for key in ("beta_joint", "eight_joint", "residual", "hits", "ic")
    }
    np.testing.assert_allclose(
        sum(residuals[key] for key in ("beta_joint", "eight_joint", "residual")),
        gross,
        rtol=0,
        atol=1.0e-7,
    )
    means.update({"diff_" + k: v.mean() for k, v in residuals.items()})
    return (
        means,
        h,
        dict(
            same=same,
            timing=delta,
            shuffled=shuffled,
            gross_timing=gross,
            fee_diff=trading,
        ),
        cnt,
    )


def draws(mat, weights):
    return ((weights @ mat) * weights).sum(1)


def describe(samples):
    x = np.where(abs(samples) < 1.0e-10, 0.0, samples)
    return dict(
        zip(
            ("low", "q25", "median", "q75", "high", "gt0"),
            [*np.quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975]), (x > 0).mean()],
        )
    )


def inference(meta, sims, cfg):
    """Joint 30-contrast family on P0. Duplicates remain visible in the family."""
    keys = [k for k in meta if k[1] == "P0" and k[2] in cfg["matrix"]["primary"]]
    assert len(keys) == cfg["acceptance"]["simultaneous"]
    mean = np.array([meta[k]["mean"] for k in keys])
    samples = np.stack([sims[k][6] for k in keys])
    sd = samples.std(1, ddof=1)
    statistic = np.divide(
        abs(samples - mean[:, None]),
        sd[:, None],
        out=np.zeros_like(samples),
        where=sd[:, None] > 1.0e-10,
    )
    quantile = np.quantile(statistic.max(0), 0.95)
    primary, contrasts = [], []
    for k, se in zip(keys, sd):
        model, _, rule, signal = k
        m = meta[k]
        pair = (model, "P1", rule, signal)
        p1 = meta[pair]["mean"]
        lo, hi = m["mean"] - se * quantile, m["mean"] + se * quantile
        passed = (
            m["mean"] > cfg["acceptance"]["margin_bp"]
            and m["targets"] >= 2
            and min(lo, m["first"], m["second"], m["gross_timing"], m["shuffle"], p1)
            > 1.0e-9
        )
        primary.append(
            dict(**m, P1=p1, sim_low=lo, sim_high=hi, critical=quantile, passed=passed)
        )
        if signal == "both":
            for a in (k, pair):
                for single in ("age", "gp"):
                    b = (*a[:3], single)
                    contrasts.append(
                        dict(
                            model=model,
                            route=a[1],
                            rule=rule,
                            relative_to=single,
                            mean=meta[a]["mean"] - meta[b]["mean"],
                            raw=meta[a]["net"] - meta[b]["net"],
                            **describe(sims[a][6] - sims[b][6]),
                        )
                    )
    return pd.DataFrame(primary), pd.DataFrame(contrasts)


def ledgers(picks, ratios, score, y, ex, cov, budget, realized):
    result, w = account(picks, ratios, y, ex, cov, budget, realized)
    result["ic"] = corr(rank(score), rank(y)[:, None, :]).T
    np.testing.assert_array_equal(
        np.sort(np.argsort(-score, axis=-1, kind="stable")[:, :, :5], axis=2), picks
    )
    return result, w


def performance(acc, months, idx, meta, bench, costs):
    perf = []
    for rate in costs:
        v = summary(acc["net" + str(rate)] * 1.0e-4, bench * 1.0e-4)
        perf.append(idx.assign(**meta, bps=rate, cash=0.0, **v))
    x = acc["net10"] * 1.0e-4
    yearly = []
    for year in np.unique([s[:4] for s in months]):
        use = np.array([d[:4] == year for d in months])
        yearly.append(
            idx.assign(
                **meta,
                year=year,
                months=int(use.sum()),
                growth=np.prod(1 + x[:, use], 1) - 1,
                benchmark=np.prod(1 + bench[use] * 1.0e-4) - 1,
            )
        )
    res = dict(
        annual=perf[1].annual.median(),
        dd=perf[1].dd.median(),
        sharpe=perf[1].sharpe.median(),
        net=acc["net10"].mean(),
        active=acc["net10"].mean() - bench.mean(),
        avg_k=acc["k"].mean(),
        te=acc["te"].mean(),
        hits=acc["hits"].mean(),
        ic=acc["ic"].mean(),
        turnover=acc["turn"].mean(),
        beta=acc["beta"].mean(),
    )
    return res, perf, yearly


def resampling(cfg):
    return {
        b: block_weights(
            dict(bootstrap=cfg["acceptance"]["bootstrap"], seed=cfg["seed"]), b
        )
        for b in (3, 6, 12)
    }
