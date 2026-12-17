"""Ex-post decomposition of projected scores in their original financial coordinates."""

import numpy as np
import pandas as pd


def normalized_terms(coeff, relation, payoff):
    """Each coordinate uses the full forecast volatility as its common denominator."""
    f, g = coeff, relation[:, None, :]
    value = f * g
    mu, avg = f.mean(0), g.mean(0)
    y = payoff - payoff.mean()
    den = value.sum(2).std(0) * y.std()
    if np.min(den) < 1.0e-14:
        raise ValueError("undefined correlation")

    def contribution(v):
        return (v * y[:, None, None]).mean(0) / den[:, None]

    total = contribution(value)
    signal = contribution((f - mu) * avg)
    relation_change = contribution((g - avg) * mu)
    interaction = contribution((g - avg) * (f - mu))
    np.testing.assert_allclose(
        signal + relation_change + interaction, total, atol=1.0e-10
    )
    return dict(
        total=total,
        coefficient=signal,
        overlap=relation_change,
        interaction=interaction,
    )


def score_components(sc, models, z, y, exposure, features, timing):
    s = sc[:, models.index("O0")]
    coeff = np.linalg.pinv(z) @ s.transpose(0, 2, 1)
    raw = z @ coeff
    np.testing.assert_allclose(raw.transpose(0, 2, 1), s, rtol=0, atol=1.0e-10)
    leg = z[:, :, [0, 9]] @ coeff[:, [0, 9]]
    np.testing.assert_allclose(
        leg.transpose(0, 2, 1), sc[:, models.index("Leg")], rtol=0, atol=1.0e-10
    )
    pair = exposure[:, :, 1:]
    proj = pair @ (pair.transpose(0, 2, 1) @ raw) / 30
    np.testing.assert_allclose(
        proj.transpose(0, 2, 1), sc[:, models.index("Proj")], rtol=0, atol=1.0e-10
    )
    rows, pred, price = [], [], []
    for j, key in enumerate(("beta", "C", "D")):
        q = exposure[:, :, j]
        v = q / (q * q).sum(1, keepdims=True)
        a = np.einsum("ti,tik->tk", v, z)
        premium = np.sum(v * (y - y.mean(1, keepdims=True)), axis=1) * 1.0e4
        terms = normalized_terms(coeff.transpose(0, 2, 1), a, premium)
        forecast = np.einsum("tmpi,ti->tmp", sc, v)
        np.testing.assert_allclose(
            forecast[:, models.index("O0")],
            forecast[:, models.index("Proj")],
            atol=1.0e-10,
        )
        test = timing[
            (timing.axis == key)
            & (timing.route == "P0")
            & (timing.target == "ALL")
            & (timing.model == "O0")
        ]
        assert abs(terms["total"].mean(0).sum() - test.pearson.item()) < 1.0e-10
        for label, sl in [
            ("ALL", slice(None)),
            ("L2", slice(24)),
            ("U", slice(24, 48)),
            ("L3", slice(48, 72)),
        ]:
            for name, group in [(f, [h]) for h, f in enumerate(features)] + [
                ("Eight", range(1, 9)),
                ("Beta", [0, 9]),
            ]:
                rows.append(
                    dict(
                        axis=key,
                        target=label,
                        factor=name,
                        **{k: r[sl][:, group].sum(1).mean() for k, r in terms.items()},
                    )
                )
        pred.append(forecast)
        price.append(premium)
    return pd.DataFrame(rows), np.stack(pred, axis=1), np.stack(price, axis=1)


def sampled_corr(w, x, y):
    """Time-weighted correlations, kept separate across forecast paths."""
    mu = w @ x
    avg = w @ y
    vx = w @ (x * x) - mu * mu
    vy = w @ (y * y) - avg * avg
    if vx.min() <= 0 or vy.min() <= 0:
        raise ValueError("sample with no time variation")
    return (w @ (x * y) - mu * avg) / np.sqrt(vx * vy)


def sign_summary(values, tol=1.0e-12):
    """Identical projections have no meaningful positive resample share."""
    if not np.isfinite(values).all():
        raise ValueError("non-finite comparison")
    exact = abs(values).max() < tol
    return (
        (np.zeros_like(values), True, np.nan)
        if exact
        else (values, False, (values[1:] > 0).mean())
    )


def compare(w, pred, price, models, pairs, monthly):
    r = {}
    for j, axis in enumerate(("beta", "C", "D")):
        x = pred[:, j].reshape(len(pred), -1)
        vals = sampled_corr(w, x, price[:, j : j + 1])
        r[axis] = vals.reshape(len(w), len(models), -1).mean(2)
    rows = []
    for a, b in pairs:
        for key, value in {
            **{
                ax: rc[:, models.index(a)] - rc[:, models.index(b)]
                for ax, rc in r.items()
            },
            **{
                rt: w @ (monthly[rt, a].net10 - monthly[rt, b].net10).to_numpy()
                for rt in ("P0", "P1")
            },
        }.items():
            value, identical, share = sign_summary(value)
            low, q25, med, q75, high = np.quantile(
                value[1:], [0.025, 0.25, 0.5, 0.75, 0.975]
            )
            rows.append(
                dict(
                    pair=a + "-" + b,
                    metric=key,
                    value=value[0],
                    low=low,
                    q25=q25,
                    median=med,
                    q75=q75,
                    high=high,
                    gt0=share,
                    equal_within_tolerance=identical,
                )
            )
    return pd.DataFrame(rows)
