"""Ex-post arithmetic checks on complete Beta ledgers, with no new prediction."""

import numpy as np
import pandas as pd
from .style_axis_mechanism import block_weights


def component_split(x, f, w):
    """For every resample, recompute the two means before taking their product."""
    if x.ndim != 2 or x.shape != f.shape or w.shape[1] != len(x):
        raise ValueError("inconsistent exposure and realized slope dates")
    total = w @ (x * f).sum(1)
    fixed = ((w @ x) * (w @ f)).sum(1)
    return total, fixed, total - fixed


def time_split(c, months, y, z, ex, active, monthly):
    cd = ex[:, :, 1:]
    rest = z[:, :, 1:9]
    rate = (y - y.mean(1, keepdims=True))[:, :, None] * 1e4
    aux = np.concatenate([cd, rest], axis=-1)
    slopes = (np.linalg.pinv(aux) @ rate)[:, :, 0]
    liq = 1 + c["feature_set"].index("liquidity")
    v = cd - rest @ np.linalg.pinv(rest) @ cd

    def fit(x):
        return (np.linalg.pinv(x) @ rate)[:, :, 0]

    forms = {
        "physical_only": (ex[:, :, :1], fit(ex[:, :, :1])),
        "beta_first": (cd, fit(cd)),
        "beta_last": (v, fit(v)),
        "beta_joint": (cd, slopes[:, :2]),
        "common": (cd[:, :, :1], slopes[:, :1]),
        "difference": (cd[:, :, 1:], slopes[:, 1:2]),
        "liquidity": (aux[:, :, liq : liq + 1], slopes[:, liq : liq + 1]),
    }
    sw = np.vstack([np.full((1, len(months)), 1 / len(months)), block_weights(c, 6)])
    result, detail = [], []
    for route in c["b"]["matrix"]["routes"]:
        for a, b in c["b"]["matrix"]["pairs"]:
            diff = active[route, a] - active[route, b]
            for key, (basis, returns) in forms.items():
                x = np.einsum("ti,tik->tk", diff, basis)
                pnl = (x * returns).sum(1)
                if key != "physical_only":

                    def values(which):
                        m = monthly[route, which]
                        return (
                            m.common + m.difference if key == "beta_joint" else m[key]
                        )

                    np.testing.assert_allclose(
                        pnl, (values(a) - values(b)).to_numpy(), atol=1.0e-8
                    )
                obj = component_split(x, returns, sw)
                for term, w in zip(["total", "average", "time_covariance"], obj):
                    q = np.quantile(w[1:], [0.025, 0.25, 0.5, 0.75, 0.975])
                    result.append(
                        dict(
                            route=route,
                            pair=a + "-" + b,
                            basis=key,
                            term=term,
                            mean=w[0],
                            low=q[0],
                            q25=q[1],
                            median=q[2],
                            q75=q[3],
                            high=q[4],
                            gt0=(w[1:] > 0).mean(),
                        )
                    )
                for j in range(x.shape[1]):
                    detail.append(
                        pd.DataFrame(
                            dict(
                                route=route,
                                pair=a + "-" + b,
                                origin=months,
                                basis=key,
                                axis=j,
                                exposure=x[:, j],
                                premium_bp=returns[:, j],
                                payoff_bp=x[:, j] * returns[:, j],
                            )
                        )
                    )
    return pd.DataFrame(result), pd.concat(detail, ignore_index=True)


def capacity(facts, ledger, c):
    segments = []
    for (route, key), group in facts.groupby(["route", "key"]):
        frames = []
        for side in ["A", "B"]:
            v = ledger[(ledger.route == route) & (ledger.variant == key + "_" + side)]
            for k in ["origin", "target", "draw"]:
                np.testing.assert_array_equal(group[k].to_numpy(), v[k].to_numpy())
            frames.append(v[["gross", "net10"]].to_numpy())
        delta = frames[0] - frames[1]
        counts = group["count"].to_numpy()
        shifted = (
            group[["delta_c", "delta_d", "delta_beta"]].abs().max(axis=1).to_numpy()
            > 1.0e-10
        )
        for name, keep in [
            ("all", counts > 0),
            ("unchanged", ~shifted),
            ("moved", shifted),
            ("one", counts == 1),
            ("two_nine", (counts > 1) & (counts < 10)),
            ("ten_plus", counts >= 10),
        ]:
            if not keep.any():
                continue
            if name == "one":
                assert abs(delta[keep, 0]).max() < 1.0e-9
            segments.append(
                dict(
                    key=key,
                    route=route,
                    segment=name,
                    n=int(keep.sum()),
                    fraction=keep.mean(),
                    gross_gap=delta[keep, 0].mean(),
                    net_gap=delta[keep, 1].mean(),
                    contribution=(delta[:, 1] * keep).mean(),
                )
            )
    return pd.DataFrame(segments)
