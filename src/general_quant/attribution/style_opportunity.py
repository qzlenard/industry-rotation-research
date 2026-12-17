"""Cross-sectional industry projections and ex-post opportunity diagnostics."""

import numpy as np
import pandas as pd


def top_weights(scores, k=5):
    if not np.isfinite(scores).all() or scores.shape[-1] < k:
        raise ValueError("incomplete or non-finite selection universe")
    idx = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    w = np.zeros_like(scores, dtype=float)
    np.put_along_axis(w, idx, 1 / k, axis=-1)
    return w


def projection(x, y):
    z = x - x.mean(axis=1, keepdims=True)
    z = z / z.std(axis=1, keepdims=True)
    if not np.isfinite(z).all() or np.any(np.linalg.matrix_rank(z) != z.shape[2]):
        raise ValueError("risk design not identified")
    active = y - y.mean(axis=1, keepdims=True)
    b = (np.linalg.pinv(z, rcond=1e-10) @ active[..., None])[..., 0]
    fitted = (z @ b[..., None])[..., 0]
    return z, b, active - fitted


def oracle(x, y, names, months, draws, seed):
    z, b, resid = projection(x, y)
    active = y - y.mean(axis=1, keepdims=True)
    fitted = active - resid
    w = top_weights(y)
    best = (w * active).sum(1)
    if np.any(best <= 0):
        raise ValueError("zero hindsight spread")
    pieces = (w[:, :, None] * z).sum(1) * b
    risk = pieces.sum(1)
    np.testing.assert_allclose(best, risk + (w * resid).sum(1), atol=1e-12)
    capture = (top_weights(fitted) * active).sum(1)
    out = pd.DataFrame(pieces, index=months, columns=names)
    out["equal"] = y.mean(1)
    out["top5"] = out.equal + best
    out["active"] = best
    out["risk"] = risk
    out["residual"] = best - risk
    out["style_only_active"] = capture
    out["share"] = risk / best
    out["rolling12_share"] = out.risk.rolling(12).sum() / out.active.rolling(12).sum()
    out["r2"] = 1 - (resid**2).sum(1) / (active**2).sum(1)
    out["cond"] = np.linalg.cond(z)
    out["overlap"] = (top_weights(fitted) * w).sum(1) * 25
    # Reassign returns within each month; the projected design stays fixed.
    rng = np.random.default_rng(seed)
    sim = np.empty((len(y), draws))
    for i, a in enumerate(active):
        fake = a[rng.random((draws, len(a))).argsort(1)]
        proj = z[i] @ np.linalg.pinv(z[i])
        sim[i] = ((fake @ proj) * top_weights(fake)).sum(1)
    periods = []
    for key, mask in {
        "all": months != "",
        "development": months < "2021-01",
        "evaluation": months >= "2021-01",
        **{yr: months.str.startswith(yr) for yr in months.str[:4].unique()},
    }.items():
        t = out[mask]
        if t.empty:
            continue
        total = t.active.sum()
        share = t.risk.sum() / total
        null = sim[mask].sum(0) / total
        periods.append(
            dict(
                period=key,
                n=len(t),
                active=t.active.mean(),
                risk=t.risk.mean(),
                residual=t.residual.mean(),
                risk_share=share,
                residual_share=1 - share,
                capture=t.style_only_active.sum() / total,
                overlap=t.overlap.mean(),
                mean_r2=t.r2.mean(),
                null_mean=null.mean(),
                null95=np.quantile(null, 0.95),
                null_p=(1 + (null >= share).sum()) / (1 + len(null)),
                **{n: t[n].sum() / total for n in names},
            )
        )
    return (
        out.rename_axis("origin").reset_index(),
        pd.DataFrame(periods),
        w,
        top_weights(fitted),
    )
