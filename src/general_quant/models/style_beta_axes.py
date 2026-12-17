"""Coordinate systems for two industry Beta exposures and fixed-age experts."""

import numpy as np
from scipy.stats import rankdata
from .style_alignment import alignment
from .style_delay import historical_state
from .style_family_losses import Fit
from .style_channels import axes
from general_quant.attribution.style_opportunity import projection

JOINT = ("O0", "O1", "O2", "O3", "O4", "O3raw")
ONE = {"onlyX": ("O0", 0), "onlyY": ("O0", 9), "onlyC": ("O3", 0), "onlyD": ("O3", 9)}


def frames(z):
    """Industry axes U=Z M. Each M depends solely on the current 30-industry panel."""
    if z.shape[2] != 10 or not np.isfinite(z).all():
        raise ValueError("ten complete style exposures required")
    np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(z.std(axis=1), 1.0, atol=1e-10)
    pair = z[:, :, [0, 9]]
    rho = (pair[:, :, 0] * pair[:, :, 1]).mean(axis=1)
    if np.max(abs(rho)) >= 1 - 1.0e-12:
        raise ValueError("unidentified beta pair")
    sd = np.sqrt(1 - rho * rho)
    _, cs = axes(z)
    mix = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    unit = np.tile(np.eye(2), (len(z), 1, 1))
    one = unit.copy()
    one[:, 0, 1] = -rho / sd
    one[:, 1, 1] = 1 / sd
    transforms = {
        "O0": unit,
        "O1": one,
        "O2": one[:, ::-1, ::-1],
        "O3": cs,
        "O4": cs @ mix,
        "O3raw": unit @ mix,
    }
    result = {}
    for name, mat in transforms.items():
        m = np.tile(np.eye(10), (len(z), 1, 1))
        m[:, 0, [0, 9]] = mat[:, 0]
        m[:, 9, [0, 9]] = mat[:, 1]
        if name == "O3":
            # Preserve D7 column order for a bitwise comparable optimization problem.
            m = m[:, :, [1, 2, 3, 4, 5, 6, 7, 8, 0, 9]]
        u = z @ m
        indices = (8, 9) if name == "O3" else (0, 9)
        if name != "O0":
            np.testing.assert_allclose(
                (u[:, :, indices[0]] * u[:, :, indices[1]]).mean(1), 0.0, atol=1e-10
            )
        result[name] = (u, m, indices)
    for name, (basis, j) in ONE.items():
        idx = 1 if j == 9 else 0
        u, m, ab = result[basis]
        use = [*range(8), ab[idx]] if basis == "O3" else sorted([*range(1, 9), j])
        result[name] = (u[:, :, use], m[:, :, use], None)
    return result


def labels(u, y):
    """Return coefficients in the input's own units, even for unscaled sum/difference."""
    a = u[: len(y)]
    if np.any(np.linalg.matrix_rank(a) < a.shape[-1]):
        raise ValueError("singular risk basis")
    return (np.linalg.pinv(a, rcond=1e-10) @ (y - y.mean(1, keepdims=True))[..., None])[
        ..., 0
    ]


def gp_residual(x, keep):
    """Within a draw, not across time. Pairwise missing GP state rows stay missing."""
    out = x.copy()
    other = 9 - keep
    for t, v in enumerate(x):
        ok = np.isfinite(v[:, [0, 9]]).all(1)
        if ok.sum() < 3:
            raise ValueError("insufficient GP states")
        a = v[ok][:, [keep, other]]
        a = a - a.mean(0)
        a[:, 1] -= a[:, 0] * np.dot(a[:, 0], a[:, 1]) / np.dot(a[:, 0], a[:, 0])
        if a.std(0).min() < 1e-12:
            raise ValueError("unidentified GP-state pair")
        out[t, :, [0, 9]] = np.nan
        out[t, ok, keep], out[t, ok, other] = (a / a.std(0)).T
    return out


def pair_corr(x):
    a = x - x.mean(axis=1, keepdims=True)
    return (a[:, :, 0] * a[:, :, 1]).mean(1) / a.std(1).prod(1)


def state_corr(x):
    ok = np.isfinite(x).all(2)
    n = ok.sum(1)
    mu = np.where(ok[:, :, None], x, 0.0).sum(1) / n[:, None]
    y = np.where(ok[:, :, None], x - mu[:, None], 0.0)
    return (y[:, :, 0] * y[:, :, 1]).sum(1) / np.sqrt((y * y).sum(1).prod(1))


def train_experts(x, z, b, y, tr, keys, ages, temp=None):
    """Use one mature label sample per age. Hold current exposures fixed for scoring."""
    preds, slopes, rows = [], [], []
    for h in ages:
        lagged = historical_state(None, z, x, h, "STATE")
        obj = Fit(lagged, b, z, y, tr)
        if temp is not None:
            obj.panel.temp = temp
        sol = [obj.solve(k, 1.0) for k in keys]
        for k, (_, _, stat) in zip(keys, sol):
            rows.append(
                dict(
                    target=k,
                    age=h,
                    gradient=stat["grad"],
                    temperature=obj.panel.temp,
                    active=stat["active"],
                    steps=stat["steps"],
                )
            )
        preds.append(np.stack([v[0][36:] for v in sol]))
        slopes.append(np.stack([v[1] for v in sol]))
    return np.stack(preds, axis=-1), np.stack(slopes, axis=-1), rows


def setups():
    plan = {k: (k, k) for k in JOINT}
    for j in "1234":
        plan["O5_" + j] = ("O" + j, "O0")
        plan["O6_" + j] = ("O0", "O" + j)
    for j in "12":
        plan["O5G" + j] = ("O5G" + j, "O0")
    for name in ONE:
        plan[name] = (name, name)
    plan["O3temp"] = ("O3", "O3")
    return plan


def score_variants(name, p, mean, rho):
    """Prediction-only shrinkage diagnostics. The joint fit is left untouched."""
    yield name, p
    if name in ("O1", "O2", "O3"):
        j = 0 if name == "O2" else 9
        mult = np.minimum(1.0, np.sqrt(1 - rho if name == "O3" else 1 - rho * rho))
        v = p.copy()
        v[..., j] *= mult
        yield "O7_" + name[1], v
    if name == "O3":
        for tag, value in [("O3freezeD", mean[-1]), ("O3zeroD", 0.0)]:
            v = p.copy()
            v[..., 9] = value
            yield tag, v


def fit_group(job):
    draw, g, state, z, y, targets, ages = job
    tr = np.arange(3, 35)
    if len(y) != 35 or z.shape[0] != 102:
        raise ValueError("fixed training data and as-of dates required")
    fs = frames(z)
    # GP state arrays are in canonical X/Y slots until paired with the output basis.
    states = {"O0": state}
    labels_by = {}
    diagnostics = {}
    baseline = projection(z[:35], y)[1]
    for name, (u, m, ix) in fs.items():
        b = labels(u, y)
        labels_by[name] = b
        if name in ONE:
            original, j = ONE[name]
            take = [*range(1, 9), j] if original == "O3" else sorted([*range(1, 9), j])
            states[name] = states[original][:, :, take]
            continue
        np.testing.assert_allclose(
            (u[:35] @ b[..., None]), z[:35] @ baseline[..., None], atol=1e-11
        )
        if name == "O3raw":
            states[name] = states["O3"]
        elif name != "O0":
            new = state.copy()
            new[:, :, [0, 9]] = alignment(g, u[:, :, list(ix)])
            states[name] = new
        diagnostics[name] = state_corr(states[name][:, :, [0, 9]])
    for j, k in enumerate([0, 9], 1):
        tag = "O5G" + str(j)
        states[tag] = gp_residual(state, k)
        diagnostics[tag] = state_corr(states[tag][:, :, [0, 9]])
        np.testing.assert_allclose(diagnostics[tag], 0.0, atol=1.0e-11)
    rho = (z[36:, :, 0] * z[36:, :, 9]).mean(1)
    temp = np.linalg.norm(baseline[tr].std(0))
    paths, weights, tests = {}, {}, []
    for name, (inp, out) in setups().items():
        x = states[inp]
        u, m, ix = fs[out]
        if out == "O3":
            x = x[:, :, [1, 2, 3, 4, 5, 6, 7, 8, 0, 9]]
        b = labels_by[out]
        v, w, info = train_experts(
            x, u, b, y, tr, targets, ages, temp if name == "O3temp" else None
        )
        weights[name] = w
        tests.extend(dict(draw=draw, variant=name, **r) for r in info)
        for bg, p in [("H0", v[..., 0]), ("EW", v.mean(-1))]:
            for tag, pred in score_variants(name, p, b[tr].mean(0), rho):
                scores = np.einsum("tnk,mtk->mtn", u[36:], pred)
                back = np.einsum("tkj,mtj->mtk", m[36:], pred)
                np.testing.assert_allclose(
                    scores, np.einsum("tnk,mtk->mtn", z[36:], back), atol=1e-11, rtol=0
                )
                native = np.zeros_like(back)
                native[..., : pred.shape[-1]] = pred
                paths[bg, tag] = (inp, out, back, native, scores)
    return paths, weights, tests, diagnostics


def geometry(z, months):
    rows = []
    for name, (u, _, ix) in frames(z).items():
        if ix is None:
            continue
        v = u[:, :, list(ix)]
        sd = v.std(1)
        for d, t in enumerate(
            zip(months, pair_corr(v), pair_corr(rankdata(v, axis=1)), np.linalg.cond(u))
        ):
            rows.append(
                dict(
                    basis=name,
                    origin=t[0],
                    pearson=t[1],
                    spearman=t[2],
                    condition=t[3],
                    sd_1=sd[d, 0],
                    sd_2=sd[d, 1],
                )
            )
    return rows
