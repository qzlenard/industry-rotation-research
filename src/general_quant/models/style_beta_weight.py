"""Manipulate predicted two-axis scores. No evaluation returns enter any operation."""

from itertools import product
import numpy as np

from .style_alignment import alignment
from .style_beta_axes import frames, labels
from .style_delay import historical_state
from .style_family_losses import Fit


def axes(z):
    x, y = z[:, :, 0], z[:, :, 9]
    rho = (x * y).mean(1)
    if not np.isfinite(rho).all() or np.any(abs(rho) >= 1 - 1e-12):
        raise ValueError("singular beta basis")
    return np.sqrt((1 + rho) / 2), np.sqrt((1 - rho) / 2)


def decompose(p, z):
    """Forecast coordinates on unit C,D and the SD of the other eight scores."""
    c, d = axes(z)
    x, y = p[..., 0], p[..., 9]
    beta = np.stack([(x + y) * c, (x - y) * d], axis=-1)
    norm = np.linalg.norm(beta, axis=-1)
    rest = np.einsum("ptk,tik->pti", p[..., 1:9], z[..., 1:9]).std(-1)
    if not np.isfinite(norm + rest).all() or np.minimum(norm, rest).min() < 1e-12:
        raise ValueError("undefined amplitude or direction")
    return beta, norm, rest


def assemble(z, beta, donor):
    c, d = axes(z)
    p = donor.copy()
    v, w = beta[..., 0] / (2 * c), beta[..., 1] / (2 * d)
    p[..., 0], p[..., 9] = v + w, v - w
    return p


def grid_name(model, axis, value):
    return (
        model
        + "_"
        + axis
        + "_"
        + ("third" if np.isclose(value, 1 / 3) else f"{value:g}")
    )


def cube_name(bits, relative=False):
    return ("rel" if relative else "abs") + "".join(map(str, bits))


def interventions(z, p0, p3, matrix):
    """Bit order for the cube: constant level, remaining magnitude, direction, rest."""
    spec, result = [], {}

    def add(k, p, group, **aux):
        if k in result or p.shape != p0.shape or not np.isfinite(p).all():
            raise ValueError(k)
        result[k] = p
        spec.append(dict(variant=k, group=group, **aux))

    parents = [p3, p0]
    blocks = [decompose(p, z) for p in parents]
    for j, model in enumerate(("O3", "O0")):
        parent = parents[j]
        beta, mag, _ = blocks[j]
        add(model, parent, "base", parent=model)
        for axis, scale in product(matrix["axes"], matrix["multiplier"]):
            if scale == 1:
                continue
            q = beta.copy()
            if axis == "pair":
                q *= scale
            else:
                q[..., int(axis == "D")] *= scale
            add(
                grid_name(model, axis, scale),
                assemble(z, q, parent),
                "grid",
                parent=model,
                axis=axis,
                alpha=scale,
            )
    for rel in (False, True):
        for level, size, direction, rest in product((0, 1), repeat=4):
            if rel and level != size:
                continue
            mag = blocks[size][1] * 3.0 ** (level - size)
            if rel:
                mag *= blocks[rest][2] / blocks[size][2]
            beta = blocks[direction][0] * (mag / blocks[direction][1])[..., None]
            p = assemble(z, beta, parents[rest])
            np.testing.assert_allclose(decompose(p, z)[1], mag, atol=1e-12, rtol=0)
            add(
                cube_name((level, size, direction, rest), rel),
                p,
                "relative" if rel else "absolute",
                level_src=level,
                magnitude_src=size,
                direction_src=direction,
                rest_src=rest,
            )
    for k, same in [
        ("abs0000", "O3"),
        ("abs1111", "O0"),
        ("rel0000", "O3"),
        ("rel1111", "O0"),
        ("abs1000", "O3_pair_3"),
        ("abs0111", "O0_pair_third"),
    ]:
        np.testing.assert_allclose(result[k], result[same], atol=1e-11, rtol=0)
    # Remove exact aliases before any portfolio/risk computation.
    skip = {"abs0000", "abs1111", "rel0000", "rel1111", "abs1000", "abs0111"}
    return {k: p for k, p in result.items() if k not in skip}, [
        r for r in spec if r["variant"] not in skip
    ]


def training_scale(z, returns):
    if len(returns) != 35 or len(z) < 36:
        raise ValueError("expected 35 settled labels and the embargo row")
    tr = np.arange(3, 35)
    parts = {}
    bases = frames(z)
    for name in ("O0", "O3"):
        u, m, ix = bases[name]
        b = labels(u, returns)
        sd = b[tr].std(0)
        parts[name] = (u, m, list(ix), b, np.linalg.norm(sd[list(ix)]))
    q = parts["O0"][-1] / parts["O3"][-1]
    if not np.isfinite(q) or q <= 0:
        raise ValueError("invalid train scale")
    return parts, q


def scale_expert(signal, state, z, returns, targets, ages):
    """Within-basis radial swaps, retaining intercept, temperature and unit ridge."""
    bases, q = training_scale(z, returns)
    tr = np.arange(3, 35)
    out, slopes, records = {}, {}, []
    for model, (u, m, pair, b, _) in bases.items():
        v = state.copy()
        if model == "O3":
            v[:, :, [0, 9]] = alignment(signal, u[:, :, pair])
            v = v[:, :, [1, 2, 3, 4, 5, 6, 7, 8, 0, 9]]
        ratio = q if model == "O3" else 1 / q
        center = b[tr].mean(0)
        for mode in ("replay", "refit"):
            seq, coeff = [], []
            for h in ages:
                delayed = historical_state(None, u, v, h, "STATE")
                fit = Fit(delayed, b, u, returns, tr)
                old_temp = fit.panel.temp
                if mode == "refit":
                    fit.sd[pair] *= ratio
                assert fit.panel.temp == old_temp
                sol = [fit.solve(key, 1.0) for key in targets]
                for key, (pred, w, info) in zip(targets, sol):
                    np.testing.assert_allclose(
                        pred,
                        center + fit.sd * np.einsum("tpk,pk->tk", fit.u, w),
                        atol=1e-12,
                        rtol=0,
                    )
                    records.append(
                        dict(
                            parent=model,
                            mode=mode,
                            target=key,
                            age=h,
                            q=q,
                            multiplier=ratio if mode == "refit" else 1.0,
                            temp=old_temp,
                            grad=info["grad"],
                            sigma_1=fit.sd[pair[0]],
                            sigma_2=fit.sd[pair[1]],
                            steps=info["steps"],
                            norm2_pair=(w[:, pair] ** 2).sum(),
                            norm2_others=np.delete(w, pair, 1).ravel()
                            @ np.delete(w, pair, 1).ravel(),
                        )
                    )
                seq.append(np.stack([a[0] for a in sol]))
                coeff.append(np.stack([a[1] for a in sol]))
            native = np.stack(seq, axis=-1).mean(-1)

            def convert(p):
                return np.einsum("tij,mtj->mti", m[36:], p[:, 36:])

            out[model + "_" + mode] = convert(native)
            slopes[model + "_" + mode] = np.stack(coeff)
            if mode == "replay":
                adjusted = native.copy()
                adjusted[..., pair] = (
                    center[pair] + (native[..., pair] - center[pair]) * ratio
                )
                out[model + "_post"] = convert(adjusted)
    return out, slopes, records
