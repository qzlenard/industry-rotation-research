"""Explicit fixed multipliers on the V roster. No outcome enters score decomposition."""

import numpy as np

from .style_axis_mechanism import prepare, rank_inputs
from .style_full_orthogonal import bases
from .style_gp_scale import compact, match, solve


def projected_states(signal, state, z):
    if not np.array_equal(np.isfinite(state).all(2), np.isfinite(state).any(2)):
        raise ValueError("partial state")
    q = bases(z)["ZCA"][0]
    _, x, geometry = rank_inputs(signal, state, z, q, list(range(10)))
    return x, geometry


def fit_draw(x, z, settled, refs, mat):
    """Parallel unit of work. Warm-start EDF matching from the scale-adjusted penalty."""
    if settled.shape != (35, 30) or x.shape != (100, 734, 10):
        raise ValueError("Only 35 settled labels and the complete V roster are allowed")
    coeff = np.zeros((4, 3, 64, 10))
    weights = np.empty((4, 4, 3, 32, 10))
    info = []
    for age in mat["ages"]:
        source = prepare(x, age)
        for i, n in enumerate(mat["sizes"]):
            obj, _ = compact(source[:, :n], z, settled)
            price = 0.1 * n / 192
            for h, goal in enumerate(mat["targets"]):
                a = solve(obj, goal, price)
                if n == 192:
                    coeff[3, h] += a[0][36:] / 4
                    weights[3, age, h] = a[1]
                ref = refs[goal, age]
                (v, w, rec), ok, count = match(
                    obj, goal, a, price, ref, mat["tolerance"]
                )
                if (
                    not ok
                    or abs(rec["edf"] - ref) > mat["tolerance"]
                    or rec["grad"] > 2.0e-7
                ):
                    raise ArithmeticError("unmatched training fit")
                coeff[i, h] += v[36:] / 4
                weights[i, age, h] = w
                info.append(
                    dict(
                        size=n,
                        age=age,
                        target=goal,
                        pre=a[2]["edf"],
                        edf=rec["edf"],
                        reference=ref,
                        grad=rec["grad"],
                        solves=count,
                        penalty=rec["penalty"],
                    )
                )
    return coeff, weights, info


def components(z, coeff, axes):
    """Scores are [month, path, industry]. Only the two Beta directions form a group."""
    ids = [axes.index(k) for k in ("market_beta", "physical_beta")]
    pair = z[:, :, ids]
    if np.any(np.linalg.matrix_rank(pair) != 2):
        raise ValueError("unidentified double Beta")
    projector = pair @ np.linalg.pinv(pair)

    def project(a):
        return np.einsum("tij,tpj->tpi", projector, a)

    full = np.einsum("tnk,ptk->tpn", z, coeff)
    parts = {}
    for j, axis in enumerate(axes):
        if j not in ids:
            part = z[:, None, :, j] * coeff[:, :, j].T[:, :, None]
            parts[axis] = part - project(part)
    b = project(full)
    np.testing.assert_allclose(b + sum(parts.values()), full, atol=1.0e-10, rtol=0.0)
    return full, b, parts


def top(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite score")
    order = np.argsort(-x, axis=-1, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=-1)
    if np.any(sorted_x[..., 4] == sorted_x[..., 5]):
        raise ValueError("tied selection")
    return np.sort(order[..., :5], axis=-1).astype("uint8")


def variants(z, coeff, axes, mat):
    full, b, parts = components(z, coeff, axes)
    v = parts["value"]
    yield "base", full
    yield "Proj", b
    p = top(b)
    for k in mat["beta"]:
        if k <= 0:
            raise ValueError("need positive scale")
        weighted = full + (k - 1) * b
        equivalent = b + (full - b) / k
        np.testing.assert_array_equal(top(weighted), top(equivalent))
        np.testing.assert_array_equal(p, top(b * k))
        yield f"B{k:g}", weighted
    for k in mat["value"]:
        yield f"V{k:g}", full + (k - 1) * v
    for k in mat["cross"]:
        for h in mat["cross"]:
            yield f"B{k:g}V{h:g}", full + (k - 1) * b + (h - 1) * v
    for axis, delta in parts.items():
        for k in mat["other"]:
            if axis == "value" and k in mat["value"]:
                continue
            yield f"{axis}_{k:g}", full + (k - 1) * delta
