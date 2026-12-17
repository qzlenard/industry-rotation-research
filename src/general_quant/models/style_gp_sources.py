"""Training-only symmetric curvature calibration for independent GP populations."""

import numpy as np
from .style_axis_mechanism import TR, prepare
from .style_gp_scale import compact, solve, match
from .style_beta_axes import labels
from .style_timing import constant_fit

FEATURES = (list(range(10)), [0, 9])


def common_target(pilot, cap):
    """Each source gets one vote, each target and age an independent budget."""
    x = np.asarray(pilot)
    if x.shape != (24, 11, 2, 3, 4) or not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError(
            "Expected four symmetric references and seven feasibility checks"
        )
    median = np.median(x[:, :4], axis=0)
    neutral = median.mean(0)
    limit = cap * x[:, 4:].min((0, 1))
    return median, neutral, limit, np.minimum(neutral, limit)


def static_reference(z, y, mat):
    if y.shape != (35, 30):
        raise ValueError("Only completed training labels")
    out = np.zeros((2, 3, 10))
    for a, ax in enumerate(FEATURES):
        b = labels(z[:, :, ax], y)
        for h, key in enumerate(mat["targets"]):
            v, _ = constant_fit(
                b, z[:, :, ax], y, TR, key, mat["calibration"]["static_penalty"]
            )
            out[a, h, ax] = v
    return out


def train_source(state, z, y, indices, mat, tol, ref=None):
    if y.shape != (35, 30) or z.shape != (100, 30, 10) or state.shape[0] != 100:
        raise ValueError("35 settled labels, 100 features required")
    c = mat["calibration"]
    pilot = ref is None
    names = list(indices)
    if pilot:
        names = [f"C{i}_96" for i in range(4)] + [f"C{i}_24" for i in range(7)]
        probe = np.empty((len(names), 2, 3, 4))
    else:
        if ref.shape != (2, 3, 4):
            raise ValueError("Reference must be source-free")
        predictions = np.zeros((len(names), 2, 3, 64, 10))
        weights = np.zeros((len(names), 4, 3, 32, 12))
        info = []
    for age in mat["ages"]:
        design = prepare(state, age)
        for j, name in enumerate(names):
            sel = indices[name]
            n = len(sel)
            if n != len(set(sel)) or n != int(name.split("_")[1]):
                raise ValueError("Invalid selection")
            price = c["per_slope"] * n / c["anchor_size"]
            if pilot and j >= 4:
                price /= c["feasibility_divisor"]
            for a, ax in enumerate(FEATURES):
                x = design[:, sel][:, :, ax]
                obj, _ = compact(x, z[:, :, ax], y)
                g = obj.gram
                tr = np.trace(g, axis1=1, axis2=2)
                erank = np.mean(tr**2 / np.sum(g * g, axis=(1, 2)))
                missing = (
                    1 - np.isfinite(state[36 - age : 100 - age, sel][:, :, ax]).mean()
                )
                for h, key in enumerate(mat["targets"]):
                    init = solve(obj, key, price)
                    if pilot:
                        probe[j, a, h, age] = init[2]["edf"]
                        continue
                    aim = ref[a, h, age]
                    ans, ok, steps = match(obj, key, init, price, aim, tol)
                    v, w, r = ans
                    if not ok or abs(r["edf"] - aim) > tol or r["grad"] > 2e-7:
                        raise ArithmeticError(
                            (name, age, key, a, aim, r["edf"], r["grad"])
                        )
                    np.testing.assert_allclose(
                        v,
                        (np.einsum("tpk,pk->tk", obj.u, w) + obj.offset) @ obj.scale.T,
                        rtol=0,
                        atol=1.0e-10,
                    )
                    predictions[j, a, h][:, ax] += v[36:] / 4
                    weights[j, age, h, :, slice(0, 10) if a == 0 else slice(10, 12)] = w
                    info.append(
                        (
                            name,
                            n,
                            mat["models"][a],
                            key,
                            age,
                            aim,
                            r["edf"],
                            r["penalty"] / obj.k,
                            r["grad"],
                            steps,
                            erank,
                            missing,
                        )
                    )
    if pilot:
        return probe
    if not np.isfinite(predictions).all():
        raise ArithmeticError("Nonfinite prediction")
    return predictions, weights, info
