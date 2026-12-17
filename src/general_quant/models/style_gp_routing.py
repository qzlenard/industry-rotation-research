"""Feature permission matrices for joint pairwise risk-premium estimation."""

import numpy as np
from .style_gp_scale import compact, match, solve
from .style_axis_mechanism import prepare

ALL = tuple(range(10))
BETA = (0, 9)
OTHER = tuple(range(1, 9))


def specs(mat):
    # Indices are into the fixed, ordered per-draw P192, W96, F96, V96 roster.
    arms = {}

    def add(code, *pieces, model="O0"):
        cols = list(BETA if model == "Beta" else ALL)
        inputs = []
        masks = []
        for g, n, ax in pieces:
            start = {"P": 0, "W": 192, "F": 288, "V": 384}[g]
            inputs.extend(range(start, start + n))
            masks.extend([[i in ax for i in cols]] * n)
        mask = np.asarray(masks)
        if (
            len(set(inputs)) != len(inputs)
            or not mask.any(0).all()
            or not mask.any(1).all()
        ):
            raise ValueError("invalid training permission matrix")
        arms[model + "_" + code] = (cols, np.asarray(inputs), mask)

    p = mat["base"]
    core = ("P", p, ALL)
    for model in ("O0", "Beta"):
        add("P", core, model=model)
        for g in mat["supplement"] if model == "O0" else ["W"]:
            for n in mat["replacement"]:
                first, second = ("P", p - n, ALL), (g, n, ALL)
                add(f"M{g}{n}", first, second, model=model)
                if g == "W":
                    add(f"Rev{n}", second, first, model=model)
    for n in mat["sizes"]:
        add(f"P{p + n}", ("P", p + n, ALL))
        for g in mat["supplement"]:
            for tail, ax in [("A", ALL), ("N", OTHER), ("T", mat["focus"][g])]:
                add(f"{g}{n}{tail}", core, (g, n, ax))
            if n == mat["central"]:
                add(f"{g}{n}B", core, (g, n, BETA))
                if g == "W":
                    add(f"{g}{n}S", ("P", p, BETA), (g, n, OTHER))
                    add(f"{g}{n}R", ("P", p, OTHER), (g, n, BETA))
    for tail, ax in [("A", ALL), ("N", OTHER), ("T", None)]:
        add(
            "Mix" + tail,
            core,
            *[
                (g, mat["central"] // 3, ax or mat["focus"][g])
                for g in mat["supplement"]
            ],
        )
    return arms


def routed(x, spec):
    cols, idx, allowed = spec
    return np.where(allowed[None, :, :], x[:, idx][:, :, cols], 0.0)


def fit(state, z, y, mat, reference, tolerance, only=None):
    if state.shape != (100, 480, 10) or z.shape != (100, 30, 10) or y.shape != (35, 30):
        raise ValueError("Only settled training labels and a complete roster")
    cases = specs(mat)
    if only:
        cases = {k: cases[k] for k in only}
    out = np.zeros((len(cases), 3, 64, 10))
    weights = np.zeros((len(cases), 4, 3, 32, 10))
    logs = []
    for h, lag in enumerate(mat["ages"]):
        x = prepare(state, lag)
        for j, (tag, spec) in enumerate(cases.items()):
            ax, index, mask = spec
            design = routed(x, spec)
            obj, _ = compact(design, z[:, :, ax], y)
            init = 0.05 * len(index) / mat["base"]
            for i, key in enumerate(mat["targets"]):
                seed = solve(obj, key, init)
                goal = reference[tag.split("_")[0], key, lag]
                (pred, w, res), ok, steps = match(obj, key, seed, init, goal, tolerance)
                if not ok or abs(res["edf"] - goal) > tolerance or res["grad"] > 2.0e-7:
                    raise ArithmeticError((tag, key, lag, goal, res))
                np.testing.assert_allclose(
                    pred,
                    (np.einsum("tpk,pk->tk", obj.u, w) + obj.offset) @ obj.scale.T,
                    atol=1.0e-10,
                    rtol=0,
                )
                out[j, i][:, ax] += pred[36:] / 4
                weights[j, h, i][:, ax] = w
                logs.append(
                    (
                        tag,
                        lag,
                        key,
                        len(index),
                        int(mask.sum()),
                        goal,
                        res["edf"],
                        res["grad"],
                        res["penalty"] / obj.k,
                        steps,
                    )
                )
    if not np.isfinite(out).all():
        raise ValueError("unavailable forecast")
    return out, weights, logs


def interventions(base, mat):
    """All manipulations are pointwise. Native replacement retains the other eight slopes."""
    extra = {}
    for g in mat["supplement"]:
        for n in mat["sizes"]:
            k = f"O0_{g}{n}"
            q = base[k + "N"].copy()
            q[..., list(BETA)] = base["O0_P"][..., list(BETA)]
            extra[k + "H"] = q
    for model in ("O0", "Beta"):
        for g in mat["supplement"] if model == "O0" else ["W"]:
            for n in mat["replacement"]:
                alpha = n / mat["base"]
                extra[f"{model}_L{g}{n}"] = (1 - alpha) * base[
                    model + "_P"
                ] + alpha * base[model + "_" + g]
    return extra
