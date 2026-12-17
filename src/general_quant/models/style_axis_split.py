"""Within-coordinate controls. Axis order and labels are locked by the parent study."""

import numpy as np

from .style_axis_mechanism import (
    TR,
    CompactFit,
    coordinates,
    factorize,
    mv,
    prepare,
    rank_inputs,
)
from .style_beta_axes import labels
from .style_beta_coupling import conditional
from .style_family_losses import Fit


def parent_mask(mask):
    if not 0 <= mask < 64:
        raise ValueError("six-bit mask required")
    if (mask & 14) not in (0, 14):
        return None
    return (mask & 1) + (2 if mask & 14 else 0) + (mask >> 4) * 4


def split_pool(signal, state, z, y, targets, ages, only=None):
    if len(y) != 35 or len(z) != 100:
        raise ValueError("settled history only")
    raw = labels(z, y)
    mu, sd = raw[TR].mean(0), raw[TR].std(0)
    t0 = np.linalg.norm(sd)
    pred, params, log, controls = {}, {}, [], []
    for tag, q, m, a, axes in coordinates(z):
        if only and tag != only:
            continue
        native, _, _ = rank_inputs(signal, state, z, q, axes)
        labels1 = labels(q, y)
        mu1, sd1 = labels1[TR].mean(0), labels1[TR].std(0)
        t1 = np.linalg.norm(sd1)
        srcs = [state, native @ a, state @ m, native]
        ref0, ref1 = np.tile(mu, (100, 1)), np.tile(mu1, (100, 1))
        refs = [[ref0, mv(m, ref1)], [mv(a, ref0), ref1]]
        for age in ages:
            inputs = [factorize(prepare(x, age)) for x in srcs]
            for mask in range(1, 63):
                if parent_mask(mask) is not None:
                    continue
                _, _, out, scale, inter, tmp = [mask >> j & 1 for j in range(6)]
                key = tag + "_" + str(mask)
                coords, root = inputs[mask & 3]
                model = CompactFit(
                    coords,
                    q if out else z,
                    y,
                    refs[out][inter],
                    t1 if tmp else t0,
                    np.diag(sd1 if scale else sd),
                )
                values, coefs = [], []
                for goal in targets:
                    p, w, info = model.estimate(goal)
                    values.append(mv(m, p) if out else p)
                    coefs.append(np.einsum("kij,jk->ik", root, w))
                    log.append(
                        dict(
                            case=key,
                            target=goal,
                            age=age,
                            grad=info["grad"],
                            objective=info["objective"],
                            steps=info["steps"],
                        )
                    )
                    if mask == 8 and age == 0 and goal == "L2":
                        base = Fit(state, raw, z, y, TR)
                        penalty = (sd / sd1) ** 2
                        other = conditional(base, "L2", penalty, t0, TR)
                        err = abs(other[0] - p).max()
                        if err > 2e-7:
                            raise ArithmeticError(("scale equivalence", err))
                        for i in axes:
                            controls.append(
                                dict(
                                    basis=tag,
                                    axis=i,
                                    raw_sd=sd[i],
                                    new_sd=sd1[i],
                                    penalty=penalty[i],
                                    error=err,
                                )
                            )
                pred.setdefault(key, []).append(np.stack(values)[:, 36:])
                params.setdefault(key, []).append(np.stack(coefs))
    return (
        {k: np.mean(v, 0) for k, v in pred.items()},
        {k: np.stack(v) for k, v in params.items()},
        log,
        controls,
    )
