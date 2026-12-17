"""Fixed-dictionary controls and training-only local curvature calibration."""

import numpy as np
from scipy.stats import rankdata
from .style_axis_mechanism import prepare, TR
from .style_gp_scale import compact, match, solve


def cover(families, seed, draw):
    """Use exactly the same representative as the single 734 fit in this world."""
    if families.shape != (24, 734):
        raise ValueError("expected 24 family permutations")
    lookup = {name: i for i, name in enumerate(families[draw])}
    pools = np.array([[lookup[name] for name in row[:192]] for row in families])
    order = np.random.default_rng(np.random.SeedSequence([seed, draw, 9])).permutation(
        734
    )
    four = np.r_[order, order[:34]].reshape(4, 192)
    for selection in (pools, four):
        if len(np.unique(selection)) != 734 or any(
            len(set(row)) != 192 for row in selection
        ):
            raise ValueError("non-identical coverage")
    np.testing.assert_array_equal(pools[draw], np.arange(192))
    return np.vstack((pools, four))


def aggregate(scores, method="rank"):
    """Aggregate along the first axis, using only the last (industry) axis for ranks."""
    if not np.isfinite(scores).all() or method not in ("rank", "score"):
        raise ValueError("invalid prediction")
    # Integer rank sums. Tie corrections cannot change unequal totals or basket order.
    stand = scores - scores.mean(axis=-1, keepdims=True)
    sd = stand.std(axis=-1, keepdims=True)
    if np.any(sd <= 0):
        raise ValueError("flat ranking")
    pooled = (stand / sd).mean(0)
    tie = (pooled.shape[-1] - np.arange(pooled.shape[-1])) * 1.0e-12
    if method == "score":
        return pooled + tie
    summed = rankdata(scores, axis=-1).sum(0)
    return (summed + 0.001 * pooled + tie * 64) / len(scores) - (
        scores.shape[-1] + 1
    ) / 2


def rotations(scores, sizes, seed, prefix):
    """Path-major within loss. At 24 members a single forecast is repeated only for joins."""
    a = scores.reshape(3, 24, 64, 30)
    order = np.random.default_rng(seed).permutation(24)
    ranks = rankdata(a, axis=-1)
    standard = (a - a.mean(-1, keepdims=True)) / a.std(-1, keepdims=True)
    result, logs = {}, []
    for size in sizes:
        output = np.empty_like(a)
        for draw in range(24):
            start = int(np.where(order == draw)[0][0])
            members = np.roll(order, -start)[:size]
            members.sort()
            if size == 24 and draw > 0:
                output[:, draw] = output[:, 0]
            else:
                output[:, draw] = aggregate(a[:, members].swapaxes(0, 1))
            sums = np.sort(ranks[:, members].sum(1), axis=-1)
            logs.append(
                dict(
                    case=prefix + str(size),
                    draw=draw,
                    members=",".join(map(str, members)),
                    boundary_ties=int((sums[:, :, -5] == sums[:, :, -6]).sum()),
                )
            )
        result[prefix + str(size)] = output.reshape(scores.shape)
    pooled = aggregate(a.swapaxes(0, 1), "score")
    np.testing.assert_allclose(pooled, standard.mean(1), atol=1.0e-9, rtol=0)
    result["Z" + prefix] = np.repeat(pooled[:, None], 24, axis=1).reshape(scores.shape)
    return result, logs


def fit_matched(state, z, settled, positions, references, targets, tol):
    """One independent draw. Positions for each case index a compact GP union."""
    if settled.shape != (35, 30) or z.shape != (100, 30, 10) or state.shape[0] != 100:
        raise ValueError("35 matured months only")
    if references.shape != (3, 4) or len(targets) != 3:
        raise ValueError("missing calibration")
    names = list(positions)
    parameters = np.empty((len(names), 4, 3, 32, 10))
    estimates = np.zeros((len(names), 3, 64, 10))
    records = []
    for age in range(4):
        design = prepare(state, age)
        for j, key in enumerate(names):
            selected = positions[key]
            count = len(selected)
            x = design[:, selected]
            if not np.isfinite(x).all() or len(set(selected)) != count:
                raise ValueError("duplicate or missing")
            obj, _ = compact(x, z, settled)
            # Descriptive participation rank of each channel, computed on training rows.
            a = x[TR].transpose(2, 0, 1)
            gram = a @ a.transpose(0, 2, 1)
            eff = (np.trace(gram, axis1=1, axis2=2) ** 2 / (gram**2).sum((1, 2))).mean()
            missing = 1 - np.isfinite(state[36 - age : 100 - age, selected]).mean()
            for h, target in enumerate(targets):
                price = 0.1 * count / 192
                init = solve(obj, target, price)
                ref = references[h, age]
                ans, ok, steps = match(obj, target, init, price, ref, tol)
                value, w, info = ans
                if not ok or abs(info["edf"] - ref) > tol or info["grad"] > 2.0e-7:
                    raise ArithmeticError(
                        (key, age, target, info["grad"], info["edf"], ref)
                    )
                parameters[j, age, h] = w
                independent = (
                    np.einsum("tpk,pk->tk", obj.u, w) + obj.offset
                ) @ obj.scale.T
                np.testing.assert_allclose(independent, value, atol=1.0e-11, rtol=0)
                estimates[j, h] += value[36:] / 4
                records.append(
                    (
                        key,
                        count,
                        target,
                        age,
                        ref,
                        info["edf"],
                        info["penalty"] / 10,
                        info["grad"],
                        steps,
                        eff,
                        missing,
                    )
                )
    scores = np.einsum("tnk,ihtk->ihtn", z[36:], estimates)
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite")
    return scores, estimates, parameters, records
