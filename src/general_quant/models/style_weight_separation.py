"""Training-only intercept separation on two out-of-fold signals."""

import numpy as np
from scipy.optimize import linprog

from .style_weight_frontier import decide, fit_policy, INPUTS


def prefix_path(x, net, available, cutoff, config):
    """Each final-eight prediction uses only earlier rows with settled labels."""
    if x.shape != (16, 72, 3) or net.shape != (16, 72, 6):
        raise ValueError("expected the two internal validation folds")
    if not np.isfinite(x).all() or not np.isfinite(net).all():
        raise ValueError("nonfinite training sample")
    grid = config["multipliers"]
    candidates = np.asarray(config["nested"]["candidates"])
    paths, audit = [], []
    for i in range(8, 16):
        use = np.flatnonzero((np.arange(len(x)) < i) & (available <= cutoff[i]))
        if len(use) < 3:
            raise ValueError("insufficient settled labels")
        sample = x[use]
        mu, sd = sample.mean((0, 1)), sample.std((0, 1))
        if sd.min() < 1.0e-12:
            raise ValueError("constant prefix input")

        def standardize(a):
            return np.clip((a - mu) / sd, -config["clip"], config["clip"])

        features = standardize(sample).reshape(-1, 3)
        center = features.mean(0)
        y = net[use].reshape(-1, len(grid))
        y = y - y[:, [grid.index(1)]]
        base = y.mean(0)
        pred = []
        for h in config["inputs"]:
            cols = INPUTS[h]
            z = (features - center)[:, cols]
            # Augmented least squares, identical mean-square ridge scaling to the full fit.
            penalty = np.eye(len(cols)) * np.sqrt(len(z) * config["ridge"])
            beta = np.linalg.lstsq(
                np.vstack((z, penalty)),
                np.vstack((y - base, np.zeros((len(cols), len(grid))))),
                rcond=None,
            )[0]
            v = (standardize(x[i]) - center)[:, cols] @ beta
            pred.append(decide(v[None] + candidates[:, None, None] * base, grid))
        paths.append(np.stack(pred))
        audit.append(
            dict(
                months=len(use),
                last=int(use[-1]),
                available=str(available[use].max()),
                cutoff=str(cutoff[i]),
                age_mean=mu[0],
                gp_mean=mu[1],
                age_sd=sd[0],
                gp_sd=sd[1],
                spread=base[-1] - base[0],
            )
        )
    return np.stack(paths), audit


def deviations(x, params, config):
    z = np.clip((x - params["mu"]) / params["sd"], -config["clip"], config["clip"])
    return np.einsum("tpi,hik->htpk", z - params["center"], params["slopes"])


def fit_final(x, net, best, config):
    if len(best) != len(config["inputs"]) or not set(best).issubset(
        config["nested"]["candidates"]
    ):
        raise ValueError("invalid training-only shrinkage")
    p = fit_policy(x, net, dict(config, policies=config["inputs"]))
    dyn = deviations(x, p, config)
    np.testing.assert_allclose(dyn.mean((1, 2)), 0, atol=1.0e-10)
    g = config["multipliers"]
    centered = config["around_one"]
    p["rho"] = np.array(
        [*[np.repeat(v, len(best)) for v in config["frozen"].values()], best]
    )
    spread = dyn[..., g.index(1.25)] - dyn[..., g.index(0.75)]
    p["cutoffs"] = np.quantile(spread, centered["quantiles"], axis=(1, 2)).T
    if (p["cutoffs"][:, 0] >= p["cutoffs"][:, 1]).any():
        raise ValueError("flat centered forecast")
    return p


def balanced(sequence, horizon):
    """Smallest feasible causal adjustment to ensure sum of ternary moves is zero."""
    shifts = np.asarray(sequence)
    if not np.isin(shifts, [-1, 0, 1]).all() or len(shifts) > horizon:
        raise ValueError("invalid centered actions")
    total = np.zeros(shifts.shape[1:], dtype=int)
    result = []
    for t, move in enumerate(shifts):
        left = horizon - t - 1
        nxt = np.clip(move, -left - total, left - total)
        total += nxt
        result.append(nxt)
    return np.stack(result)


def decision_panel(x, p, config):
    if not np.isfinite(x).all() or x.max() > 1 or x.min() < 0:
        raise ValueError("invalid agreement signal")
    g = config["multipliers"]
    flex = deviations(x, p, config)
    raw = flex[None] + p["rho"][:, :, None, None, None] * p["base"]
    choices = decide(raw, g)
    spread = flex[..., g.index(1.25)] - flex[..., g.index(0.75)]
    move = (spread > p["cutoffs"][:, 1, None, None]).astype(int)
    move -= (spread < p["cutoffs"][:, 0, None, None]).astype(int)
    corrected = balanced(
        move.transpose(1, 0, 2), config["around_one"]["horizon"]
    ).transpose(1, 0, 2)
    center = g.index(1)
    return np.concatenate(
        (choices, corrected[None] + center, move[None] + center)
    ), flex


def bounds(p, config):
    """Upper support over the natural marginal [0,1] box, independent of test history."""
    clip = config["clip"]
    low = np.clip(-p["mu"] / p["sd"], -clip, clip) - p["center"]
    high = np.clip((1 - p["mu"]) / p["sd"], -clip, clip) - p["center"]
    g = config["multipliers"]
    rows = []
    for i, name in enumerate(config["primary"] + [config["around_one"]["unguarded"]]):
        for j, signal in enumerate(config["inputs"]):
            b = p["slopes"][j].T
            for k, value in enumerate(g):
                row = dict(rule=name, signal=signal, k=value)
                if i < 4:
                    a = p["rho"][i, j] * p["base"]
                    other = np.arange(len(g)) != k
                    sol = linprog(
                        [0.0, 0.0, 0.0, -1.0],
                        A_ub=np.column_stack((b[other] - b[k], np.ones(other.sum()))),
                        b_ub=a[k] - a[other],
                        bounds=[*zip(low, high), (None, None)],
                        method="highs",
                    )
                    if not sol.success:
                        raise ArithmeticError("cannot bound trained score")
                    row.update(
                        max_margin=-sol.fun,
                        possible=bool(sol.fun <= 1.0e-9),
                        rho=p["rho"][i, j],
                        base=a[k],
                        age=b[k, 0],
                        gp=b[k, 1],
                    )
                else:
                    row.update(
                        possible=value in config["around_one"]["arms"],
                        low_cut=p["cutoffs"][j, 0],
                        high_cut=p["cutoffs"][j, 1],
                    )
                rows.append(row)
    return rows
