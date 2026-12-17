"""Use identical model kernels for synthetic panels and independently prepared panels."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from general_quant.models.style_information import fit_pair
from general_quant.models.style_noise_controls import (
    generate,
    inputs,
    objective,
    stream,
    train_states,
)
from general_quant.portfolio.style_noise_controls import choose
from general_quant.attribution.style_noise_controls import paired_indices
from general_quant.risk.style_budget import monthly_covariance

ARMS = {"C": "J5", "D": "D", "E": "J6", "G": "J7", "R": "R"}


def _fit(task):
    key, signal, z, y, protocol = task
    if y.shape != (35, 30):
        raise ValueError(
            "only the 35 matured warm-up and training rows may enter fitting"
        )
    cfg = protocol["matrix"]
    tests = z[36:]
    if key in ARMS:
        scores, _, _, log, *_ = fit_pair(signal, z, y, cfg)
        return {key + "-direct": scores[0], ARMS[key]: scores[1]}, [
            dict(bank=key, **row) for row in log
        ]
    x = generate(protocol["noise_seed"], "J1" if key == "J8" else key, 0, signal)
    price, _, stats = train_states(
        inputs(x, z),
        objective(z, y),
        {**cfg, "tolerance": cfg["noise_tolerance"]},
        no_prior=key == "J8",
    )
    rows = [
        dict(
            bank=key,
            model="Style",
            age=age,
            loss=loss,
            edf=edf,
            grad=grad,
            lambda_per_slope=penalty,
        )
        for age, loss, penalty, edf, grad, _ in stats
    ]
    return {key: np.einsum("tnk,htk->htn", tests, price[:, 36:])}, rows


def forecasts(banks, z, matured, protocol, mapper=map):
    if matured.shape != (35, 30):
        raise ValueError("test labels cannot enter the model")
    seed = protocol["noise_seed"]
    mu, sd, _ = objective(z, matured)
    rand = stream(seed, "J9", 0).standard_normal((100, 10)) * sd
    paths = {
        "J0": (z[36:] @ mu)[None],
        "J9": np.einsum("tnk,tk->tn", z[36:], rand[36:])[None],
        "J10": (z[36:] @ rand[0])[None],
        "J12": stream(seed, "J12", 0).standard_normal((1, 100, 30))[:, 36:],
    }
    rows = []
    keys = [*ARMS, "J1", "J2", "J3", "J4", "J8"]
    jobs = [(k, banks.get(k, banks["C"]), z, matured, protocol) for k in keys]
    for scores, diagnostics in mapper(_fit, jobs):
        paths.update(scores)
        rows.extend(diagnostics)
    fit = pd.DataFrame(rows)
    if (
        not np.isfinite(fit[["edf", "grad", "lambda_per_slope"]]).all().all()
        or (
            np.abs(fit.edf - protocol["matrix"]["edf"])
            > protocol["matrix"]["tolerance"]
        ).any()
    ):
        raise ArithmeticError("invalid fit or complexity mismatch")
    names = [
        (arm, 0, loss)
        for arm, sc in paths.items()
        for loss in (protocol["matrix"]["losses"] if len(sc) == 3 else ["none"])
    ]
    table = pd.DataFrame(names, columns=["arm", "draw", "loss"])
    table["signal_id"] = np.arange(len(table))
    scores = np.concatenate(list(paths.values()))
    if scores.shape != (len(table), 64, 30) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    return scores, table, fit


def comparison_pairs(paths, protocol):
    keys = ["-".join(row) for row in protocol["pairs"]]
    pairs = paired_indices(paths, dict(pairs=keys, losses=protocol["matrix"]["losses"]))
    # Add direct-vs-style tests explicitly. Hyphens in arm names are not pair separators.
    rows = []
    for k, arm in ARMS.items():
        for loss in protocol["matrix"]["losses"]:
            ids = paths.loc[paths.loss == loss].set_index("arm").signal_id
            rows.append(
                dict(
                    pair=f"{arm}-vs-{k}-direct",
                    left=ids[arm],
                    right=ids[k + "-direct"],
                    draw=0,
                    loss=loss,
                )
            )
    return pd.concat([pairs, pd.DataFrame(rows)], ignore_index=True)


def _choose(job):
    return choose(*job)


def _one_blas_thread():
    global _limit
    _limit = threadpool_limits(limits=1)


def calculate(data, clock, protocol, workers):
    cfg = protocol["matrix"]
    y = data["returns"]
    cov, _, limits = monthly_covariance(
        clock, y, [f"I{i:02}" for i in range(30)], 36, cfg["lookback"], cfg["shrink"]
    )
    if not np.array_equal(limits, np.arange(35, 99)):
        raise ValueError("incorrect covariance availability")
    banks = {k: data[k] for k in ARMS}
    with ProcessPoolExecutor(max_workers=workers, initializer=_one_blas_thread) as pool:
        scores, paths, fit = forecasts(
            banks, data["z"], y[:35].copy(), protocol, pool.map
        )
        pairs = comparison_pairs(paths, protocol)
        jobs = [
            (
                scores[:, t],
                data["physical"][36 + t],
                cov[t],
                cfg,
                pairs.left.to_numpy(),
                pairs.right.to_numpy(),
            )
            for t in range(64)
        ]
        allocation = list(pool.map(_choose, jobs))
    return cov, limits, scores, paths, fit, pairs, allocation
