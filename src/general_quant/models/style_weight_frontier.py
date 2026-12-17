"""Reconstruct four age and 734 family contributions. Train policies only on forward folds."""

import numpy as np
from .style_axis_mechanism import row_space
from .style_family_losses import Fit
from .style_beta_axes import labels
from .style_delay import historical_state

FEATURES = ("age", "gp", "votes")
INPUTS = {"age": [0], "gp": [1], "both": [0, 1], "votes": [2]}


def resultant(x, equal=False):
    norms = np.linalg.norm(x, axis=-1)
    if equal:
        x = x / np.where(norms > 1.0e-14, norms, 1.0)[..., None]
        norms = np.linalg.norm(x, axis=-1)
    length = np.linalg.norm(x.sum(-2), axis=-1)
    return np.clip(length / np.maximum(norms.sum(-1), 1.0e-15), 0.0, 1.0)


def compressed(state, z, y, tr, age, *, v_layout=False):
    """Use only training coordinates to express the original unwhitened ridge norm."""
    if tr[0] != 3 or tr[-1] >= len(y) or len(tr) < 10:
        raise ValueError("need a settled common panel")
    v = historical_state(None, state, state, age, "STATE")
    fit = Fit(v, labels(z, y), z, y, tr)
    raw = fit.u
    if v_layout:
        # V trained O0 on x[:,:n,axes], ZCA on x[:,:n]. The serialized weights are
        # in a signed eigenbasis. Recreate the exact V strides before diagonalization.
        raw = raw[:, : state.shape[1], list(range(10))]
    red, root = row_space(raw.transpose(2, 0, 1), tr)
    fit.u = red.transpose(1, 2, 0)
    fit.x = fit.u[tr]
    return fit, raw, root


def recover_block(states, z, settled, tr, dates, mat, frozen=None):
    """Report additive family vectors in an orthonormal frame of the industry Beta plane."""
    if len(settled) > dates[0] - 1 or tr[-1] != len(settled) - 1:
        raise ValueError("unsettled outcome")
    q = np.linalg.qr(z[dates][:, :, [0, 9]], mode="reduced")[0]
    exposure = q.transpose(0, 2, 1) @ z[dates]
    ages = np.zeros((2, 3, len(dates), 4, 10))
    votes = np.zeros((2, 3, len(dates), 734, 2))
    check = np.zeros((2, 3, len(dates), 2))
    rows = []
    for lag in mat["ages"]:
        refs = {}
        if frozen is None:
            anchor = compressed(states[0][:, :192], z, settled, tr, lag)[0]
            for target in mat["targets"]:
                refs[target] = anchor.solve(target, penalty=1.0, edf=True)[2]["edf"]
        for a, x in enumerate(states):
            obj, u, root = compressed(
                x, z, settled, tr, lag, v_layout=(frozen is not None and a == 0)
            )
            for h, target in enumerate(mat["targets"]):
                if frozen is None:
                    # Fit.match caches the starting solution at log(lambda) = 0.
                    # Its coordinate is absolute, unlike the relative scale used by V.match.
                    b = obj.solve(target, penalty=1.0, edf=True)
                    _, w, info = obj.match(target, b, refs[target])
                    if abs(info["edf"] - refs[target]) > 0.003:
                        raise ValueError("inner EDF mismatch")
                    rows.append(
                        dict(
                            model=mat["models"][a],
                            target=target,
                            lag=lag,
                            first=int(tr[0]),
                            last=int(tr[-1]),
                            origin=int(dates[0]),
                            n_train=len(tr),
                            edf=info["edf"],
                            reference=refs[target],
                            penalty=info["penalty"],
                            grad=info["grad"],
                        )
                    )
                else:
                    w = frozen[a, lag, h]
                theta = np.einsum("kij,jk->ik", root, w)
                slopes = np.einsum("tpk,tk->pk", u[tr], theta) * obj.sd
                pieces = u[dates] * slopes
                pred = obj.ref + obj.sd * np.einsum("tpk,pk->tk", obj.u[dates], w)
                np.testing.assert_allclose(
                    pred, obj.ref + pieces.sum(1), atol=1.0e-10, rtol=0
                )
                ages[a, h, :, lag] = pred
                votes[a, h] += (pieces @ exposure.transpose(0, 2, 1)) / 4
                check[a, h] += np.einsum("tdk,tk->td", exposure, pred - obj.ref) / 4
    np.testing.assert_allclose(votes.sum(-2), check, atol=1.0e-10, rtol=0)
    age_vectors = np.einsum("tdk,ahtlk->ahtld", exposure, ages)
    features = np.stack(
        [1 - resultant(age_vectors), resultant(votes), resultant(votes, True)], axis=-1
    )
    assert np.isfinite(features).all()
    return ages, features, rows


def run_draw(raw, projected, z, y, folds, frozen, mat):
    if (
        y.shape != (35, 30)
        or z.shape != (100, 30, 10)
        or raw.shape != projected.shape
        or raw.shape != (100, 734, 10)
    ):
        raise ValueError("invalid panel")
    out = []
    for tr, dates in folds:
        end = tr[-1] + 1
        stop = dates[-1] + 1
        out.append(
            recover_block(
                [raw[:stop], projected[:stop]], z[:stop], y[:end], tr, dates, mat
            )
        )
    out.append(
        recover_block(
            [raw, projected], z, y, np.arange(3, 35), np.arange(36, 100), mat, frozen
        )
    )
    return (
        np.concatenate([v[0] for v in out], axis=2),
        np.concatenate([v[1] for v in out], axis=2),
        [row for v in out for row in v[2]],
    )


def decide(score, grid):
    # Stable tie convention for arms with identical training decisions.
    preference = np.argsort(abs(np.asarray(grid) - 1), kind="stable")
    return preference[np.argmax(score[..., preference], axis=-1)]


def fit_policy(x, net, mat):
    """x [16,72,3], net [16,72,6], all from the two internal validation folds."""
    if (
        x.shape != (16, 72, 3)
        or net.shape != (16, 72, 6)
        or not np.isfinite(x).all()
        or not np.isfinite(net).all()
    ):
        raise ValueError("fixed training-only policy window")
    grid = mat["multipliers"]
    mu = x.mean((0, 1))
    sd = x.std((0, 1))
    if sd.min() <= 1.0e-12:
        raise ValueError("no variation")
    u = np.clip((x - mu) / sd, -mat["clip"], mat["clip"]).reshape(-1, 3)
    center = u.mean(0)
    y = (net - net[:, :, grid.index(1.0) : grid.index(1.0) + 1]).reshape(-1, len(grid))
    base = y.mean(0)
    models = []
    for method in mat["policies"]:
        use = INPUTS[method]
        z = (u - center)[:, use]
        coef = np.zeros((3, len(grid)))
        coef[use] = np.linalg.solve(
            z.T @ z / len(z) + np.eye(len(use)) * mat["ridge"],
            z.T @ (y - base) / len(y),
        )
        models.append(coef)
    return dict(
        mu=mu,
        sd=sd,
        center=center,
        cut=np.quantile(x, [1 / 3, 2 / 3], axis=(0, 1)),
        base=base,
        slopes=np.stack(models),
        constant=int(decide(base, grid)),
    )


def predict(x, params, mat):
    z = (
        np.clip((x - params["mu"]) / params["sd"], -mat["clip"], mat["clip"])
        - params["center"]
    )
    value = params["base"] + np.einsum("tpi,mij->mtpj", z, params["slopes"])
    return decide(value, mat["multipliers"]), value
