import numpy as np
from general_quant.models.style_family_losses import Fit, evaluate
from general_quant.models.style_losses import estimate
from general_quant.models.style_gp_pooling import standardize


def toy():
    rng = np.random.default_rng(1234)
    return [rng.normal(size=s) for s in [(44, 9, 3), (44, 3), (44, 12, 3), (44, 12)]]


def test_crossed_pair_curvature_and_local_df():
    state, b, z, y = toy()
    a = Fit(state, b, z, y, np.arange(35))
    p = a.panel
    for m in ("L0", "L1", "L2", "L3", "L4", "U", "W"):
        v, w, _ = a.solve(m)
        pred = v[:35]
        vec = np.ones_like(pred) * np.arange(1, 4)
        eps = 1e-5
        delta = (
            (
                p.value(m, pred + p.sd * vec * eps)[1]
                - p.value(m, pred - p.sd * vec * eps)[1]
            )
            * p.sd
            / (2 * eps)
        )
        h = p.curvature(m, pred)
        np.testing.assert_allclose(delta, (h @ vec[..., None])[..., 0], atol=1e-8)
        direct = np.einsum("tpk,tkl,tql->pkql", a.x, h, a.x).reshape(27, 27)
        assert (
            abs(
                a.edf(m, w, 1)
                - np.trace(np.linalg.solve(direct + 2 * np.eye(27) / 3, direct))
            )
            < 1e-9
        )


def test_training_only_and_solver_parity():
    state, b, z, y = toy()
    ix = np.arange(35)
    folds = [(np.arange(t - 1), np.arange(t, t + 8)) for t in (19, 27)]

    def run():
        return evaluate(state, b, z, y, ix, folds, [1.0, 0.25, 4.0], True)

    a, v = run()
    ref = estimate(standardize(state, ix)[0], b, z, y, ix, np.arange(36, 44))
    for m in ref:
        np.testing.assert_allclose(a["A0", m][0][36:], ref[m][0], atol=2e-7)
        assert abs(a["A1", m][-1]["edf"] - a["A0", "L2"][-1]["edf"]) < 0.003
    y[35:] += 100
    z[35:] *= -2
    b[35:] = 0
    state[37:] = np.nan
    other, v2 = run()
    assert v == v2
    for key in a:
        np.testing.assert_allclose(a[key][0][:37], other[key][0][:37], atol=1e-12)
        assert np.isfinite(other[key][0]).all()
