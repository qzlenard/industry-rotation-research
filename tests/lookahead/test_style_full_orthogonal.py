import numpy as np
from general_quant.models.style_full_orthogonal import bases, calibrate, attainable
from general_quant.attribution.style_opportunity import projection


def test_full_basis_and_future_invariance():
    rng = np.random.default_rng(21)
    z = projection(rng.normal(size=(43, 30, 10)), rng.normal(size=(43, 30)))[0]
    p = rng.normal(size=(2, 43, 10))
    g = bases(z)
    for key, (u, t) in g.items():
        np.testing.assert_allclose(u @ t, z, atol=1e-12)
        w = calibrate(2 * p, p, p)
        for k in w:
            if k != "unit":
                np.testing.assert_allclose(w[k], 2.0)
        target = 2 * p.copy()
        target[:, 35:] *= -6
        np.testing.assert_allclose(calibrate(target, p, p)["positive"], 2.0)
    z[37:] *= -1
    for k, (u, t) in bases(z).items():
        np.testing.assert_allclose(u[:37], g[k][0][:37])
        np.testing.assert_allclose(t[:37], g[k][1][:37])


def test_feasible_sign_cone_and_incompatible_order():
    rng = np.random.default_rng(93)
    q = rng.normal(size=(30, 10))
    q -= q.mean(axis=0)
    u = np.linalg.qr(q)[0]
    a = rng.normal(size=10)
    order = np.argsort(-(u @ a))
    assert attainable(u, a, order, False) > 0
    assert attainable(u, a, order, True) > 0
    assert attainable(u, -a, order, True) < 0
    assert attainable(u, np.zeros(10), order, False) <= 0
