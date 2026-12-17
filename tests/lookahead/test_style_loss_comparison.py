import numpy as np
from general_quant.models.style_losses import LOSSES, LossPanel, estimate
from general_quant.models.style_gp_pooling import standardize, pooled


def fixture():
    g = np.random.default_rng(72)
    b = g.normal(size=(50, 4)) * 0.02
    z = g.normal(size=(50, 12, 4))
    y = np.einsum("tnk,tk->tn", z, b) + g.normal(size=(50, 12)) * 0.01
    return g.normal(size=(50, 7, 4)), b, z, y


def test_all_gradients_and_pair_normalization():
    state, b, z, y = fixture()
    sd = b.std(0)
    panel = LossPanel(b, z, y, sd)
    direction = state[:, 1] * sd
    for k in LOSSES:
        v, g = panel.value(k, b * 0.3)
        h = 1e-5
        fd = (
            panel.value(k, b * 0.3 + h * direction)[0]
            - panel.value(k, b * 0.3 - h * direction)[0]
        ) / (2 * h)
        np.testing.assert_allclose(fd, (g * direction).sum(), atol=1e-8)
        if k in ("L2", "L3"):
            np.testing.assert_allclose(panel.value(k, np.zeros_like(b))[0], 1)
            assert v < 1
    assert (np.count_nonzero(panel.weights["L3"], axis=1) == 35).all()


def test_frozen_forecast_and_ridge():
    state, b, z, y = fixture()
    ix, ev = np.arange(35), np.arange(36, 50)

    def fit():
        return estimate(standardize(state, ix)[0], b, z, y, ix, ev)

    first = fit()
    ref = pooled(standardize(state, ix)[0], b, ix, 1)[0]["M5"]
    np.testing.assert_allclose(first["L0"][0], ref[ev], atol=1e-8)
    b[35:] *= -99
    y[35:] *= -15
    z[35:] *= -3
    state[37:] *= -1
    second = fit()
    for k in LOSSES:
        np.testing.assert_allclose(first[k][1], second[k][1])
        np.testing.assert_allclose(first[k][0][0], second[k][0][0])


def test_ranking_loss_targets():
    _, b, z, y = fixture()
    sd = b.std(0)
    panel = LossPanel(b, z, y, sd)
    score = np.einsum("tnk,tk->tn", z, b) / np.linalg.norm(sd)
    l2, l3 = [], []
    for realized, s in zip(y, score):
        order = np.argsort(-realized)
        delta = s[order, None] - s[order][None, :]
        errors = np.logaddexp(0, -delta) / np.log(2)
        l2.append(errors[np.triu_indices(12, 1)].mean())
        w = realized[order[:5], None] - realized[order[5:]][None, :]
        l3.append(np.average(errors[:5, 5:], weights=w))
    np.testing.assert_allclose(panel.value("L2", b)[0], np.mean(l2))
    np.testing.assert_allclose(panel.value("L3", b)[0], np.mean(l3))
    np.testing.assert_allclose(panel.value("L4", b)[0], np.mean(l3) * 0.5)
