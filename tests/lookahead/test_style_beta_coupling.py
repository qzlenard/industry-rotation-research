from pathlib import Path
import numpy as np
import pytest
from general_quant.models.style_alignment import alignment
from general_quant.models.style_beta_coupling import (
    conditional,
    whiten,
    transport,
    calibrated,
    fit_draw,
)
from general_quant.models.style_beta_axes import frames, labels
from general_quant.models.style_family_losses import Fit
from general_quant.attribution.style_opportunity import projection


def sample():
    rng = np.random.default_rng(47)
    x = rng.normal(size=(46, 30, 10))
    x[..., 9] = x[..., 0] + 0.3 * x[..., 9]
    y = 0.04 * rng.normal(size=x.shape[:2])
    z, b, _ = projection(x, y)
    signals = rng.normal(size=(46, 8, 30))
    return z, b, y, signals, alignment(signals, z)


def test_partial_gradient_and_freezing():
    z, b, y, g, s = sample()
    ix = np.arange(3, 35)
    f = Fit(s, b, z, y, ix)
    p, w, info = f.solve("U")
    lam = np.ones(10)
    lam[[0, 9]] = 9.0
    fixed = conditional(f, "U", lam, f.panel.temp, ix, w, [0, 9])
    np.testing.assert_allclose(fixed[0], p, atol=1e-7, rtol=0)
    free = conditional(f, "U", lam, f.panel.temp, ix, w, range(1, 9))
    np.testing.assert_allclose(free[0][:, 1:9], p[:, 1:9], atol=1e-13)
    assert np.max(abs(free[0] - p)) > 1e-5
    test = conditional(f, "U", np.ones(10), f.panel.temp, ix)
    np.testing.assert_allclose(p, test[0], atol=1e-11)
    with pytest.raises(ValueError):
        conditional(f, "U", np.zeros(10), f.panel.temp, ix)


def test_full_basis_change_preserves_predictions_and_penalty():
    z, b, y, g, s = sample()
    tr = np.arange(3, 35)
    u, m, _ = frames(z)["O3"]
    f = Fit(s, b, z, y, tr)
    p, w, _ = f.solve("L3")
    delta, dg, naive = transport(f, "L3", w, u, m, tr, y)
    assert max(delta, dg) < 1.0e-12 and abs(naive) > 1.0e-10
    q, a = whiten(z)
    np.testing.assert_allclose(q @ a @ p[..., None], z @ p[..., None], atol=1e-12)
    np.testing.assert_allclose(labels(u, y)[:, :8], b[:, 1:9], atol=1e-12)
    z[:, :, 9] = z[:, :, 0]
    with pytest.raises(ValueError):
        whiten(z)


def test_calibration_uses_training_only():
    z, b, y, g, s = sample()
    tr = np.arange(3, 35)
    a = b[None].copy()
    p = b[None] * 0.8
    first = calibrated(a, p, z, tr)
    a[:, 35:] *= 100
    p[:, 39:] *= -200
    z[39:] = z[39:, ::-1].copy()
    second = calibrated(a, p, z, tr)
    for j in range(2):
        np.testing.assert_allclose(first[j][:, :39], second[j][:, :39])
        np.testing.assert_allclose(first[j + 2], second[j + 2])
