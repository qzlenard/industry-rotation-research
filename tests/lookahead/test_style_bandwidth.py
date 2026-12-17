"""Causal input, analytic kernel and training-grid invariants."""

import numpy as np
import pytest
from scipy.optimize import check_grad
from general_quant.models.style_bandwidth import (
    age_loss,
    kernel,
    earlier_ranks,
    fit_kernels,
    moving_forecasts,
    oof_grid,
    panels_for,
    lag_fit,
)
from general_quant.models.style_delay import historical_state


def toy():
    rng = np.random.default_rng(51)
    b = rng.normal(size=(35, 3)) * 0.03
    z = rng.normal(size=(42, 30, 3))
    y = rng.normal(size=(35, 30)) * 0.05
    x = rng.normal(size=(42, 4, 3))
    folds = [(np.arange(18), np.arange(19, 27)), (np.arange(26), np.arange(27, 35))]
    prior = earlier_ranks(z, b, [np.arange(max(0, t - 1)) for t in range(35)])
    return x, b, z, y, folds, prior


@pytest.mark.parametrize("mode,n", [("A", 2), ("B", 4), ("C", 4), ("D", 6)])
def test_kernel_gradient(mode, n):
    x, b, z, y, folds, _ = toy()
    panels = panels_for(b, z, y, folds, 3)
    inputs = [(x[v].transpose(0, 2, 1) * 0.02, p) for (_, v), p in zip(folds, panels)]
    f = lambda v: age_loss(v, mode, inputs, "U", [0.35, 8.0], 0.1)
    assert (
        check_grad(lambda v: f(v)[0], lambda v: f(v)[1], np.linspace(0.2, 0.8, n))
        < 2e-6
    )
    w, _, info, _ = fit_kernels(inputs, "U", [0.35, 8.0], 0.1, mode)[mode]
    assert (w >= 0).all() and info["gap"] < 2.0e-5
    np.testing.assert_allclose(w.sum(1), 1.0)


def test_extremes_and_causality():
    assert kernel(np.array([2 / 3, 0.0]), "A", 3, [0.35, 8.0])[0][0, 2] > 0.96
    np.testing.assert_allclose(
        kernel(np.array([0.3, 1.0]), "A", 3, [0.35, 1.0e9])[0], 0.25
    )
    p = moving_forecasts(np.arange(3, 8)[:, None], np.arange(3)[:, None])
    np.testing.assert_allclose(p[:, 0], np.arange(1.5, 6.0))
    x, b, z, y, folds, prior = toy()
    h = historical_state(None, z, x, 3, "STATE")
    assert np.isnan(h[:3]).all()
    np.testing.assert_array_equal(h[3:], x[:-3])
    with pytest.raises(ValueError):
        earlier_ranks(z, b, [[0]])


def test_grid_and_boundary_use_only_training_labels():
    x, b, z, y, folds, prior = toy()
    tr = folds[0][0]
    keys = [
        "U",
        "L2",
        "L3",
        "Mix25",
        "Mix50",
        "Mix75",
        "Root",
        "Cap90",
        "EdgePre",
        "EdgeY",
    ]
    f = lag_fit(x, b, z, y, tr, prior)
    for key in keys:
        np.testing.assert_allclose(f.panel.weights[key].sum(), 1 / np.log(2))
    a, _ = oof_grid(x, b, z, y, folds, 0, keys, [1.0], prior)
    y[18:] *= -2
    b[18:] *= -2
    x[27:] += 30
    p, _ = oof_grid(x, b, z, y, folds, 0, keys, [1.0], prior)
    np.testing.assert_allclose(a[:, :, 0], p[:, :, 0])
    with pytest.raises(ValueError):
        panels_for(b, z, y, [(np.arange(20), np.arange(19, 27))], 0)
