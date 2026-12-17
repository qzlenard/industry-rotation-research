import numpy as np
import pytest
from general_quant.models.style_axis_mechanism import (
    coordinates,
    rank_inputs,
    prepare,
    restore,
    mv,
    metric_scale,
    CompactFit,
    TR,
    run_pool,
    factorize,
)
from general_quant.models.style_alignment import alignment
from general_quant.models.style_beta_axes import labels
from general_quant.models.style_family_losses import Fit


def sample():
    rng = np.random.default_rng(429)
    z = rng.normal(size=(100, 30, 10))
    z[:, :, -1] += z[:, :, 0] * 2
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    signal = rng.normal(size=(100, 12, 30))
    signal[14, 0, :3] = np.nan
    return signal, z, rng.normal(size=(35, 30)) * 0.03


def test_design_age_and_maturity():
    sig, z, y = sample()
    r = alignment(sig, z)
    with pytest.raises(ValueError):
        run_pool(sig, r, z, y[:34], ["L2"], [0])
    for name, q, m, a, axes in coordinates(z):
        nr, pr, _ = rank_inputs(sig, r, z, q, axes)
        np.testing.assert_allclose(nr, alignment(sig, q), atol=1e-12)
        for age in [0, 1, 2, 3]:
            np.testing.assert_allclose(
                restore(r @ m, age, a, "source")[age:], r[: 100 - age], atol=1e-11
            )
        sig2 = sig.copy()
        sig2[50:] *= -1
        nr2, pr2, _ = rank_inputs(sig2, alignment(sig2, z), z, q, axes)
        np.testing.assert_allclose(pr[:50], pr2[:50])
        np.testing.assert_allclose(prepare(nr, 2)[:52], prepare(nr2, 2)[:52])
        np.testing.assert_allclose(
            mv(q, mv(a, labels(z, y)[0] + np.zeros((100, 10)))),
            z @ labels(z, y)[0],
            atol=1e-11,
        )


def test_row_gram_against_explicit_design_and_gradient():
    sig, z, y = sample()
    r = alignment(sig, z)
    b = labels(z, y)
    mean = b[TR].mean(0)
    sd = b[TR].std(0)
    temp = np.linalg.norm(sd)
    for group in [[], [0, 9], list(range(10))]:
        x = prepare(r, 0)
        fac, root = factorize(x, group)
        explicit = np.zeros((100, x.shape[1] * max(1, len(group)), 10))
        explicit[:, : x.shape[1]] = x
        if group:
            explicit[:, :, group] = x[:, :, group].reshape(100, -1, 1)
        fit = Fit(explicit, b, z, y, TR)
        raw = fit.solve("U")
        comp = CompactFit(fac, z, y, np.tile(mean, (100, 1)), temp, np.diag(sd))
        pred, w, info = comp.estimate("U")
        np.testing.assert_allclose(raw[0], pred, atol=2e-7, rtol=0.0)
        assert abs(info["objective"] - raw[2]["objective"]) < 1e-9
        np.testing.assert_allclose((raw[1] ** 2).sum(), (w**2).sum(), atol=1e-6)
    for _, _, m, _, _ in coordinates(z):
        scale = metric_scale(m, sd, True)
        orig = m[TR] @ scale
        np.testing.assert_allclose(
            np.mean(((orig / sd[None, :, None]) ** 2).sum(1), 0), 1.0, atol=1e-11
        )
