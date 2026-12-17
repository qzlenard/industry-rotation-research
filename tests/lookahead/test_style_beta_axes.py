import numpy as np
import pytest
from general_quant.models.style_beta_axes import (
    frames,
    labels,
    gp_residual,
    pair_corr,
    train_experts,
    state_corr,
    score_variants,
    geometry,
)
from general_quant.attribution.style_opportunity import projection
from general_quant.models.style_alignment import alignment


def fixture():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(102, 30, 10))
    y = rng.normal(size=(102, 30)) * 0.05
    x[:, :, -1] = x[:, :, 0] + 0.21 * x[:, :, -1]
    z, b, _ = projection(x, y)
    return z, y, b, rng.normal(size=(102, 9, 10))


def test_basis_and_span():
    z, y, b, _ = fixture()
    f = frames(z)
    for tag, (u, m, pair) in f.items():
        np.testing.assert_allclose(z @ m, u, atol=1e-13)
        if pair:
            bb = labels(u, y)
            np.testing.assert_allclose(u @ bb[..., None], z @ b[..., None], atol=1e-12)
            if tag != "O0":
                np.testing.assert_allclose(
                    pair_corr(u[:, :, list(pair)]), 0, atol=1e-10
                )
            if tag != "O3raw":
                np.testing.assert_allclose(u.std(1), 1, atol=1e-10)
    np.testing.assert_allclose(f["O1"][0][:, :, 0], z[:, :, 0])
    np.testing.assert_allclose(f["O2"][0][:, :, 9], z[:, :, 9])
    np.testing.assert_allclose(
        f["O3raw"][0][:, :, 9], (z[:, :, 0] - z[:, :, 9]) / np.sqrt(2), atol=1e-12
    )
    np.testing.assert_allclose(
        f["O4"][0][:, :, 0], f["O3"][0][:, :, 8:].sum(-1) / np.sqrt(2), atol=1e-12
    )
    assert len(geometry(z, range(len(z)))) == 612
    z[:, :, -1] = z[:, :, 0]
    with pytest.raises(ValueError):
        frames(z)


def test_input_resid_and_gate():
    z, _, _, x = fixture()
    x[50, 0, 0] = np.nan
    for k in (0, 9):
        r = gp_residual(x, k)
        np.testing.assert_allclose(state_corr(r[:, :, [0, 9]]), 0.0, atol=1e-10)
        assert np.isnan(r[50, 0, 9])
        np.testing.assert_array_equal(r[:, :, 1:9], x[:, :, 1:9])
    rho = (z[:, :, 0] * z[:, :, 9]).mean(1)
    v = dict(score_variants("O3", np.ones((1, 102, 10)), np.arange(10), rho))
    np.testing.assert_allclose(v["O7_3"][0, :, -1], np.sqrt(1 - rho))
    np.testing.assert_allclose(v["O3zeroD"][0, :, -1], 0.0)
    np.testing.assert_allclose(v["O3freezeD"][0, :, -1], 9.0)
    np.testing.assert_allclose(v["O3"], 1.0)


def test_future_states_cannot_modify_earlier_choice():
    z, y, _, x = fixture()

    def run():
        u = frames(z)["O3"][0]
        states = alignment(x @ np.random.default_rng(43).normal(size=(10, 30)), u)
        pred, w, _ = train_experts(
            states, u, labels(u, y[:35]), y[:35], np.arange(3, 35), ["L2"], [0, 1, 2, 3]
        )
        return pred, w

    a, w = run()
    y[35:] *= -5
    z[75:] *= -1
    x[75:] = x[75:][::-1].copy()
    b, v = run()
    np.testing.assert_allclose(a[:, :39], b[:, :39], atol=1e-12)
    np.testing.assert_allclose(w, v, atol=1e-12)
    assert np.max(abs(a[:, 39:] - b[:, 39:])) > 1e-5
