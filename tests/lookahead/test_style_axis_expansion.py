import numpy as np
import pytest
from general_quant.models.style_axis_expansion import (
    run_pool,
    balanced_orders,
    residual_axes,
    Forecast,
    StateBank,
    whiten,
)
from general_quant.models.style_alignment import alignment


def sample():
    gen = np.random.default_rng(77)
    z = gen.normal(size=(100, 30, 10))
    z[:, :, -1] += z[:, :, 0] * 2
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    sig = gen.normal(size=(100, 11, 30))
    sig[1, 0, :5] = np.nan
    sig[4, 3, :8] = np.nan
    return z, sig, gen.normal(size=(35, 30)) * 0.04


def test_joint_and_sequential():
    z, sig, y = sample()
    q, _ = whiten(z[:, :, 1:9])
    both = z[:, :, [0, 9]]
    a, p = residual_axes(q, both)
    b, _ = residual_axes(q, both, True)
    c, _ = residual_axes(q, both[:, :, ::-1], True)
    for v in [a, c]:
        np.testing.assert_allclose(
            v @ v.transpose(0, 2, 1), b @ b.transpose(0, 2, 1), atol=1e-11
        )
    assert np.max(abs(c[:, :, 0] - b[:, :, 1])) > 0.1
    assert ((p > 0) & (p <= 1 + 1e-12)).all()
    with pytest.raises(ValueError):
        residual_axes(q, q[:, :, :1])
    seq = balanced_orders(20261215, 4)
    for axis in np.array(seq).T:
        np.testing.assert_array_equal(np.bincount(axis), np.full(10, 4))


def test_new_information_feature_only_and_no_leak():
    z, sig, y = sample()
    state = alignment(sig, z)
    config = dict(omitted={"A": [9]}, slope_penalty=0.1)

    def fit(zz, ss, rr):
        return run_pool(ss, rr, zz, y, ["L2"], [1], config, 20261215, True)

    a = fit(z, sig, state)
    assert a[3][0][1] < 1e-10
    for name in ["AR0", "AW0", "AR3", "AW3", "AR3s", "AW3s", "AR4", "AW4", "AP0"]:
        assert abs(a[0][name][:, :, -1]).max() < 1e-11
    z[60:] *= -1
    sig[60:] *= -1
    b = fit(z, sig, alignment(sig, z))
    for key in a[0]:
        np.testing.assert_allclose(
            a[0][key][:, :24], b[0][key][:, :24], rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(a[1][key], b[1][key], rtol=0, atol=1e-11)
    with pytest.raises(ValueError):
        Forecast(z, y[:34], sig, state, ["U"], [1], 0.1)


def test_rank_masks_and_held_column():
    z, sig, y = sample()
    state = alignment(sig, z)
    q, _ = whiten(z)
    bank = StateBank(sig, state)
    np.testing.assert_allclose(bank.state(q), alignment(sig, q), atol=1.0e-12)
    f = Forecast(z, y, sig, state, ["U", "L3"], [0], 0.1)
    x = bank.state(q)
    old, t = f.fit("old", q[:, :, :9], x[:, :, :9])
    p, _ = f.fit("new", q, x, t, old)
    np.testing.assert_array_equal(p[:, :, :, :9], old)
