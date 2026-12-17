import numpy as np
from general_quant.attribution.style_axis_channels import expand, shares


def test_fixed_amplification_upper_bound_and_decomposition():
    rng = np.random.default_rng(56)
    z = rng.normal(size=(64, 30, 10))
    old = rng.normal(size=(64, 10))
    old[:, -1] = 0
    end = old * rng.normal(size=10)
    v, x = expand(old, end, z, [9])
    assert x["old_rss"] < 1e-20
    end[:, -1] = rng.normal(size=64)
    v, x = expand(old, end, z, [9])
    np.testing.assert_allclose(v[3] + v[4] - v[0], end, atol=1e-12)
    z[31:] *= -1
    end[31:] *= 9
    w, _ = expand(old, end, z, [9])
    np.testing.assert_allclose(w[:, :31], v[:, :31])
    value = rng.normal(size=(8, 72, 64))
    a, b, c = shares(value, True)
    np.testing.assert_allclose(
        a + b, (value[3] - value[0] + value[7] - value[4]) / 2, atol=1e-12
    )
    np.testing.assert_allclose(
        c, (value[4] - value[0] + value[7] - value[3]) / 2, atol=1e-12
    )
    np.testing.assert_allclose(
        shares(value, False).sum(0), value[7] - value[0], atol=1e-12
    )
