import numpy as np
from general_quant.attribution.style_axis_checks import grams
from general_quant.models.style_axis_mechanism import TR


def test_pooled_kernel_matches_original_features():
    x = np.random.default_rng(121).normal(size=(100, 5, 10))
    group = [0, 9]
    a = grams(x, group)
    xf = x[:, :, group].reshape(len(x), -1)
    np.testing.assert_allclose(a[0], xf @ xf[TR].T)
    np.testing.assert_array_equal(a[0], a[9])
    np.testing.assert_allclose(a[5], x[:, :, 5] @ x[TR, :, 5].T)
    x[35:] += 10
    np.testing.assert_array_equal(a[:, :35], grams(x, group)[:, :35])
