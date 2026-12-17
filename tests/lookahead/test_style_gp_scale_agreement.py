import numpy as np
from general_quant.attribution.style_gp_scale_agreement import profile, split_agreement


def test_rank_agreement():
    rng = np.random.default_rng(9)
    y = rng.normal(size=(5, 30))
    a = profile(np.stack([y, y, y]), y)
    b = profile(np.stack([y, -y, y]), y)
    np.testing.assert_allclose(a[0], 1.0)
    parts = split_agreement(a, b)
    np.testing.assert_allclose(parts["agreement_effect"], 2 / 3)
    np.testing.assert_allclose(parts["alignment_effect"], 0.0, atol=1.0e-12)
