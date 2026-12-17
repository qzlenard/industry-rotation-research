import numpy as np
from itertools import permutations
from general_quant.attribution.style_axis_split import switch_weights
from general_quant.models.style_axis_split import parent_mask
from general_quant.attribution.style_axis_mechanism import shapley


def test_grouping_and_interactions():
    grouped, six, inter = switch_weights()
    data = np.random.default_rng(2026).normal(size=(64, 2, 4))
    v = data.reshape(64, -1)
    old = np.array([k for k in range(64) if parent_mask(k) is not None])
    coarse = shapley(data[old])[0].reshape(4, -1)
    g = grouped @ v
    np.testing.assert_allclose(np.array([g[0], g[1:4].sum(0), g[4], g[5]]), coarse)
    brute = np.zeros((6, len(v[0])))
    for order in permutations(range(6)):
        m = 0
        for k in order:
            brute[k] += v[m + (1 << k)] - v[m]
            m += 1 << k
    np.testing.assert_allclose(brute / 720, six @ v, atol=1e-12)
    interaction = ((np.arange(64) & 12) == 12).astype(float)
    assert len(inter) == 15
    for a, b, w in inter:
        assert w @ interaction == int((a, b) == (2, 3))
