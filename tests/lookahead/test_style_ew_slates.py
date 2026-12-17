"""STATE_EW forecast continuation uses only historical states and frozen weights."""

import numpy as np
from general_quant.models.style_delay import historical_state, substitute_inputs


def test_state_ew_prefix_and_timing():
    rng = np.random.default_rng(1215)
    x = rng.normal(size=(102, 4, 2))
    z = np.zeros((len(x), 30, 2))
    b = rng.normal(size=(35, 2))
    ix = np.arange(3, 35)
    weights = rng.normal(size=(3, 4, 2, 4))

    def predict(states, h):
        shifted = historical_state(None, z[: len(states)], states, h, "STATE")
        return substitute_inputs(shifted, shifted[36:], b, ix, weights[..., h])

    for h in range(4):
        a = predict(x, h)
        np.testing.assert_allclose(a[:, :-1], predict(x[:-1], h), atol=1e-13, rtol=0)
        v = x.copy()
        v[101 - h] *= -100
        updated = predict(v, h)
        np.testing.assert_allclose(a[:, :-1], updated[:, :-1], atol=1e-13, rtol=0)
        assert np.max(abs(a[:, -1] - updated[:, -1])) > 1e-3
