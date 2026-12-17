import numpy as np
import pytest
from general_quant.attribution.style_axis_mechanism import selections, shapley, primary


def test_swaps_and_boundaries():
    actual = np.arange(30.0)[None, None]
    score = actual.copy()
    score[0, 0, 24] = 32.0
    m, changes = selections(score, actual)
    assert m["margin"].item() == -7 and m["overlap"].item() == 4
    assert changes["removed"].item() == 25 and changes["added"].item() == 24
    assert changes["revised_gap"].item() == -7
    score[0, 0, 24] = 24.0
    m, changes = selections(score, actual)
    assert m["margin"].item() == 1 and len(changes["slot"]) == 0


def test_shapley_interaction():
    terms = np.array(
        [int(bool(i & 2)) + 2 * int((i & 5) == 5) for i in range(16)], float
    )
    v, low, high = shapley(terms[:, None, None])
    np.testing.assert_allclose(v.ravel(), [1, 1, 1, 0])
    np.testing.assert_allclose(low.ravel(), [0, 1, 0, 0])
    np.testing.assert_allclose(high.ravel(), [2, 1, 2, 0])
    with pytest.raises(ValueError):
        shapley(terms[:-1, None, None])


def test_primary_uses_paired_reductions():
    rng = np.random.default_rng(56)
    c = dict(
        matrix=dict(axes=["CD"]), primary=["full", "project"], bootstrap=199, seed=22
    )
    v = rng.uniform(0.5, 1.5, (72, 64))
    d = primary(
        {
            "CD_mask15": dict(mse=v),
            "CD_full": dict(mse=v * 0.8),
            "CD_project": dict(mse=1.5 * v),
        },
        c,
    )
    np.testing.assert_allclose(d.recovery, [0.2, -0.5])
    assert d.supported.tolist() == [True, False]
