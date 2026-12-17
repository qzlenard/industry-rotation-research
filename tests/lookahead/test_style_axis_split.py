import numpy as np
import pytest
from general_quant.models.style_axis_split import parent_mask, split_pool
from general_quant.models.style_alignment import alignment


def test_masks():
    assert [parent_mask(i) for i in range(64) if parent_mask(i) is not None] == list(
        range(16)
    )
    assert parent_mask(63) == 15
    with pytest.raises(ValueError):
        parent_mask(64)


def test_training_cutoff():
    rng = np.random.default_rng(18)
    sig = rng.normal(size=(100, 5, 30))
    z = rng.normal(size=(100, 30, 10))
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    y = rng.normal(size=(35, 30)) * 0.03
    with pytest.raises(ValueError):
        split_pool(sig, alignment(sig, z), z, np.r_[y, y[:1]], ["L2"], [0])

    def run():
        return split_pool(sig, alignment(sig, z), z, y, ["L2"], [0], only="CD")

    p, w, _, check = run()
    assert len(p) == 48 and max(a["error"] for a in check) < 2e-7
    sig[60:] *= -1
    z[60:, :, 0] *= -1
    p2, w2, _, _ = run()
    for k in w:
        np.testing.assert_allclose(w[k], w2[k], atol=1e-12)
        np.testing.assert_allclose(p[k][:, :24], p2[k][:, :24], atol=1e-12)
