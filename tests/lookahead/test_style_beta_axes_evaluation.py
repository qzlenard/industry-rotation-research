import numpy as np
from general_quant.attribution.style_beta_axes import simultaneous, contrasts
from general_quant.models.style_beta_axes import setups
from general_quant.models.style_alignment import blocks


def test_shared_resampling_and_specs():
    x = np.random.default_rng(31).normal(size=(5, 64))
    c = dict(seed=241, bootstrap=999)
    l, h, k = simultaneous(x, c)
    idx = blocks(64, 6, c["bootstrap"], c["seed"])
    m = x[:, idx].mean(2)
    expected = np.quantile(
        abs((m - x.mean(1)[:, None]) / m.std(1, ddof=1)[:, None]).max(0), 0.95
    )
    np.testing.assert_allclose(expected, k)
    np.testing.assert_allclose((l + h) / 2, x.mean(1))
    variants = list(setups()) + ["O3zeroD", "O3freezeD", "O7_1", "O7_2", "O7_3"]
    labels = set()
    for _, key, terms in contrasts(variants):
        assert key not in labels
        labels.add(key)
        assert sum(a for _, a in terms) == 0
        assert all(v in variants for (_, v), _ in terms)
