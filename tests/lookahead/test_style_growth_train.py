import numpy as np
import pytest
from general_quant.models.style_gp_growth import cohort, standardize, samples
from general_quant.models.style_family_losses import design


def test_vintage_activation():
    years = np.arange(2015, 2026)
    assert [cohort(a, 2020, years).sum() for a in ["Y1", "Y2", "Y3", "Y4", "Y5"]] == [
        1,
        4,
        4,
        5,
        3,
    ]
    assert cohort("Y2", 2026, years).sum() == 10
    z = np.random.default_rng(43).normal(size=(56, 5, 10))
    train = np.arange(3, 47)
    x, mask = standardize(z[:, :4], train, years[:4], True)
    y = z.copy()
    y[:36, 3] = 1.0e6
    y[-1] = 1.0e6
    q, _ = standardize(y[:, :4], train, years[:4], True)
    np.testing.assert_array_equal(x[:-1], q[:-1])
    assert (q[:36, 3] == 0).all()
    np.testing.assert_allclose(q[36:44, 3].std(0), 1.0)
    with pytest.raises(ValueError):
        standardize(z, train, years[:5], True)
    check = design(z[:, :1], np.arange(44))[0]
    np.testing.assert_allclose(check, x[:, :1], atol=1.0e-12)
    assert mask.all()


def test_annual_clock_and_embargo():
    ix = np.arange(124)
    train, q = samples(ix + 2, ix, 48)
    assert (train[0], train[-1], q[0], q[-1]) == (3, 46, 48, 59)
    train, q = samples(ix + 2, ix, 120)
    assert (train.size, train[-1], len(q)) == (116, 118, 4)
    with pytest.raises(ValueError):
        samples(ix + 1, ix, 48)
