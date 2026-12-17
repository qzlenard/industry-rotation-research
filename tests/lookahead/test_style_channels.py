import numpy as np
from general_quant.models.style_channels import (
    axes,
    interventions,
    make_bases,
    objectives,
)
from general_quant.models.style_bandwidth import panels_for
from general_quant.models.style_alignment import alignment
from general_quant.attribution.style_opportunity import projection
from general_quant.portfolio.beta_sleeve import capped_five


def test_beta_freezing_and_rotation():
    rng = np.random.default_rng(777)
    z, b, r = projection(rng.normal(size=(10, 30, 10)), rng.normal(size=(10, 30)))
    p = rng.normal(size=(2, 10, 10))
    ref = b.mean(0)
    f = interventions(p, ref)
    np.testing.assert_allclose(f["only_beta"] + f["freeze_pair"], p + ref)
    np.testing.assert_allclose(
        f["freeze_common"] + f["freeze_diff"], p + f["freeze_pair"]
    )
    np.testing.assert_allclose(f["freeze_pair"][:, :, 1:-1], p[:, :, 1:-1])
    rot, m = axes(z)
    np.testing.assert_allclose(z[:, :, [0, -1]] @ m, rot)
    np.testing.assert_allclose((rot[:, :, 0] * rot[:, :, 1]).mean(1), 0, atol=1.0e-11)


def test_reprojection_and_state_no_future():
    rng = np.random.default_rng(23)
    y = rng.normal(size=(12, 30))
    z, _, _ = projection(rng.normal(size=(12, 30, 10)), y)
    g = rng.normal(size=(12, 3, 30))

    def run():
        return list(make_bases(g, alignment(g, z), z, y[:6]))

    before = run()
    z[8:] *= -1
    g[8:] *= 10
    y[7:] *= -8
    for a, v in zip(before, run()):
        for i in [1, 2, 3, 4]:
            np.testing.assert_allclose(a[i][:8], v[i][:8])
        assert v[3].shape[0] == 6


def test_scale_methods_and_cap():
    rng = np.random.default_rng(7821)
    y = rng.normal(size=(26, 30))
    z, b, _ = projection(rng.normal(size=(26, 30, 10)), y)
    folds = [(np.arange(11), np.arange(12, 20))]
    panels = panels_for(b, z, y, folds, 0)
    args = (z, y, [1.0, 2.0], folds, panels)
    p = rng.normal(size=(1, 8, 10))
    a = objectives(p, *args)
    v = objectives(2 * p, *args)
    for key in ["standardized", "rank_ic", "cutoff", "regret"]:
        np.testing.assert_allclose(a[key], v[key])
    np.testing.assert_allclose(a["raw"], v["T2.0"])
    s = z[:2, :, 0]
    w = capped_five(s, s, 0.1)
    assert (np.count_nonzero(w, axis=1) == 5).all()
    assert (abs((w * s).sum(1)) <= 0.1 + 1.0e-10).all()
