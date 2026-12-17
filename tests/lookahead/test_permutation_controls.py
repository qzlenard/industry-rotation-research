import numpy as np
from general_quant.models.style_noise_controls import generate


def test_input_processes():
    x = generate(111, "J1", 8)
    for arm in ("J3", "J4"):
        p = generate(111, arm, 2, x)
        np.testing.assert_array_equal(np.sort(x, axis=2), np.sort(p, axis=2))
        np.testing.assert_allclose(
            x @ x.transpose(0, 2, 1), p @ p.transpose(0, 2, 1), atol=1.0e-12
        )
        if arm == "J4":
            np.testing.assert_allclose(p[0] @ p[5].T, x[0] @ x[5].T, atol=1.0e-12)
        else:
            assert not np.allclose(p[0] @ p[5].T, x[0] @ x[5].T)
    r = generate(111, "J2", 8)
    assert (np.sort(r, axis=-1) == np.arange(30)).all()
    assert not np.array_equal(np.argsort(x, axis=-1), r)
    np.testing.assert_array_equal(x, generate(111, "J1", 8))
