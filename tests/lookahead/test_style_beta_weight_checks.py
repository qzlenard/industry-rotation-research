import numpy as np
import pandas as pd
import pytest
from general_quant.attribution.style_beta_weight_checks import grid_audit, robustness


def test_grid_requires_all_contrasts_and_uses_common_months():
    t = np.random.default_rng(7).normal(size=64)
    frame = pd.DataFrame(
        {
            "origin": np.tile(np.arange(64), 54),
            "comparison": np.repeat(["grid_" + str(i) for i in range(54)], 64),
            "route": "P0",
            "target": "ALL",
            "net10": np.tile(t, 54) * 1e-4,
        }
    )
    c = {"seed": 41, "bootstrap": 399}
    grid = grid_audit(frame, c)
    np.testing.assert_allclose(grid.mean_bp, t.mean())
    np.testing.assert_allclose(grid.low, grid.low[0])
    with pytest.raises(ValueError):
        grid_audit(frame.iloc[64:], c)
    frame.origin = frame.origin.astype(str)
    v = robustness(np.arange(64).astype(str), t[:, None], frame)
    assert (v[v.group == "state"].groupby("comparison")["size"].sum() == 64).all()
