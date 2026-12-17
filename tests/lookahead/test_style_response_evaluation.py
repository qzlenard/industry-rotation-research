import numpy as np
import pandas as pd
from general_quant.attribution.style_response import block_evidence, pair_spec
from general_quant.models.style_alignment import blocks


def test_paired_blocks_exact_and_thresholds():
    c = dict(blocks=[3, 6, 12], seed=24, bootstrap=101, size=192)
    xs = np.array([np.arange(64) - 24.0, np.full(64, 10.0), np.full(64, -2.0)])
    meta = pd.DataFrame(
        dict(route="P0", target="ALL", comparison=["a", "b", "c"], n=192)
    )
    hist = block_evidence(meta, xs, c)
    for n in c["blocks"]:
        b = blocks(64, n, 101, 24)
        np.testing.assert_allclose(
            meta["q025_" + str(n)], np.quantile(xs[:, b].mean(-1), 0.025, axis=1)
        )
        assert meta["gt10_" + str(n)].iloc[1] == 0
        assert hist[hist.block == n]["count"].sum() == 303
    assert block_evidence(meta.assign(n=24), xs, c).empty


def test_main_targets_exclude_diagnostics():
    c = dict(
        targets=["L2", "U", "L3"],
        extra=["Root"],
        matrix={"ridge": ["D1", "EDF", "Wide", "Old"]},
        size=192,
        branches=["STATE", "GP"],
    )
    pairs = list(pair_spec(c, 192))
    assert len(pairs) == len(set(pairs))
    assert ("bandwidth", "ALL", "STATE_C", "STATE_A", "ALL", "STATE") in pairs
    assert ("static_check", "ALL", "Wide", "M0", "shared", "") in pairs
    assert not any(t[1] == "Root" and t[0] == "bandwidth" for t in pairs)
