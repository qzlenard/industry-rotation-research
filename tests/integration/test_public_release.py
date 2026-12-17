"""Boundary checks independent of licensed data or a previous run."""

import ast
from pathlib import Path

import numpy as np
import pytest
from general_quant.data.rotation_demo import market, snapshot
from general_quant.data.rotation_panel import BANKS, read_panel, validate, fingerprint
from general_quant.models.style_noise_controls import inputs, objective
from general_quant.models.style_axis_mechanism import prepare
from general_quant.pipelines.rotation import protocol, run


@pytest.fixture
def example():
    *_, data = market(protocol()["market_seed"])
    r = np.random.default_rng(138)
    data.update({key: r.standard_normal((100, 24, 30)) for key in BANKS})
    return data


def test_label_isolation_and_stable_snapshot():
    dates, idx, raw, y, meta = market(7)
    sample = snapshot(dates, idx, raw, 70)
    assert sample.dates[-1] < meta["discovery_end"] < meta["decision"][0]
    assert (
        np.isnan(sample.forward_returns).all()
        and np.isnat(sample.return_available_at).all()
    )
    assert len(y) == 70
    with pytest.raises(ValueError):
        sample.daily_values["close"][0, 0] = 0


def test_feature_changes_do_not_propagate_backwards(example):
    x = example["C"]
    z = example["z"]
    before = inputs(x, z)
    x[63:] *= -1
    z[63:] *= -1
    after = inputs(x, z)
    for a in (0, 1, 2, 3):
        np.testing.assert_array_equal(
            prepare(before, a)[: 63 + a], prepare(after, a)[: 63 + a]
        )


def test_clock_and_non_overwrite(tmp_path, example):
    assert len(validate(example)) == 100
    with pytest.raises(FileExistsError):
        run(tmp_path, 1)
    with pytest.raises(ValueError):
        objective(example["z"], example["returns"][:36])
    with pytest.raises(ValueError):
        run(tmp_path / "unused", 0)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize(
    "key",
    [
        "feature_asof",
        "decision",
        "execution",
        "available",
        "physical",
        "z",
        "G",
        "returns",
        "discovery_end",
    ],
)
def test_rejects_bad_panels(example, key):
    if key == "physical":
        example[key][4] *= -1
    elif key == "z":
        example[key][2, :, 4] = example[key][2, :, 5]
    elif key == "G":
        example[key][:25] = np.nan
    elif key == "returns":
        example[key][8, 0] = -1
    elif key == "available":
        example[key][34] = example["decision"][36] + np.timedelta64(1, "h")
    elif key == "decision":
        example[key][3] = example[key][2]
    elif key == "execution":
        example[key][2] = example["decision"][2]
    elif key == "feature_asof":
        example[key][0] += np.timedelta64(1, "s")
    else:
        example[key] = example["decision"][0]
    with pytest.raises(ValueError):
        validate(example)


def test_object_arrays_are_rejected(tmp_path, example):
    path = tmp_path / "fixture.npz"
    np.savez(path, **example)
    assert fingerprint(read_panel(path)) == fingerprint(example)
    example["C"] = np.array([{}], dtype=object)
    np.savez(path, **example)
    with pytest.raises(ValueError):
        read_panel(path)
    np.savez(path, other=np.ones(1))
    with pytest.raises(ValueError):
        read_panel(path)


def test_no_private_code_or_network_dependencies():
    root = Path(__file__).resolve().parents[2] / "src" / "general_quant"
    for p in root.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            else:
                continue
            assert not {s.partition(".")[0] for s in names} & {
                "requests",
                "httpx",
                "urllib",
                "socket",
                "experiments",
                "scripts",
                "subprocess",
            }, p
