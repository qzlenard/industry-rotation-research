"""An offline panel uses positional axes. No serialized Python objects or credentials."""

from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

BANKS = ("C", "D", "E", "G", "R")
TIMES = ("feature_asof", "decision", "execution", "available")
KEYS = {"z", "returns", "physical", "discovery_end", *TIMES, *BANKS}


def read_panel(path: Path):
    with zipfile.ZipFile(path) as zf:
        records = zf.infolist()
        if len(records) != len(KEYS) or {r.filename for r in records} != {
            k + ".npy" for k in KEYS
        }:
            raise ValueError("unexpected panel keys")
        if sum(r.file_size for r in records) > 16 * 1024**2:
            raise ValueError("unexpected panel size")
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in sorted(KEYS)}


def fingerprint(data):
    h = hashlib.sha256()
    for k, v in sorted(data.items()):
        a = np.asarray(v)
        h.update(json.dumps([k, str(a.dtype), a.shape], separators=(",", ":")).encode())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def validate(data):
    if set(data) != KEYS:
        raise ValueError("unexpected panel keys")
    for k in (*TIMES, "discovery_end"):
        v = np.asarray(data[k])
        if (
            v.shape != (() if k == "discovery_end" else (100,))
            or v.dtype != np.dtype("datetime64[ns]")
            or np.isnat(v).any()
        ):
            raise ValueError(f"{k} requires complete nanosecond dates")
    f, d, e, a = (data[k] for k in TIMES)
    if (
        np.any(f > d)
        or np.any(d >= e)
        or np.any(e >= a)
        or np.any(a[:-1] < e[1:])
        or np.any(data["discovery_end"] >= d[0])
    ):
        raise ValueError("data availability or execution order violation")
    if any(np.any(x[1:] <= x[:-1]) for x in (d, e, a)) or np.any(e[:-1] > d[1:]):
        raise ValueError("unordered dates")
    if not np.all(np.diff(d.astype("datetime64[M]").astype(int)) == 1):
        raise ValueError("expected consecutive monthly decisions")
    before = e - np.timedelta64(1, "D")
    if not np.array_equal(
        np.searchsorted(a, before, side="right"), np.searchsorted(a, d, side="right")
    ):
        raise ValueError("risk clock would consume labels published after the decision")
    if not np.array_equal(np.searchsorted(a, d[36:], side="right"), np.arange(35, 99)):
        raise ValueError("expected one unsettled month at each test decision")
    shapes = {"z": (100, 30, 10), "physical": (100, 30), "returns": (100, 30)}
    for k, shape in shapes.items():
        x = data[k]
        if x.dtype.kind != "f" or x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"{k} has wrong shape, type or missing values")
    z = data["z"]
    if (
        np.max(np.abs(z.mean(1))) > 1e-6
        or np.max(np.abs(z.std(1) - 1)) > 1e-6
        or (np.linalg.matrix_rank(z) < 10).any()
    ):
        raise ValueError("each style panel must be standardized and full rank")
    ph = data["physical"]
    if np.any(ph.std(1) < 1.0e-8) or not np.allclose(
        (ph - ph.mean(1, keepdims=True)) / ph.std(1, keepdims=True),
        z[:, :, 9],
        atol=1e-6,
    ):
        raise ValueError("physical beta must agree with style 10 in original units")
    if np.any(data["returns"] <= -1) or np.any(np.ptp(data["returns"], axis=1) == 0):
        raise ValueError("unusable realized returns")
    for k in BANKS:
        x = data[k]
        if x.shape != (100, 24, 30) or x.dtype.kind != "f" or np.isinf(x).any():
            raise ValueError(f"invalid signal bank {k}")
        valid = np.isfinite(x[:35]).sum(2) >= 24
        if np.any(valid.sum(0) < 28):
            raise ValueError(f"insufficient training coverage for {k}")
    return pd.DataFrame(
        dict(execution_close_date=e, label_available_at=a, list_decision_at=d)
    )
