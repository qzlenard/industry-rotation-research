"""A self-contained, fresh-directory research run without run-to-run file bindings."""

import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from general_quant.data.rotation_demo import build_demo
from general_quant.data.rotation_panel import validate, read_panel, fingerprint
from general_quant.pipelines.rotation_fit import calculate
from general_quant.attribution.rotation_accounts import evaluate


def digest(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def protocol():
    return json.loads(Path(__file__).with_name("protocol.json").read_bytes())


def source_hash():
    src = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(src.rglob("*.py"), key=lambda p: p.relative_to(src).as_posix()):
        h.update(p.relative_to(src).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _json(path, obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n"
    tmp = path.with_suffix(".part")
    tmp.write_text(raw, encoding="utf8", newline="\n")
    os.replace(tmp, path)


def run(destination, workers, panel=None):
    if not __debug__:
        raise RuntimeError(
            "validation requires assertions. Disable optimized Python mode"
        )
    if not 1 <= workers <= 24:
        raise ValueError("choose 1 to 24 workers")
    out = Path(destination).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = protocol()
    state = dict(
        status="running",
        source="synthetic" if panel is None else "external",
        python=platform.python_version(),
        workers=workers,
        blas_threads=1,
        packages={
            name: version(name)
            for name in ["numpy", "scipy", "pandas", "threadpoolctl"]
        },
        code_sha256=source_hash(),
        protocol=cfg,
    )
    manifest = out / "manifest.json"
    _json(manifest, state)
    try:
        with threadpool_limits(limits=1):
            tables = {}
            if panel is None:
                data, formulas, history = build_demo(cfg)
                tables.update(
                    formulas=pd.DataFrame(formulas), search=pd.DataFrame(history)
                )
            else:
                data = read_panel(Path(panel))
            clock = validate(data)
            if panel is None:
                # Save only the public generator's arrays. Private panels are never copied.
                np.savez(out / "synthetic_panel.npz", **data)
            state["input_sha256"] = fingerprint(data)
            cov, limits, scores, paths, fit, pairs, allocation = calculate(
                data, clock, cfg, workers
            )
            tables.update(evaluate(data, cov, limits, scores, paths, pairs, allocation))
            tables["fit"] = fit
            outputs = {}
            for key, frame in tables.items():
                path = out / (key + ".csv")
                frame.to_csv(
                    path,
                    index=False,
                    float_format="%.12g",
                    lineterminator="\n",
                    encoding="utf8",
                )
                outputs[path.name] = dict(rows=len(frame), sha256=digest(path))
            state.update(status="completed", outputs=outputs)
    except BaseException as exc:
        state.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        _json(manifest, state)
    return state
