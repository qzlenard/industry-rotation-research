"""Recompute net returns, path summaries and contrasts independently from output rows."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from general_quant.pipelines.rotation import digest, protocol, source_hash
from general_quant.data.rotation_panel import read_panel, fingerprint, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder, expected=None):
    folder = Path(folder)
    info = json.loads((folder / "manifest.json").read_bytes())
    require(info["status"] == "completed", "incomplete run")
    require(info["source"] in {"synthetic", "external"}, "unknown source")
    require(
        info["protocol"] == protocol() and info["code_sha256"] == source_hash(),
        "different code or protocol",
    )
    files = {"budget", "fit", "summary", "monthly", "contrasts"}
    if info["source"] == "synthetic":
        files.update({"formulas", "search"})
        panel = read_panel(folder / "synthetic_panel.npz")
        validate(panel)
        require(
            fingerprint(panel) == info["input_sha256"], "synthetic input fingerprint"
        )
    require(
        set(info["outputs"]) == {k + ".csv" for k in files}, "unexpected file inventory"
    )
    tables = {}
    for k in sorted(files):
        item = info["outputs"][k + ".csv"]
        f = folder / (k + ".csv")
        require(
            not f.is_symlink() and digest(f) == item["sha256"], f"file mismatch for {k}"
        )
        tables[k] = pd.read_csv(f, keep_default_na=False)
        require(len(tables[k]) == item["rows"], "row count mismatch")
    cfg = protocol()["matrix"]
    if "search" in tables:
        candidates = tables["search"]
        initial = protocol()["search"]["initial"]
        shared = candidates[candidates.slot < initial].pivot(
            index="slot", columns="source", values="expression_hash"
        )
        require(
            len(shared) == initial and shared.G.equals(shared.R),
            "invalid common search population",
        )
        require(
            candidates.groupby("source").expression_hash.nunique().to_dict()
            == {"G": 224, "R": 224},
            "unequal search budget",
        )
        require(
            candidates.groupby("source").chosen.sum().to_dict() == {"G": 24, "R": 24},
            "invalid selected set",
        )
        require(
            tables["formulas"].groupby("bank").size().to_dict()
            == dict.fromkeys(protocol()["banks"], 24),
            "invalid bank sizes",
        )
    fit = tables["fit"]
    require(
        len(fit) == 180 and not fit.duplicated(["model", "bank", "age", "loss"]).any(),
        "incomplete model fits",
    )
    require(
        ((fit.edf - cfg["edf"]).abs() <= cfg["tolerance"]).all(),
        "EDF outside tolerance",
    )
    budget = tables["budget"]
    require(
        len(budget) == 64 and np.array_equal(budget.last_cov_row, np.arange(34, 98)),
        "covariance window",
    )
    require(
        (pd.to_datetime(budget.last_label) <= pd.to_datetime(budget.decision)).all(),
        "future covariance input",
    )
    require(budget.cap.between(1e-12, cfg["budget"] + 1e-10).all(), "invalid risk cap")
    summary = tables["summary"].set_index(["account", "path"]).sort_index()
    monthly = tables["monthly"].sort_values(["account", "path", "month"])
    require(
        len(summary) == 352 and len(monthly) == 64 * len(summary), "incomplete accounts"
    )
    require(
        set(summary.index.get_level_values(0)) == {"P0", "P1"}
        and summary.index.is_unique,
        "duplicate path",
    )
    require(
        np.array_equal(monthly.month, np.tile(budget.month, len(summary))),
        "month ordering",
    )
    require(
        not monthly.duplicated(["account", "path", "month"]).any(), "duplicate month"
    )
    picks = monthly[[f"slot{i}" for i in range(1, 6)]].to_numpy()
    require(
        ((picks >= 0) & (picks < 30) & (picks == np.floor(picks))).all()
        and (np.diff(picks, axis=1) > 0).all(),
        "invalid basket",
    )
    require(monthly.ratio.between(0, 1).all(), "sleeve outside [0,1]")
    np.testing.assert_allclose(monthly.query("account=='P0'").ratio, 1, atol=1e-12)
    np.testing.assert_allclose(
        monthly.query("account=='P1'").ex_ante_te,
        np.tile(budget.cap, len(summary) // 2),
        rtol=0,
        atol=1e-10,
    )
    require(monthly.traded.between(0, 2 + 1e-9).all(), "invalid traded notional")
    np.testing.assert_allclose(
        monthly.net10, monthly.gross - 0.001 * monthly.traded, rtol=0, atol=1e-10
    )
    grouped = monthly.groupby(["account", "path"], sort=True)
    require(grouped.size().index.equals(summary.index), "unmatched path")
    np.testing.assert_allclose(grouped.traded.first(), 1, atol=1e-10)
    for cost in cfg["costs"]:
        ret = (
            (monthly.gross - cost * 0.0001 * monthly.traded)
            .to_numpy()
            .reshape(len(summary), 64)
        )
        annual = np.prod(1 + ret, axis=1) ** (12 / 64) - 1
        np.testing.assert_allclose(annual, summary[f"annual_{cost}"], rtol=0, atol=1e-9)
    beta = monthly.active_beta.to_numpy().reshape(len(summary), 64)
    require(
        np.max(abs(beta[summary.control == "zero"])) <= cfg["beta_tolerance"] + 1e-10,
        "zero beta mismatch",
    )
    require((summary["case"] == "J11").sum() == 6, "missing zero-beta Gaussian control")
    net = grouped.net10.mean()
    pairs = tables["contrasts"]
    require(
        len(pairs) == 234
        and not pairs.duplicated(["pair", "loss", "control", "account"]).any(),
        "missing contrasts",
    )
    for row in pairs.itertuples():
        lkey = (row.account, row.left_path)
        rkey = (row.account, row.right_path)
        delta = (net.loc[lkey] - net.loc[rkey]) * 1e4
        np.testing.assert_allclose(row.mean_delta_bp, delta, rtol=0, atol=1e-7)
        gap = abs(
            beta[summary.index.get_loc(lkey)] - beta[summary.index.get_loc(rkey)]
        ).max()
        np.testing.assert_allclose(gap, row.max_beta_gap, rtol=0, atol=1e-9)
        if row.control != "free":
            require(gap <= 2 * cfg["beta_tolerance"] + 1e-9, "paired beta mismatch")
    if expected is not None:
        require(
            info["source"] == "synthetic",
            "the reference only applies to the synthetic demonstration",
        )
        target = json.loads(Path(expected).read_bytes())
        for record in target["checks"]:
            mask = (
                (summary.index.get_level_values(0) == record["account"])
                & (summary["case"] == record["case"])
                & (summary.loss == record["loss"])
                & (summary.control == record["control"])
            )
            single = summary.loc[mask]
            require(len(single) == 1, "ambiguous reference")
            np.testing.assert_allclose(
                single.iloc[0].annual,
                record["annual"],
                rtol=0,
                atol=target["absolute_tolerance"],
            )
    return info
