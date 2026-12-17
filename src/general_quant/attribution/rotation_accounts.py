"""Evaluate a fixed score bank, recording the holdings and both sides of each match."""

import numpy as np
import pandas as pd
from general_quant.attribution.style_noise_controls import ledger_batch, routing
from general_quant.attribution.style_family_losses import accounts, corr, rank
from general_quant.portfolio.beta_sleeve import baskets


def evaluate(data, cov, limits, scores, paths, pairs, allocation):
    y = data["returns"][36:]
    ph = data["physical"][36:]
    dates = data["decision"][36:].astype("datetime64[M]").astype(str)
    meta = routing(paths, pairs)
    meta["case"] = meta.arm
    meta.loc[(meta.arm == "J1") & (meta.control == "zero"), "case"] = "J11"
    ic = corr(rank(scores), rank(y)[None, :, :])
    cap = np.asarray([v[0] for v in allocation])
    risk = pd.DataFrame(
        dict(
            month=dates,
            cap=cap,
            last_cov_row=limits - 1,
            last_label=data["available"][limits - 1],
            decision=data["decision"][36:],
        )
    )
    equal = np.full((64, 1, 30), 1 / 30)
    gross, turn = accounts(equal, y)
    bench = gross[0] - 0.001 * turn[0]
    risk["equal_net10"] = bench
    summaries = []
    monthly = []
    contrasts = []
    for i, account in enumerate(["P0", "P1"]):
        ids, ratios, beta, te, goal, offset, _, _ = [
            np.stack(s) for s in zip(*(v[1][i] for v in allocation), strict=True)
        ]
        stats, arrays, err = ledger_batch(
            y, ph, cov, ids, ratios, te, beta, cap if i else None
        )
        stats["rank_ic"] = ic.mean(1)[meta.signal_id]
        stats["excess_bp"] = (arrays["net"] - bench).mean(1) * 1.0e4
        stats["ledger_max_te_error"] = err
        summaries.append(pd.concat([meta.assign(account=account), stats], axis=1))
        # Indices in the panel are fixed and zero based. No source identifiers are exported.
        flat = pd.DataFrame(
            dict(
                account=account,
                path=np.tile(meta.path, 64),
                month=np.repeat(dates, len(meta)),
                ratio=ratios.ravel(),
                active_beta=beta.ravel(),
                ex_ante_te=te.ravel(),
                gross=arrays["gross"].T.ravel(),
                traded=arrays["turn"].T.ravel(),
                net10=arrays["net"].T.ravel(),
                hits=arrays["hit"].T.ravel(),
                rank_ic=ic[meta.signal_id].T.ravel(),
            )
        )
        flat[[f"slot{k}" for k in range(1, 6)]] = baskets(30)[ids].reshape(-1, 5)
        monthly.append(flat)
        for j, control in enumerate(["free", "zero", "midpoint"]):
            if j < 2:
                left = pairs.left.to_numpy() + j * len(paths)
                right = pairs.right.to_numpy() + j * len(paths)
            else:
                left = np.arange(len(pairs)) + 2 * len(paths)
                right = left + len(pairs)
            delta = arrays["net"][left] - arrays["net"][right]
            contrasts.append(
                pairs[["pair", "loss"]].assign(
                    account=account,
                    control=control,
                    left_path=left,
                    right_path=right,
                    mean_delta_bp=delta.mean(1) * 1e4,
                    win_fraction=(delta > 0).mean(1),
                    max_beta_gap=np.abs(beta[:, left] - beta[:, right]).max(0),
                    max_target_shift=np.abs(offset).max(0) if j == 2 else 0.0,
                )
            )
    return {
        "summary": pd.concat(summaries, ignore_index=True),
        "monthly": pd.concat(monthly, ignore_index=True),
        "contrasts": pd.concat(contrasts, ignore_index=True),
        "budget": risk,
    }
