"""Accounting and paired attribution for archived pre-trade Beta matches."""

import numpy as np
import pandas as pd
from .style_axis_expansion import Inference, calendar
from .style_family_losses import accounts, corr, rank, summary
from .style_opportunity import top_weights, projection

# Native order is market, momentum, reversal, residual volatility, liquidity,
# value, growth, profitability, size and CSI beta. CD moves both Betas first.
NATIVE_LIQUIDITY = 4
CD_LIQUIDITY = 2 + (NATIVE_LIQUIDITY - 1)


def labels(matrix):
    base = [(key, key) for key in matrix["models"]]
    pairings = []
    for method in ("B3", "B4"):
        for a, b in matrix["pairs"]:
            for anchor in matrix["anchors"]:
                code = f"{a}-{b}_{method}_{anchor}"
                pairings.append(code)
                base.extend([(code + "_A", a), (code + "_B", b)])
    return base, pairings


def decomposition(data, cd):
    """Exact P&L at prevailing raw joint slopes. Two alternative Beta entry orders."""
    z, y, res = [data[key][36:] for key in ("z", "y", "res")]
    u = np.concatenate([cd, z[:, :, 1:9]], axis=2)
    _, slopes, rest = projection(u, y)
    np.testing.assert_allclose(rest, res, atol=1e-11)
    terms = u * slopes[:, None, :]
    base = dict(
        common=terms[:, :, 0],
        difference=terms[:, :, 1],
        liquidity=terms[:, :, CD_LIQUIDITY],
        others=np.delete(terms[:, :, 2:], CD_LIQUIDITY - 2, axis=2).sum(2),
        residual=res,
    )
    np.testing.assert_allclose(
        sum(base.values()), y - y.mean(1, keepdims=True), atol=1e-11
    )
    base["beta_first"] = y - y.mean(1, keepdims=True) - projection(cd, y)[2]
    base["beta_last"] = projection(z[:, :, 1:9], y)[2] - res
    return base


def view(paths, columns, route, tag, model):
    return paths.assign(
        **{name: v.ravel() for name, v in columns.items()},
        route=route,
        variant=tag,
        model=model,
    )


def ledger_bundle(c, data, cov, exposure, scores, output, budget, save):
    matrix = c["b"]["matrix"]
    ordered, controls = labels(matrix)
    months = data["months"][36:]
    y, z = data["y"][36:], data["z"][36:]
    bench = y.mean(1)
    realized = decomposition(data, exposure[:, :, 1:])
    panel = pd.MultiIndex.from_product(
        [c["targets"], range(24), months], names=["target", "draw", "origin"]
    ).to_frame(index=False)
    path = panel.iloc[::64, :2].reset_index(drop=True)
    facts, checks, cases, perf, logs, positions, counts, yearly = (
        [],
        [],
        {},
        [],
        [],
        [],
        [],
        [],
    )
    opt = top_weights(y)
    years = np.array([m[:4] for m in months])
    for j, route in enumerate(matrix["routes"]):
        picks, ratios, meta, eligible = [
            np.stack([o[1][j][f] for o in output]) for f in range(4)
        ]
        for h, tag in enumerate(controls):
            info = meta[:, h].transpose(1, 0, 2).reshape(-1, 10)
            cols = [
                "count",
                "ref_beta",
                "ref_c",
                "ref_d",
                "delta_beta",
                "delta_c",
                "delta_d",
                "err_beta",
                "err_c",
                "err_d",
            ]
            facts.append(
                pd.concat([panel, pd.DataFrame(info, columns=cols)], axis=1).assign(
                    key=tag, route=route, eligible=np.tile(eligible, 72)
                )
            )
        for v, (tag, model) in enumerate(ordered):
            top, ratio = picks[:, v], ratios[:, v]
            s = scores[:, matrix["models"].index(model)]
            w = np.zeros_like(s)
            np.put_along_axis(w, top, 0.2, axis=-1)
            assert (w.sum(2) == 1).all() and np.all((ratio > 0) & (ratio <= 1.0))
            if tag == model:
                np.testing.assert_array_equal(top_weights(s), w)
            active = (w - 1 / 30) * ratio[:, :, None]
            actual = active + 1 / 30
            te = np.sqrt(12 * np.einsum("tpi,tij,tpj->pt", active, cov, active))
            if j:
                np.testing.assert_allclose(
                    te, np.broadcast_to(budget, te.shape), atol=1e-11, rtol=0
                )
            gross, turn = accounts(actual, y)
            before = np.zeros_like(actual[0])
            err = 0.0
            for t in range(len(y)):
                row = actual[t]
                post = row * (1 + y[t])
                err = max(
                    err,
                    abs(post.sum(1) - 1 - gross[:, t]).max(),
                    abs(abs(row - before).sum(1) - turn[:, t]).max(),
                )
                before = post / post.sum(1, keepdims=True)

            def payoff(x):
                return np.einsum("tpi,ti->pt", active, x)

            pieces = {k: payoff(arr) * 1.0e4 for k, arr in realized.items()}
            cost = -0.001 * turn
            closure = np.max(
                np.abs(
                    sum(
                        pieces[k]
                        for k in (
                            "common",
                            "difference",
                            "liquidity",
                            "others",
                            "residual",
                        )
                    )
                    - (gross - bench) * 1.0e4
                )
            )
            assert (
                err < 1e-11
                and closure < c["b"]["acceptance"]["maximum_accounting_error_bp"]
            )
            checks.append(
                dict(
                    route=route,
                    variant=tag,
                    drift_error=err,
                    closure_bp=closure,
                    budget_gap=abs(te - budget).max() if j else 0.0,
                )
            )
            bits = (
                ((w > 0).astype("uint32") * (1 << np.arange(30, dtype="uint32")))
                .sum(2, dtype="uint32")
                .T
            )
            hit = (w * opt[:, None]).sum(2).T * 25
            ic = corr(rank(s), rank(y)[:, None]).T
            b = dict(
                gross=gross * 1e4,
                traded=turn,
                cost=cost * 1e4,
                beta=payoff(exposure[:, :, 0]),
                C=payoff(exposure[:, :, 1]),
                D=payoff(exposure[:, :, 2]),
                liquidity_exp=payoff(z[:, :, NATIVE_LIQUIDITY]),
                market_z=payoff(z[:, :, 0]),
                te=te,
                sleeve=ratio.T,
                ic=ic,
                hits=hit,
                hhi=(actual**2).sum(2).T,
                **pieces,
            )
            for rate in c["costs_bps"]:
                net = gross - turn * rate / 1e4
                b["net" + str(rate)] = net * 1e4
                stats = summary(net, bench)
                perf.append(
                    path.assign(
                        route=route,
                        variant=tag,
                        model=model,
                        bps=rate,
                        **stats,
                        mean_turn=turn.mean(1),
                        hits=hit.mean(1),
                        ic=ic.mean(1),
                        icir=ic.mean(1) / ic.std(1),
                        abs_beta=np.abs(b["beta"]).mean(1),
                        sleeve=ratio.mean(0),
                        hhi=b["hhi"].mean(1),
                        cash=0.0,
                    )
                )
                if rate == 10:
                    for year in np.unique(years):
                        keep = years == year
                        yearly.append(
                            path.assign(
                                route=route,
                                variant=tag,
                                year=year,
                                n=keep.sum(),
                                growth=np.prod(1 + net[:, keep], axis=1) - 1,
                                benchmark=np.prod(1 + bench[keep]) - 1,
                            )
                        )
            cases[route, tag] = (b, bits)
            logs.append(view(panel, b, route, tag, model))
            positions.append(
                view(
                    panel,
                    {
                        **{"i" + str(h): top[:, :, h].T for h in range(5)},
                        "sleeve": ratio.T,
                    },
                    route,
                    tag,
                    model,
                )
            )
            counts.append(
                pd.DataFrame(
                    dict(
                        industry=data["ids"],
                        route=route,
                        variant=tag,
                        picked=(w > 0).mean((0, 1)),
                        weight=actual.mean((0, 1)),
                    )
                )
            )
    fact = pd.concat(facts, ignore_index=True)
    acc = pd.concat(perf, ignore_index=True)
    rec = pd.DataFrame(checks)
    keys = ["route", "variant", "model", "bps"]
    agg = acc.groupby(keys)
    med = agg[
        [
            "annual",
            "active",
            "vol",
            "dd",
            "calmar",
            "sharpe",
            "sortino",
            "ir",
            "tracking",
            "worst",
            "worst12",
            "worst24",
        ]
    ].median()
    other = agg[
        ["net", "mean_turn", "abs_beta", "hits", "ic", "hhi", "sleeve", "icir", "win"]
    ].mean()
    save("overview.csv", med.join(other).reset_index())
    save("yearly.parquet", pd.concat(yearly, ignore_index=True))
    save("accounts.parquet", acc)
    save("frequency.csv", pd.concat(counts, ignore_index=True))
    save("monthly.parquet", pd.concat(logs, ignore_index=True))
    save("holdings.parquet", pd.concat(positions, ignore_index=True))
    save("feasibility.parquet", fact)
    save("reconciliation.csv", rec)
    return cases, fact, rec


def contrast(left, right):
    return {k: x - right[k] for k, x in left.items()}


def split_targets(own_a, own_b, a_at_b, b_at_a):
    """Symmetric selection and change-of-target effects across full net ledgers."""
    selection = {
        k: ((x - b_at_a[k]) + (a_at_b[k] - own_b[k])) / 2 for k, x in own_a.items()
    }
    target = {
        k: ((x - a_at_b[k]) + (b_at_a[k] - own_b[k])) / 2 for k, x in own_a.items()
    }
    return selection, target


def gap_row(cases, key, a, b, va, vb, route, fact):
    x, ix = cases[route, va]
    y, iy = cases[route, vb]
    overlap = np.bitwise_count(ix & iy)
    info = dict(
        key=key,
        route=route,
        overlap=overlap.mean(),
        same=(overlap == 5).mean(),
        left_replaced=5 - np.bitwise_count(ix & cases[route, a][1]).mean(),
        right_replaced=5 - np.bitwise_count(iy & cases[route, b][1]).mean(),
    )
    for name in ["beta", "C", "D", "liquidity_exp", "te", "market_z", "sleeve"]:
        err = abs(x[name] - y[name])
        info.update(
            {
                name: err.mean(),
                name + "_max": err.max(),
                name + "_95": np.quantile(err, 0.95),
            }
        )
    if fact is not None:
        assert len(fact) == 72 * 64 and fact["count"].min() >= 1
        moved = fact[["delta_beta", "delta_c", "delta_d"]].abs().max(axis=1) > 1e-12
        info.update(
            recenter=moved.mean(),
            minimum=fact["count"].min(),
            median=fact["count"].median(),
            one=(fact["count"] == 1).mean(),
            p05=fact["count"].quantile(0.05),
        )
    return info


def analyze(c, months, cases, facts, save):
    rules = c["b"]["acceptance"]
    mat = c["b"]["matrix"]
    stat = Inference(c, months)
    gaps, monthly, tests, attrs = [], [], [], []
    groups = {(rt, key): g for (rt, key), g in facts.groupby(["route", "key"])}
    error = 0.0
    for a, b in mat["pairs"]:
        pair = a + "-" + b
        data = {}
        for route in mat["routes"]:
            va, vb = cases[route, a][0], cases[route, b][0]
            simple = contrast(va, vb)
            data[route, "B0"] = simple
            gaps.append(gap_row(cases, pair + "_B0", a, b, a, b, route, None))
            for method in ["B3", "B4"]:
                anchors = {}
                for ref in mat["anchors"]:
                    key = pair + "_" + method + "_" + ref
                    name1, name2 = key + "_A", key + "_B"
                    x, y = cases[route, name1][0], cases[route, name2][0]
                    info = gap_row(
                        cases, key, a, b, name1, name2, route, groups[route, key]
                    )
                    gaps.append(info)
                    for col, tol in zip(["beta", "C", "D"], mat["half_width"]):
                        if col == "beta" or method == "B4":
                            assert info[col + "_max"] <= 2 * tol + 1e-10
                    if ref != "mid":
                        assert info["recenter"] == 0.0
                        np.testing.assert_array_equal(
                            cases[route, name1 if ref == "left" else name2][1],
                            cases[route, a if ref == "left" else b][1],
                        )
                    anchors[ref] = (x, y)
                    data[route, method + "_" + ref] = contrast(x, y)
                sel, change = split_targets(
                    va, vb, anchors["right"][0], anchors["left"][1]
                )
                for k, v in simple.items():
                    error = max(
                        error,
                        np.max(abs(sel[k] + change[k] - v)),
                        np.max(
                            abs(
                                sel[k]
                                - (
                                    data[route, method + "_left"][k]
                                    + data[route, method + "_right"][k]
                                )
                                / 2
                            )
                        ),
                    )
                data[route, method + "_selection"] = sel
                data[route, method + "_target"] = change
        for (route, kind), vals in data.items():
            net = vals["net10"]
            both_beta = vals["common"] + vals["difference"]
            body = dict(
                vals,
                beta_joint=both_beta,
                explained=both_beta + vals["liquidity"] + vals["others"],
                beta_order_mean=(vals["beta_first"] + vals["beta_last"]) / 2,
            )
            error = max(
                error,
                abs(net - body["explained"] - vals["residual"] - vals["cost"]).max(),
            )
            if route == "P0" and not kind.endswith(("_left", "_right")):
                stat.register("B28", pair + "_" + kind, net, data["P1", kind]["net10"])
            for target, ix in calendar(c):
                header = dict(pair=pair, route=route, kind=kind, target=target)
                monthly.append(
                    pd.DataFrame({k: v[ix].mean(0) for k, v in body.items()}).assign(
                        origin=months, **header
                    )
                )
                tests.append(
                    dict(
                        **header,
                        **stat.statistics(net[ix], target == "ALL"),
                        **{k: r[ix].mean() for k, r in body.items()},
                    )
                )
                if target == "ALL":
                    for k in [
                        "common",
                        "difference",
                        "beta_joint",
                        "liquidity",
                        "others",
                        "explained",
                        "residual",
                        "cost",
                        "beta_first",
                        "beta_last",
                        "beta_order_mean",
                    ]:
                        attrs.append(dict(**header, term=k, **stat.statistics(body[k])))
    assert error < rules["maximum_accounting_error_bp"]
    gaps = pd.DataFrame(gaps)
    primary = stat.finalize()
    assert len(primary) == rules["family"]

    def flag(r):
        name = r["name"]
        k = name.split("_")
        mask = gaps.key.eq(k[0] + "_" + k[1] + "_mid")
        ok = (
            k[1] == "B0"
            or gaps[mask].recenter.max() <= rules["maximum_mid_recenter_rate"]
        )
        return int(ok and abs(r["mean"]) > rules["threshold_bp"]) * int(r["supported"])

    primary["decision"] = primary.apply(flag, axis=1)
    save("primary.csv", primary)
    save("gaps.csv", gaps)
    save("contrasts.csv", pd.DataFrame(tests))
    save("paired.parquet", pd.concat(monthly, ignore_index=True))
    save("attribution.csv", pd.DataFrame(attrs))
    return dict(
        paired_closure_bp=float(error),
        tests=len(primary),
        supported=primary[primary.decision > 0].name.tolist(),
        adverse=primary[primary.decision < 0].name.tolist(),
        max_recenter=float(gaps.recenter.max()),
        maximum_beta_gap=float(gaps[~gaps.key.str.endswith("_B0")].beta_max.max()),
    )
