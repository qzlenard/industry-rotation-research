"""Attribution of conditional risk directions and entry order on finished models."""

from itertools import combinations
import numpy as np
import pandas as pd
from .style_opportunity import top_weights
from .style_family_losses import corr, rank, accounts, summary
from .style_axis_mechanism import block_weights
from general_quant.portfolio.style_budget import match_active
from general_quant.portfolio.beta_sleeve import common_budget
from general_quant.models.style_axis_expansion import whiten, complement, residual_axes

ARMS = {
    "raw": ("R", "O0"),
    "all_zca": ("W", "ZCA"),
    "projected": ("P", "project"),
    "append_R": ("R", "R5"),
    "append_W": ("W", "W5"),
}


def add_hybrids(p, z, c):
    """Project a completed score, with no use of realized y, into two orthogonal summands."""
    endpoints = {}
    for g, add in c["matrix"]["omitted"].items():
        keep = complement(add)
        old = z[:, :, keep]
        design = np.linalg.pinv(old) @ z[:, :, add]
        for method, (arm, last) in ARMS.items():
            base = g + arm + "0"
            end = g + last if last in ("R5", "W5") else last
            v = p[end]
            old_part = v.copy()
            old_part[:, :, keep] += np.einsum("tij,ptj->pti", design, v[:, :, add])
            old_part[:, :, add] = 0
            new_part = v - old_part
            if (
                abs(
                    np.einsum(
                        "tij,pti->ptj", old, np.einsum("tik,ptk->pti", z, new_part)
                    )
                ).max()
                > 1e-10
            ):
                raise ArithmeticError("independent component not orthogonal")
            h = g + "_" + method
            p[h + "_old"] = old_part
            p[h + "_new"] = p[base] + new_part
            endpoints[g, method] = (base, h + "_old", h + "_new", end)
    return endpoints


def calendar(c):
    return [(k, slice(j * 24, (j + 1) * 24)) for j, k in enumerate(c["targets"])] + [
        ("ALL", slice(None))
    ]


def stacked(p, names, z):
    return np.einsum("ptk,tik->tpi", np.concatenate([p[k] for k in names]), z)


def ceiling(p, z, cov, upper, batch=24):
    keys = list(p)
    level = upper.copy()
    for i in range(0, len(keys), batch):
        w = top_weights(stacked(p, keys[i : i + batch], z))
        _, _, te, _ = match_active(w, cov)
        level = np.minimum(level, te.min(1))
    return level


def book_batch(p, names, d, cov, limit, c, offset):
    """Use the same accounting and cost conventions on all diagnostic paths."""
    z, y, res, ph = (d[k][36:] for k in ("z", "y", "res", "physical"))
    months = d["months"][36:]
    dates = np.unique([m[:4] for m in months])
    score = stacked(p, names, z)
    order = np.argsort(-score, axis=2, kind="stable")
    rk = order.argsort(2).astype(np.uint8)
    assert not (np.diff(np.take_along_axis(score, order, axis=2), axis=2) == 0).any()
    pure = top_weights(score)
    mix, ratio, raw, te = common_budget(pure, cov, limit)
    assert abs(te - limit[:, None]).max() < 1.0e-11
    rank_ic = corr(rk, rank(-y)[:, None]).T
    hit = np.einsum("tpi,ti->pt", pure, top_weights(y)) * 25
    a = np.einsum("tpi,ti->pt", pure, ph - ph.mean(1, keepdims=True))
    mask = np.sum(
        (pure > 0).astype(np.uint32) * (1 << np.arange(30, dtype=np.uint32)),
        axis=2,
        dtype=np.uint32,
    ).T
    values = {
        "ic": rank_ic,
        "hits": hit,
        "bits": mask,
        "beta": a,
        "ratio": ratio.T,
        "te": raw.T,
        "rank": rk.transpose(1, 0, 2),
        "top": order[:, :, :5].transpose(1, 0, 2).astype(np.uint8),
    }
    ids = np.arange(len(rank_ic)) + offset
    acc, yr, rec = [], [], []
    equal = y.mean(1)
    bench = equal
    for route, w, lev, risk in [
        ("P0", pure, np.ones_like(ratio), raw),
        ("P1", mix, ratio, te),
    ]:
        gross, turn = accounts(w, y)
        before = np.zeros_like(w[0])
        actual = []
        for row, r in zip(w, y):
            post = row * (1 + r)
            actual.append((post.sum(1) - 1, abs(row - before).sum(1)))
            before = post / post.sum(1, keepdims=True)
        comp = np.array(actual).transpose(1, 2, 0)
        err = max(abs(comp[0] - gross).max(), abs(comp[1] - turn).max())
        explain = np.einsum("tpi,ti->pt", w - 1 / 30, y - res)
        leftover = np.einsum("tpi,ti->pt", w - 1 / 30, res)
        closure = abs(gross - equal - explain - leftover).max()
        assert max(err, closure) < 1.0e-11
        rec.append(
            dict(
                offset=offset,
                paths=len(ids),
                route=route,
                ledger=err,
                closure=closure,
                spread=np.ptp(risk, axis=1).max(),
            )
        )
        values[route] = (gross - 0.001 * turn) * 1e4
        values[route + "_traded"] = turn
        values[route + "_res"] = leftover * 1e4
        for rate in c["costs_bps"]:
            r = gross - rate * turn / 1e4
            assert abs(r - (comp[0] - rate * comp[1] / 1e4)).max() < 1e-12
            metrics = summary(r, bench)
            acc.append(
                pd.DataFrame(metrics).assign(
                    path=ids,
                    route=route,
                    bps=rate,
                    turnover=turn.mean(1),
                    sleeve=lev.mean(0),
                    hhi=(w * w).sum(2).mean(0),
                    te=risk.mean(0),
                    beta=(a * lev.T).mean(1),
                    abs_beta=abs(a * lev.T).mean(1),
                    hits=hit.mean(1),
                    ic=rank_ic.mean(1),
                    icir=rank_ic.mean(1) / rank_ic.std(1),
                )
            )
            if rate == 10:
                for year in dates:
                    t = np.array([v.startswith(year) for v in months])
                    yr.append(
                        pd.DataFrame(
                            dict(
                                path=ids,
                                route=route,
                                year=year,
                                n=t.sum(),
                                growth=np.prod(1 + r[:, t], 1) - 1,
                                index_growth=np.prod(1 + bench[t]) - 1,
                                ic=rank_ic[:, t].mean(1),
                                turnover=turn[:, t].mean(1),
                            )
                        )
                    )
    curves = {
        name: {k: v[72 * j : 72 * (j + 1)] for k, v in values.items()}
        for j, name in enumerate(names)
    }
    return (
        curves,
        pd.concat(acc, ignore_index=True),
        pd.concat(yr, ignore_index=True),
        rec,
    )


def paired(a, b):
    common = np.bitwise_count(a["bits"] & b["bits"])
    rho = 1 - 6 * ((a["rank"].astype(float) - b["rank"]) ** 2).sum(2) / (
        30 * (30**2 - 1)
    )
    return {
        "overlap": common,
        "same": common == 5,
        "rank_corr": rho,
        "ic": a["ic"] - b["ic"],
        "hits": a["hits"] - b["hits"],
    }


def signed(a, b, route):
    v = a[route] - b[route]
    d = a[route + "_traded"] - b[route + "_traded"]
    return {
        "net": v,
        "net0": v + 10 * d,
        "net20": v - 10 * d,
        "net50": v - 40 * d,
        "traded": d,
        "residual": a[route + "_res"] - b[route + "_res"],
    }


def direct_contributions(v00, v10, v01, v11):
    prior = 0.5 * ((v10 - v00) + (v11 - v01))
    new = 0.5 * ((v01 - v00) + (v11 - v10))
    interaction = (v11 - v10) - (v01 - v00)
    assert abs(prior + new - (v11 - v00)).max() < 1e-8
    return prior, new, interaction


def revenue_parts(z, y, add, weights, full_res):
    keep = complement(add)
    base, _ = whiten(z[:, :, keep])
    extra, _ = residual_axes(base, z[:, :, add])

    def pay(q):
        piece = (q @ (q.transpose(0, 2, 1) @ y[:, :, None] / 30))[:, :, 0]
        return np.einsum("pti,ti->pt", weights, piece) * 1e4

    a, b = pay(base), pay(extra)
    c = np.einsum("pti,ti->pt", weights, full_res) * 1e4
    gross = np.einsum("pti,ti->pt", weights, y) * 1e4
    assert abs(a + b + c - gross).max() < 1e-8
    return a, b, c


def weight(v, route):
    selected = (v["rank"] < 5) * 0.2 - 1 / 30
    return selected if route == "P0" else selected * v["ratio"][:, :, None]


def split_series(v, p, keys, g, c, d, route):
    z, y, res = (d[k][36:] for k in ("z", "y", "res"))
    add = c["matrix"]["omitted"][g]
    base, old, new, end = keys
    a, b = v[end], v[base]
    series = signed(a, b, route)
    series.update(paired(a, b))
    x, r, n, y1 = [v[k][route] for k in keys]
    old_share, new_share, cross = direct_contributions(x, r, n, y1)
    actual_old, actual_new, resid = revenue_parts(
        z, y, add, weight(a, route) - weight(b, route), res
    )
    cost = -10 * series["traded"]
    assert abs(actual_old + actual_new + resid + cost - series["net"]).max() < 1e-8
    assert abs(resid - series["residual"]).max() < 1e-8
    delta = stacked(p, [end], z) - stacked(p, [base], z)
    independent = stacked(p, [new], z) - stacked(p, [base], z)
    dep = stacked(p, [old], z) - stacked(p, [base], z)
    assert abs(independent + dep - delta).max() < 1e-10
    assert abs((independent * dep).sum(2)).max() < 1e-10
    series.update(
        old=old_share,
        new=new_share,
        difference=new_share - old_share,
        interaction=cross,
        old_only=r - x,
        new_only=n - x,
        old_realized=actual_old,
        new_realized=actual_new,
        cost=cost,
        unique_energy=(independent**2).sum(2).T,
        total_energy=(delta**2).sum(2).T,
    )
    return series


class Inference:
    """Calendar is the only sampling unit. Every contrast uses the same row resamples."""

    def __init__(self, c, months):
        self.c = c
        self.w = {j: block_weights(c, j) for j in (3, 6, 12)}
        self.months = months
        self.sets = {}

    def statistics(self, x, complete=False):
        monthly = x.mean(0)
        bypool = x.reshape(-1, 24, 64).mean((0, 2))
        out = dict(
            mean=monthly.mean(),
            first=monthly[:32].mean(),
            second=monthly[32:].mean(),
            draws=int((bypool > 0).sum()),
            wins=int((monthly > 0).sum()),
            no5=np.sort(monthly)[:-5].mean(),
            no2026=monthly[:60].mean(),
            targets=int((x.reshape(-1, 24, 64).mean((1, 2)) > 0).sum()),
            negative_targets=int((x.reshape(-1, 24, 64).mean((1, 2)) < 0).sum()),
        )
        rep = self.w[6] @ monthly
        out.update(
            zip(
                ["low", "q25", "median", "q75", "high"],
                np.quantile(rep, [0.025, 0.25, 0.5, 0.75, 0.975]),
            )
        )
        out["gt0"] = (rep > 0).mean()
        if complete:
            for j in (3, 12):
                sub = self.w[j] @ monthly
                out["low" + str(j)], out["high" + str(j)] = np.quantile(
                    sub, [0.025, 0.975]
                )
                out["gt0_" + str(j)] = (sub > 0).mean()
        return out

    def register(self, family, name, x, other):
        row = self.statistics(x, True)
        self.sets.setdefault(family, []).append(
            (dict(family=family, name=name, P1=other.mean(), **row), x.mean(0))
        )

    def finalize(self):
        all_rows = []
        for fam, cells in self.sets.items():
            v = np.stack([r[1] for r in cells])
            reps = self.w[6] @ v.T
            sd = reps.std(0, ddof=1)
            assert sd.min() > 0
            center = v.mean(1)
            cut = np.quantile(abs((reps - center) / sd).max(1), 0.95)
            for (item, _), mu, std in zip(cells, center, sd):
                low, high = mu - cut * std, mu + cut * std
                positive = (
                    min(low, item["P1"], item["first"], item["second"]) > 0
                    and item["targets"] >= 2
                )
                negative = (
                    max(high, item["P1"], item["first"], item["second"]) < 0
                    and item["negative_targets"] >= 2
                )
                all_rows.append(
                    dict(
                        item,
                        critical=cut,
                        sim_low=low,
                        sim_high=high,
                        supported=1 if positive else (-1 if negative else 0),
                    )
                )
        return pd.DataFrame(all_rows)


def attribution(p, v, ends, c, d, stats):
    raw = {}
    rows = []
    pairs = []
    simple = []
    groups = list(c["matrix"]["omitted"])

    def record(g, arm, route, bag):
        for target, ix in calendar(c):
            rec = {k: b[ix].mean() for k, b in bag.items()}
            for m in [
                "net",
                "new",
                "old",
                "difference",
                "new_realized",
                "old_realized",
                "residual",
                "cost",
                "new_only",
                "old_only",
                "interaction",
            ]:
                row = dict(
                    group=g, method=arm, route=route, target=target, metric=m, **rec
                )
                row.update(stats.statistics(bag[m][ix], target == "ALL"))
                rows.append(row)
            pairs.append(
                pd.DataFrame({k: b[ix].mean(0) for k, b in bag.items()}).assign(
                    group=g, method=arm, route=route, target=target, origin=stats.months
                )
            )

    singles = [g for g in groups if g != "F"]
    for arm in ARMS:
        for route in ("P0", "P1"):
            for g in groups:
                bag = split_series(v, p, ends[g, arm], g, c, d, route)
                raw[g, route] = bag
                record(g, arm, route, bag)
            mean = {
                k: np.mean([raw[g, route][k] for g in singles], axis=0) for k in bag
            }
            raw["TEN", route] = mean
            record("TEN", arm, route, mean)
        for g in ["TEN"] + singles:
            for k in ["net", "new", "old", "difference"]:
                stats.register(
                    "pooled20" if g == "TEN" else "single200",
                    g + "_" + arm + "_" + k,
                    raw[g, "P0"][k],
                    raw[g, "P1"][k],
                )
    for arm in ("W", "R"):
        for route in ("P0", "P1"):
            for choice in ("2", "3", "3s", "4", "5"):
                for g in groups + ["TEN"]:
                    if g != "TEN":
                        a, b = v[g + arm + choice], v[g + arm + "0"]
                        bag = dict(**signed(a, b, route), **paired(a, b))
                        raw[g, route] = bag
                    else:
                        bag = {
                            k: np.mean([raw[j, route][k] for j in singles], axis=0)
                            for k in bag
                        }
                    for target, ix in calendar(c):
                        rec = {k: b[ix].mean() for k, b in bag.items()}
                        simple.append(
                            dict(
                                group=g,
                                old=arm,
                                trial="N" + choice,
                                route=route,
                                target=target,
                                **rec,
                                **stats.statistics(bag["net"][ix], target == "ALL"),
                            )
                        )
    return pd.DataFrame(rows), pd.concat(pairs, ignore_index=True), pd.DataFrame(simple)


def entry_exposure(z, score, orders):
    """Shares of a fixed O0 score, with unchanged underlying bets."""
    rows = []
    energy = (score * score).sum(2)
    for key, order in orders:
        kept = complement(order)
        base = whiten(z[:, :, kept])[0] if kept else z[:, :, :0]
        q, unused = residual_axes(base, z[:, :, list(order)], True)
        coef = np.einsum("tni,tbn->tbi", q, score) / 30
        contrib = 30 * coef**2 / energy[:, :, None]
        raw = z[:, :, list(order)]
        eta = (q * raw).mean(1) ** 2
        if not kept:
            np.testing.assert_allclose(contrib.sum(2), 1, atol=1e-10)
        for j, axis in enumerate(order):
            rows.append(
                dict(
                    variant=key,
                    axis=axis,
                    position=10 - len(order) + j + 1,
                    eta=eta[:, j].mean(),
                    fixed_share=contrib[:, :, j].mean(),
                    q05=np.quantile(eta[:, j], 0.05),
                    q95=np.quantile(eta[:, j], 0.95),
                )
            )
    return pd.DataFrame(rows)


def assess_order(v, p, seq, z, c, stats):
    swaps = []
    marginals = []
    pairs = []
    ranges = []
    positions = []
    tracks = []
    for i, j in combinations(range(10), 2):
        key = str(i) + str(j)
        rev = key[::-1]
        base = v["B_" + key]
        for mode in ("J", "S"):
            va, vb = v[mode + "_" + key], v[mode + "_" + rev]
            stats.register(
                "swaps90", mode + "_" + key, va["P0"] - vb["P0"], va["P1"] - vb["P1"]
            )
            common = paired(va, vb)
            eligible = True
            for target, ix in calendar(c):
                rec = {k: u[ix].mean() for k, u in common.items()}
                good = (
                    rec["overlap"] >= 4.9
                    and rec["same"] >= 0.95
                    and rec["rank_corr"] >= 0.99
                )
                for route in ["P0", "P1"]:
                    d = signed(va, vb, route)
                    stat = stats.statistics(d["net"][ix], target == "ALL")
                    good = good and stat["low"] >= -5 and stat["high"] <= 5
                    row = dict(
                        mode=mode,
                        pair=key,
                        first_axis=i,
                        second_axis=j,
                        route=route,
                        target=target,
                        **rec,
                        **stat,
                        **{k: u[ix].mean() for k, u in d.items()},
                    )
                    swaps.append(row)
                    if target == "ALL":
                        tracks.append(
                            pd.DataFrame(
                                dict(
                                    origin=stats.months,
                                    mode=mode,
                                    pair=key,
                                    route=route,
                                    delta=d["net"].mean(0),
                                    overlap=common["overlap"].mean(0),
                                    same=common["same"].mean(0),
                                )
                            )
                        )
                eligible = eligible and good
            for row in swaps[-8:]:
                row["stable"] = eligible
            if mode == "S":
                for a, b in [(key, rev), (rev, key)]:
                    for route in ["P0", "P1"]:
                        early = v["M_" + a][route] - base[route]
                        late = v["S_" + b][route] - v["M_" + b][route]
                        for target, ix in calendar(c):
                            marginals.append(
                                dict(
                                    axis=int(a[0]),
                                    peer=int(a[1]),
                                    route=route,
                                    target=target,
                                    early=early[ix].mean(),
                                    late=late[ix].mean(),
                                    **stats.statistics(early[ix] - late[ix]),
                                )
                            )
    out = pd.DataFrame(swaps)
    mats = [
        (a.variant, tuple(int(i) for i in a.sequence))
        for a in seq.itertuples()
        if a.mode != "S"
    ]
    parts = entry_exposure(z, stacked(p, ["O0"], z), mats)
    parts["mode"] = parts.variant.str.split("_").str[0]
    for mode in ("J5", "J10"):
        keys = seq.loc[seq["mode"] == mode, "variant"].tolist()
        bits = np.stack([v[k]["bits"] for k in keys])
        ranks = (
            np.stack([v[k]["rank"] for k in keys]).astype(float).reshape(len(keys), -1)
            - 14.5
        )
        cor = ranks @ ranks.T / (72 * 64 * 30 * (30**2 - 1) / 12)
        r0 = np.stack([v[k]["P0"] for k in keys])
        r1 = np.stack([v[k]["P1"] for k in keys])
        for i in range(len(keys) - 1):
            hit = np.bitwise_count(bits[i + 1 :] & bits[i])
            avg = hit.mean((1, 2))
            same = (hit == 5).mean((1, 2))
            for j in range(i + 1, len(keys)):
                pairs.append(
                    dict(
                        mode=mode,
                        a=keys[i],
                        b=keys[j],
                        overlap=avg[j - i - 1],
                        same=same[j - i - 1],
                        rank_corr=cor[i, j],
                        P0=(r0[i] - r0[j]).mean(),
                        P1=(r1[i] - r1[j]).mean(),
                    )
                )
        for target, ix in calendar(c):
            for route, r in [("P0", r0), ("P1", r1)]:
                dif = r[:, ix] - v["O0"][route][ix]
                per = dif.mean((1, 2))
                quant = np.quantile(per, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
                orderpos = parts[parts["mode"] == mode].copy()
                orderpos["bp"] = orderpos.variant.map(dict(zip(keys, per)))
                for (k, pos), g in orderpos.groupby(["axis", "position"]):
                    positions.append(
                        dict(
                            mode=mode,
                            axis=k,
                            position=pos,
                            route=route,
                            target=target,
                            count=len(g),
                            bp=g.bp.mean(),
                            vs_mean=g.bp.mean() - per.mean(),
                            eta=g.eta.mean(),
                            fixed_share=g.fixed_share.mean(),
                        )
                    )
                ranges.append(
                    dict(
                        mode=mode,
                        target=target,
                        route=route,
                        n=len(keys),
                        mean=per.mean(),
                        sd=per.std(),
                        monthly_sd=dif.mean(1).std(0).mean(),
                        positive=(per > 0).sum(),
                        **dict(
                            zip(
                                [
                                    "minimum",
                                    "p05",
                                    "p25",
                                    "median",
                                    "p75",
                                    "p95",
                                    "maximum",
                                ],
                                quant,
                            )
                        ),
                    )
                )
    return dict(
        orders=out,
        marginals=pd.DataFrame(marginals),
        order_summary=pd.DataFrame(ranges),
        positions=pd.DataFrame(positions),
        distances=pd.DataFrame(pairs),
        energy=parts,
        order_month=pd.concat(tracks, ignore_index=True),
    )
