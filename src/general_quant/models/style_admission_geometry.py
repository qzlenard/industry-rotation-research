"""Annual graphs over observed signal histories, without access to returns."""

import numpy as np
from scipy.sparse import csr_matrix


def observe(x, years, stop):
    if len(x) < stop or stop <= 0 or np.any(years > 2014 + ((stop + 1) // 12)):
        raise ValueError("unseasoned candidate or incomplete history")
    live = np.arange(stop)[:, None] >= (years - 2015) * 12
    return np.where(live[:, :, None], x[:stop, : len(years)], np.nan).transpose(1, 0, 2)


def graph_edges(r, s, lo, hi, cut=0.95):
    # Per-month signed unit ranks, with missing industries contributing zero.
    # The month must be valid for both signals. Signal dates end in November.
    ii = slice(lo, hi)
    valid = np.isfinite(s[:, :, 0]).astype(np.float64)
    other = valid[:hi]
    n = valid[ii] @ other.T
    common = (n >= 8) & (np.arange(hi) < np.arange(lo, hi)[:, None])
    d = np.maximum(n, 1.0)
    x = np.nan_to_num(r[:hi]).reshape(hi, -1).astype(np.float64)
    raw = x[ii] @ x.T / d
    del x

    def pack(corr, mask=common):
        a, b = np.where(mask & (np.abs(corr) >= cut))
        return (
            (a + lo).astype(np.int32),
            b.astype(np.int32),
            corr[a, b].astype(np.float32),
        )

    ans = [pack(raw)]
    joint = np.zeros_like(d)
    good = common.copy()
    for k in range(10):
        x = np.ascontiguousarray(np.nan_to_num(s[:hi, :, k]))
        q = x * x
        sx = x[ii] @ other.T
        sy = valid[ii] @ x.T
        vx = q[ii] @ other.T - sx * sx / d
        vy = valid[ii] @ q.T - sy * sy / d
        ok = (vx > 1.0e-12) & (vy > 1.0e-12)
        rho = np.divide(
            x[ii] @ x.T - sx * sy / d,
            np.sqrt(np.maximum(vx * vy, 0)),
            out=np.zeros_like(d),
            where=ok,
        )
        joint += rho / 10
        good &= ok
        ans.append(pack(rho))
    ans.extend(
        [pack(joint, good), pack(joint, good & (abs(raw) >= cut) & (raw * joint > 0))]
    )
    return ans


def undirected(n, edges):
    x, y, c = edges
    g = csr_matrix((c, (x, y)), shape=(n, n))
    return (g + g.T).tocsr()


def partition(g, order, eligible, old=None):
    # Direct links to prototypes only. No transitive chaining.
    n = g.shape[0]
    owner = np.full(n, -1, np.int32)
    orient = np.ones(n, np.int8)
    if old is not None:
        owner[old] = old
    for i in order:
        if not eligible[i] or owner[i] >= 0:
            continue
        owner[i] = i
        a, b = g.indptr[i : i + 2]
        target = g.indices[a:b]
        ok = (owner[target] < 0) & eligible[target]
        owner[target[ok]] = i
        orient[target[ok]] = np.sign(g.data[a:b][ok])
    return owner, orient


def centers(r, group):
    # Medoid under mean absolute pairwise monthly rank cosine.
    ok = np.isfinite(r).any(2).astype(float)
    a = np.nan_to_num(r).astype(float)
    data = a.reshape(len(a), -1)
    ranking = np.argsort(group, kind="stable")
    sets = np.split(ranking, np.flatnonzero(np.diff(group[ranking])) + 1)
    out = []
    for ids in sets:
        if group[ids[0]] < 0:
            continue
        if len(ids) <= 2:
            out.append(ids[0])
            continue
        x = data[ids]
        cnt = ok[ids] @ ok[ids].T
        corr = np.where(cnt >= 8, (x @ x.T) / np.maximum(cnt, 1.0), 0.0)
        np.fill_diagonal(corr, 0.0)
        out.append(ids[np.argmax(abs(corr).sum(1))])
    return np.array(out, dtype=np.int32)


def lineage(past, now):
    n = len(past)
    join = np.column_stack([past, now[:n]])
    both = join[(join >= 0).all(1)]
    pairs, nobs = np.unique(both, axis=0, return_counts=True)
    p, q = pairs.T
    split = np.bincount(p)[p]
    merge = np.bincount(q)[q]
    den = np.bincount(past[past >= 0])[p] + np.bincount(now[now >= 0])[q] - nobs
    return np.column_stack([pairs, nobs, split, merge, nobs / den])
