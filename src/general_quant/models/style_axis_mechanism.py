"""Mechanism probes on historical industry exposures, with training labels isolated."""

import numpy as np
from scipy.stats import rankdata

from .style_family_losses import Fit, Pairs, design
from .style_beta_coupling import _Offset
from .style_beta_axes import frames, labels
from .style_full_orthogonal import bases
from .style_delay import historical_state


TR = np.arange(3, 35)


def mv(a, b):
    return np.einsum("tij,...tj->...ti", a, b)


def coordinates(z):
    """Q=Z M, A=M inverse. Preserve original column positions in the CD branch."""
    u, m, _ = frames(z)["O3"]
    perm = [8, *range(8), 9]
    yield "CD", u[..., perm], m[..., perm], np.linalg.inv(m[..., perm]), [0, 9]
    for tag, (q, a) in bases(z).items():
        yield tag, q, np.linalg.inv(a), a, list(range(10))


def unit_rank(v):
    r = rankdata(v, axis=0)
    r -= r.mean(axis=0)
    return r / np.linalg.norm(r, axis=0)


def rank_inputs(signal, old, z, q, axes):
    """Current cross section only. Include the rank projection for each missingness pattern."""
    fresh, projected = old.copy(), old.copy()
    records = []
    for t, s in enumerate(signal):
        finite = np.isfinite(s)
        masks, match = np.unique(finite, axis=0, return_inverse=True)
        for h, mask in enumerate(masks):
            ix = np.flatnonzero((match.ravel() == h) & np.isfinite(old[t]).all(1))
            if not len(ix):
                continue
            a = unit_rank(z[t, mask][:, axes])
            b = unit_rank(q[t, mask][:, axes])
            y = unit_rank(s[ix][:, mask].T).T
            np.testing.assert_allclose(
                y @ a, old[t][np.ix_(ix, axes)], atol=1e-12, rtol=0.0
            )
            transform = np.linalg.lstsq(b, a, rcond=1e-12)[0]
            residual = a - b @ transform
            new = y @ b
            fit = new @ transform
            fresh[t][np.ix_(ix, axes)] = new
            projected[t][np.ix_(ix, axes)] = fit
            records.append(
                dict(
                    time=t,
                    mask=h,
                    industries=int(mask.sum()),
                    count=len(ix),
                    rank=int(np.linalg.matrix_rank(np.c_[a, b])),
                    span=np.mean(np.sum(residual**2, 0)),
                    projected_error=np.mean((fit - y @ a) ** 2),
                    signal=np.mean((y @ a) ** 2),
                    max_column=np.linalg.norm(residual, axis=0).max(),
                )
            )
    return fresh, projected, records


def row_space(features, train):
    """Orthonormal training row coordinates preserve the full ridge norm and predictions."""
    # features [direction, time, inputs]. The strictly positive penalty eliminates the null space.
    tr = features[:, train]
    gram = tr @ tr.transpose(0, 2, 1)
    vals, v = np.linalg.eigh(gram)
    ok = vals > np.maximum(vals[:, -1:] * 1e-13, 1e-14)
    root = v * (ok / np.sqrt(np.where(ok, vals, 1.0)))[:, None, :]
    reduced = (features @ tr.transpose(0, 2, 1)) @ root
    assert (
        np.max(abs(reduced[:, train] @ reduced[:, train].transpose(0, 2, 1) - gram))
        < 1e-7
    )
    return reduced, root


def factorize(x, group=()):
    """Full input block only on selected directions. Other directions keep their own features."""
    red, root = row_space(x.transpose(2, 0, 1), TR)
    if group:
        shared, other = row_space(x[:, :, group].reshape(1, len(x), -1), TR)
        red[group] = shared
        root[group] = other
    return red.transpose(1, 2, 0), root


class CompactFit(Fit):
    """Same pairwise optimization in a train-only row basis, optional varying intercept."""

    def __init__(self, coords, z, y, intercept, temp, scale):
        self.k = z.shape[-1]
        self.active = int(np.count_nonzero(np.linalg.norm(coords[TR], axis=(0, 2))))
        self.sd = np.ones(self.k)
        self.ref = np.zeros(self.k)
        self.u = coords
        self.x = self.u[TR]
        self.offset = np.linalg.solve(scale, intercept.T).T
        # Model coefficients in scaled coordinates; training panel only receives settled returns.
        panel = Pairs(np.zeros((len(TR), self.k)), z[TR] @ scale, y[TR], self.sd)
        panel.temp = temp
        self.panel = _Offset(panel, self.offset[TR])
        self.scale = scale

    def estimate(self, target):
        pred, w, info = self.solve(target, 1.0)
        return (pred + self.offset) @ self.scale.T, w, info


def restore(state, age, a, kind):
    """Invert the exposure transform on the input date, or deliberately at the forecast date."""
    v = historical_state(None, state, state, age, "STATE")
    if kind == "today":
        return v @ a
    if kind != "source":
        raise ValueError(kind)
    return historical_state(None, state, state @ a, age, "STATE")


def shifted(a, age):
    out = a.copy()
    if age:
        out[age:] = a[:-age]
    return out


def prepare(v, age):
    return design(historical_state(None, v, v, age, "STATE"), TR)[0]


def normalized_on(old, v, age):
    train = old[TR - age]
    n = np.isfinite(train).sum(0)
    mean = np.nansum(train, 0) / np.maximum(n, 1)
    sd = np.nan_to_num(train - mean).std(0)
    used = (sd > 1e-12) & (n >= np.ceil(0.8 * len(TR)))
    return np.nan_to_num(v - mean) * used / np.where(used, sd, 1.0)


def metric_scale(m, oldsd, dense):
    # Average squared standardized original forecast per unit native forecast.
    f = m[TR] / oldsd[None, :, None]
    p = (f.transpose(0, 2, 1) @ f).mean(0)
    if not dense:
        p = np.diag(p.diagonal())
    scale = np.linalg.inv(np.linalg.cholesky(p).T)
    np.testing.assert_allclose(scale.T @ p @ scale, np.eye(len(p)), atol=1e-10)
    return scale


def run_pool(signal, state, z, y, targets, ages, only=None):
    if len(y) != 35 or len(z) != 100 or signal.shape[:2] != state.shape[:2]:
        raise ValueError("expected 35 matured training labels and 100 decision rows")
    if not np.array_equal(np.isfinite(state).all(2), np.isfinite(state).any(2)):
        raise ValueError("partial state coverage must be handled explicitly")
    n = len(targets)
    raw = labels(z, y)
    mu, sd = raw[TR].mean(0), raw[TR].std(0)
    t0 = np.linalg.norm(sd)
    p, params, diag, clocks, geometry, cal = {}, {}, [], [], [], []

    def collect(key, age, values):
        if key not in p:
            p[key] = np.zeros((n, 100, 10))
        p[key] += values / len(ages)

    def solve(key, age, factors, basis, intercept, temp, scale):
        coords, root = factors
        obj = CompactFit(coords, basis, y, intercept, temp, scale)
        vals, reprs = [], []
        for target in targets:
            value, w, info = obj.estimate(target)
            vals.append(value)
            # A 32 by 10 coefficient matrix on the input Gram replaces a large rectangular slope.
            reprs.append(np.einsum("kij,jk->ik", root, w))
            diag.append(
                dict(
                    case=key,
                    age=age,
                    target=target,
                    objective=info["objective"],
                    grad=info["grad"],
                    steps=info["steps"],
                    temp=temp,
                )
            )
        params.setdefault(key, []).append(np.stack(reprs))
        return np.stack(vals)

    first = {}
    for age in ages:
        u = prepare(state, age)
        fac = factorize(u)
        prior = solve("O0", age, fac, z, np.tile(mu, (len(z), 1)), t0, np.diag(sd))
        theta = np.einsum("tpk,jtk->jpk", u[TR], params["O0"][-1])
        np.testing.assert_allclose(
            mu + sd * np.einsum("tpk,jpk->jtk", u, theta), prior, rtol=0, atol=2e-10
        )
        first[age] = prior, theta, u, fac
        collect("O0", age, prior)
        for k, group in [
            ("X3", [0, 9]),
            ("X7old", [0, 4, 9]),
            ("X10", list(range(10))),
        ]:
            result = solve(
                k,
                age,
                factorize(u, group),
                z,
                np.tile(mu, (len(z), 1)),
                t0,
                np.diag(sd),
            )
            collect(k, age, result)
    for tag, q, m, a, axes in coordinates(z):
        if only and only != tag:
            continue
        prefix = tag + "_"
        b = labels(q, y)
        np.testing.assert_allclose(mv(a[:35], raw), b, atol=1e-11)
        mu1, sd1 = b[TR].mean(0), b[TR].std(0)
        t1 = np.linalg.norm(sd1)
        native, project, rows = rank_inputs(signal, state, z, q, axes)
        linear = state @ m
        back = native @ a
        np.testing.assert_allclose(
            linear @ a, state, rtol=0, atol=1e-11, equal_nan=True
        )
        for rec in rows:
            t = rec["time"]
            geometry.append(dict(basis=tag, **rec))
        raw_ref = np.tile(mu, (len(z), 1))
        new_ref = np.tile(mu1, (len(z), 1))
        refs = {
            (0, 0): raw_ref,
            (1, 1): new_ref,
            (1, 0): mv(a, raw_ref),
            (0, 1): mv(m, new_ref),
        }
        for age in ages:
            old, theta, ux, _ = first[age]
            inputs = {
                "orig": ux,
                "lin": prepare(linear, age),
                "new": prepare(native, age),
                "back": prepare(back, age),
                "project": prepare(project, age),
            }
            compressed = {}

            def model(key, src, output, intercept, temp, cross=(), penalty="base"):
                factors = (src, tuple(cross))
                if factors not in compressed:
                    compressed[factors] = factorize(inputs[src], cross)
                scale = np.diag(sd1 if output else sd)
                if penalty == "width":
                    scale[axes, axes] /= np.sqrt(len(axes))
                if penalty == "metric":
                    scale = metric_scale(m, sd, bool(cross))
                v = solve(
                    prefix + key,
                    age,
                    compressed[factors],
                    q if output else z,
                    refs[output, intercept],
                    t1 if temp else t0,
                    scale,
                )
                actual = mv(m, v) if output else v
                collect(prefix + key, age, actual)
                return actual

            for mask in range(1, 16):
                rank, coord, inter, temp = [(mask >> i) & 1 for i in range(4)]
                src = ("orig", "back", "lin", "new")[rank + 2 * coord]
                model("mask" + str(mask), src, coord, inter, temp)
            model("full", "new", 1, 1, 1, axes)
            model("linfull", "lin", 1, 1, 1, axes)
            model("backfull", "back", 0, 0, 0, axes)
            model("width", "new", 1, 1, 1, axes, "width")
            model("metric", "new", 1, 1, 1, (), "metric")
            model("densemetric", "new", 1, 1, 1, axes, "metric")
            model("rawfull", "orig", 1, 1, 1, axes)
            model("rawdiag", "orig", 1, 1, 1)
            model("project", "project", 0, 0, 0)
            if tag == "CD":
                model("X7", "new", 1, 1, 1, [0, 4, 9])

            # Frozen O0. No new fit, no rolling calibration. Errors isolated by age.
            def old_prediction(v):
                standardized = normalized_on(state, v, age)
                return mu + sd * np.einsum("tpk,jpk->jtk", standardized, theta)

            exact = mv(m, mv(a, old_prediction(restore(linear, age, a, "source"))))
            moved = shifted(a, age)
            diff = dict(
                exact=exact,
                input_today=old_prediction(restore(linear, age, a, "today")),
                output_old=mv(m, mv(moved, old)),
                output_fixed=mv(m, old @ a[TR].mean(0).T),
                inverse=old_prediction(restore(native, age, a, "source")),
                projected=old_prediction(
                    historical_state(None, z, project, age, "STATE")
                ),
            )
            orig_score = mv(z, old)[:, 36:]
            for key, v in diff.items():
                score = mv(z, v)[:, 36:]
                err = score - orig_score
                order = np.argsort(-score, axis=2, kind="stable")
                oldorder = np.argsort(-orig_score, axis=2, kind="stable")
                if key == "exact" or (
                    age == 0 and key in ("input_today", "output_old")
                ):
                    np.testing.assert_allclose(err, 0.0, atol=1e-10)
                    np.testing.assert_array_equal(order, oldorder)
                if key != "exact":
                    collect(prefix + key, age, v)
                for j, goal in enumerate(targets):
                    idx = np.take_along_axis(
                        oldorder[j].argsort(1), order[j, :, :5], axis=1
                    )
                    clocks.append(
                        dict(
                            basis=tag,
                            case=key,
                            age=age,
                            target=goal,
                            mse=(err[j] ** 2).mean(),
                            max_error=abs(err[j]).max(),
                            same_order=int((order[j] == oldorder[j]).all(1).sum()),
                            same_five=int((idx < 5).all(1).sum()),
                            overlap=(idx < 5).sum(1).mean(),
                        )
                    )
        if tag == "CD":
            ref = mv(a, p["O0"])
            for name, label in [("mask15", "K4"), ("full", "X6")]:
                src = mv(a, p[prefix + name])
                mult = abs(ref[:, TR][:, :, axes]).mean(1) / abs(
                    src[:, TR][:, :, axes]
                ).mean(1)
                src[:, :, axes] *= mult[:, None]
                p[prefix + label] = mv(m, src)
                for j, goal in enumerate(targets):
                    cal.append(
                        dict(target=goal, case=label, c=mult[j, 0], d=mult[j, 1])
                    )
    if any(not np.isfinite(v[:, 36:]).all() for v in p.values()):
        raise ValueError("invalid forecasts")
    return (
        {k: v[:, 36:] for k, v in p.items()},
        {k: np.stack(v) for k, v in params.items()},
        diag,
        clocks,
        geometry,
        cal,
    )
