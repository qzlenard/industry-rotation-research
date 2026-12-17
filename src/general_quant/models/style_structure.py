"""Training-only signal pooling and risk-basis controls."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from general_quant.models.style_losses import LossPanel
from general_quant.models.style_gp_pooling import standardize
from general_quant.models.style_alignment import alignment
from general_quant.attribution.style_opportunity import projection


def groups(corr, threshold):
    dist = np.clip(1 - abs(corr), 0, 1)
    np.fill_diagonal(dist, 0)
    lab = fcluster(
        linkage(squareform((dist + dist.T) / 2), method="average"),
        1 - threshold,
        criterion="distance",
    )
    return sorted(
        [np.flatnonzero(lab == k) for k in np.unique(lab)], key=lambda j: j[0]
    )


def cluster_states(u, sig, ix, threshold, names):
    shared = np.mean(
        [
            pd.DataFrame(v.T).corr(method="spearman", min_periods=15).values
            for v in sig[ix]
        ],
        axis=0,
    )
    output = {}
    rows = []
    for model in ["G1", "G2"]:
        reduced = np.zeros_like(u)
        for k, name in enumerate(names):
            r = shared if model == "G1" else np.corrcoef(u[ix, :, k].T)
            for col, grp in enumerate(groups(r, threshold)):
                ctr = grp[abs(r[np.ix_(grp, grp)]).sum(1).argmax()]
                signs = np.where(r[grp, ctr] < 0, -1.0, 1.0)
                v = (u[:, grp, k] * signs).mean(1)
                sd = v[ix].std()
                if sd < 1e-12:
                    raise ValueError("constant cluster")
                reduced[:, col, k] = (v - v[ix].mean()) / sd
                for j, sgn in zip(grp, signs):
                    rows.append(
                        dict(
                            model=model,
                            style=name,
                            gp=j,
                            cluster=col,
                            medoid=ctr,
                            size=len(grp),
                            sign=sgn,
                        )
                    )
        output[model] = reduced
    # Substituting x/sqrt(n) in the ordinary ridge design gives n*beta^2 in original units.
    scaled = u.copy()
    for grp in groups(shared, threshold):
        scaled[:, grp] /= np.sqrt(len(grp))
    output["G3"] = scaled
    return output, rows


def risk_bases(z, y):
    residual = (
        z[:, :, -1] - (z[:, :, 0] * z[:, :, -1]).mean(1, keepdims=True) * z[:, :, 0]
    )
    orth = z.copy()
    orth[:, :, -1] = residual / residual.std(1, keepdims=True)
    np.testing.assert_allclose((orth[:, :, 0] * orth[:, :, -1]).mean(1), 0, atol=1e-12)
    return {
        key: projection(v, y)[:2]
        for key, v in [("R1", z[:, :, :-1]), ("R2", z[:, :, 1:]), ("R3", orth)]
    }


def fit_l2(u, b, z, y, ix, ev):
    sd, ref = b[ix].std(0), b[ix].mean(0)
    x = u[ix] * sd
    panel = LossPanel(b[ix], z[ix], y[ix], sd)
    k = len(sd)

    def objective(theta):
        t = theta.reshape(-1, k)
        val, grad = panel.value("L2", ref + (x * t).sum(1))
        return val + (t**2).sum() / k, (
            (x * grad[:, None, :]).sum(0) + 2 * t / k
        ).ravel()

    fit = minimize(
        objective,
        np.zeros(u.shape[1] * k),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1000, ftol=1e-15, gtol=1e-10, maxls=50),
    )
    if not fit.success or not abs(fit.jac).max() < 2e-7:
        raise ValueError("L2 failed convergence")
    theta = fit.x.reshape(-1, k)
    pred = ref + sd * (u[ev] * theta).sum(1)
    return np.einsum("tij,tj->ti", z[ev], pred), pred, theta


def variants(data, families=None):
    sig, state, z, b, y, ix, ev, names, threshold = data
    u = standardize(state, ix)[0]
    designs, rows = cluster_states(u, sig, ix, threshold, names)
    designs["G0_R0"] = u
    if families is not None:
        for fam in ("price", "turn", "amount", "mix"):
            designs["G4_" + fam] = u[:, families != fam]
    sols = {k: fit_l2(v, b, z, y, ix, ev) for k, v in designs.items()}
    for key, (alt, labels) in risk_bases(z, y).items():
        alt_u = standardize(alignment(sig, alt), ix)[0]
        sols[key] = fit_l2(alt_u, labels, alt, y, ix, ev)
    sols["R4"] = sols["R1"]
    sols["Both"] = sols["G0_R0"]
    return sols, rows
