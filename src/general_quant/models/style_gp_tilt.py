"""Point-in-time active multipliers in the dual-Beta subspace and its complement."""

import numpy as np


def scores(z, premia, mat):
    b = z[:, :, [0, 9]]
    if not np.all(np.linalg.matrix_rank(b) == 2):
        raise ValueError("Unidentified Beta directions")
    projector = b @ np.linalg.pinv(b)

    def project(x):
        return np.einsum("tij,tpj->tpi", projector, x)

    def value(name):
        return np.einsum("tnk,ptk->tpn", z, premia["O0_" + name])

    out = {s: value(s) for s in mat["reference"]}
    p = out["P"]
    for g in mat["sources"]:
        for n in mat["sizes"]:
            prefix = g + str(n)
            q = value(prefix + "H")
            inc = q - p
            focus = value(prefix + "T") - p
            other = inc - project(inc)
            alts = [q, p + other, p + 0.5 * other, p + focus - project(focus)]
            for code, x in zip(mat["overlays"], alts, strict=True):
                if code != "H":
                    np.testing.assert_allclose(
                        project(x - p), 0.0, rtol=0, atol=1.0e-10
                    )
                out[prefix + code] = x
    count = len(out) - 2
    for src in mat["reference"]:
        coeff = premia["O0_" + src]
        parts = [project(out[src])]
        for k in range(1, 9):
            a = z[:, None, :, k] * coeff[:, :, k].T[:, :, None]
            parts.append(a - project(a))
        np.testing.assert_allclose(sum(parts), out[src], rtol=0, atol=1.0e-10)
        for tag, x in zip(mat["axes"], parts, strict=True):
            for scale in mat["tilt"]:
                out[f"{src}.{tag}.{scale:.2f}"] = out[src] + (scale - 1) * x
    return list(out), np.stack(list(out.values()), axis=1), count
