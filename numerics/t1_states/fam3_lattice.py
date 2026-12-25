"""Family 3: modulations along two directions of the phase plane (one degree of freedom) on a lattice of commuting
displacements.  Wave vectors k = n1 k1 + n2 k2 with k1 ^ k2 = pi m (units sigma = 1, hbar = 2): D(k1), D(k2) commute.
For a nonnegative symbol f on the torus with Fourier coefficients fh[n] (fh[0] = 1), the flat-envelope Husimi function is
    Q(x) ~ sum_n fh[n] (-1)^(m n1 n2) exp(-|k_n|^2/2) exp(i k_n.x),      d = d_x1 - i d_x2,  d dbar = Laplacian.
Symbols: 'cos' (1 + c sum over the shortest vectors, c at the positivity limit), 'comb' (fh = 1 for all n),
'fejer' (|g|^2 with g = 1 + shortest vectors).
Check: square lattice, m = 1, comb  ->  a pure (Zak) state: J = 1, mu2 = 2.
usage: python3 fam3_lattice.py [OUT.json]"""
import os, sys, json
import numpy as np
from math import pi, sqrt, exp
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E


def lattice(kind, m):
    if kind == "square":
        a = sqrt(pi * m); k1 = np.array([a, 0.0]); k2 = np.array([0.0, a])
    else:                                              # hexagonal: |k|^2 sin 60 = pi m
        a = sqrt(2 * pi * m / sqrt(3)); k1 = np.array([a, 0.0]); k2 = np.array([a / 2, a * sqrt(3) / 2])
    return k1, k2


def moments_lattice(k1, k2, m, fh, n=96):
    """fh: dict {(n1, n2): coefficient} (hermitian symmetric, includes (0,0): 1)."""
    Bm = 2 * pi * np.linalg.inv(np.array([k1, k2]))     # columns b1, b2 with b_i . k_j = 2 pi delta
    s = np.arange(n) / n
    S1, S2 = np.meshgrid(s, s, indexing="ij")
    X = S1[..., None] * Bm[:, 0] + S2[..., None] * Bm[:, 1]
    Q = np.zeros((n, n), dtype=complex); der = [np.zeros((n, n), dtype=complex) for _ in range(E.NMAX)]
    lap = np.zeros((n, n), dtype=complex)
    for (n1, n2), c in fh.items():
        k = n1 * k1 + n2 * k2; k2n = k @ k
        amp = c * (-1) ** (m * n1 * n2) * exp(-k2n / 2)
        if abs(amp) < 1e-18:
            continue
        w = amp * np.exp(1j * (X @ k))
        Q += w; lap += -k2n * w
        fac = 1j * (k[0] - 1j * k[1])
        for j in range(E.NMAX):
            der[j] += fac ** (j + 1) * w
    Qr = np.real(Q)
    r = E.moments_from_fields(Qr.ravel(), [d.ravel() for d in der], np.real(lap).ravel(), np.full(n * n, 1.0 / n ** 2),
                              floor=1e-13 * Qr.max())
    r["Qmin_over_Qmax"] = float(Qr.min() / Qr.max()); r["imag"] = float(np.abs(Q.imag).max())
    return r


def shortest(kind):
    return [(1, 0), (0, 1)] if kind == "square" else [(1, 0), (0, 1), (-1, 1)]


def symbol_cos(kind, m, c=None):
    """f = 1 + c sum_{shortest} cos(theta_n) with sign chosen so that the Q coefficients are positive; c at the positivity limit."""
    vs = shortest(kind)
    th = np.linspace(0, 2 * pi, 241)
    T1, T2 = np.meshgrid(th, th, indexing="ij")
    sg = [(-1) ** (m * v[0] * v[1]) for v in vs]
    g = sum(s_ * np.cos(v[0] * T1 + v[1] * T2) for s_, v in zip(sg, vs))
    cmax = -1 / g.min()
    c = cmax if c is None else c
    fh = {(0, 0): 1.0}
    for s_, v in zip(sg, vs):
        fh[v] = s_ * c / 2; fh[(-v[0], -v[1])] = s_ * c / 2
    return fh, cmax


def symbol_comb(nmax=9):
    return {(a, b): 1.0 for a in range(-nmax, nmax + 1) for b in range(-nmax, nmax + 1)}


def symbol_fejer(kind):
    vs = [(0, 0)] + shortest(kind)
    fh = {}
    for a in vs:
        for b in vs:
            d = (a[0] - b[0], a[1] - b[1]); fh[d] = fh.get(d, 0) + 1.0 / len(vs)
    return fh


KEYS = ("J", "mu2", "mu3", "XV", "R2", "RV", "logconvex", "Qmin_over_Qmax", "imag")


def main():
    out = {"rows": []}
    chk = moments_lattice(*lattice("square", 1), 1, symbol_comb(), n=192)
    out["check_square_m1_comb_is_pure"] = {k: chk[k] for k in ("J", "mu2", "mu3", "Qmin_over_Qmax")}
    print("check (pure Zak state): J %.6f mu2 %.6f mu3 %.6f Qmin/Qmax %.1e" % (chk["J"], chk["mu2"], chk["mu3"], chk["Qmin_over_Qmax"]))
    for kind in ("square", "hex"):
        for m in (1, 2, 3, 4, 5, 6, 8):
            k1, k2 = lattice(kind, m)
            fhc, cmax = symbol_cos(kind, m)
            for name, fh in (("cos", fhc), ("comb", symbol_comb()), ("fejer", symbol_fejer(kind))):
                r = moments_lattice(k1, k2, m, fh, n=144)
                row = {k: r[k] for k in KEYS}; row.update(lattice=kind, m=m, symbol=name, k_length=float(np.linalg.norm(k1)))
                if name == "cos":
                    row["c_at_positivity_limit"] = float(cmax)
                out["rows"].append(row)
                print("%-6s m %d %-5s |k| %.3f  J %.3e  R2 %.4f  RV %.4f  Qmin/Qmax %.1e  lc %s" % (
                    kind, m, name, row["k_length"], r["J"], r["R2"], r["RV"], r["Qmin_over_Qmax"],
                    ["%.2f" % x for x in r["logconvex"][1:3]]))
    small = [r for r in out["rows"] if r["J"] < 1e-2]
    out["max_R2_all"] = max(out["rows"], key=lambda x: x["R2"])
    out["max_R2_J_below_1e-2"] = max(small, key=lambda x: x["R2"])
    print("max R2 (all): %.4f; max R2 for J < 1e-2: %.4f at %s m %d %s (J %.2e)" % (
        out["max_R2_all"]["R2"], out["max_R2_J_below_1e-2"]["R2"], out["max_R2_J_below_1e-2"]["lattice"],
        out["max_R2_J_below_1e-2"]["m"], out["max_R2_J_below_1e-2"]["symbol"], out["max_R2_J_below_1e-2"]["J"]))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
