"""Family 3b: lattices of smeared zeros (deep valleys), where the Riesz density V is not bounded.
Flat-envelope states
    Q_w = w + (1 - w) Q_comb,     Q_comb: the comb state on the commuting lattice with flux m (m = 1: a pure Zak state with a
    lattice of zeros; m = 2: rank two per cell),  w in (0, 1): weight of the flat (thermal) background.
As w -> 0 the zeros of the m = 1 comb are filled only slightly (V ~ 1/w at the valleys); as w -> 1 the state is nearly flat.
Each smeared zero contributes a w-independent amount to X_V = E(V-1)^2 (X_V is not continuous at pure states with zeros).
Reported: J, R2 = mu2/h(J), RV = X_V/h(J), max V, and the defect eps_2 = E[(V-1)|G2|^2] against sqrt(mu2) and mu3.
usage: python3 fam3b_smeared_zeros.py [OUT.json]"""
import os, sys, json
import numpy as np
from math import pi, sqrt, exp
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E
import fam3_lattice as F


def fields(k1, k2, m, fh, n):
    Bm = 2 * pi * np.linalg.inv(np.array([k1, k2]))
    s = np.arange(n) / n
    S1, S2 = np.meshgrid(s, s, indexing="ij")
    X = S1[..., None] * Bm[:, 0] + S2[..., None] * Bm[:, 1]
    Q = np.zeros((n, n), dtype=complex); der = [np.zeros((n, n), dtype=complex) for _ in range(3)]; lap = np.zeros((n, n), dtype=complex)
    for (n1, n2), c in fh.items():
        k = n1 * k1 + n2 * k2; k2n = k @ k
        amp = c * (-1) ** (m * n1 * n2) * exp(-k2n / 2)
        if abs(amp) < 1e-18:
            continue
        w = amp * np.exp(1j * (X @ k)); Q += w; lap += -k2n * w
        fac = 1j * (k[0] - 1j * k[1])
        for j in range(3):
            der[j] += fac ** (j + 1) * w
    return np.real(Q), der, np.real(lap)


def main():
    out = {"rows": []}
    comb = F.symbol_comb(11)
    for kind in ("square", "hex"):
        for m in (1, 2):
            k1, k2 = F.lattice(kind, m)
            for w in (1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.97, 0.99, 0.999):
                fh = {key: (1 - w) * v for key, v in comb.items()}; fh[(0, 0)] = 1.0
                n = 1536 if w < 1e-2 else 256      # the valleys have radius ~ sqrt(w); w < 1e-4 is not resolved on this grid and is not used
                Q, der, lap = fields(k1, k2, m, fh, n)
                mass = float(np.mean(Q))
                Ew = lambda f: float(np.mean(Q * f) / mass)
                G2 = np.abs(der[0]) ** 2 / Q ** 2; V = 1 + lap / Q - G2
                mu = [Ew(np.abs(d) ** 2 / Q ** 2) for d in der]
                J = mu[0]; XV = Ew((V - 1) ** 2); eps2 = Ew((V - 1) * np.abs(der[1]) ** 2 / Q ** 2)
                h = E.h_of(J)
                row = {"lattice": kind, "m": m, "w_flat": w, "J": J, "mu2": mu[1], "mu3": mu[2], "XV": XV, "R2": mu[1] / h, "RV": XV / h,
                       "Vmax": float(V.max()), "eps2": eps2, "eps2_over_sqrt_mu2": eps2 / sqrt(mu[1]), "eps2_over_mu3": eps2 / mu[2],
                       "mu2^2/(mu1 mu3)": mu[1] ** 2 / (mu[0] * mu[2]), "mu2^2/(mu1 (mu3+eps2))": mu[1] ** 2 / (mu[0] * (mu[2] + eps2))}
                out["rows"].append(row)
                print("%-6s m %d w %.3g: J %.3e R2 %.4f RV %.4f Vmax %.2e | eps2/sqrt(mu2) %.3f eps2/mu3 %.3f | mu2^2/(mu1 mu3) %.3f" % (
                    kind, m, w, J, row["R2"], row["RV"], row["Vmax"], row["eps2_over_sqrt_mu2"], row["eps2_over_mu3"], row["mu2^2/(mu1 mu3)"]))
    out["max_R2"] = max(r["R2"] for r in out["rows"]); out["max_RV"] = max(r["RV"] for r in out["rows"])
    out["max_eps2_over_sqrt_mu2"] = max(r["eps2_over_sqrt_mu2"] for r in out["rows"])
    out["max_R2_with_J_below_0.1"] = max((r for r in out["rows"] if r["J"] < 0.1), key=lambda x: x["R2"])
    print("max R2 %.4f, max RV %.4f, max eps2/sqrt(mu2) %.4f; for J < 0.1: max R2 %.4f (J %.2e, w %.3g, %s m=%d)" % (
        out["max_R2"], out["max_RV"], out["max_eps2_over_sqrt_mu2"], out["max_R2_with_J_below_0.1"]["R2"], out["max_R2_with_J_below_0.1"]["J"],
        out["max_R2_with_J_below_0.1"]["w_flat"], out["max_R2_with_J_below_0.1"]["lattice"], out["max_R2_with_J_below_0.1"]["m"]))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
