"""Lemma D3(a): E_u[phi_1(q + u)] <= phi_1(q) + (M_4/2) E|u|^2 for a centred Gaussian u; the version without the error term must fail on Z_0.
Potentials: V_a, and a further one in two degrees of freedom, V_c = l [cos q_1 + 0.3 cos(q_1 - q_2)] with the largest eigenvalue of -Hess V equal to 1.
Reported: the largest ratio (E phi_1(q + u) - phi_1(q)) / ((M_4/2) E|u|^2) over a grid of q, for u along e_1 and for isotropic u.
usage: python3 check_blurred_curvature.py [OUT.json]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
import numpy as np
from math import sqrt, pi


def pots():
    eps = 0.3; lam = 2 / (1 + 2 * eps + sqrt(1 + 4 * eps * eps))
    b1 = {"name": "V_c", "modes": [(lam, np.array([1.0, 0.0])), (lam * eps, np.array([1.0, -1.0]))], "M4": lam * (1 + 4 * eps)}
    a = {"name": "V_a", "modes": [(2 / 3, np.array([1.0, 0.0])), (1 / 6, np.array([1.0, 1.0])), (1 / 6, np.array([1.0, -1.0]))], "M4": 2.0}
    for P in (b1, a):
        H0 = np.eye(2) - sum(c * np.outer(m, m) for c, m in P["modes"])
        w, U = np.linalg.eigh(H0)
        P["e1"] = U[:, 0]                       # kernel direction of Phi(0)
    return [b1, a]


def phi1(P, q):
    """lambda_min of Phi(q) = I - sum c cos(m.q) m m^T, q: (N, 2)."""
    a = np.ones(len(q)); b = np.zeros(len(q)); c = np.ones(len(q))
    for cm, m in P["modes"]:
        cs = cm * np.cos(q @ m)
        a -= cs * m[0] * m[0]; b -= cs * m[0] * m[1]; c -= cs * m[1] * m[1]
    return (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)


def main():
    x, w = np.polynomial.hermite_e.hermegauss(40); w = w / w.sum()
    g = np.linspace(-pi, pi, 121)
    Q = np.array([[a, b] for a in g for b in g] + [[0.0, 0.0]])
    out = []
    for P in pots():
        base = phi1(P, Q)
        for kind in ("along e1", "isotropic"):
            for v in (1e-6, 1e-3, 1e-1, 1.0):
                if kind == "along e1":
                    acc = np.zeros(len(Q))
                    for xi, wi in zip(x, w):
                        acc += wi * phi1(P, Q + sqrt(v) * xi * P["e1"][None, :])
                    Eu2 = v
                else:
                    acc = np.zeros(len(Q))
                    for xi, wi in zip(x, w):
                        for xj, wj in zip(x, w):
                            acc += wi * wj * phi1(P, Q + sqrt(v) * np.array([xi, xj])[None, :])
                    Eu2 = 2 * v
                diff = acc - base
                ratio = diff / (P["M4"] / 2 * Eu2)
                row = {"potential": P["name"], "blur": kind, "v": v, "max ratio (proved <= 1)": float(ratio.max()),
                       "false claim: max of E phi1(q+u) - phi1(q)": float(diff.max()), "at Z_0 (q=0)": float(diff[-1]),
                       "false claim broken": bool(diff.max() > 0)}
                out.append(row)
                print("%s, blur %s, v %.0e: max (E phi1 - phi1)/((M4/2)E|u|^2) = %.4f (<= 1); E phi1(0+u) - phi1(0) = %.3e > 0 -> false claim broken: %s" % (
                    P["name"], kind, v, row["max ratio (proved <= 1)"], row["at Z_0 (q=0)"], row["false claim broken"]))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)
    ok = all(r["max ratio (proved <= 1)"] <= 1 and r["at Z_0 (q=0)"] > 0 for r in out)
    print("CHECK check_blurred_curvature", "PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
