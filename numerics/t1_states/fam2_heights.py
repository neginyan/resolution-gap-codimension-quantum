"""Family 2: mixtures whose Husimi function varies over many orders of magnitude:
   (1 - eps) thermal(nbar) + eps tau,   tau = |1><1|, |2><2|, cat, (|0>+|3>)/sqrt2  (E1 grid; E2 for the Fock states)
and nearly pure states with smeared zeros:  w thermal(nbar) + (1 - w) |n><n|, w = 1e-1 .. 1e-8 (E2, graded radial grid).
usage: python3 fam2_heights.py [OUT.json]"""
import os, sys, json
import numpy as np
from math import pi, sqrt, exp, lgamma
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E

KEYS = ("J", "mu2", "mu3", "mu4", "XV", "eV", "R2", "RV", "logconvex", "mass")


def cat(beta, M=40, sign=+1):
    a = np.array([exp(-beta * beta / 2 + n * np.log(beta) - lgamma(n + 1) / 2) for n in range(M)])
    v = a * (1 + sign * (-1) ** np.arange(M)); v = v / np.linalg.norm(v)
    return np.outer(v, v.conj())


def radial_graded(N, xmax, n_inner=6000, n_outer=20000, r0=1e-6, r1=0.5):
    """Radial engine with a geometric grid on (r0, r1) and a uniform one on (r1, sqrt(xmax))."""
    R = E.Radial.__new__(E.Radial); R.N = N; R.nmax = E.NMAX
    edges = np.concatenate([[0.0], np.geomspace(r0, r1, n_inner), np.linspace(r1, sqrt(xmax), n_outer)[1:]])
    r = 0.5 * (edges[1:] + edges[:-1]); dr = np.diff(edges)
    R.x = r ** 2; R.wx = 2 * r * dr
    n = np.arange(N + R.nmax + 1)[:, None]
    lg = np.array([lgamma(k + 1) for k in range(N + R.nmax + 1)])[:, None]
    R.P = np.exp(-R.x[None, :] + n * np.log(R.x[None, :]) - lg)
    return R


def main():
    out = {"mixtures_E1": [], "fock_E2": [], "near_pure_E2": []}
    v03 = np.zeros(4, dtype=complex); v03[0] = v03[3] = 1 / sqrt(2)
    taus = {"fock1": np.diag([0.0, 1.0]), "fock2": np.diag([0.0, 0.0, 1.0]), "cat_beta1.5": cat(1.5, 24),
            "cat_beta2.5": cat(2.5, 34), "(|0>+|3>)/sqrt2": np.outer(v03, v03.conj())}
    for nbar in (1, 3, 10, 30):
        d = 1 / (nbar + 1); L = sqrt(36 / d); hstep = 0.1 if nbar <= 10 else 0.14
        for name, R in taus.items():
            for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
                r = E.state_moments([("thermal", 1 - eps, d), ("fock", eps, R)], max(L, 9.0), hstep)
                row = {k: r[k] for k in KEYS}; row.update(nbar=nbar, tau=name, eps=eps, Vmax=r["Vmax"])
                out["mixtures_E1"].append(row)
        print("E1 nbar", nbar, "done", flush=True)
    # the same with the radial engine for the Fock states (cross-check, and smaller eps)
    for nbar in (1, 3, 10, 30, 100):
        d = 1 / (nbar + 1)
        rad = radial_graded(4, 40 / d + 60)
        for n in (1, 2):
            for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
                w = np.zeros(4); w[n] = eps
                r = rad.moments(w, wth=1 - eps, delta=d)
                row = {k: r[k] for k in KEYS}; row.update(nbar=nbar, tau="fock%d" % n, eps=eps)
                out["fock_E2"].append(row)
    # nearly pure states with a smeared zero: w thermal(nbar) + (1-w) |n><n|
    for nbar in (0.2, 1, 10):
        d = 1 / (nbar + 1)
        rad = radial_graded(5, 40 / d + 80, r0=1e-9)
        for n in (1, 2, 3):
            for wth in (0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8):
                w = np.zeros(5); w[n] = 1 - wth
                r = rad.moments(w, wth=wth, delta=d)
                row = {k: r[k] for k in KEYS}; row.update(nbar=nbar, n=n, w_thermal=wth)
                out["near_pure_E2"].append(row)
    for k, rows in list(out.items()):
        b = max(rows, key=lambda x: x["R2"]); bv = max(rows, key=lambda x: x["RV"])
        lc = max(max(r["logconvex"][1:]) for r in rows)
        out["summary_" + k] = {"max_R2": b, "max_RV": bv, "max_logconvex_ratio_n>=2": lc}
        print(k, "max R2 %.4f at" % b["R2"], {x: b[x] for x in b if x not in KEYS or x == "J"},
              "| max RV %.4f" % bv["RV"], "| max mu_n^2/(mu_{n-1}mu_{n+1}), n>=2: %.3f" % lc)
    # cross-check E1 against E2
    chk = []
    for a in out["mixtures_E1"]:
        if a["tau"] in ("fock1", "fock2"):
            for b in out["fock_E2"]:
                if b["tau"] == a["tau"] and b["nbar"] == a["nbar"] and b["eps"] == a["eps"]:
                    chk.append(max(abs(a[k] / b[k] - 1) for k in ("J", "mu2", "XV")))
    out["E1_vs_E2_max_relative_difference"] = max(chk)
    print("E1 vs E2 max relative difference:", max(chk))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
