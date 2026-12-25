"""Family 6c: adversarial search in the small-J regime: flat-envelope states on commuting lattices (family 3) with an
optimized nonnegative symbol f = |g|^2, g a trigonometric polynomial with coefficients on the points |n1|, |n2| <= 2.
Objective: R2 = mu2 / (J (1 + ln(1/J))).  Compared with the comb symbol (f = point mass) on the same lattice.
usage: python3 fam6c_lattice_opt.py [OUT.json]"""
import os, sys, json
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fam3_lattice as F

PTS = [(a, b) for a in range(-2, 3) for b in range(-2, 3)]


def symbol_from_g(p):
    g = p[:len(PTS)] + 1j * p[len(PTS):]
    nrm = float(np.sum(np.abs(g) ** 2))
    fh = {}
    for i, a in enumerate(PTS):
        for j, b in enumerate(PTS):
            d = (a[0] - b[0], a[1] - b[1]); fh[d] = fh.get(d, 0) + g[i] * np.conj(g[j]) / nrm
    return fh


def main():
    rng = np.random.default_rng(3)
    out = {"rows": []}
    for kind in ("square", "hex"):
        for m in (2, 3, 4, 5):
            k1, k2 = F.lattice(kind, m)
            comb = F.moments_lattice(k1, k2, m, F.symbol_comb(), n=96)
            best = None
            for trial in range(4):
                p0 = rng.normal(size=2 * len(PTS))
                if trial == 0:
                    p0 = np.concatenate([np.ones(len(PTS)), np.zeros(len(PTS))]) + 0.05 * p0      # near the comb-like symbol
                res = minimize(lambda p: -F.moments_lattice(k1, k2, m, symbol_from_g(p), n=48)["R2"], p0, method="Powell",
                               options={"maxiter": 3, "xtol": 1e-3, "ftol": 1e-6})
                if best is None or res.fun < best.fun:
                    best = res
            r = F.moments_lattice(k1, k2, m, symbol_from_g(best.x), n=96)
            row = {"lattice": kind, "m": m, "R2_optimized": r["R2"], "J_optimized": r["J"], "RV_optimized": r["RV"],
                   "R2_comb": comb["R2"], "J_comb": comb["J"], "logconvex_optimized": r["logconvex"]}
            out["rows"].append(row)
            print("%-6s m %d: optimized R2 %.4f (J %.2e) | comb R2 %.4f (J %.2e)" % (kind, m, r["R2"], r["J"], comb["R2"], comb["J"]), flush=True)
    out["max_R2_optimized"] = max(r["R2_optimized"] for r in out["rows"])
    out["optimized_exceeds_comb_anywhere"] = bool(any(r["R2_optimized"] > r["R2_comb"] * (1 + 1e-6) for r in out["rows"]))
    print("optimized symbol exceeds the comb somewhere:", out["optimized_exceeds_comb_anywhere"])
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
