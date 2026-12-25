"""Family 1: modulated thermal states with several frequencies along one direction, flat-envelope limit.
rho ~ rho_th^{1/2} f(v^) rho_th^{1/2},  f(v) = sum_k fhat_k e^{i k K v} >= 0,  fhat_0 = 1;
Q ~ 1 + sum_{k>=1} a_k cos(k K v + phi_k),  a_k = 2 |fhat_k| e^{-(kK)^2/2}.
(1a) f = 1 + cos        (1b) f = |g|^2, g a trigonometric polynomial of degree n (Fejer-Riesz extremal and optimized)
(1c) f = comb (all harmonics, a_k = 2 e^{-(kK)^2/2}): Q = periodized unit Gaussian
(1d) two nearby frequencies K1 = pK0, K2 = (p+1)K0.
usage: python3 fam1_multifreq.py [OUT.json]"""
import os, sys, json
import numpy as np
from math import pi, sqrt, exp, log, cos
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E

KS = [round(x, 3) for x in np.arange(0.6, 6.01, 0.1)]


def from_g(g, K, n=4096):
    """f = |sum_j g_j e^{ijKv}|^2 / sum|g|^2  ->  Q coefficients (amplitudes and phases)."""
    g = np.asarray(g, dtype=complex)
    fh = np.correlate(g, g, mode="full")[len(g) - 1:] / np.sum(np.abs(g) ** 2)      # fhat_k, k >= 0
    a = [2 * abs(fh[k]) * exp(-(k * K) ** 2 / 2) for k in range(1, len(g))]
    ph = [float(np.angle(fh[k])) for k in range(1, len(g))]
    r, qmin = E.periodic_1d(a, K, ph, n=n)
    r["c1"] = float(2 * abs(fh[1])) if len(g) > 1 else 0.0
    return r


def row(r, **kw):
    d = dict(J=r["J"], mu2=r["mu2"], mu3=r["mu3"], XV=r["XV"], R2=r["R2"], RV=r["RV"], logconvex=r["logconvex"])
    d.update(kw); return d


def best(rows, key="R2"):
    return max(rows, key=lambda x: x[key])


def main():
    out = {}
    # 1a single cosine
    rows = [row(E.periodic_1d([exp(-K * K / 2)], K)[0], K=K) for K in KS]
    out["1a_single"] = {"rows": rows, "max_R2": best(rows), "max_RV": best(rows, "RV")}
    # 1b Fejer-Riesz extremal g_j = sin((j+1) pi/(n+2)), degree n
    for n in (1, 2, 3, 5, 8):
        g = [np.sin((j + 1) * pi / (n + 2)) for j in range(n + 1)]
        rows = [row(from_g(g, K), K=K, c1=2 * cos(pi / (n + 2))) for K in KS]
        out["1b_fejer_riesz_n%d" % n] = {"rows": rows, "max_R2": best(rows), "max_RV": best(rows, "RV")}
    # 1b optimized g (degree 2 and 3) at each K on a coarse K grid
    rng = np.random.default_rng(1)
    for n in (2, 3):
        rows = []
        for K in [1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4, 3.8, 4.2]:
            def negR(p):
                g = p[:n + 1] + 1j * np.concatenate([[0.0], p[n + 1:]])
                return -from_g(g, K, n=1024)["R2"]
            bestv = None
            for trial in range(6):
                p0 = np.concatenate([np.abs(rng.normal(size=n + 1)) + 0.3, 0.3 * rng.normal(size=n)])
                res = minimize(negR, p0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 3000})
                if bestv is None or res.fun < bestv.fun:
                    bestv = res
            g = bestv.x[:n + 1] + 1j * np.concatenate([[0.0], bestv.x[n + 1:]])
            rows.append(row(from_g(g, K), K=K, g=[[float(z.real), float(z.imag)] for z in g / np.linalg.norm(g)]))
        out["1b_optimized_n%d" % n] = {"rows": rows, "max_R2": best(rows), "max_RV": best(rows, "RV")}
    # 1c comb: a_k = 2 exp(-(kK)^2/2) for all k
    rows = []
    for K in KS:
        kk = int(np.ceil(9.0 / K)) + 2
        r, qmin = E.periodic_1d([2 * exp(-(k * K) ** 2 / 2) for k in range(1, kk + 1)], K, n=8192)
        rows.append(row(r, K=K, Qmin=qmin))
    out["1c_comb"] = {"rows": rows, "max_R2": best(rows), "max_RV": best(rows, "RV")}
    # 1d two nearby frequencies K1 = p K0, K2 = (p+1) K0, f = 1 + c1 cos + c2 cos(. + phi)
    rows = []
    for p in (4, 8):
        for K1 in (2.5, 3.0, 3.5, 3.84, 4.2):
            K0 = K1 / p
            for (c1, c2) in ((1.0, 0.0), (0.5, 0.5), (0.7, 0.3), (0.3, 0.7)):
                a = [0.0] * (p + 1)
                a[p - 1] = c1 * exp(-(p * K0) ** 2 / 2); a[p] = c2 * exp(-((p + 1) * K0) ** 2 / 2)
                r, qmin = E.periodic_1d(a, K0, n=8192)
                rows.append(row(r, p=p, K1=K1, K2=(p + 1) * K0, c1=c1, c2=c2, note="c1 + c2 = 1, f >= 0"))
    out["1d_two_nearby"] = {"rows": rows, "max_R2": best(rows), "max_RV": best(rows, "RV")}
    summary = {k: {"max_R2": v["max_R2"]["R2"], "at_K": v["max_R2"].get("K", v["max_R2"].get("K1")), "J": v["max_R2"]["J"],
                   "max_RV": v["max_RV"]["RV"],
                   "max_logconvex_ratio": max(max(r["logconvex"]) for r in v["rows"])} for k, v in out.items()}
    out["summary"] = summary
    out["small_J_tail"] = {k: [(r["K"], r["J"], r["R2"]) for r in v["rows"] if r.get("K") in (4.0, 5.0, 6.0)]
                           for k, v in out.items() if k.startswith(("1a", "1c", "1b_fejer"))}
    for k, v in summary.items():
        print(k, json.dumps(v))
    print("small-J tail (K, J, R2):", json.dumps(out["small_J_tail"]))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
