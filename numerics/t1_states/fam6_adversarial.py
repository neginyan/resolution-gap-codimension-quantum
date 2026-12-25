"""Family 6: adversarial optimization.
(6a) rotation-invariant states  wth * thermal(delta) + sum_{n<N} w_n |n><n|  (engine E2, N = 32, delta >= 0.2):
     for target values J_t >= 0.1, maximize mu2 subject to J close to J_t (penalty); also maximize RV (J <= 0.5); also
     maximize the log-convexity ratio mu2^2/(mu1 mu3) with J <= 0.15.
(6b) thermal(delta >= 0.25) + rank-2 Fock part of dimension 8 (engine E1, coarse grid): maximize R2 with J <= J_cap.
By construction (N, delta bounded below so that the grids cover the state) these two searches cannot reach J << 0.1;
the small-J regime is searched in fam6c_lattice_opt.py (optimized symbols on commuting lattices).
Power check: does (6a) find the pure states (R2 = 2 at J = 1) from random starts?
usage: python3 fam6_adversarial.py [OUT.json] [quick]"""
import os, sys, json, time
import numpy as np
from math import pi, sqrt, log, exp
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E

QUICK = len(sys.argv) > 2 and sys.argv[2] == "quick"
N = 32
RAD = E.Radial(N=N, nx=1000)
RADF = E.Radial(N=N, nx=8000)


def unpack(p):
    """p: N+2 reals -> (w, wth, delta) with total weight one."""
    z = p[:N + 1] - p[:N + 1].max(); e = np.exp(z); e = e / e.sum()
    return e[:N], e[N], 0.2 + 0.8 / (1 + np.exp(p[N + 1]))  # delta in (0.2, 1): the radial grid covers the thermal part


def mom(p, rad=RAD):
    w, wth, delta = unpack(p)
    return rad.moments(w, wth=wth, delta=delta)


def run_radial(objective, starts, maxiter):
    best = None
    for p0 in starts:
        res = minimize(lambda p: -objective(mom(p)), p0, method="L-BFGS-B", options={"maxiter": maxiter, "maxfun": 80 * maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return best


def starts_radial(rng, k):
    out = []
    for i in range(k):
        p = rng.normal(scale=2.0, size=N + 2) - 3.0
        p[N] = rng.uniform(0, 6)                                # thermal weight (logit scale)
        p[N + 1] = rng.uniform(-2, 4)
        if i % 3 == 0:                                          # a few lumps
            for j in rng.integers(0, N, size=3):
                p[j] += rng.uniform(2, 8)
        out.append(p)
    return out


def describe(p):
    w, wth, delta = unpack(p)
    r = mom(p, RADF)
    top = sorted([(float(w[n]), n) for n in range(N)], reverse=True)[:6]
    return {"J": r["J"], "mu2": r["mu2"], "mu3": r["mu3"], "XV": r["XV"], "R2": r["R2"], "RV": r["RV"],
            "logconvex": r["logconvex"], "w_thermal": float(wth), "delta": float(delta),
            "largest_w_n": [(n, v) for v, n in top]}


def main():
    rng = np.random.default_rng(7)
    out = {"6a_max_mu2_at_J": [], "6a_max_RV": [], "6a_logconvexity": None, "6b": []}
    nst, mit = (3, 60) if QUICK else (5, 150)
    t0 = time.time()
    # power check: unconstrained maximization of R2 (should find a pure state, R2 = 2)
    b = run_radial(lambda r: r["R2"], starts_radial(rng, nst), mit)
    out["6a_unconstrained_R2"] = describe(b.x)
    print("6a unconstrained: R2 %.4f at J %.4f (pure states have R2 = 2 at J = 1)" % (out["6a_unconstrained_R2"]["R2"], out["6a_unconstrained_R2"]["J"]), flush=True)
    for Jt in ([0.3] if QUICK else [0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
        obj = lambda r, Jt=Jt: (log(r["mu2"]) - 50 * (log(r["J"]) - log(Jt)) ** 2) if r["J"] > 0 and r["mu2"] > 0 else -1e9
        b = run_radial(obj, starts_radial(rng, nst), mit)
        d = describe(b.x); d["J_target"] = Jt; out["6a_max_mu2_at_J"].append(d)
        print("6a J_t %.0e: J %.3e mu2 %.3e R2 %.4f RV %.4f (w_th %.2e delta %.3f, top %s)" % (
            Jt, d["J"], d["mu2"], d["R2"], d["RV"], d["w_thermal"], d["delta"], d["largest_w_n"][:3]), flush=True)
    b = run_radial(lambda r: r["RV"] if r["J"] < 0.5 else r["RV"] - 10 * (r["J"] - 0.5), starts_radial(rng, nst), mit)
    out["6a_max_RV"] = describe(b.x)
    print("6a max RV with J <= 0.5: RV %.4f at J %.3e" % (out["6a_max_RV"]["RV"], out["6a_max_RV"]["J"]), flush=True)
    lcobj = lambda r: (r["logconvex"][1] if r["J"] <= 0.15 else r["logconvex"][1] - 50 * (r["J"] - 0.15))
    b = run_radial(lcobj, starts_radial(rng, nst), mit)
    out["6a_logconvexity"] = describe(b.x)
    print("6a max mu2^2/(mu1 mu3) with J <= 0.15: %.4f at J %.3e" % (out["6a_logconvexity"]["logconvex"][1], out["6a_logconvexity"]["J"]), flush=True)
    # 6b: thermal + rank-2 Fock part (dimension D), general (not rotation invariant)
    D = 8; Lh, hs = 7.5, 0.15

    def state(p):
        v1 = p[:D] + 1j * p[D:2 * D]; v2 = p[2 * D:3 * D] + 1j * p[3 * D:4 * D]
        R = np.outer(v1, v1.conj()) + np.outer(v2, v2.conj()); R = R / np.trace(R).real
        wth = 1 / (1 + exp(-p[4 * D])); delta = 0.25 + 0.75 / (1 + exp(-p[4 * D + 1]))     # delta in (0.25, 1): the grid covers it
        return [("thermal", wth, delta), ("fock", 1 - wth, R)], wth, delta

    for Jcap in ([0.5] if QUICK else [0.3, 0.5]):
        bestv = None
        for trial in range(2 if QUICK else 4):
            p0 = rng.normal(size=4 * D + 2); p0[4 * D] = rng.uniform(1, 5)

            def neg(p):
                r = E.state_moments(state(p)[0], Lh, hs, nmax=3)
                return -(r["R2"] - 30 * max(0.0, r["J"] - Jcap))
            res = minimize(neg, p0, method="Powell", options={"maxiter": 2 if QUICK else 6, "xtol": 1e-3, "ftol": 1e-5})
            if bestv is None or res.fun < bestv.fun:
                bestv = res
        parts, wth, delta = state(bestv.x)
        r = E.state_moments(parts, Lh, hs / 2)
        out["6b"].append({"J_cap": Jcap, "J": r["J"], "mu2": r["mu2"], "R2": r["R2"], "RV": r["RV"], "w_thermal": wth, "delta": delta,
                          "logconvex": r["logconvex"]})
        print("6b J <= %.2f: R2 %.4f at J %.3e (w_th %.3f, delta %.3f)" % (Jcap, r["R2"], r["J"], wth, delta), flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
