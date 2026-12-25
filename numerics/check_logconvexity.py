"""Theorem D4 and Corollary D7: log-convexity of the Fisher information along the one-dimensional heat flow (convention f_t = Pi * g_t).
Families: atoms, Gaussian mixtures, and polynomial-times-Gaussian densities (the lines of the class C_d), 675 cases.
R = (J J'' - J'^2) / (J <v_1^6>/45) must be >= 1.  F4: an adversarial search over 2 to 4 atoms.
Deliberately wrong versions that the same families must break:
  W1 three times the constant 1/45;  W2 't J(t) is non-increasing in t';  W3 the chord inequality without the loss tau.
usage: python3 check_logconvexity.py [OUT.json]"""
import json
import math
import os, sys

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.optimize import minimize

RNG = np.random.default_rng(20261221)


# ---------------------------------------------------------------- families
class GaussMix:
    """nu = sum_i w_i N(a_i, s_i) (s_i = 0: atoms). f_t = sum_i w_i N(a_i, s_i + t)."""

    def __init__(self, a, w, s=None):
        self.a = np.asarray(a, float)
        self.w = np.asarray(w, float)
        self.s = np.zeros_like(self.a) if s is None else np.asarray(s, float)
        self.q = float(self.w.sum())

    def span(self, t):
        S = self.s + t
        return float(self.a.min() - 12 * np.sqrt(S.max())), float(self.a.max() + 12 * np.sqrt(S.max()))

    def derivs(self, x, t):
        S = self.s + t
        z = (x[:, None] - self.a[None, :]) / np.sqrt(S)[None, :]
        g = self.w[None, :] * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi * S)[None, :]
        r = np.sqrt(S)[None, :]
        f0 = g.sum(1)
        f1 = (g * (-z / r)).sum(1)
        f2 = (g * ((z ** 2 - 1) / r ** 2)).sum(1)
        f3 = (g * (-(z ** 3 - 3 * z) / r ** 3)).sum(1)
        return f0, f1, f2, f3


class PolyGauss:
    """nu(x) = (|F(x)|^2 + eps) phi_{s0}(x); f_t = phi_{s0+t}(x) * Pt(x) with Pt(x) = E[P(mu x + sqrt(kappa) G)]."""

    def __init__(self, Fc, eps, s0):
        Fr, Fi = np.real(Fc), np.imag(Fc)
        self.Pc = P.polyadd(P.polyadd(P.polymul(Fr, Fr), P.polymul(Fi, Fi)), [eps])
        self.s0 = s0
        # mass q = E[P(sqrt(s0) G)]
        self.q = float(sum(c * (s0 ** (n / 2)) * self.gmom(n) for n, c in enumerate(self.Pc)))

    @staticmethod
    def gmom(k):
        return 0.0 if k % 2 else float(np.prod(np.arange(k - 1, 0, -2))) if k > 0 else 1.0

    def pt(self, t):
        S = self.s0 + t
        mu, kap = self.s0 / S, self.s0 * t / S
        out = np.zeros(len(self.Pc))
        for n, c in enumerate(self.Pc):
            for k in range(0, n + 1, 2):
                out[n - k] += c * math.comb(n, k) * mu ** (n - k) * kap ** (k / 2) * self.gmom(k)
        return out, S

    def span(self, t):
        S = self.s0 + t
        deg = len(self.Pc)
        return -14 * np.sqrt(S) * (1 + 0.2 * deg), 14 * np.sqrt(S) * (1 + 0.2 * deg)

    def derivs(self, x, t):
        c, S = self.pt(t)
        ph = np.exp(-0.5 * x ** 2 / S) / np.sqrt(2 * np.pi * S)
        # f = ph * p ; derivatives by Leibniz, with ph^(k) = ph * h_k, h_1 = -x/S, h_2 = (x^2/S - 1)/S, h_3 = -(x^3/S - 3x)/S^2
        p0 = P.polyval(x, c)
        p1 = P.polyval(x, P.polyder(c, 1))
        p2 = P.polyval(x, P.polyder(c, 2))
        p3 = P.polyval(x, P.polyder(c, 3))
        h1 = -x / S
        h2 = (x ** 2 / S - 1) / S
        h3 = -(x ** 3 / S - 3 * x) / S ** 2
        f0 = ph * p0
        f1 = ph * (p1 + h1 * p0)
        f2 = ph * (p2 + 2 * h1 * p1 + h2 * p0)
        f3 = ph * (p3 + 3 * h1 * p2 + 3 * h2 * p1 + h3 * p0)
        return f0, f1, f2, f3


# ---------------------------------------------------------------- quantities
def moments(fam, t, n=40001):
    lo, hi = fam.span(t)
    x = np.linspace(lo, hi, n)
    f0, f1, f2, f3 = fam.derivs(x, t)
    keep = f0 > 1e-300
    x, f0, f1, f2, f3 = x[keep], f0[keep], f1[keep], f2[keep], f3[keep]
    v1 = f1 / f0
    v2 = f2 / f0 - v1 ** 2
    v3 = f3 / f0 - 3 * v1 * v2 - v1 ** 3

    def av(g):
        return float(np.trapezoid(g * f0, x))

    m = {"q": av(np.ones_like(x)), "J": av(v1 ** 2), "v2sq": av(v2 ** 2), "v1_4": av(v1 ** 4), "v1_6": av(v1 ** 6),
         "Jpp_formula": av(v3 ** 2 + 2 * v1 ** 2 * v2 ** 2 + 4 * v1 * v2 * v3),
         "Jpp_alt": av(v3 ** 2 - 2 * v2 ** 3),
         "slice1_lhs": float(np.trapezoid(4 * f0 * (v2 / 2 + v1 ** 2 / 4) ** 2, x))}
    scale = max(av(np.abs(v1) ** 2 * np.abs(v2)), av(v1 ** 6), av(v3 ** 2), av(v2 ** 2), 1e-300)
    m["P"] = [av(v2 ** 2 + v1 ** 2 * v2 + v1 * v3) / scale, av(v1 ** 4 + 3 * v1 ** 2 * v2) / scale,
              av(v1 ** 3 * v3 + v1 ** 4 * v2 + 3 * v1 ** 2 * v2 ** 2) / scale, av(v1 ** 6 + 5 * v1 ** 4 * v2) / scale,
              av(v2 ** 3 + v1 ** 2 * v2 ** 2 + 2 * v1 * v2 * v3) / scale]
    return m


def check(fam, t, taus=(0.1, 0.5, 0.9)):
    m = moments(fam, t)
    h = 1e-3 * t
    Jp, Jm = moments(fam, t + h)["J"], moments(fam, t - h)["J"]
    J = m["J"]
    Jprime_fd = (Jp - Jm) / (2 * h)
    Jpp_fd = (Jp - 2 * J + Jm) / h ** 2
    Jprime = -m["v2sq"]
    Jpp = m["Jpp_formula"]
    lc = J * Jpp - Jprime ** 2
    R = lc / (J * m["v1_6"] / 45)
    q = m["q"]
    chord = {}
    for tau in taus:
        rhs = J / ((1 - tau) * t) * math.log(q / (tau * t * J))
        chord[str(tau)] = (-Jprime) / rhs
    return {"t": t, "q": q, "J": J, "err_Jprime": abs(Jprime - Jprime_fd) / abs(Jprime),
            "err_Jpp": abs(Jpp - Jpp_fd) / max(abs(Jpp), 1e-300), "err_Jpp_alt": abs(Jpp - m["Jpp_alt"]) / abs(Jpp),
            "R": R, "R_W1": lc / (J * m["v1_6"] / 15), "maxP": max(abs(p) for p in m["P"]),
            "slice1_err": abs(m["slice1_lhs"] - (m["v2sq"] - m["v1_4"] / 12)) / m["v2sq"],
            "slice1_ratio": m["slice1_lhs"] / (-Jprime), "tJ_over_q": t * J / q, "chord_ratio": chord,
            "W3_ratio": (-Jprime) / (J / t * math.log(q / (t * J))) if q / (t * J) > 1 else float("inf")}


def families():
    out = []
    for L in (1.0, 5.0, 20.0):
        for n in range(2, 7):
            for rep in range(3):
                a = RNG.uniform(-L, L, n)
                w = RNG.uniform(0, 1, n) if rep < 2 else 10 ** RNG.uniform(-6, 0, n)
                out.append(("F1 atoms L=%g n=%d" % (L, n), GaussMix(a, w), L ** 2))
    for rep in range(12):
        n = RNG.integers(2, 5)
        out.append(("F2 gauss-mix", GaussMix(RNG.uniform(-4, 4, n), RNG.uniform(0.1, 1, n), 10 ** RNG.uniform(-3, 0.5, n)), 4.0))
    for eps in (1.0, 1e-3, 1e-8):
        for rep in range(6):
            deg = RNG.integers(1, 7)
            Fc = RNG.normal(size=deg + 1) + 1j * RNG.normal(size=deg + 1)
            out.append(("F3 poly-gauss eps=%g deg=%d" % (eps, deg), PolyGauss(Fc, eps, 0.5), 1.0))
    return out


def adversarial(n_atoms, seed):
    rng = np.random.default_rng(seed)

    def obj(p):
        a = p[:n_atoms]
        w = np.exp(np.clip(p[n_atoms:2 * n_atoms], -14, 3))
        t = math.exp(np.clip(p[-1], -5, 3))
        try:
            r = check(GaussMix(a, w), t, taus=(0.5,))["R"]
        except Exception:
            return 1e9
        return r if np.isfinite(r) else 1e9

    best = None
    for k in range(4):
        x0 = np.concatenate([rng.uniform(-5, 5, n_atoms), rng.uniform(-6, 0, n_atoms), [rng.uniform(-3, 2)]])
        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-4, "fatol": 1e-7})
        if best is None or res.fun < best[0]:
            best = (float(res.fun), res.x.tolist())
    return best


def main():
    rows = []
    for name, fam, sc in families():
        for t in sc * np.geomspace(1e-2, 1e2, 9):
            c = check(fam, float(t))
            c["family"] = name
            rows.append(c)
    summ = {
        "n_cases": len(rows),
        "max_rel_err_Jprime": max(r["err_Jprime"] for r in rows),
        "max_rel_err_Jpp": max(r["err_Jpp"] for r in rows),
        "max_rel_err_Jpp_two_forms": max(r["err_Jpp_alt"] for r in rows),
        "max_P1_P6_relative": max(r["maxP"] for r in rows),
        "max_slice1_identity_err": max(r["slice1_err"] for r in rows),
        "max_slice1_ratio(<=1)": max(r["slice1_ratio"] for r in rows),
        "max_tJ/q(<=1)": max(r["tJ_over_q"] for r in rows),
        "min_R(>=1)": min(r["R"] for r in rows),
        "max_chord_ratio(<=1)": {tau: max(r["chord_ratio"][tau] for r in rows) for tau in ("0.1", "0.5", "0.9")},
        "W1_min_ratio(break if <1)": min(r["R_W1"] for r in rows),
        "W1_broken_cases": sum(r["R_W1"] < 1 for r in rows),
        "W3_max_ratio(break if >1)": max(r["W3_ratio"] for r in rows),
        "W3_broken_cases": sum(r["W3_ratio"] > 1 for r in rows),
    }
    # W2: t J(t) non-increasing?  break = some family where tJ increases along the grid
    w2 = 0
    by = {}
    for r in rows:
        by.setdefault((r["family"], round(r["q"], 12), id(r) // 10 ** 9), []).append(r)
    fams = {}
    for r in rows:
        fams.setdefault(r["family"] + "|%.12g" % r["q"], []).append(r)
    for k, rs in fams.items():
        rs = sorted(rs, key=lambda r: r["t"])
        tj = [r["tJ_over_q"] for r in rs]
        if any(tj[i + 1] > tj[i] * (1 + 1e-9) for i in range(len(tj) - 1)):
            w2 += 1
    summ["W2_families_with_tJ_increasing(break if >0)"] = w2
    summ["W2_n_families"] = len(fams)
    adv = {}
    for n_atoms in (2, 3, 4):
        adv[str(n_atoms)] = adversarial(n_atoms, 100 + n_atoms)
    summ["F4_adversarial_min_R"] = {k: v[0] for k, v in adv.items()}
    json.dump({"summary": summ, "adversarial": adv}, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1, sort_keys=True)
    for k, v in summ.items():
        print(k, v)
    ok = (summ["min_R(>=1)"] >= 1 and min(summ["F4_adversarial_min_R"].values()) >= 1 and max(summ["max_chord_ratio(<=1)"].values()) <= 1
          and summ["max_slice1_ratio(<=1)"] <= 1 and summ["W1_broken_cases"] > 0 and summ["W3_broken_cases"] > 0 and w2 == len(fams))
    print("CHECK log-convexity", "PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
