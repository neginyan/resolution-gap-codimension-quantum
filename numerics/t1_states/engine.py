"""moments of the Husimi function at the cut (one degree of freedom).

alpha = (z + i p)/(2 sigma), d = d/d alpha, d dbar = sigma^2 Laplacian; q is the Husimi density w.r.t. d^2 alpha.
  mu_n = int |d^n q|^2 / q d^2alpha     (mu_1 = J, mu_2 = E|G2|^2 = X_2, mu_n <= n!)
  X_V  = E (V - 1)^2,  V = 1 + d dbar ln q,     e_V = E[V |G|^2]
  h(J) = J (1 + ln(1/J))

Three engines (all derivatives are analytic, no finite differences):
  E1  thermal part (analytic) + Fock-matrix part, on a Cartesian grid in the alpha plane
  E2  rotation-invariant states sum_n w_n |n><n| (+ thermal part), one-dimensional integral in x = |alpha|^2
  E3  flat-envelope limit of modulated thermal states: periodic functions (one direction, or a commuting lattice)

usage: python3 engine.py [OUT.json]     (runs the self-checks)
"""
import os, sys, json
import numpy as np
from math import pi, sqrt, log, exp, factorial, lgamma

NMAX = 6


def h_of(J):
    return J * (1 + log(1 / J)) if J > 0 else 0.0


# ---------------------------------------------------------------- E1
def coherent_amplitudes(alpha, M):
    """a[g, n] = exp(-|alpha|^2/2) alpha^n / sqrt(n!)"""
    a = np.empty((alpha.size, M), dtype=complex)
    a[:, 0] = np.exp(-np.abs(alpha) ** 2 / 2)
    for n in range(1, M):
        a[:, n] = a[:, n - 1] * alpha / sqrt(n)
    return a


def fock_fields(R, alpha, nmax=NMAX, pad=None):
    """Fields of the (unnormalized) operator with Fock matrix R (d0 x d0):
    q, [d^k q for k = 1..nmax], d dbar q.   d^k q = (1/pi) <alpha| rho (a^dag - conj alpha)^k |alpha>."""
    d0 = R.shape[0]
    M = d0 + nmax + 2 if pad is None else pad
    Rp = np.zeros((M, M), dtype=complex); Rp[:d0, :d0] = R
    a = coherent_amplitudes(alpha, M)
    L = np.conj(a) @ Rp                                   # row vectors <alpha| rho
    sq = np.sqrt(np.arange(1, M))
    w = a.copy(); out = []
    q = np.real(np.einsum("gn,gn->g", L, w)) / pi
    w1 = None
    for k in range(1, nmax + 1):
        up = np.zeros_like(w); up[:, 1:] = w[:, :-1] * sq          # a^dag w
        w = up - np.conj(alpha)[:, None] * w
        if k == 1:
            w1 = w.copy()
        out.append(np.einsum("gn,gn->g", L, w) / pi)
    B11 = np.real(np.einsum("gm,mn,gn->g", np.conj(w1), Rp, w1)) / pi
    return q, out, B11 - q


def thermal_fields(delta, alpha, nmax=NMAX):
    """Thermal state with 1/(nbar+1) = delta: q = (delta/pi) exp(-delta |alpha|^2)."""
    q = delta / pi * np.exp(-delta * np.abs(alpha) ** 2)
    out = [(-delta * np.conj(alpha)) ** k * q for k in range(1, nmax + 1)]
    return q, out, (delta ** 2 * np.abs(alpha) ** 2 - delta) * q


def moments_from_fields(q, dq, ddb, wt, floor=1e-290):
    """wt: quadrature weights (d^2 alpha).  Returns dict with mass, mu_1.., X_V, e_V, EV."""
    mass = float(np.sum(q * wt))
    ok = q > floor
    qs = np.where(ok, q, 1.0)
    res = {"mass": mass}
    for k, f in enumerate(dq, start=1):
        res["mu%d" % k] = float(np.sum(np.where(ok, np.abs(f) ** 2 / qs, 0) * wt) / mass)
    G2 = np.abs(dq[0]) ** 2 / qs ** 2
    Vm1 = ddb / qs - G2
    res["XV"] = float(np.sum(np.where(ok, q * Vm1 ** 2, 0) * wt) / mass)
    res["eV"] = float(np.sum(np.where(ok, q * (Vm1 + 1) * G2, 0) * wt) / mass)
    res["EV"] = float(np.sum(np.where(ok, q * (Vm1 + 1), 0) * wt) / mass)
    res["Vmin"] = float(np.min(np.where(ok, Vm1 + 1, np.inf)))
    res["Vmax"] = float(np.max(np.where(ok & (q > 1e-12 * q.max()), Vm1 + 1, -np.inf)))
    return finish(res)


def finish(res):
    J = res["mu1"]; res["J"] = J
    res["h"] = h_of(J)
    res["R2"] = res["mu2"] / res["h"] if J > 0 else float("nan")
    res["RV"] = res["XV"] / res["h"] if J > 0 else float("nan")
    mu = [1.0] + [res["mu%d" % k] for k in range(1, NMAX + 1) if "mu%d" % k in res]
    res["logconvex"] = [mu[n] ** 2 / (mu[n - 1] * mu[n + 1]) if mu[n - 1] * mu[n + 1] > 0 else float("nan")
                        for n in range(1, len(mu) - 1)]          # <= 1 means log-convex at n
    res["identity_mu2"] = res["XV"] + J - res["eV"]               # should equal mu2 (Lemma C6)
    return res


def grid(Lhalf, hstep):
    x = np.arange(-Lhalf, Lhalf + hstep / 2, hstep)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return (X + 1j * Y).ravel(), hstep ** 2


def state_moments(parts, Lhalf, hstep, nmax=NMAX):
    """parts: list of ("thermal", weight, delta) or ("fock", weight, R) with R a (trace-one) Fock matrix."""
    alpha, w2 = grid(Lhalf, hstep)
    q = 0; dq = [0] * nmax; ddb = 0
    for kind, wgt, par in parts:
        if kind == "thermal":
            a, b, c = thermal_fields(par, alpha, nmax)
        else:
            a, b, c = fock_fields(np.asarray(par, dtype=complex), alpha, nmax)
        q = q + wgt * a; ddb = ddb + wgt * c
        dq = [x + wgt * y for x, y in zip(dq, b)]
    return moments_from_fields(q, dq, ddb, w2)


# ---------------------------------------------------------------- E2
class Radial:
    """rho = wth * thermal(delta) + sum_n w[n] |n><n|;  x = |alpha|^2."""

    def __init__(self, N=60, xmax=None, nx=6000, nmax=NMAX):
        self.N = N; self.nmax = nmax
        xmax = xmax or (N + nmax + 12 * sqrt(N + nmax) + 30)
        r = (np.arange(nx) + 0.5) * (sqrt(xmax) / nx)            # midpoint rule in r, x = r^2
        self.x = r ** 2; self.wx = 2 * r * (sqrt(xmax) / nx)      # dx = 2 r dr
        n = np.arange(N + nmax + 1)[:, None]
        lg = np.array([lgamma(k + 1) for k in range(N + nmax + 1)])[:, None]
        self.P = np.exp(-self.x[None, :] + n * np.log(self.x[None, :]) - lg)     # Poisson weights

    def fields(self, w, wth=0.0, delta=1.0):
        N, nmax = self.N, self.nmax
        wp = np.zeros(N + 2 * nmax + 1); wp[:len(w)] = w
        d = [wp]
        for k in range(nmax):
            d.append(d[-1][1:] - d[-1][:-1])
        q = wp[:N + nmax + 1] @ self.P / pi
        qk = [d[k][:N + nmax + 1] @ self.P / pi for k in range(1, nmax + 1)]
        if wth:
            e = wth * delta / pi * np.exp(-delta * self.x)
            q = q + e; qk = [f + (-delta) ** k * e for k, f in enumerate(qk, start=1)]
        return q, qk

    def moments(self, w, wth=0.0, delta=1.0):
        q, qk = self.fields(w, wth, delta)
        x, wx = self.x, self.wx
        mass = pi * np.sum(q * wx)
        ok = q > 1e-290; qs = np.where(ok, q, 1.0)
        res = {"mass": float(mass)}
        for k, f in enumerate(qk, start=1):
            res["mu%d" % k] = float(pi * np.sum(np.where(ok, x ** k * f ** 2 / qs, 0) * wx) / mass)
        l1 = qk[0] / qs; l2 = qk[1] / qs - l1 ** 2
        Vm1 = l1 + x * l2; G2 = x * l1 ** 2
        res["XV"] = float(pi * np.sum(np.where(ok, q * Vm1 ** 2, 0) * wx) / mass)
        res["eV"] = float(pi * np.sum(np.where(ok, q * (Vm1 + 1) * G2, 0) * wx) / mass)
        res["EV"] = float(pi * np.sum(np.where(ok, q * (Vm1 + 1), 0) * wx) / mass)
        return finish(res)


# ---------------------------------------------------------------- E3
def periodic_1d(a, K, phases=None, n=4096, nmax=NMAX):
    """Q(v) = 1 + sum_k a[k-1] cos(k K v + phase_k) on one period; |d^n Q| = |Q^(n)|, d dbar = d^2/dv^2."""
    v = np.arange(n) * (2 * pi / K / n)
    ph = phases if phases is not None else [0.0] * len(a)
    Q = np.ones(n); der = [np.zeros(n) for _ in range(nmax)]
    for k, (ak, pk) in enumerate(zip(a, ph), start=1):
        arg = k * K * v + pk
        Q += ak * np.cos(arg)
        for m in range(1, nmax + 1):
            der[m - 1] += ak * (k * K) ** m * np.cos(arg + m * pi / 2)
    return moments_from_fields(Q, der, der[1], np.full(n, 1.0 / n)), float(Q.min())


def single_frequency_exact(K):
    a = exp(-K * K / 2); b = sqrt(1 - a * a)
    J = K * K * a * a / (1 + b)
    return J, K * K * J / b


# ---------------------------------------------------------------- self-checks
def main():
    out = {}
    # thermal: J = delta, mu_n = n! delta^n, X_V = delta^2
    d = 0.2
    r = state_moments([("thermal", 1.0, d)], 14.0, 0.1)
    out["thermal_E1"] = {k: r[k] for k in ("mass", "mu1", "mu2", "mu3", "mu4", "XV", "eV", "identity_mu2")}
    out["thermal_exact"] = {"mu1": d, "mu2": 2 * d * d, "mu3": 6 * d ** 3, "mu4": 24 * d ** 4, "XV": d * d,
                            "eV": d * (1 - d)}
    # mixture with zeros filled: 0.5|0><0| + 0.3|1><1| + 0.2|3><3| (rotation invariant): E1 against E2
    R = np.diag([0.5, 0.3, 0.0, 0.2])
    r1 = state_moments([("fock", 1.0, R)], 9.0, 0.05)
    rad = Radial(N=8)
    r2 = rad.moments(np.array([0.5, 0.3, 0.0, 0.2]))
    out["diag_E1"] = {k: r1[k] for k in ("mass", "mu1", "mu2", "mu3", "mu4", "mu5", "XV", "eV", "identity_mu2")}
    out["diag_E2"] = {k: r2[k] for k in ("mass", "mu1", "mu2", "mu3", "mu4", "mu5", "XV", "eV", "identity_mu2")}
    # a non-diagonal mixed state: 0.6 * (|0>+|2>)/sqrt2 projector + 0.4 thermal(delta = 0.5); grid refinement
    v = np.zeros(3, dtype=complex); v[0] = v[2] = 1 / sqrt(2)
    parts = [("fock", 0.6, np.outer(v, v.conj())), ("thermal", 0.4, 0.5)]
    ra = state_moments(parts, 9.0, 0.1); rb = state_moments(parts, 9.0, 0.05)
    out["offdiag_h0.1"] = {k: ra[k] for k in ("mass", "mu1", "mu2", "mu3", "XV", "eV", "identity_mu2")}
    out["offdiag_h0.05"] = {k: rb[k] for k in ("mass", "mu1", "mu2", "mu3", "XV", "eV", "identity_mu2")}
    # pure coherent state (mu_n = n!) and thermal + Fock 1 in E2 against E1
    rc = state_moments([("fock", 1.0, np.array([[1.0]]))], 8.0, 0.05)
    out["coherent_E1"] = {k: rc[k] for k in ("mu1", "mu2", "mu3", "mu4", "mu5", "mu6", "XV")}
    p = [("thermal", 0.99, 0.25), ("fock", 0.01, np.diag([0.0, 1.0]))]
    re1 = state_moments(p, 13.0, 0.05)
    re2 = Radial(N=4, xmax=160.0, nx=40000).moments(np.array([0.0, 0.01]), wth=0.99, delta=0.25)
    out["thermal_plus_fock1_E1"] = {k: re1[k] for k in ("mass", "mu1", "mu2", "mu3", "XV", "eV")}
    out["thermal_plus_fock1_E2"] = {k: re2[k] for k in ("mass", "mu1", "mu2", "mu3", "XV", "eV")}
    # E3 against the closed form (single frequency)
    chk = []
    for K in (1.0, 2.0, 3.0, 4.0):
        rr, qmin = periodic_1d([exp(-K * K / 2)], K)
        J, m2 = single_frequency_exact(K)
        chk.append({"K": K, "J": rr["mu1"], "J_exact": J, "mu2": rr["mu2"], "mu2_exact": m2, "XV": rr["XV"]})
    out["E3_single_frequency"] = chk
    for k, v_ in out.items():
        print(k, json.dumps(v_))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)


if __name__ == "__main__":
    main()
