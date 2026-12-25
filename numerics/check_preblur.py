"""Lemma 10, Lemma D3(b) and Corollary D2 on two-mode states (V_a, sigma = 0.05, centred at a point of Z_0).
The pre-blur acts on the first mode exactly, by the heat series in the number basis: Q^ = exp((m_1/2) d dbar) Q, then the blur along w_1.
Reported per state: the used part of the bound N_0^dd - N_0 <= c_1 sigma^2 E|s_v|^2 (<= 1); hat B/B against the bound of Lemma 10(b);
the slack of Jensen's inequality over the conditional states; f(A, B)/f(A_w1, B); B^dd/B.
usage: python3 check_preblur.py [OUT.json]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
import numpy as np
from math import pi, sqrt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E

DIM = 30
M4 = 2.0                          # V_a
EPS_T, RM1MAX = 1 / 50, 4.0362
MODES_A = [(2 / 3, np.array([1.0, 0.0])), (1 / 6, np.array([1.0, 1.0])), (1 / 6, np.array([1.0, -1.0]))]


def phi1(q1, q2):
    a = np.ones_like(q1); b = np.zeros_like(q1); c = np.ones_like(q1)
    for cm, m in MODES_A:
        cs = cm * np.cos(m[0] * q1 + m[1] * q2)
        a -= cs * m[0] * m[0]; b -= cs * m[0] * m[1]; c -= cs * m[1] * m[1]
    return (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)


def pad(X, M):
    return np.pad(X, ((0, M - X.shape[0]), (0, M - X.shape[1])))


def heat(D, m1, m, nterms=40):
    """exp(G) D with G = (m1/2) d dbar + (m/8)(2 d dbar - i d^2 + i dbar^2), as matrices of Husimi functions (series)."""
    def G(X):
        ddb = E.db_op(E.d_op(X)); d2 = E.d_op(E.d_op(X)); db2 = E.db_op(E.db_op(X))
        M_ = max(ddb.shape[0], d2.shape[0], db2.shape[0])
        return pad((m1 / 2 + m / 4) * ddb, M_) + pad((-1j * m / 8) * d2, M_) + pad((1j * m / 8) * db2, M_)
    tot = np.asarray(D, complex); term = tot.copy()
    for n in range(1, nterms + 1):
        term = G(term) / n
        M_ = max(tot.shape[0], term.shape[0])
        tot = pad(tot, M_) + pad(term, M_)
        if np.abs(term).max() < 1e-18 * np.abs(tot).max():
            break
    return tot


class Mode:
    def __init__(self, D, delta):
        D0 = np.asarray(D, complex)
        Da = E.d_op(D0); Db = E.db_op(D0)
        M = Da.shape[0]
        self.m = {k: pad(X, M) for k, X in (("0", D0), ("a", Da), ("b", Db))}
        self.M = M; self.delta = delta

    def fields(self, u):
        a = u - self.delta
        A = np.empty((a.size, self.M), dtype=complex); A[:, 0] = 1.0
        for n in range(1, self.M):
            A[:, n] = A[:, n - 1] * a / sqrt(n)
        ex = np.exp(-np.abs(a) ** 2) / pi
        f = {k: ex * np.einsum("gm,mn,gn->g", np.conj(A), X, A) for k, X in self.m.items()}
        return {"Q": f["0"], "x": f["a"] + f["b"], "y": 1j * (f["a"] - f["b"])}


def make_state(name):
    P = lambda v: np.outer(v, np.conj(v))
    vac = P(E.fock_vec(0, DIM)); f1 = P(E.fock_vec(1, DIM)); f2 = P(E.fock_vec(2, DIM))
    if name == "coherent mixture":
        return [(0.4, vac, 0.6 + 0.2j, vac, -0.4 + 0.1j), (0.35, vac, -0.7 - 0.3j, vac, 0.5 - 0.5j), (0.25, E.thermal_rho(0.5, DIM), 0.1j, vac, 0.3 + 0.0j)]
    if name == "cat mixture, filled":
        return [(0.35, P(E.cat_vec(1.5, DIM, +1)), 0j, vac, 0.2j), (0.3, f1, 0.3, P(E.cat_vec(1.2j, DIM, -1)), 0j),
                (0.35, E.thermal_rho(0.8, DIM), 0j, E.thermal_rho(0.8, DIM), 0j)]
    if name == "thermal + number":
        return [(0.5, E.thermal_rho(0.3, DIM), 0j, f2, 0j), (0.3, f1, 0.2j, E.thermal_rho(0.5, DIM), -0.3), (0.2, E.thermal_rho(0.8, DIM), 0j, E.thermal_rho(0.8, DIM), 0j)]
    if name == "skewed superpositions + thermal":
        psi = np.zeros(DIM, complex); psi[:3] = [1, 0.9 * np.exp(1j * pi / 3), 0.6j]; psi /= np.linalg.norm(psi)
        phi = np.zeros(DIM, complex); phi[:2] = [1, 0.7j]; phi /= np.linalg.norm(phi)
        return [(0.7, P(psi), 0j, P(phi), 0j), (0.3, E.thermal_rho(0.4, DIM), 0.2, E.thermal_rho(0.4, DIM), -0.1j)]
    if name == "entangled (|01>+|10>)/sqrt2 + thermal":
        e0, e1 = E.fock_vec(0, DIM), E.fock_vec(1, DIM)
        o = lambda x, y: np.outer(x, np.conj(y))
        return [(0.3, o(e0, e0), 0j, o(e1, e1), 0j), (0.3, o(e0, e1), 0j, o(e1, e0), 0j), (0.3, o(e1, e0), 0j, o(e0, e1), 0j),
                (0.3, o(e1, e1), 0j, o(e0, e0), 0j), (0.4, E.thermal_rho(0.5, DIM), 0.1j, E.thermal_rho(0.5, DIM), 0.2)]
    raise ValueError(name)


PC = (0.3 + 0j, -0.2 + 0j)        # momentum centre p_c in alpha units is p/(2 sigma); we place the states at alpha = i p/(2 sigma)


def compute(terms, sigma, L=5.5, h=0.2, chunk=40):
    g = np.arange(-L, L + h / 2, h) + 0.37 * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    u = (X + 1j * Y).ravel()
    off = [1j * PC[0].real / (2 * sigma), 1j * PC[1].real / (2 * sigma)]
    modes = [(c, Mode(A, d1 + off[0]), Mode(B, d2 + off[1])) for (c, A, d1, B, d2) in terms]
    uu = [u + off[0], u + off[1]]
    F2 = [m2.fields(uu[1]) for _, _, m2 in modes]
    acc = {k: 0.0 for k in ("mass", "J", "B", "Aw1", "Aw2", "Sv", "N0")}
    colJ = np.zeros(u.size); colM = np.zeros(u.size)
    q2 = 2 * sigma * u.real
    for s in range(0, u.size, chunk):
        u1 = uu[0][s:s + chunk]
        F1 = [m1.fields(u1) for _, m1, _ in modes]
        outer = lambda k1, k2: sum(c * np.outer(f1[k1], f2[k2]) for (c, _, _), f1, f2 in zip(modes, F1, F2)).real
        Q = outer("Q", "Q")
        sq1 = outer("x", "Q") / (2 * Q); sp1 = outer("y", "Q") / (2 * Q); sq2 = outer("Q", "x") / (2 * Q); sp2 = outer("Q", "y") / (2 * Q)
        w = Q * h ** 4
        sv1 = (sq1 + sp1) / sqrt(2); sw1 = (sq1 - sp1) / sqrt(2); sv2 = (sq2 + sp2) / sqrt(2); sw2 = (sq2 - sp2) / sqrt(2)
        q1 = (2 * sigma * u[s:s + chunk].real)[:, None]
        ph = phi1(np.broadcast_to(q1, Q.shape), np.broadcast_to(q2[None, :], Q.shape))
        acc["mass"] += w.sum(); acc["B"] += (w * sv1 ** 2).sum(); acc["Aw1"] += (w * sw1 ** 2).sum(); acc["Aw2"] += (w * sw2 ** 2).sum()
        acc["Sv"] += (w * (sv1 ** 2 + sv2 ** 2)).sum(); acc["J"] += (w * (sq1 ** 2 + sp1 ** 2 + sq2 ** 2 + sp2 ** 2)).sum()
        acc["N0"] += 0.5 * (w * ph * (sv1 ** 2 + sv2 ** 2)).sum()
        colJ += (w * (sq1 ** 2 + sp1 ** 2)).sum(axis=0); colM += w.sum(axis=0)
    Jy = colJ / colM
    J1 = colJ.sum() / colM.sum()
    acc["J1"] = J1
    acc["E_y sqrt(J_y)/sqrt(J1)"] = float((colM * np.sqrt(Jy)).sum() / colM.sum() / sqrt(J1))
    acc["E_y J_y^(1/3)/J1^(1/3)"] = float((colM * Jy ** (1 / 3)).sum() / colM.sum() / J1 ** (1 / 3))
    return {k: float(v) for k, v in acc.items()}


def blurred_terms(terms, m1, m):
    return [(c, heat(A, m1, m), d1, B, d2) for (c, A, d1, B, d2) in terms]


def f(x, y, m1):
    return sqrt(x * np.log(10 / (m1 * x)) * y * np.log(10 / (m1 * y)))


def main():
    sigma = 0.05
    out = {"sigma": sigma, "states": {}}
    names = ("coherent mixture", "cat mixture, filled", "thermal + number", "skewed superpositions + thermal", "entangled (|01>+|10>)/sqrt2 + thermal")
    for name in names:
        terms = make_state(name)
        r0 = compute(terms, sigma)
        B = r0["B"]; lam = 2e-4 * B; m1 = 2 * lam / (1 - lam); m = 0.5
        rh = compute(blurred_terms(terms, m1, 0.0), sigma)
        rd = compute(blurred_terms(terms, m1, m), sigma)
        c1 = M4 / 4 * (m1 + m / 2)
        ratio1 = (rd["N0"] - r0["N0"]) / (c1 * sigma ** 2 * r0["Sv"])
        J1 = r0["J1"]
        D1 = (3 + sqrt(2)) * sqrt(lam * J1) + RM1MAX * lam + ((3 + sqrt(2)) * sqrt(J1)) ** (2 / 3) * (lam ** 2 / (1 - lam)) ** (1 / 3)
        Tlow = (1 - lam) ** 3 * (1 - EPS_T) * (B - D1) - (1 - lam) * (1 / EPS_T - 1) * lam * (2 - lam)
        A = r0["Aw1"] + r0["Aw2"]
        row = {"Q": r0, "Q^ (pre-blur)": rh, "Q^dd": rd, "lambda": lam, "m1": m1, "c1": c1,
               "used part of the curvature bound (N0dd - N0)/(c1 sigma^2 E|s_v|^2)": ratio1,
               "hatB/B actual": rh["B"] / B, "lower bound of Lemma 10(b) / B": Tlow / B,
               "actual loss / bound loss": (B - rh["B"]) / (B - Tlow),
               "Jensen sqrt": r0["E_y sqrt(J_y)/sqrt(J1)"], "Jensen cube root": r0["E_y J_y^(1/3)/J1^(1/3)"],
               "f(A,B)/f(A_w1,B)": f(A, B, m1) / f(r0["Aw1"], B, m1), "Bdd/B": rd["B"] / B}
        out["states"][name] = row
        print("%s: mass %.6f B %.4f J %.4f J1 %.4f A %.4f (A_w1 %.4f) | used part of the curvature bound %.4f | hatB/B %.8f vs bound of Lemma 10(b) %.4f (actual loss/bound loss %.2e) | Jensen %.4f, %.4f | f(A,B)/f(A_w1,B) %.4f | Bdd/B %.6f" % (
            name, r0["mass"], B, r0["J"], J1, A, r0["Aw1"], ratio1, rh["B"] / B, Tlow / B, row["actual loss / bound loss"],
            row["Jensen sqrt"], row["Jensen cube root"], row["f(A,B)/f(A_w1,B)"], rd["B"] / B), flush=True)
    # grid check on one state
    terms = make_state("cat mixture, filled")
    a = compute(terms, sigma, h=0.2); b = compute(terms, sigma, h=0.25, L=6.0)
    B = a["B"]; lam = 2e-4 * B; m1 = 2 * lam / (1 - lam)
    da = compute(blurred_terms(terms, m1, 0.5), sigma, h=0.2); db = compute(blurred_terms(terms, m1, 0.5), sigma, h=0.25, L=6.0)
    c1 = M4 / 4 * (m1 + 0.25)
    out["grid_check"] = {"used part of the curvature bound h0.2": (da["N0"] - a["N0"]) / (c1 * sigma ** 2 * a["Sv"]), "used part of the curvature bound h0.25": (db["N0"] - b["N0"]) / (c1 * sigma ** 2 * b["Sv"]),
                         "B h0.2": a["B"], "B h0.25": b["B"]}
    print("grid check (cat mixture, filled): used part of the curvature bound %.5f (h 0.2) vs %.5f (h 0.25); B %.8f vs %.8f" % (
        out["grid_check"]["used part of the curvature bound h0.2"], out["grid_check"]["used part of the curvature bound h0.25"], a["B"], b["B"]))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)
    ok = all(r["used part of the curvature bound (N0dd - N0)/(c1 sigma^2 E|s_v|^2)"] <= 1 and r["hatB/B actual"] >= r["lower bound of Lemma 10(b) / B"]
             and r["Bdd/B"] >= 3 / 4 for r in out["states"].values()) and len(out["states"]) == 5
    print("CHECK check_preblur", "PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
