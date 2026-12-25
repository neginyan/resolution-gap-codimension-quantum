"""Certificate of the constants 25.31, 27.31, 28.31 and 18.32 of Theorem C13 (interval arithmetic, mpmath.iv).

Chain (Appendix C).  Write X_L = E(L - 1)^2 and z = M_1 - 1.
  Proposition C12 with Lemma C11:  z <= (36/5) [ J/X + X e2/18 + T X^2 ],  0 < X <= 1,  T = c_{>=3} = sum_{j>=3} 1/((j+1)^2 j!)
  Proposition C10:                 e2 <= (c(a)/2) [ sqrt(X_L) + sqrt(pi/a) sqrt(J) ],  c(a) = 2(1+a)^3/a
  Lemma C6:                        X_L <= z_+ + 2J
Put y = z_+ + 2J >= X_L.  Then y <= A + 2J + B sqrt(y) with
  A = (36/5)[J/X + (X/36) c(a) sqrt(pi/a) sqrt(J) + T X^2],   B = X c(a)/5,
so sqrt(y) <= (B + sqrt(B^2 + 4(A + 2J)))/2.  With X = kappa J^(1/3), kappa = 3/4, a = 1/2 and t = J^(1/6):
  y / J^(2/3) <= S(t) := [ (b + sqrt(b^2 + 4(a0(t) + 2 t^2)))/2 ]^2,  b = kappa c/5,
  a0(t) = (36/5)[1/kappa + (kappa c/36) sqrt(pi/a) t + T kappa^2],   nondecreasing in t.
Hence for 0 < J <= 1:  X_L <= S(1) J^(2/3),  z <= sup_t (S(t) - 2t^2) J^(2/3),  E|G_uu|^2 <= (S(1) + 1) J^(2/3);
as J -> 0 the constants tend to S(0).  Power check: S(0) <= 18.30 must be rejected.
usage: python3 cert_bootstrap.py [OUT.json]"""
import os, sys, json
import mpmath
from mpmath import iv, mpf

iv.dps = 40
mpmath.mp.dps = 40

A_PAR = iv.mpf(1) / 2            # a = 1/2
KAPPA = iv.mpf(3) / 4            # X = (3/4) J^(1/3)


def tail_T():
    s = iv.mpf(0)
    f = iv.mpf(1)
    for j in range(1, 41):
        f = f * j                                       # j!
        if j >= 3:
            s += 1 / ((j + 1) ** 2 * f)
    # remainder j >= 41: each term <= 1/j! and sum_{j>=41} 1/j! <= 2/41!
    rem = 2 / iv.factorial(41)
    return s + iv.mpf([0, rem.b])


def S_of(t, a, kappa, T):
    c = 2 * (1 + a) ** 3 / a
    b = kappa * c / 5
    a0 = iv.mpf(36) / 5 * (1 / kappa + kappa * c / 36 * iv.sqrt(iv.pi / a) * t + T * kappa ** 2)
    s = (b + iv.sqrt(b * b + 4 * (a0 + 2 * t * t))) / 2
    return s * s


def up(x, d=2):
    """decimal rounded up from the upper end of an interval (or an mpf)."""
    v = x.b if hasattr(x, "b") else x
    return float(mpmath.ceil(mpmath.mpf(v) * 10 ** d) / 10 ** d)


def S_series(j, X):
    """S_j(X) by its alternating series, in high precision floats."""
    X = mpmath.mpf(X)
    return mpmath.nsum(lambda n: (-1) ** int(n) * X ** (j + n + 1) / (mpmath.factorial(n) * (j + n + 1) ** 2), [0, mpmath.inf])


def S_integral(j, X):
    X = mpmath.mpf(X)
    R = mpmath.sqrt(X)
    return 4 * mpmath.quad(lambda r: r ** (2 * j + 1) * mpmath.exp(-r * r) * mpmath.log(R / r), [0, R])


def main():
    out = {}
    T = tail_T()
    out["T_upper"] = up(T, 6)
    c = 2 * (1 + A_PAR) ** 3 / A_PAR
    out["c(1/2)"] = str(c.b)
    out["sqrt(pi/a) at a=1/2 (upper)"] = str(iv.sqrt(iv.pi / A_PAR).b)
    out["E|u| for gamma_2 = sqrt(2 pi)/2 (upper)"] = str((iv.sqrt(2 * iv.pi) / 2).b)
    S1 = S_of(iv.mpf(1), A_PAR, KAPPA, T)
    S0 = S_of(iv.mpf(0), A_PAR, KAPPA, T)
    # sup over t in [0,1] of S(t) - 2 t^2, by subdivision (S nondecreasing: use S(t_hi) - 2 t_lo^2 on each piece)
    n = 2000
    sup_z = iv.mpf(-100)
    for i in range(n):
        tl = iv.mpf(i) / n; th = iv.mpf(i + 1) / n
        v = S_of(th, A_PAR, KAPPA, T).b - 2 * (tl * tl).a
        if v > sup_z.b:
            sup_z = iv.mpf(v)
    out["parameters"] = {"a": "1/2", "X": "(3/4) J^(1/3)"}
    out["C_X (E(L-1)^2 <= C_X J^(2/3), 0 < J <= 1)"] = up(S1)
    out["C_zeta (M_1 - 1 <= C_zeta J^(2/3), 0 < J <= 1)"] = up(sup_z)
    out["C_mu (E|G|^2 <= C_mu J^(2/3), 0 < J <= 1)"] = up(S1 + 1)
    out["limit J -> 0 of the three constants (S(0))"] = up(S0)
    # the same at J <= 1e-4 and 1e-8 (sup over t <= J^(1/6), S nondecreasing)
    for Jc in ("1e-2", "1e-4", "1e-8"):
        tc = iv.mpf(Jc) ** (iv.mpf(1) / 6)
        out["C_X for J <= " + Jc] = up(S_of(iv.mpf([0, tc.b]), A_PAR, KAPPA, T))
    # checks of the three inequalities on S_j for 0 < X <= 1 (high-precision series against the integral, and the bounds)
    chk = []
    for X in [mpmath.mpf(k) / 200 for k in range(1, 201)]:
        s0 = S_series(0, X); s1 = S_series(1, X)
        row = {"X": float(X), "S0<=X": bool(s0 <= X), "S1>=5X^2/36": bool(s1 >= 5 * X * X / 36)}
        row["Sj<=X^(j+1)/(j+1)^2, j=0..8"] = all(S_series(j, X) <= X ** (j + 1) / (j + 1) ** 2 for j in range(9))
        chk.append(row)
    out["S_inequalities_on_grid_X=k/200"] = all(r["S0<=X"] and r["S1>=5X^2/36"] and r["Sj<=X^(j+1)/(j+1)^2, j=0..8"] for r in chk)
    out["series_vs_integral_max_abs_diff"] = float(max(abs(S_series(j, X) - S_integral(j, X)) for j in (0, 1, 2, 5)
                                                       for X in (mpmath.mpf("0.1"), mpmath.mpf("0.5"), mpmath.mpf(1))))
    out["S1(1)/(5/36)"] = float(S_series(1, 1) / (mpmath.mpf(5) / 36))
    print("T <= %s" % mpmath.nstr(mpmath.mpf(T.b), 10))
    for k, v in out.items():
        if k.startswith("C_") or k.startswith("limit") or k.startswith("S_") or k.startswith("series"):
            print(k, "->", v)
    # the decisions: intervals compared with integers (mpmath.iv returns True only if the inequality holds for every point of the interval)
    dec = [("S(1) <= 2731/100", S1, 100 * S1 <= 2731), ("sup (S(t) - 2t^2) <= 2531/100", sup_z, 100 * sup_z <= 2531), ("S(1) + 1 <= 2831/100", S1 + 1, 100 * (S1 + 1) <= 2831),
           ("S(0) <= 1832/100", S0, 100 * S0 <= 1832), ("power check: S(0) <= 1830/100 is rejected", S0, 100 * S0 > 1830), ("c_{>=3} <= 123466/10^7", T, 10 ** 7 * T <= 123466)]
    for text, val, good in dec:
        print("[%s] %s  (upper end %s)" % ("ok" if good is True else "FAILED", text, mpmath.nstr(mpmath.mpf(val.b), 9)))
    ok = all(good is True for _, _, good in dec) and out["S_inequalities_on_grid_X=k/200"]
    print("CERTIFICATE bootstrap constants", "PASS" if ok else "FAILED")
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
