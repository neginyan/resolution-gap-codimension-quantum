"""Certificate of the constants of Appendices C and E that come from the Riesz masses in the Landau levels and from the
one-mode expansion.  Exact rational arithmetic for the series, interval arithmetic with outward rounding (iv.py) for the rest.

 (1) Theorem C4: M_1 <= 4.0362 (X = 87/25), and the numerical bounds mbar_j >= M_j for j <= 14 used in (3)
 (2) Theorem C7: psi(1) <= 3.0362
 (3) Lemma E3: the recursion (urec) at s = 1/5 gives u_jl <= 4 * 2^n sqrt(n!) for n = j + l <= 14
     (n >= 15 is proved by hand in Lemma E3)
 (4) after Lemma E5: kbar_30 <= 2.004667 and kbar_21 = kbar_12 <= 0.667334 for s <= 1/10
 (5) after Lemma E5: R_4(1/10) <= 0.0883; the orders n >= 15 are bounded by u_jl <= 4 * 2^n sqrt(n!)
Each claim is followed by a power check: a claim that is known to be false must be rejected.
usage: python3 cert_landau.py [values.json]"""
import sys, json
from fractions import Fraction as Fr
from math import factorial, comb
import iv
from iv import Iv

OK = True
VALUES = {}
hi = lambda x: float(Iv.c(x).hi)
UP = lambda x: Iv(Iv.c(x).hi)
LO = lambda x: Iv(Iv.c(x).lo)


def claim(where, text, cond):
    global OK
    OK &= bool(cond)
    print('[%s] %s: %s' % ('ok' if cond else 'FAILED', where, text))


def S_low(j, X):
    """rational lower bound of S_j(X): the partial sum of the alternating series up to a negative term after which the terms decrease"""
    s = Fr(0); n = 0
    while True:
        term = Fr((-1) ** n) * X ** (j + n + 1) / (factorial(n) * (j + n + 1) ** 2)
        s += term
        if n % 2 == 1 and n + 1 > X + 1 and abs(term) < Fr(1, 10 ** 40) * abs(s):
            return s
        n += 1


# ---------------------------------------------------------------- (1), (2)
X1 = Fr(87, 25)
z1 = X1 / S_low(1, X1)
claim('Theorem C4', 'M_1 <= X/S_1(X) at X = 87/25: %.7f <= 4.0362' % float(z1), z1 <= Fr(40362, 10000))
psi1 = X1 / S_low(1, X1) - 1                                # J = 1: the term S_0 (1 - J) vanishes
claim('Theorem C7', 'psi(1) <= %.7f <= 3.0362' % float(psi1), psi1 <= Fr(30362, 10000))
best = min(X / S_low(1, X) for X in (Fr(k, 100) for k in range(300, 400)))
claim('power check', 'the method cannot give M_1 <= 4.036 (best value on 3 <= X < 4: %.5f)' % float(best), best > Fr(4036, 1000))
ZB = [Fr(1)]
for j in range(1, 15):
    vals = [Fr(factorial(j) ** 2) * X / S_low(j, X) for X in (Fr(k, 8) for k in range(2, 8 * (j + 8))) if S_low(j, X) > 0]
    ZB.append(min(vals))
claim('Theorem C4', 'mbar_j <= 2e (j+1)! for j <= 14 (mbar_1 = %.6f, mbar_2 = %.4f, mbar_3 = %.3f)' % tuple(float(z) for z in ZB[1:4]),
      all(ZB[j] <= Fr(54365, 10000) * factorial(j + 1) for j in range(1, 15)))
VALUES.update({'M_1(87/25)': float(z1), 'psi(1)': float(psi1), 'mbar': [float(z) for z in ZB]})


# ---------------------------------------------------------------- (3)
def sq(x):
    return UP(iv.sqrt(Iv.c(x)))


def u_table(s):
    sg = Iv(s); u = {}
    for j in range(15):
        u[(j, 0)] = sq(Fr(factorial(j))); u[(0, j)] = sq(Fr(factorial(j)))
    for n in range(2, 15):
        for l in range(1, n):
            j = n - l
            u[(j, l)] = UP(sg * u[(j, l - 1)] + sq(Fr(factorial(j) * factorial(l - 1))) + sq(Iv(ZB[j]) * Iv(ZB[l - 1])) + j * u[(j - 1, l - 1)])
    return u


u5 = u_table(Fr(1, 5))
vn = {n: max(hi(u5[(j, n - j)] / (Iv(2 ** n) * LO(iv.sqrt(Iv(Fr(factorial(n))))))) for j in range(n + 1)) for n in range(15)}
claim('Lemma E3', 'u_jl <= 4 * 2^n sqrt(n!) for n <= 14, s <= 1/5 (largest ratio u_jl/(2^n sqrt(n!)) = %.4f)' % max(vn.values()), max(vn.values()) <= 4)
VALUES['v_max'] = max(vn.values())


# ---------------------------------------------------------------- (4)
def mul(a, b):
    r = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for k, y in enumerate(b):
            r[i + k] += x * y
    return r


def power(a, n):
    r = [Fr(1)]
    for _ in range(n):
        r = mul(r, a)
    return r


def bernstein(c):
    """Bernstein coefficients on [0, 1]: if they have one sign, so has the polynomial"""
    d = len(c) - 1
    return [sum(Fr(comb(k, i), comb(d, i)) * c[i] for i in range(k + 1)) for k in range(d + 1)]


def kbar(j, l, t2):
    """kbar_jl(t) = mu_jl + t^2 int tau^2 P_jl; t2 = t^2 = s^2/4"""
    P = [a + b for a, b in zip(mul(power([Fr(1), Fr(1)], j), power([Fr(1), Fr(-1)], l)), mul(power([Fr(1), Fr(-1)], j), power([Fr(1), Fr(1)], l)))]
    D = list(P); D[0] -= 2
    integral = lambda c: sum(x / (i + 1) for i, x in enumerate(c))
    b = bernstein(D) if len(D) > 1 else D
    if all(x >= 0 for x in b) or all(x <= 0 for x in b):
        mu = Iv(abs(integral(D)))
    else:
        mu = iv.sqrt(Iv(integral(mul(D, D))))
    return UP(mu + Iv(t2 * integral([Fr(0), Fr(0)] + P)))


t2 = Fr(1, 400)
claim('after Lemma E5', 'kbar_30 <= %.7f <= 2.004667 and kbar_21 = kbar_12 <= %.7f <= 0.667334' % (hi(kbar(3, 0, t2)), hi(kbar(2, 1, t2))),
      kbar(3, 0, t2) <= Iv('2.004667') and kbar(2, 1, t2) <= Iv('0.667334') and hi(kbar(1, 2, t2)) == hi(kbar(2, 1, t2)))
VALUES.update({'kbar_30': hi(kbar(3, 0, t2)), 'kbar_21': hi(kbar(2, 1, t2))})


# ---------------------------------------------------------------- (5)
def R4(s):
    u = u_table(s); sg = Iv(s); t2 = s * s / 4; tot = Iv(0)
    for n in range(4, 15):
        U = Iv(0); K = Iv(0)
        for j in range(n + 1):
            w = u[(j, n - j)] / Iv(factorial(j) * factorial(n - j))
            U = U + w; K = K + kbar(j, n - j, t2) * w
        tot = tot + sg ** (n - 3) * (U / 2 ** n + K / 2 ** (n + 1))
    # n >= 15: U_n <= 4 * 2^n sqrt(n!) * 2^n/n!, kbar_jl <= 2 * 2^n, so the n-th term is at most s^(n-3) 4 (1 + 2^n) 2^n/sqrt(n!)
    # <= 8 (4 s)^n / (s^3 sqrt(n!)); the ratio of consecutive terms is 4 s/sqrt(n+1) <= 1/2
    first = Iv(8) * (Iv(4) * sg) ** 15 / sg ** 3 / LO(iv.sqrt(Iv(Fr(factorial(15)))))
    return UP(tot + 2 * first)


r4 = R4(Fr(1, 10))
claim('after Lemma E5', 'R_4(1/10) <= %.6f <= 0.0883' % hi(r4), r4 <= Iv('0.0883'))
claim('power check', 'R_4(1/10) <= 0.084 is rejected', not (r4 <= Iv('0.084')))
VALUES['R4(1/10)'] = hi(r4)
if len(sys.argv) > 1:
    json.dump(VALUES, open(sys.argv[1], 'w'), indent=1)
print('CERTIFICATE Landau levels and one-mode expansion', 'PASS' if OK else 'FAILED')
sys.exit(0 if OK else 1)
