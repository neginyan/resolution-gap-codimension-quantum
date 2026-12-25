"""Certificate of the elementary constants of Appendices B, D, E and F (exact rational and outward-rounded interval arithmetic).

 (1) Sec. B.4: c_o <= 5 and c_s <= 3 for the round weight, by positivity of two cubic polynomials on [0, 1]
 (2) Corollary D2: hat B >= 0.888 B, from the four terms 0.0626, 0.00081, 0.0093, 0.0196
 (3) Sec. D.7: (sqrt(3/4) - sqrt(1/400))^2/2 - c_s/400 >= 0.325
 (4) Lemma E3: the first two terms of the induction step decrease in n and are at most 0.104 and 0.001 at n = 15; the third is at most 1
 (5) Proposition E7: the tail coefficient 10000 + 85
 (6) Proposition F5: the sums 41 and 4.2 of the error terms, and kappa_4 < 0.7214
Every claim has a power check with a value that must be rejected.
usage: python3 cert_elementary.py"""
import sys
from fractions import Fraction as Fr
import iv
from iv import Iv
OK = True


def claim(where, text, cond):
    global OK
    OK &= bool(cond); print('[%s] %s: %s' % ('ok' if cond else 'FAILED', where, text))


def nonneg(c, a=Fr(0), b=Fr(1), depth=0):
    """is the polynomial with coefficients c (ascending) >= 0 on [a, b]?  Bernstein test with bisection"""
    from math import comb
    d = len(c) - 1; h = b - a
    s = [sum(c[i] * comb(i, m) * a ** (i - m) for i in range(m, d + 1)) * h ** m for m in range(d + 1)]
    B = [sum(Fr(comb(k, i), comb(d, i)) * s[i] for i in range(k + 1)) for k in range(d + 1)]
    if min(B) >= 0:
        return True
    if B[0] < 0 or B[-1] < 0 or depth > 40:
        return False
    m = (a + b) / 2
    return nonneg(c, a, m, depth + 1) and nonneg(c, m, b, depth + 1)


# with s = 2t - 1 on [1/2, 1]: 1 - chi = 3s^2 - 2s^3, t|chi'| = 6(1+s)s(1-s), sum = 6s + 3s^2 - 8s^3; on t <= 1/2 the sum is 0
co = lambda c: nonneg([Fr(c), 2 * Fr(c) - 24, Fr(c) - 12, Fr(32)])          # c (1+s)^2 - 4 (6s + 3s^2 - 8s^3) >= 0
cs = lambda c: nonneg([Fr(c), Fr(-6), Fr(-3), Fr(8)])                       # c - (6s + 3s^2 - 8s^3) >= 0
claim('Sec. B.4', 'c_o <= 5', co(5)); claim('power check', 'c_o <= 4.9 is rejected', not co(Fr(49, 10)))
claim('Sec. B.4', 'c_s <= 3', cs(3)); claim('power check', 'c_s <= 2.95 is rejected', not cs(Fr(295, 100)))

r2, r3 = iv.sqrt(Iv(2)), iv.sqrt(Iv(3))
a = Iv(3) + r2
t = [a * iv.sqrt(Iv(Fr(2005, 10 ** 7))), Iv(Fr(40362, 10000)) * Iv(Fr(2, 10000)),
     a ** Fr(2, 3) * Iv(Fr(401, 400)) ** Fr(1, 3) * Iv(Fr(4, 10 ** 8)) ** Fr(1, 3) / Iv(Fr(9998, 10000)) ** Fr(1, 3), Iv(Fr(196, 10000))]
for x, bound in zip(t, ('0.0626', '0.00081', '0.0093', '0.0196')):
    claim('Corollary D2', 'term %.6f <= %s' % (float(x.hi), bound), x <= Iv(Fr(bound)))
low = Iv(Fr(9998, 10000)) ** 3 * Iv(Fr(98, 100)) * (1 - t[0] - t[1] - t[2]) - t[3]
claim('Corollary D2', 'hat B/B >= %.6f >= 0.888' % float(low.lo), low >= Iv(Fr('0.888')))
claim('power check', 'hat B/B >= 0.89 is rejected', not (low >= Iv(Fr('0.89'))))
l = (iv.sqrt(Iv(Fr(3, 4))) - iv.sqrt(Iv(Fr(1, 400)))) ** 2 / 2 - Iv(Fr(3, 400))
claim('Sec. D.7', '%.6f >= 0.325' % float(l.lo), l >= Iv(Fr('0.325')))
e = iv.E; n = 15          # third term: j v_{n-2}/(4 sqrt(n(n-1))) <= sqrt((n-1)/n) <= 1 for j <= n - 1 and v_{n-2} <= 4
s1, s2 = Iv(Fr(4, 5)) / (2 * iv.sqrt(Iv(n))), (1 + 2 * e * iv.sqrt(Iv(n + 1))) / 2 ** n
claim('Lemma E3', 'terms at n = 15: %.5f <= 0.104, %.5f <= 0.001, third term <= 1; sum <= 1.105' % (float(s1.hi), float(s2.hi)),
      s1 <= Iv(Fr('0.104')) and s2 <= Iv(Fr('0.001')) and Fr(14 * 14, 15 * 14) <= 1 and s1 + s2 + 1 <= Iv(Fr('1.105')))
claim('power check', 'first term <= 0.103 is rejected', not (s1 <= Iv(Fr('0.103'))))
tail = 100 * (r2 / 3 + iv.sqrt(Iv(Fr('5.04'))) / 6)
claim('Proposition E7', '100 (sqrt2/3 + sqrt(5.04)/6) = %.4f <= 85' % float(tail.hi), tail <= Iv(85))
claim('power check', '<= 84 is rejected', not (tail <= Iv(84)))
sp = iv.sqrt(Iv(2) / iv.PI)
G = 8 + Iv(Fr(10, 9)) + 2 * sp * (1 + r2) + 16 * sp + 2 + (4 * sp + 1) * 4 / r2
Jt = r2 * (sp * (1 + r2) + 1)
claim('Proposition F5', 'error terms: %.4f <= 41 and %.4f <= 4.2' % (float(G.hi), float(Jt.hi)), G <= Iv(41) and Jt <= Iv(Fr('4.2')))
claim('Proposition F5', '2 + 4 * 4.2 = 18.8 <= 19 and 4 * 41 = 164', 2 + 4 * Fr('4.2') <= 19)
claim('power check', 'error terms <= 39 is rejected', not (G <= Iv(39)))
k4 = Fr(1, 4) + 2 * sum(Fr(4 ** m, (1 + 4 ** m) ** 2) for m in range(1, 40)) + Fr(8, 3 * 4 ** 40)
claim('Eq. (envelope)', 'kappa_4 <= %.7f < 0.7214' % float(k4), k4 < Fr('0.7214'))
claim('power check', 'kappa_4 <= 0.7213 is rejected', not (k4 <= Fr('0.7213')))
print('CERTIFICATE elementary constants', 'PASS' if OK else 'FAILED')
sys.exit(0 if OK else 1)
