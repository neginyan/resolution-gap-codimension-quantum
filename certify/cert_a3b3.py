"""Certificate of the coefficient corrections a3 and b3 of Appendix E (exact rational arithmetic).

For s = |k| sigma and t = s/2, x = t^2, the second-order coefficients of the one-mode expansion are
    c_A(s) = s e^{-x} [1/4 + I_20(x)/8],   c_B(s) = s e^{-x} [1/4 + I_11(x)/8],
    I_jl(x) = int_0^1 [e^{-x tau^2} P_jl(tau) - 2] dtau,   P_20 = 2 + 2 tau^2,   P_11 = 2 - 2 tau^2.
Claim:  a3 := sup_{0 < s <= 1/10} |c_A(s) - s/3| / s^3 <= 0.11689   and   b3 := sup |c_B(s) - s/6| / s^3 <= 0.05008.

Proof checked here.  e^{-x tau^2} = sum_m (-x)^m tau^{2m}/m!, so I(x) = sum_m (-x)^m/m! (2/(2m+1) +- 2/(2m+3)) - 2 and
c(s)/s - target = sum_{n>=1} g_n x^n with exact rational g_n (g_0 = 0 is checked).  With x = s^2/4,
|c(s) - target s|/s^3 = |sum_{n>=1} g_n x^n| / (4x) <= (1/4) sum_{n>=1} |g_n| x0^{n-1},  x0 = 1/400,
since x <= x0.  The first N coefficients are summed exactly; for n > N, |g_n| <= 2^n/n! (each coefficient of
1/4 + I/8 is at most 1/(2 m!) in modulus for m >= 1 and at most 1 for m = 0, and e^{-x} has coefficients 1/i!),
and sum_{n>N} 2^n x0^{n-1}/n! <= 2^{N+1} x0^N/(N+1)! / (1 - 2 x0/(N+2)) (geometric comparison).
The bound 2^n/n! is also checked exactly for n <= N.
usage: python3 cert_a3b3.py"""
from fractions import Fraction as Fr
from math import factorial

N = 40
X0 = Fr(1, 400)


def coefficients(sign):
    inner = []
    for m in range(N + 1):
        c = Fr((-1) ** m, factorial(m)) * (Fr(2, 2 * m + 1) + sign * Fr(2, 2 * m + 3))
        if m == 0:
            c -= 2
        inner.append(c / 8 + (Fr(1, 4) if m == 0 else 0))
    ex = [Fr((-1) ** n, factorial(n)) for n in range(N + 1)]
    g = [sum(ex[i] * inner[n - i] for i in range(n + 1)) for n in range(N + 1)]
    g[0] -= Fr(1, 3) if sign > 0 else Fr(1, 6)
    return g


def bound(sign):
    g = coefficients(sign)
    assert g[0] == 0, "constant term must vanish"
    assert all(abs(g[n]) <= Fr(2 ** n, factorial(n)) for n in range(1, N + 1)), "coefficient bound 2^n/n!"
    head = sum(abs(g[n]) * X0 ** (n - 1) for n in range(1, N + 1))
    tail = Fr(2 ** (N + 1)) * X0 ** N / factorial(N + 1) / (1 - 2 * X0 / (N + 2))
    return (head + tail) / 4, abs(g[1]) / 4


ok = True
for name, sign, target in (("a3", +1, Fr(11689, 100000)), ("b3", -1, Fr(5008, 100000))):
    b, lead = bound(sign)
    good = b <= target
    ok &= good
    print("%s <= %.8f  (leading coefficient %s = %.8f)  claim <= %s: %s" % (name, float(b), lead, float(lead), float(target), "ok" if good else "FAILED"))
# power check: claims just below the leading values 7/60 and 1/20 must fail
for name, sign, wrong in (("a3", +1, Fr(1166, 10000)), ("b3", -1, Fr(4999, 100000))):
    b, _ = bound(sign)
    print("power check: %s <= %s is %s (must be rejected)" % (name, float(wrong), "rejected" if b > wrong else "ACCEPTED - FAILED"))
    ok &= b > wrong
print("ALL OK" if ok else "SOME CLAIM FAILED")
raise SystemExit(0 if ok else 1)
