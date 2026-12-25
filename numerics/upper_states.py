"""The explicit upper bound of Proposition F5 for coherent mixtures, V_a (k = 2), and its ratio to the lower bound (Sec. VI).

At the Husimi scale sigma the classical resolution is sigma_c = sqrt2 sigma, and Gamma/(sigma J) = sqrt2 Gamma_c/(sigma_c J_c).
Parameters: s_M = 9 (L_0 = 3 < L = pi), M = floor(log_4(9/(400 sigma_c))), tau_p = 900, beta_i = sigma_c sqrt(2/(h lambda_i));
C = diag(1/2, 1/6), b_5 = 0 (cosine polynomial with coefficients >= 0).  Proposition F5 holds for every h that satisfies its
hypotheses; h is chosen by a one-dimensional minimization of the whole bound (a grid in ln h, then golden sections), and the
hypotheses are checked at every evaluation.  The bound at the h that is used is a proved bound whether or not h is optimal.
4 int |grad U|^2 <= 16 pi kappa_4 (M + 1) and Z_E <= (80 pi/9) s_M are used for the envelope.
usage: python3 upper_states.py [OUT.json]"""
import os, sys, json, functools
import mpmath as mp
import bounds as B
M_ = mp.mpf
LAM = (M_(1) / 2, M_(1) / 6)


@functools.lru_cache(maxsize=None)
def widths(ell):
    """sigma_c, M, s_0 with enough digits for the integer part of M (sigma_c = sqrt2 exp(-ell), ell up to exp(10^4)), and kappa_4"""
    with mp.workdps(80 + int(mp.log10(ell))):
        s = mp.sqrt(2) * mp.exp(-ell); M = mp.floor(mp.log(9 / (400 * s)) / mp.log(4)); s0 = 9 * M_(4) ** (-M)
    with mp.workdps(80):
        return +s, +M, +s0, M_(1) / 4 + 2 * mp.fsum(M_(4) ** n / (1 + M_(4) ** n) ** 2 for n in range(1, 200))


def upper_h(ell, h):
    """sqrt2 times the right side of Proposition F5 at sigma_c = sqrt2 exp(-ell) for the parameter h; None if a hypothesis fails"""
    s, M, s0, k4 = widths(M_(ell))
    with mp.workdps(80):
        s2 = s * s; tau = M_(900); T = tau + s2; T0 = s0 + s2
        h = M_(h)
        if M < 1 or h <= 0:
            return None
        b = [s * mp.sqrt(2 / (h * l)) for l in LAM]
        Theta = h * T / s2
        if min(b) <= s2 or max(b) - s2 > s0 or max(b) > T0 or Theta < 9 or h * min(b) / s2 < 1:
            return None
        eps = mp.exp(-h / 4 * (b[0] / (b[0] - s2) + T / tau))                     # e_1 = f_1, omega = (1, 0)
        rt = mp.sqrt(1 - eps ** 2); S = 2 / (1 + rt); C = S / rt
        c = [x / (2 - x / T0) for x in b]; rho = 1 / mp.sqrt((1 - b[0] / (2 * T0)) * (1 - b[1] / (2 * T0)))
        t1 = S * rho / (2 * s) * (LAM[0] * c[0] + LAM[1] * c[1])
        t2 = s * C * rho / h * (c[0] / b[0] ** 2 + c[1] / b[1] ** 2)
        num = 16 * mp.pi * k4 * (M + 1) + 2 * 80 * mp.pi / 9 * 9 / T
        t3 = 2 * s / h * num / (eps ** 2 * (M + 1) ** 2 * mp.pi * (1 - s2 / b[0]) * (1 - s2 / b[1]) * mp.sqrt(b[0] * b[1]))
        e0 = eps * mp.sqrt((1 - s2 / b[0]) * (1 - s2 / b[1]))
        w = mp.exp(max(-Theta / 4, -M_(10) ** 6))                                # an upper value where the exponent is astronomically small
        ws = mp.exp(max(-Theta / 4 - mp.log(s), -M_(10) ** 6))
        eJ = 19 / (1 - eps) * w / e0; eGs = 164 / (1 - eps) * ws / e0
        return mp.sqrt(2) * (t1 + t2 + t3 + eGs) / (1 - eJ) if eJ < 1 else None


def upper(ell, full=False):
    """the smallest value of upper_h(ell, h) found by the minimization over h (and that h)"""
    val = lambda x: upper_h(ell, mp.exp(x)) or mp.inf
    top = mp.log(4 * mp.log(M_(ell)) + 10); grid = [M_(-4) + (top + 4) * i / 60 for i in range(61)]
    v = [val(x) for x in grid]; i = min(range(61), key=lambda n: v[n])
    if mp.isinf(v[i]):
        return (None, None) if full else None
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, 60)]; g = (mp.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a); fc, fd = val(c), val(d)
    for _ in range(45):
        if fc <= fd:
            b, d, fd = d, c, fc; c = b - g * (b - a); fc = val(c)
        else:
            a, c, fc = c, d, fd; d = a + g * (b - a); fd = val(d)
    u, x = min((v[i], grid[i]), (fc, c), (fd, d))
    return (u, mp.exp(x)) if full else u


out = {'sandwich': [], 'coefficient': [], 'thresholds': []}
CP = mp.sqrt(LAM[0] / 2) + mp.sqrt(LAM[1] / 2)
p = B.potential('V_a'); lc = B.line_constants(p)
for e in (20, 35, 50, 100, 203.864, 300, 1000, 1e6, 1e20, 1e40, 1e80):
    ell = M_(e) * mp.log(10); up, h = upper(ell, True)
    low = max(min(B.line_bound(p, lc, ell).values()), B.muW(p, ell))
    out['sandwich'].append({'log10(1/sigma)': e, 'lnln(1/sigma)': mp.nstr(mp.log(ell), 6), 'h': mp.nstr(h, 6), 'lower': mp.nstr(low, 6), 'upper': mp.nstr(up, 6), 'ratio': mp.nstr(up / low, 5)})
    print('sigma 1e-%g  lnln %s  h %s  lower %s  upper %s  ratio %s' % (e, mp.nstr(mp.log(ell), 5), mp.nstr(h, 5), mp.nstr(low, 5), mp.nstr(up, 5), mp.nstr(up / low, 5)))
print('coefficient: upper * sqrt(lnln(1/sigma)) / sqrt2, limit c_2^+ = %s' % mp.nstr(CP, 6))
last = mp.inf; ok = True
for x in (M_(50), 80 * mp.log(10) + mp.log(mp.log(10)), M_(400), 400 * mp.log(10) + mp.log(mp.log(10)), M_(3000), M_(10000)):
    u, h = upper(mp.exp(x), True); co = u * mp.sqrt(x / 2); ok &= CP < co < last; last = co
    out['coefficient'].append({'lnln(1/sigma)': mp.nstr(x, 6), 'coefficient': mp.nstr(co, 6)}); print('  lnln %s  coefficient %s' % (mp.nstr(x, 6), mp.nstr(co, 6)))
# Thresholds.  Because M is an integer, the bound is monotone in sigma only up to a small sawtooth (0.2 per cent): it jumps
# up where M increases by one, i.e. at s_0 = 400 sigma_c, and decreases until the next jump.  The thresholds are taken at the jumps, so
# that the bound holds for every smaller sigma; the shape inside a period is checked on samples.
start = lambda M: mp.log(mp.sqrt(2) * 400 / 9) + mp.log(4) * M + M_(10) ** (-20)
for cst in (1, 0.5, 0.1):
    with mp.workdps(120):
        a, b = M_(3), mp.floor(mp.exp(200))
        while b - a > 1:
            m = mp.floor((a + b) / 2); u = upper(start(m))
            a, b = (a, m) if u is not None and u < cst else (m, b)
        x = mp.log(start(b))
        phases = [upper(start(b + n) + mp.log(4) * M_(k) / 8) for n in (0, 1, 5, 100) for k in range(8)]
        ok &= all(u < cst for u in phases) and all(phases[8 * q] >= max(phases[8 * q:8 * q + 8]) for q in range(4))
    out['thresholds'].append({'Gamma/(sigma J) <': cst, 'lnln(1/sigma) >=': mp.nstr(x, 6)})
    print('Gamma/(sigma J) < %g for lnln(1/sigma) >= %s' % (cst, mp.nstr(x, 6)))
print('CHECK upper bounds (coefficient decreasing and above its limit; thresholds hold on the sampled smaller sigma)', 'PASS' if ok else 'FAILED')
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, 'w'), indent=1); sys.exit(0 if ok else 1)
