"""The explicit lower bounds of the paper as functions (multiple precision, 60 digits), for the two test potentials.

  mu_3    Theorem 2          mu_W   Theorem 3(a)          mu_LL  Theorem 3(b) = Theorem D13 with k = 2
  delta   Theorem E9 (the infimum over J_0 is found by bisection; every J_0 in (0, 1] gives a valid bound)
The constants of the potentials are those of Sec. B.5; c_0 is certified by certify/cert_c0.py and certify/cert_c0_dec.py.
The constants 28.31, 27.31, 25.31, M_1 <= 4.0362 and psi(1) <= 3.0362 are certified by certify/cert_bootstrap.py and
certify/cert_landau.py, a_3 and b_3 by certify/cert_a3b3.py.
Weight parameters of Theorem D13 used for all numbers of the paper: theta = 19/1000, theta_2 = 1/1000, theta_3 = 1/100."""
import mpmath as mp
mp.mp.dps = 60
M = mp.mpf
THETA, THETA2, THETA3 = M(19) / 1000, M(1) / 1000, M(1) / 100
CO, CS = M(5), M(3)
CW = (1 + mp.sqrt(3)) / M('0.9')
TAU, MBLUR, VTH0, M1MAX = M(1) / 10, M(1) / 2, M(2) / 5, M('4.001e-4')
CX, CZ, CH = M('27.31'), M('25.31'), M('28.31')
A3, B3 = M('0.11689'), M('0.05008')


def potential(name):
    """constants of V_a (d = k = 2) and V_b (d = k = 3); L = pi, r_0 = 1, d_0 = 2 pi, nu = 1, phi_max = 2"""
    if name == 'V_a':
        p = dict(d=2, k=2, G3=M(4) / 3, M4=M(2), delta2=M(2) / 3, c0=M('0.150'), m4=M(2) / 3 + M(4) / 3, m5=M(2) / 3 + 2 ** M('2.5') / 3)
    else:
        p = dict(d=3, k=3, G3=M(16) / 11, M4=M(26) / 11, delta2=M(8) / 11, c0=M('0.082'), m4=M(6) / 11 + M(20) / 11, m5=M(6) / 11 + M(5) / 11 * 2 ** M('2.5'))
    p.update(name=name, nu=M(1), phimax=M(2), r0=M(1), d0=2 * mp.pi, L=+mp.pi, kmax=mp.sqrt(2))
    r1 = min(p['r0'], p['delta2'] / (2 * p['G3']))
    p['Cperp'] = max(4 / p['delta2'] * (1 + 4 * p['G3'] ** 2 / (p['delta2'] * p['c0'])), 1 / (p['c0'] * r1 ** 2))                 # Lemma B5
    p['Cb'] = 2 * p['Cperp'] + 1 / p['nu']
    p['Ca'] = p['G3'] * p['d'] * (1 / mp.sqrt(p['nu']) + mp.sqrt(2 * p['Cperp'])) + 4 * mp.sqrt(2 * p['d'] * p['M4'] * (1 + p['phimax'] * p['Cperp']))   # Lemma E8
    p['KI'] = p['Ca'] / (2 * mp.sqrt(2)); p['KII'] = p['G3'] * (p['d'] - 1) / (2 * mp.sqrt(2)) * mp.sqrt(CH * p['Cb'] ** (M(2) / 3))
    p['rho'] = min(p['d0'] / 2, max(p['r0'], p['L'])) if p['k'] <= 2 else min(p['d0'] / 4, max(p['r0'], p['L']))
    return p


def alpha(p, sig, extra=0):
    return p['k'] / (2 * (p['L'] ** 2 + (1 + M(extra)) * sig ** 2))


def lH(p, ell, a):
    return ell + mp.log(p['rho']) + M(1) / 2 + 4 / (a * p['rho'] ** 2)


def hardy(p, a):
    return M(2) / (p['k'] - 2) ** 2 * (1 + mp.sqrt(2 / (a * p['rho'] ** 2))) ** 2


def mu3(p, ell):
    sig = mp.exp(-ell); H = hardy(p, alpha(p, sig))
    return 1 / (4 * mp.sqrt(p['d'] * H / (27 * p['c0'] * p['nu'])) + sig * ((1 + 8 * H) / p['nu'] + 8 / (p['c0'] * p['r0'] ** 2)))


def muW(p, ell):
    sig = mp.exp(-ell); l = lH(p, ell, alpha(p, sig))
    return 1 / (2 * mp.sqrt(p['d'] * l / (2 * p['c0'] * p['nu'])) + sig * ((1 + (p['d'] + 4) * l) / p['nu'] + 8 / (p['c0'] * p['r0'] ** 2)))


def line_constants(p, th=THETA, th2=THETA2, th3=THETA3):
    c = {}
    c['a_star'] = 1 / (400 * p['nu'] * p['Cb'])
    c['lam'] = (mp.sqrt(M(3) / 4) - mp.sqrt(c['a_star'])) ** 2 / 2 - th - th2 - CS * c['a_star']
    c['Cr'] = 2 * CO / (p['c0'] * th)
    c['c1'] = p['M4'] / 4 * (M1MAX + MBLUR / 2)
    c['Csigma'] = max(M(1), 2 * CO * c['c1'] * M(401) / 400 / (p['c0'] * th2))
    c['K0'] = 8 / ((1 - TAU) * VTH0)
    c['cm'] = max(c['Csigma'] / 2, p['c0'] * c['Cr'] ** 2 / (16 * p['nu']))
    c['sigma_LL'] = p['r0'] / mp.sqrt(c['Csigma'])
    c['th3'] = th3
    c['P0'] = 1 / (2 * p['nu'] * p['c0']) + c['Cr'] * c['a_star'] / (4 * p['nu'])
    c['c_LL'] = M(400) / 401 * c['lam'] * mp.sqrt((1 - th3) / (c['K0'] * c['P0']))
    return c


def line_bound(p, c, ell):
    """the terms of the minimum in Theorem D13; the term of case 2b is omitted if Lambda_1 <= 0 or Lambda_2 <= 0 (the case is then empty)"""
    ell = M(ell); sig = mp.exp(-ell); nu, c0, Cb = p['nu'], p['c0'], p['Cb']
    add = alpha(p, sig, extra=M1MAX + MBLUR / 2)
    if p['k'] == 1:
        m = mp.exp(ell) * (2 / (add * p['rho']) + 4 * mp.sqrt(2) / mp.sqrt(add))
    else:
        m = lH(p, ell, add) if p['k'] == 2 else 2 * hardy(p, add)
    Lk = mp.log(max(mp.e, c['cm'] * m / (TAU * VTH0)))
    P = 1 / (2 * nu * c0) + max(c['Csigma'] * sig ** 2 / nu ** 2, c['Cr'] * c['a_star'] / (4 * nu))
    q = M(401) / 400; a = alpha(p, sig)
    L1 = 4 * ell + mp.log(M('62.5') / (Cb * nu * a ** 2)); L2 = 4 * ell + mp.log(M('0.15625') / (Cb * nu * a) ** 2)
    L3 = mp.log(1 + M('3.125') * mp.exp(2 * ell) / (Cb * nu * a))
    PP = q * 64 * CW ** 2 * (1 + M1MAX + MBLUR) / nu * L1 * L2 * L3 ** 2
    terms = {'main': c['lam'] / q * mp.sqrt((1 - c['th3']) / (c['K0'] * P * Lk)),
            '2a': nu * c['th3'] * c['lam'] ** 2 / (sig * c['K0'] * Lk * 2 * c['c1'] / c0 * q ** 2),
            'case1': 1 / (401 * Cb * sig), 'Gamma>=sigma B': 1 / q, 'r>r0': p['r0'] ** 2 / (q * c['Cr'] * sig)}
    if L1 > 0 and L2 > 0:
        terms['2b'] = 1 / (sig * PP)
    return terms


# ---------------------------------------------------------------- the remainder, Theorem E9
def psi(J):
    c = 4 * mp.sqrt(2) / 3
    return c * mp.sqrt(J) / (1 - c * mp.sqrt(J)) if J <= M(1) / 18 else M('3.0362')


def rel(J, s):
    t = J ** (M(2) / 3); ps = psi(J)
    z = min(ps, CZ * t); xL = min(ps + 2 * J, CX * t); x2 = min(M(2), ps + 3 * J, CH * t)
    y30 = mp.sqrt(6 * J); y21 = s * mp.sqrt(J * x2) + mp.sqrt(xL * x2) + 2 * J
    y12 = s * (2 * mp.sqrt(J) + mp.sqrt(xL * J) + s * J) + 5 * J + z
    # kbar_30 = 2 + (7/15) s^2, kbar_21 = 2/3 + (1/15) s^2 (exact integrals; below the certified values at s = 1/10)
    k30, k21 = kbar(3, 0, s), kbar(2, 1, s)
    return (y30 / 3 + (y21 + y12) / 2) / 8 + (k30 * y30 / 3 + k21 * (y21 + y12) / 2) / 16, xL, x2


def kbar(j, l, s):
    P = lambda t: (1 + t) ** j * (1 - t) ** l + (1 - t) ** j * (1 + t) ** l
    return abs(poly(j, l, 0) - 2) + s ** 2 / 4 * poly(j, l, 2)


_poly = {}


def poly(j, l, m):
    if (j, l, m) not in _poly:
        _poly[(j, l, m)] = mp.quad(lambda t: t ** m * ((1 + t) ** j * (1 - t) ** l + (1 - t) ** j * (1 + t) ** l), [0, 1])
    return _poly[(j, l, m)]


def delta(p, ell, mu, branch=None):
    """delta(sigma) for sigma <= 1/(10 k_max) (no tail), minimized over J_0 by bisection; returns (delta, J_0)"""
    sig = mp.exp(-M(ell)); na = p['nu'] * alpha(p, sig); th = M(1) / 3; s = min(M(1) / 10, p['kmax'] * sig)
    assert sig <= 1 / (10 * p['kmax'])
    m4, m5 = p['m4'], p['m5']

    def both(J):
        r3, xL, x2 = rel(J, s)
        hi = (p['KI'] * mp.sqrt(CH * sig / mu) + p['KII'] * sig ** th / mu ** (2 * th)) * J ** (-th / 2) + m4 / 3 * sig / mu + m4 * sig * r3 / (mu * J) \
            + M('0.883') * m5 * sig ** 2 / (mu * J) + m5 * sig ** 2 / mu * (A3 * mp.sqrt(x2 / J) + B3 * mp.sqrt(xL / J) + B3 / 10)
        lo = p['KI'] * mp.sqrt(CH / na) * J ** th + p['KII'] * mp.sqrt(J) / (sig ** th * na ** (2 * th)) + m4 / 3 * J / na + m4 * r3 / na \
            + M('0.883') * m5 * sig / na + m5 * sig / na * (A3 * mp.sqrt(J * x2) + B3 * mp.sqrt(J * xL) + B3 * J / 10)
        return hi, lo
    a, b = mp.log(sig) - 200, M(0)
    for _ in range(200):
        c = (a + b) / 2; hi, lo = both(mp.exp(c))
        a, b = (c, b) if hi > lo else (a, c)
    J0 = mp.exp((a + b) / 2)
    return max(both(J0)), J0
