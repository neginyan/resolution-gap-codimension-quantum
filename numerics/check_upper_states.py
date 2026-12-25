"""Direct numerical check of Appendix F at moderate resolutions (floating point).
 (a) k = d = 1, V = cos q: the modulated density (F-state) is blurred numerically and compared with the closed form of Lemma F4(b);
     Gamma_c/(sigma J_c) from the definition is compared with the bound of Proposition F5 and with its phase-averaged main terms
 (b) k = d = 3, V_b: the Gaussian densities of Proposition F3 by Gauss-Hermite quadrature; the limit is c_3^+ = tr sqrt(2C)
 (c) wrong versions: the wave number without the factor beta/(beta - sigma^2) breaks Lemma F4(b), and t_3 omitted breaks the bound F5 for a
     narrow envelope
usage: python3 check_upper_states.py [OUT.json]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json
import numpy as np
from math import sqrt, pi, exp
out = {}


def state1(sig, h, s0, tau=1.0, beta=None):
    lam = 0.5; s2 = sig * sig; beta = sig * sqrt(2 / (h * lam)) if beta is None else beta
    kap = sqrt(h) / sig; T = tau + s2; T0 = s0 + s2
    eps = exp(-h / 4 * (beta / (beta - s2) + T / tau)); eta0 = eps * sqrt(1 - s2 / beta)
    return dict(sig=sig, h=h, s0=s0, tau=tau, beta=beta, kap=kap, T=T, T0=T0, eps=eps, eta0=eta0, lam=lam)


def closed(st, q, p):
    s2 = st['sig'] ** 2; a = st['s0'] / st['T0']
    E = sqrt(a) * np.exp(-q * q / (2 * st['T0'])); th = st['kap'] * (q + p) / sqrt(2)
    return np.exp(-p * p / (2 * st['T'])) / sqrt(2 * pi * st['T']) * (E + st['eta0'] * np.exp(-q * q / (2 * st['beta'])) * np.cos(th))


def gamma_J(st, n=9):
    """Gamma_c and J_c (times the normalization) from the definition, trapezoidal rule with a step far below the wavelength"""
    sig, kap = st['sig'], st['kap']; lamb = 2 * pi * sqrt(2) / kap; dx = lamb / 24
    Q = np.arange(-n * sqrt(st['T0']), n * sqrt(st['T0']), dx); Pm = np.arange(-8 * sqrt(st['T']), 8 * sqrt(st['T']), dx)
    G = J = 0.0
    a = sqrt(st['s0'] / st['T0'])
    for block in np.array_split(Q, max(1, len(Q) // 400)):
        q = block[:, None]; p = Pm[None, :]
        th = kap * (q + p) / sqrt(2); E = a * np.exp(-q * q / (2 * st['T0'])); e = st['eta0'] * np.exp(-q * q / (2 * st['beta']))
        g = np.exp(-p * p / (2 * st['T'])) / sqrt(2 * pi * st['T']); br = E + e * np.cos(th)
        sq = sig * (-q / st['T0'] * E - q / st['beta'] * e * np.cos(th) - kap / sqrt(2) * e * np.sin(th)) / br
        sp = sig * (-p / st['T'] - kap / sqrt(2) * e * np.sin(th) / br)
        w = g * br; phi = 1 - np.cos(q)
        J += np.sum(w * (sq ** 2 + sp ** 2)); G += np.sum(w * (sq ** 2 + sp ** 2 - sq * sp * (2 - phi)))
    return G * dx * dx, J * dx * dx


def bound(st, with_t3=True):
    s, h, b, T0, T, eps, s2 = st['sig'], st['h'], st['beta'], st['T0'], st['T'], st['eps'], st['sig'] ** 2
    rt = sqrt(1 - eps ** 2); S = 2 / (1 + rt); C = S / rt; c = b / (2 - b / T0); rho = 1 / sqrt(1 - b / (2 * T0))
    t1 = S * rho / (2 * s) * st['lam'] * c; t2 = s * C * rho / h * c / b ** 2
    gu = 4 * sqrt(2 * pi * st['s0']) * st['s0'] / (4 * st['s0'] ** 2); ZE = sqrt(2 * pi * st['s0'])
    t3 = 2 * s / h * (gu + ZE / T) / (eps ** 2 * sqrt(pi) * (1 - s2 / b) * sqrt(b))
    th = h * T / s2; w = exp(-th / 4); e0 = eps * sqrt(1 - s2 / b)
    eJ = 19 / (1 - eps) * w / e0; eG = 164 / (1 - eps) * w / e0 / s
    return (t1 + t2 + (t3 if with_t3 else 0) + eG) / (1 - eJ)


# (a) the blur
st = state1(0.1, 1.0, 1.0); s2 = st['sig'] ** 2
xq, wq = np.polynomial.hermite_e.hermegauss(80); wq = wq / wq.sum()
rng = np.random.default_rng(1); pts = rng.uniform(-1.2, 1.2, (40, 2)) * [0.5, 1.0]


def raw(q, p, factor=True):
    b = st['beta'] - s2; f = st['beta'] / b if factor else 1.0
    kq = st['kap'] / sqrt(2) * f; kp = st['kap'] / sqrt(2) * st['T'] / st['tau']
    return np.exp(-p * p / (2 * st['tau'])) / sqrt(2 * pi * st['tau']) * (np.exp(-q * q / (2 * st['s0'])) + np.exp(-q * q / (2 * b)) * np.cos(kq * q + kp * p))


for name, fac in (('closed form of Lemma F4(b)', True), ('wrong wave number', False)):
    err = 0
    for q, p in pts:
        val = np.einsum('i,j,ij', wq, wq, raw(q + st['sig'] * xq[:, None], p + st['sig'] * xq[None, :], fac)); err = max(err, abs(val - closed(st, q, p)))
    out[name] = err; print('(a) %s: largest difference to the numerical blur %.2e' % (name, err))
out['F5'] = []
for sig, h, s0 in ((0.1, 1.0, 1.0), (0.05, 1.5, 1.0), (0.02, 2.0, 1.0), (0.02, 1.0, 4.0), (0.01, 2.3, 1.0), (0.02, 2.0, 0.05)):
    st = state1(sig, h, s0); G, J = gamma_J(st); r = G / (sig * J); b = bound(st); b0 = bound(st, False)
    out['F5'].append(dict(sigma=sig, h=h, s0=s0, ratio=r, bound=b, without_t3=b0))
    print('(a) sigma %.3f h %.1f s0 %.2f: Gamma/(sigma J) = %.4f  bound F5 %.4f  (holds: %s)   without t3 %.4f (broken: %s)' % (sig, h, s0, r, b, r <= b, b0, r > b0))
# (b)
C = np.array([1 / 2, 3 / 22, 1 / 11]); X = sqrt(2) / np.sqrt(C); lim = np.sum(np.sqrt(2 * C)); out['F3'] = []
x, w = np.polynomial.hermite_e.hermegauss(40); w = w / w.sum()
for sig in (1e-1, 1e-2, 1e-3, 1e-4):
    s2 = sig * sig; v1 = sig ** 3 + s2; w1 = 2 * sig * X[0] + s2; q2, q3 = sig * X[1] + s2, sig * X[2] + s2; p2 = 1 + s2
    J = s2 * (1 / v1 + 1 / w1 + 1 / q2 + 1 / q3 + 2 / p2)
    A, B_, D, F = np.meshgrid(sqrt(v1) * x, sqrt(w1) * x, sqrt(q2) * x, sqrt(q3) * x, indexing='ij', sparse=True)
    W = np.einsum('i,j,k,l->ijkl', w, w, w, w); q1 = (A + B_) / sqrt(2)
    c1, sn1 = np.cos(q1), np.sin(q1); f = 6 / 11
    H11 = -f * c1 * (1 + np.cos(D) / 2 + np.cos(F) / 3); H12 = f * sn1 * np.sin(D) / 2; H13 = f * sn1 * np.sin(F) / 3
    sv, sw, sq2, sq3 = -sig * A / v1, -sig * B_ / w1, -sig * D / q2, -sig * F / q3      # scores; those of p_2, p_3 are centred and independent of the rest
    s_q1, s_p1 = (sv + sw) / sqrt(2), (sv - sw) / sqrt(2)
    lin = (1 - H11) * s_q1 * s_p1 - H12 * sq2 * s_p1 - H13 * sq3 * s_p1                 # s_q^T (I - Hess V) s_p; terms with s_{p2}, s_{p3} have mean 0
    G = J - np.sum(W * lin); r = G / (sig * J); out['F3'].append(dict(sigma=sig, ratio=r))
    print('(b) V_b, sigma %.0e: Gamma/(sigma J) = %.5f   limit tr sqrt(2C) = %.5f' % (sig, r, lim))
ok = out['closed form of Lemma F4(b)'] < 1e-10 < out['wrong wave number'] and all(d['ratio'] <= d['bound'] for d in out['F5']) and any(d['ratio'] > d['without_t3'] for d in out['F5']) and abs(r - lim) < 1e-3
out['ok'] = bool(ok); print('CHECK Appendix F', 'PASS' if ok else 'FAILED')
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, 'w'), indent=1); sys.exit(0 if ok else 1)
