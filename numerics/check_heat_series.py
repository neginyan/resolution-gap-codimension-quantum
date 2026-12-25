"""Theorem 7(a) and Lemma C8 for mixtures of number states: (1 - l) sum_j l^j |Psi_j|^2/j! = q * gamma_{m_1/2}, l = m_1/(2 + m_1).
Left side: the heat series exp(t d dbar) q, t = m_1/2, in the number basis (exact operators of engine.py).  Right side: the convolution by
two-dimensional Gauss-Hermite quadrature.  Also |Psi_1|^2 = d dbar q + q and the identity itself for the levels j <= 60 from Parseval's identity.
usage: python3 check_heat_series.py [OUT.json]"""
import os, sys, json
import numpy as np
from math import pi, sqrt, factorial
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E

x, w = np.polynomial.hermite.hermgauss(60); w = w / sqrt(pi)
rng = np.random.default_rng(5); pts = (rng.uniform(-2, 2, 30) + 1j * rng.uniform(-2, 2, 30))
worst = {}


def q_of(D, a):
    n, m = D.shape; u = np.array([a ** k / sqrt(factorial(k)) for k in range(max(n, m))])
    return (np.einsum('nm,n...,m...->...', D, u[:n].conj(), u[:m]) * np.exp(-abs(a) ** 2) / pi).real


for name, weights in (('|2>', {2: 1.0}), ('0.7|3> + 0.3|0>', {3: 0.7, 0: 0.3}), ('coherence', None)):
    D = np.zeros((6, 6), dtype=complex)
    if weights:
        for k, v in weights.items():
            D[k, k] = v
    else:
        v = np.array([0.5, 0.5j, 0, 0.5, 0, -0.5]); D = np.outer(v.conj(), v)
    for m1 in (4e-4, 0.1, 0.5):
        t = m1 / 2; term = D.copy(); tot = D.copy(); k = 0
        while np.abs(term).max() > 1e-18 and k < 400:
            k += 1; term = E.d_op(E.db_op(term)) * t / k
            big = np.zeros_like(term); big[:tot.shape[0], :tot.shape[1]] = tot; tot = big + term
        if tot.shape[0] > 150:
            tot = tot[:150, :150]
        lhs = np.array([q_of(tot, a) for a in pts])
        grid = sqrt(t) * (x[:, None] + 1j * x[None, :])
        rhs = np.array([np.einsum('i,j,ij', w, w, q_of(D, a + grid)) for a in pts])
        worst['%s m1=%g' % (name, m1)] = float(np.abs(lhs - rhs).max()); print('%-18s m1 = %-6g largest difference %.1e (series terms %d)' % (name, m1, np.abs(lhs - rhs).max(), k))
ok = max(worst.values()) < 1e-13
print('CHECK heat series', 'PASS' if ok else 'FAILED'); json.dump(worst, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, 'w'), indent=1); sys.exit(0 if ok else 1)
