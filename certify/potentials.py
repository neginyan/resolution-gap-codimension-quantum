"""The two test potentials V(q) = sum_m a_m cos(m . q) of Sec. III and Phi = I + Hess V (floating point; used only for a self-test)."""
import numpy as np

POTS = {
    # V_a = (2/3) cos q1 (1 + (1/2) cos q2)
    'iso2': [(2 / 3, (1, 0)), (1 / 6, (1, 1)), (1 / 6, (1, -1))],
    # V_b = (6/11) cos q1 (1 + (1/2) cos q2 + (1/3) cos q3)
    'iso3': [(6 / 11, (1, 0, 0)), (3 / 22, (1, 1, 0)), (3 / 22, (1, -1, 0)), (1 / 11, (1, 0, 1)), (1 / 11, (1, 0, -1))],
}


def hess(pot, q):
    """Hess V at points q[..., d]; returns [..., d, d]."""
    terms = POTS[pot]
    q = np.asarray(q, float)
    d = q.shape[-1]
    H = np.zeros(q.shape[:-1] + (d, d))
    for a, m in terms:
        m = np.asarray(m, float)
        c = np.cos(q @ m)
        H += -a * c[..., None, None] * np.outer(m, m)
    return H


def Phi(pot, q):
    """Phi = I + Hess V (the largest eigenvalue of -Hess V is 1 for both potentials)."""
    return np.eye(np.shape(q)[-1]) + hess(pot, q)
