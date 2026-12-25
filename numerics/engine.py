"""Landau-level quantities of a one-mode Husimi function (units: zeta or its complex conjugate as the variable; all quantities are invariant).

alpha = (z + i p)/(2 sigma), d = d/d alpha, q = Husimi density w.r.t. d^2 alpha (int q = 1).
B_jl as derivatives of q (Appendix C):
    d q = B_10,  d^2 q = B_20,  |Psi_1|^2 = B_11 = d dbar q + q,  |Psi_2|^2 = B_22 = (d dbar)^2 q + 4 d dbar q + 2 q.
Derived quantities (Lemma C1: V = (q |Psi_1|^2 - |d q|^2)/q^2 >= 0, a Gram determinant):
    G = d q / q,  J = E|G|^2,  V = 1 + d dbar ln q,  X_V = E (V-1)^2,  mu2 = E |d^2 q / q|^2,  e_V = E[V |G|^2],
    zeta = M_1 - 1, M_1 = int V |Psi_1|^2 (V = L of the paper),  M_2 = int V |Psi_2|^2,  eps_2 = 1 - M_2/2,
    I1 = int (1-V)_+ q,   L1 = || q * gamma_2 - q ||_1,   grad1 = int |grad q| = 2 int |d q|.
gamma_t(alpha) = (pi t)^{-1} exp(-|alpha|^2/t).

Two evaluators:
  FockGrid   a density matrix in the number basis, on a Cartesian grid in the alpha plane (chunked).  Derivatives are
             exact: in the basis u_m = alpha^m/sqrt(m!), q = pi^{-1} e^{-|alpha|^2} sum_nm rho_nm conj(u_n) u_m, and
               d    : D'[n,m] = sqrt(m+1) D[n,m+1] - sqrt(n) D[n-1,m]
               dbar : D'[n,m] = sqrt(n+1) D[n+1,m] - sqrt(m) D[n,m-1].
  Periodic   flat-envelope limits : Q = sum_k c_k exp(i k.x) on a lattice cell; the derivative d
             multiplies a mode by i(k0 - i k1), d dbar by -|k|^2, and q * gamma_t by exp(-t |k|^2) (coordinates
             x = 2 alpha).  Averages are normalized by the mean of Q.
"""
import numpy as np
from math import pi, sqrt, log

C_STEP1 = 13.5            # 2 (1+a)^3 / a at a = 1/2


def h_of(J):
    return J * (1 + log(1 / J)) if J > 0 else 0.0


# ------------------------------------------------------------------ Fock basis
def d_op(D):
    n0, m0 = D.shape
    P = np.zeros((n0 + 1, m0 + 1), dtype=complex); P[:n0, :m0] = D
    out = np.zeros_like(P)
    m = np.arange(m0 + 1); n = np.arange(n0 + 1)
    out[:, :-1] += np.sqrt(m[1:])[None, :] * P[:, 1:]
    out[1:, :] -= np.sqrt(n[1:])[:, None] * P[:-1, :]
    return out


def db_op(D):
    n0, m0 = D.shape
    P = np.zeros((n0 + 1, m0 + 1), dtype=complex); P[:n0, :m0] = D
    out = np.zeros_like(P)
    m = np.arange(m0 + 1); n = np.arange(n0 + 1)
    out[:-1, :] += np.sqrt(n[1:])[:, None] * P[1:, :]
    out[:, 1:] -= np.sqrt(m[1:])[None, :] * P[:, :-1]
    return out


def thermal_rho(nbar, dim):
    p = (nbar / (1 + nbar)) ** np.arange(dim) / (1 + nbar)
    return np.diag(p.astype(complex))


def cat_vec(beta, dim, sign=+1):
    from math import lgamma
    b = complex(beta)
    n = np.arange(dim)
    lg = np.array([lgamma(k + 1) for k in n])
    a = np.exp(-abs(b) ** 2 / 2 - lg / 2) * np.power(b, n)
    v = a * (1 + sign * (-1.0) ** n)
    return v / np.linalg.norm(v)


def fock_vec(k, dim):
    v = np.zeros(dim, dtype=complex); v[k] = 1.0
    return v


def amplitudes(alpha, M):
    """A[g, m] = exp(-|alpha|^2/2) alpha^m / sqrt(m!) (coherent-state amplitudes, all of modulus <= 1)."""
    A = np.empty((alpha.size, M), dtype=complex)
    A[:, 0] = np.exp(-np.abs(alpha) ** 2 / 2)
    for m in range(1, M):
        A[:, m] = A[:, m - 1] * alpha / sqrt(m)
    return A


class FockGrid:
    """Fields of the density matrix rho on the grid {-L + h k} x {-L + h k}."""

    def __init__(self, rho, L, h, chunk=40000):
        self.rho = rho; self.L = L; self.h = h
        x = np.arange(-L, L + h / 2, h)
        self.x = x; self.n = x.size
        D0 = rho.astype(complex)
        D1 = d_op(D0); D2 = d_op(D1); Ddb = db_op(D1); Ddb2 = db_op(d_op(Ddb))
        M = Ddb2.shape[0]
        pad = lambda D: np.pad(D, ((0, M - D.shape[0]), (0, M - D.shape[1])))
        self.mats = [pad(D) for D in (D0, D1, D2, Ddb, Ddb2)]
        self.M = M; self.chunk = chunk

    def rows(self):
        """Yield (alpha, q, dq, d2q, ddbq, ddb2q) on chunks of the grid (row-major)."""
        X, Y = np.meshgrid(self.x, self.x, indexing="ij")
        al = (X + 1j * Y).ravel()
        for s in range(0, al.size, self.chunk):
            a = al[s:s + self.chunk]
            A = amplitudes(a, self.M)
            f = [np.sum(np.conj(A) * (A @ D.T), axis=1) / pi for D in self.mats]
            yield a, f[0].real, f[1], f[2], f[3].real, f[4].real

    def q_grid(self):
        q = np.concatenate([r[1] for r in self.rows()])
        return q.reshape(self.n, self.n)


def gauss_blur_grid(q, h, t):
    """q * gamma_t on a periodic extension of the grid (the grid is chosen so that q is negligible at its edge)."""
    n = q.shape[0]
    k = 2 * pi * np.fft.fftfreq(n, d=h)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    mult = np.exp(-t * (KX ** 2 + KY ** 2) / 4)      # gamma_t has variance t/2 per real coordinate
    return np.real(np.fft.ifft2(np.fft.fft2(q) * mult))


def quantities_fock(rho, L, h, t_blur=2.0):
    """All Landau-level quantities of a Fock-basis state (needs q > 0 on the grid: positive Husimi function)."""
    F = FockGrid(rho, L, h)
    w = h * h
    qg = F.q_grid()
    qb = gauss_blur_grid(qg, h, t_blur).ravel()
    acc = dict(mass=0.0, J=0.0, XV=0.0, mu2=0.0, eV=0.0, RM1=0.0, RM2=0.0, I1=0.0, I2=0.0, I2abs=0.0, grad1=0.0,
               psi1=0.0, psi2=0.0, sup_psi2_over_q=0.0, sup_psi2_over_bound=0.0, qmin=np.inf)
    pos = 0
    for a, q, dq, d2q, ddb, ddb2 in F.rows():
        nloc = q.size
        qbl = qb[pos:pos + nloc]; pos += nloc
        G = dq / q
        V = 1 + ddb / q - np.abs(G) ** 2
        p1 = ddb + q
        p2 = ddb2 + 4 * ddb + 2 * q
        acc["mass"] += w * q.sum(); acc["J"] += w * np.sum(q * np.abs(G) ** 2)
        acc["XV"] += w * np.sum(q * (V - 1) ** 2); acc["mu2"] += w * np.sum(np.abs(d2q) ** 2 / q)
        acc["eV"] += w * np.sum(q * V * np.abs(G) ** 2); acc["RM1"] += w * np.sum(V * p1); acc["RM2"] += w * np.sum(V * p2)
        acc["I1"] += w * np.sum(np.clip(1 - V, 0, None) * q); acc["I2"] += w * np.sum((1 - V) * p2)
        acc["I2abs"] += w * np.sum(np.clip(1 - V, 0, None) * p2)
        acc["grad1"] += w * 2 * np.sum(np.abs(dq)); acc["psi1"] += w * p1.sum(); acc["psi2"] += w * p2.sum()
        acc["sup_psi2_over_q"] = max(acc["sup_psi2_over_q"], float(np.max(p2 / q)))
        acc["sup_psi2_over_bound"] = max(acc["sup_psi2_over_bound"], float(np.max(p2 / (C_STEP1 * qbl))))
        acc["qmin"] = min(acc["qmin"], float(q.min()))
        acc.setdefault("Vmin", np.inf); acc["Vmin"] = min(acc["Vmin"], float(V.min()))
        acc.setdefault("Vmax", -np.inf); acc["Vmax"] = max(acc["Vmax"], float(V.max()))
    acc["L1"] = w * float(np.sum(np.abs(qb - qg.ravel())))
    return finish(acc)


def finish(a):
    r = {k: float(v) for k, v in a.items()}
    m = r["mass"]
    for k in ("J", "XV", "mu2", "eV", "RM1", "RM2", "I1", "I2", "I2abs", "grad1", "psi1", "psi2", "L1"):
        r[k] = r[k] / m
    r["zeta"] = r["RM1"] - 1
    r["eps2"] = 1 - r["RM2"] / 2
    r["two_minus_RM2"] = 2 - r["RM2"]
    J = r["J"]
    r["step2_bound_mid"] = C_STEP1 * (r["I1"] + r["L1"])                      # 13.5 [int (1-V)_+ q + ||q*g2 - q||_1]
    r["step2_bound_final"] = C_STEP1 * (sqrt(max(r["XV"], 0.0)) + sqrt(2 * pi) * sqrt(J))  # 13.5 [sqrt X_V + 2.5066 sqrt J]
    r["ratio_mid"] = r["two_minus_RM2"] / r["step2_bound_mid"] if r["step2_bound_mid"] > 0 else 0.0
    r["ratio_final"] = r["two_minus_RM2"] / r["step2_bound_final"] if r["step2_bound_final"] > 0 else 0.0
    r["ratio_first_term_only"] = r["two_minus_RM2"] / (C_STEP1 * sqrt(r["XV"])) if r["XV"] > 0 else float("inf")
    r["identity_check_mu2"] = r["mu2"] - (r["XV"] + J - r["eV"])       # Lemma 39 of N (P_+ states): 0
    r["identity_check_zeta"] = r["zeta"] - (r["XV"] + r["eV"] - 2 * J)  # Lemma 39 of N: 0
    r["grad1_over_2sqrtJ"] = r["grad1"] / (2 * sqrt(J)) if J > 0 else 0.0
    r["h"] = h_of(J)
    for k in ("zeta", "XV", "mu2"):
        r[k + "_over_J23"] = r[k] / J ** (2 / 3) if J > 0 else 0.0
    return r


# ------------------------------------------------------------------ periodic (flat-envelope limit)
def quantities_periodic(modes, cell, n, t_blur=2.0):
    """modes: list of (k (2-vector), complex amplitude); cell: 2x2 matrix whose columns span the period
    cell; n: grid points per side.  Returns the same quantities as quantities_fock (normalized by the mean of Q)."""
    n1, n2 = (n, n) if np.isscalar(n) else n
    S1, S2 = np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2, indexing="ij")
    X = S1[..., None] * cell[:, 0] + S2[..., None] * cell[:, 1]
    Q = np.zeros(S1.shape, dtype=complex); dQ = np.zeros_like(Q); d2Q = np.zeros_like(Q)
    L = np.zeros_like(Q); L2 = np.zeros_like(Q); QB = np.zeros_like(Q)
    for k, c in modes:
        k = np.asarray(k, dtype=float); k2 = float(k @ k)
        e = c * np.exp(1j * (X @ k))
        fac = 1j * (k[0] - 1j * k[1])
        Q += e; dQ += fac * e; d2Q += fac * fac * e; L += -k2 * e; L2 += k2 * k2 * e
        QB += np.exp(-t_blur * k2) * e
    q = Q.real; ddb = L.real; ddb2 = L2.real; qb = QB.real
    w = 1.0 / q.size
    G = dQ / q; V = 1 + ddb / q - np.abs(G) ** 2
    p1 = ddb + q; p2 = ddb2 + 4 * ddb + 2 * q
    acc = dict(mass=w * q.sum(), J=w * np.sum(q * np.abs(G) ** 2), XV=w * np.sum(q * (V - 1) ** 2),
               mu2=w * np.sum(np.abs(d2Q) ** 2 / q), eV=w * np.sum(q * V * np.abs(G) ** 2), RM1=w * np.sum(V * p1),
               RM2=w * np.sum(V * p2), I1=w * np.sum(np.clip(1 - V, 0, None) * q), I2=w * np.sum((1 - V) * p2),
               I2abs=w * np.sum(np.clip(1 - V, 0, None) * p2), grad1=w * 2 * np.sum(np.abs(dQ)), psi1=w * p1.sum(),
               psi2=w * p2.sum(), L1=w * np.sum(np.abs(qb - q)), sup_psi2_over_q=float(np.max(p2 / q)),
               sup_psi2_over_bound=float(np.max(p2 / (C_STEP1 * qb))), qmin=float(q.min() / q.max()),
               Vmin=float(V.min()), Vmax=float(V.max()))
    return finish(acc)


def modes_1d(a, K, phases=None):
    """Q(v) = 1 + sum_k a_k cos(k K v + phase_k)."""
    ph = phases if phases is not None else [0.0] * len(a)
    modes = [((0.0, 0.0), 1.0)]
    for k, (ak, pk) in enumerate(zip(a, ph), start=1):
        modes.append(((k * K, 0.0), ak / 2 * np.exp(1j * pk)))
        modes.append(((-k * K, 0.0), ak / 2 * np.exp(-1j * pk)))
    return modes


def quantities_1d(a, K, phases=None, n=2048):
    cell = np.array([[2 * pi / K, 0.0], [0.0, 1.0]])
    return quantities_periodic(modes_1d(a, K, phases), cell, (n, 1))


def modes_lattice(k1, k2, m, fh):
    modes = []
    for (n1, n2), c in fh.items():
        k = n1 * k1 + n2 * k2
        amp = c * (-1) ** (m * n1 * n2) * np.exp(-(k @ k) / 2)
        if abs(amp) > 1e-18:
            modes.append((k, amp))
    return modes


def quantities_lattice(k1, k2, m, fh, n=128):
    cell = 2 * pi * np.linalg.inv(np.array([k1, k2]))
    return quantities_periodic(modes_lattice(k1, k2, m, fh), cell, n)
