"""Proposition A4(b): the Wehrl entropy S_W of every state with finite second moments is differentiable in time and dS_W/dt = -N,
with N from the two-point formula of Proposition A4(a).  The two sides are computed independently of each other:
  left side   S_W of the state evolved by the Schroedinger equation (split-step on a grid), differenced in time;
  right side  N of the initial state alone, from its Husimi function and the two-point amplitude b_k.
States: pure states with zeros of the Husimi function, a pure state whose momentum density decays only like p^-4 (it is not in the domain
of p^2), a pure state with position tails x^-4, a zero filled with a small weight, a mixture of 24 components, and two modes with V_a.
Also: one-sided difference quotients at a state with zeros (first order in the step), and S_W(T) - S_W(0) = -int_0^T N dt.
Power check: wrong versions of N (opposite sign, half of the potential part, no kinetic part, shift hbar k/2, no phase e^{ikq}) must fail.
Units: hbar = 1, sigma^2 = 1/2.
usage: python3 check_entropy_rate.py [OUT.json]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json
import numpy as np
from math import pi, sqrt, factorial

xlnx = lambda a: a * np.log(np.where(a > 0, a, 1.0))
WRONG = ("opposite sign", "half potential part", "no kinetic part", "shift hbar k/2", "no phase")
rows, ok = [], True


def claim(name, text, cond, **kw):
    global ok
    ok &= bool(cond); rows.append(dict(name=name, ok=bool(cond), **kw)); print('[%s] %s: %s' % ('ok' if cond else 'FAILED', name, text), flush=True)


# ------------------------------------------------------------------------------------------------------------------ one mode
class Mode:
    """V(x) = v cos(x + ph); states are lists of (weight, psi on the grid)"""

    def __init__(self, X=16.0, nx=1024, zq=7.0, zp=7.0, h=0.05, v=1.0, ph=0.7):
        self.x = np.arange(nx) * (2 * X / nx) - X; self.dx = 2 * X / nx; self.p = 2 * pi * np.fft.fftfreq(nx, self.dx); self.v, self.ph = v, ph
        self.h = h; self.q = np.arange(-zq, zq + h / 2, h) + h / 3; self.pg = np.arange(-zp, zp + h / 2, h) + h / 3   # offset: zeros are not on nodes
        self.G = np.exp(-(self.x[None, :] - self.q[:, None]) ** 2 / 2) / pi ** 0.25
        self.Y = self.x[None, :] - self.q[:, None]

    def norm(self, f):
        f = np.asarray(f, complex); return f / sqrt((abs(f) ** 2).sum() * self.dx)

    def evolve(self, st, T, n):
        """Strang splitting"""
        a = np.exp(-1j * self.v * np.cos(self.x + self.ph) * T / n / 2); b = np.exp(-1j * self.p ** 2 / 2 * T / n); out = []
        for w, f in st:
            for _ in range(n):
                f = a * np.fft.ifft(b * np.fft.fft(a * f))
            out.append((w, f))
        return out

    def amp(self, f, dp=0.0, mult=None):
        """<phi_(q, p + dp), f> without the common phase e^{ipq}, on the grid; mult: extra factor (x - q)"""
        K = self.G if mult is None else self.G * mult
        return (K * f[None, :]) @ np.exp(-1j * np.outer(self.x, self.pg + dp)) * self.dx

    def Q(self, st, dp=0.0):
        return sum(w * abs(self.amp(f, dp)) ** 2 for w, f in st) / (2 * pi)

    def S(self, st):
        return -xlnx(self.Q(st)).sum() * self.h ** 2

    def N(self, st):
        """returns kinetic part, potential part, and the potential part with two deliberate errors"""
        dA = self.h ** 2; Q = 0; Qq = 0; Qp = 0; Q1 = 0; Qh = 0; b = 0; bh = 0; e = np.exp(1j * self.q)[:, None]
        for w, f in st:
            a0 = self.amp(f); a1 = self.amp(f, mult=self.Y)                       # <phi, f>, <(x - q) phi, f>
            m1 = self.amp(f, dp=-1.0); mh = self.amp(f, dp=-0.5)
            # the coherent states carry e^{-ipq}: phases e^{i p q} cancel in |.|^2 and leave e^{-i dp q} in the two-point amplitude
            Q = Q + w * abs(a0) ** 2; Qp = Qp + w * 2 * np.real(np.conj(a0) * (-1j) * a1)
            pf = np.fft.ifft(self.p * np.fft.fft(f)); ap = self.amp(pf)            # d_q <phi_z, f> = -i <phi_z, p f> + i p <phi_z, f> + ... on |.|^2:
            Qq = Qq + w * 2 * np.real(np.conj(a0) * 1j * ap)                       # d_q |<phi_z, f>|^2 = 2 Re conj(a0) <phi_z, f'>
            Q1 = Q1 + w * abs(m1) ** 2; Qh = Qh + w * abs(mh) ** 2
            b = b + w * m1 * np.conj(a0) * np.exp(-1j * self.q)[:, None]           # <phi_{z - eta}, rho phi_z>; e^{i(p-1)q} e^{-ipq} = e^{-iq}
            bh = bh + w * mh * np.conj(a0) * np.exp(-0.5j * self.q)[:, None]
        kin = float(np.sum(np.where(Q > 0, Qq * Qp / np.where(Q > 0, Q, 1), 0)) * dA / (2 * pi) / 2)          # sigma^2 = 1/2
        lr = lambda A: np.where((Q > 0) & (A > 0), np.log(np.where(Q > 0, Q, 1)) - np.log(np.where(A > 0, A, 1)), 0)
        c = self.v * np.exp(1j * self.ph); I = lambda A, B: float(np.sum(lr(A) * np.imag(c * B)) * dA / (2 * pi))
        return kin, I(Q1, e * b), I(Qh, np.exp(0.5j * self.q)[:, None] * bh * 1.0), I(Q1, b)

    def rate(self, st, dt=0.02, n=40):
        """fourth-order central difference of S_W at t = 0"""
        S = {m: self.S(self.evolve(st, m * dt, n * abs(m))) for m in (-2, -1, 1, 2)}
        return (8 * (S[1] - S[-1]) - (S[2] - S[-2])) / (12 * dt)

    def herm(self, n):
        c = np.zeros(n + 1); c[n] = 1
        return self.norm(np.polynomial.hermite.hermval(self.x, c) * np.exp(-self.x ** 2 / 2) / sqrt(2.0 ** n * factorial(n)))

    def coh(self, q, p, r=1.0):
        return self.norm(np.exp(-(self.x - q) ** 2 / (2 * r * r) + 1j * p * self.x))


def wrong_versions(d, kin, pot, half, nophase):
    return dict(zip(WRONG, (abs(d - (kin + pot)), abs(d + kin + pot / 2), abs(d + pot), abs(d + kin + half), abs(d + kin + nophase))))


def compare(name, m, st, tol, dt=0.02, fine=None, n=40):
    """fine: a finer grid for N, whose kinetic part has an integrand that is bounded but not continuous at the zeros of Q"""
    d = m.rate(st, dt, n); kin, pot, half, noph = (fine or m).N(st); err = abs(d + kin + pot); wr = wrong_versions(d, kin, pot, half, noph); lo = min(wr.values())
    claim(name, 'dS_W/dt %+.8f, -N %+.8f, difference %.1e; closest wrong version (%s) %.1e' % (d, -kin - pot, err, min(wr, key=wr.get), lo), err < tol and lo > 30 * tol,
          dSdt=d, minusN=-kin - pot, kinetic=kin, potential=pot, difference=err, wrong=wr)
    return err


def one_mode():
    m = Mode(); fine = Mode(h=0.0125); H = m.herm; c = m.coh; P = lambda f: [(1.0, m.norm(f))]
    sup = H(0) + (0.8 - 0.3j) * H(1) + 0.9j * H(2) + 0.5 * H(4)
    pure = {'cat, displaced': c(1.6, 0.5) + 0.8 * c(-1.4, -0.6), 'superposition of |0>,|1>,|2>,|4>': sup, 'three packets': c(2, 0) + 1j * c(-1, 1.7) - c(-1, -1.7, 0.8)}
    for k, f in pure.items():
        compare('pure, ' + k, m, P(f), 2e-5, fine=fine)
    one = (m.x - 0.8) * np.exp(-(0.5 - 0.3j) * (m.x - 0.6) ** 2 + 0.9j * m.x)
    compare('pure, zero close to the maximum', m, P(one), 2e-5, fine=fine)
    for w in (1e-2, 1e-4, 1e-6):
        compare('zeros filled with weight %g' % w, m, [(1 - w, m.norm(sup)), (w, c(0.4, 0.2))], 2e-5, fine=fine)
    rng = np.random.default_rng(3); ws = 0.75 ** np.arange(24); ws /= ws.sum()
    mix = [(w, m.norm(sum((rng.normal() + 1j * rng.normal()) * 0.8 ** n * H(n) for n in range(9)))) for w in ws]
    compare('mixture of 24 components, weights 0.75^j', m, mix, 2e-5)
    t = Mode(X=20, nx=4096, zq=9, zp=30, h=0.08)
    kink = np.exp(-abs(t.x - 0.3) * 1.3 + 0.8j * t.x) * (1 + 0.5 * np.tanh(t.x) + 0.4j * t.x)
    compare('momentum tails p^-4 (not in D(p^2))', t, [(1.0, t.norm(kink))], 2e-5, n=15)
    t = Mode(X=45, nx=2048, zq=30, zp=14, h=0.1)
    tail = (1 + 0.6j * t.x) / (1 + (t.x - 0.5) ** 2) ** 1.5 * np.exp(0.5j * t.x)
    compare('position tails |psi|^2 ~ x^-4', t, [(1.0, t.norm(tail))], 2e-5, n=15)
    return m, fine, sup


def limits(m, fine, sup):
    """order of differentiation and limit at a state with zeros; the integrated form over a long time"""
    st = [(1.0, m.norm(sup))]; kin, pot, _, _ = fine.N(st); S0 = m.S(st); e = []
    hs = [0.1 / 2 ** j for j in range(6)]
    for h in hs:
        e.append((m.S(m.evolve(st, h, 60)) - S0) / h + kin + pot)
    r = [e[j] / e[j + 1] for j in range(5)]
    claim('one-sided quotients at a state with zeros', 'errors %s, ratios %s (first order: 2)' % (' '.join('%.1e' % x for x in e), ' '.join('%.3f' % x for x in r)), all(1.8 < x < 2.2 for x in r), errors=e)
    m = Mode(zq=12, zp=9, h=0.06, X=20); st = [(1.0, m.norm(sum(z * m.herm(j) for j, z in ((0, 1), (1, 0.8 - 0.3j), (2, 0.9j), (4, 0.5)))))]; S0 = m.S(st)
    T, n = 2.0, 40; xs, wg = np.polynomial.legendre.leggauss(n); ts = T * (xs + 1) / 2; cur, tc, tot, Ns = st, 0.0, 0.0, []
    for tt, w in zip(ts, wg):
        cur = m.evolve(cur, tt - tc, max(4, int((tt - tc) / 1e-3))); tc = tt; k, p, _, _ = m.N(cur); Ns.append(k + p); tot += w * T / 2 * (k + p)
    end = m.S(m.evolve(cur, T - tc, 10)); err = abs(end - S0 + tot)
    claim('integrated form, 0 <= t <= 2', 'S_W(2) - S_W(0) = %.7f, -int N dt = %.7f, difference %.1e; N(t) between %.3f and %.3f' % (end - S0, -tot, err, min(Ns), max(Ns)), err < 1e-4, difference=err, N=Ns)


# ----------------------------------------------------------------------------------------------------------------- two modes
def two_modes():
    """V = (2/3) cos q1 (1 + cos(q2)/2) = (2/3) cos q1 + (1/6) [cos(q1 + q2) + cos(q1 - q2)]; entangled states"""
    nx, X = 64, 11.0; x = np.arange(nx) * (2 * X / nx) - X; dx = 2 * X / nx; p = 2 * pi * np.fft.fftfreq(nx, dx); X1, X2 = np.meshgrid(x, x, indexing='ij'); P1, P2 = np.meshgrid(p, p, indexing='ij')
    V = 2 / 3 * np.cos(X1) * (1 + np.cos(X2) / 2)
    h = 0.32; g = np.arange(-7.04, 7.05, h) + 0.11; n = g.size
    base = np.exp(-(x[None, :] - g[:, None]) ** 2 / 2) / pi ** 0.25 * dx
    def kern(dp, mult=None, der=False):
        """matrix (q, p) x x of conj phi without the phase e^{ipq}"""
        K = base if mult is None else base * (x[None, :] - g[:, None])
        return (K[:, None, :] * np.exp(-1j * (g + dp)[None, :, None] * x[None, None, :])).reshape(n * n, nx)
    K0, KY = kern(0), kern(0, 1); Kd = {d: kern(-d) for d in (1, -1)}
    A = lambda f, L=K0, R=K0: L @ f @ R.T                                         # indices (q1 p1), (q2 p2)
    q = np.repeat(g, n)
    norm = lambda f: f / sqrt((abs(f) ** 2).sum() * dx * dx)
    def evolve(st, T, m):
        a = np.exp(-1j * V * T / m / 2); b = np.exp(-1j * (P1 ** 2 + P2 ** 2) / 2 * T / m); out = []
        for w, f in st:
            for _ in range(m):
                f = a * np.fft.ifft2(b * np.fft.fft2(a * f))
            out.append((w, f))
        return out
    Qf = lambda st: sum(w * abs(A(f)) ** 2 for w, f in st) / (2 * pi) ** 2
    S = lambda st: -xlnx(Qf(st)).sum() * h ** 4
    def N(st):
        Q = 0; kin1 = [0, 0, 0, 0]; two = {}
        for w, f in st:
            a0 = A(f); Q = Q + w * abs(a0) ** 2
            f1 = np.fft.ifft2(1j * P1 * np.fft.fft2(f)); f2 = np.fft.ifft2(1j * P2 * np.fft.fft2(f))
            for i, z in enumerate((A(f1), A(f2), -1j * A(f, KY, K0), -1j * A(f, K0, KY))):
                kin1[i] = kin1[i] + w * 2 * np.real(np.conj(a0) * z)
            for key, (L, R) in {(1, 0): (Kd[1], K0), (1, 1): (Kd[1], Kd[1]), (1, -1): (Kd[1], Kd[-1])}.items():
                m1 = A(f, L, R); o = two.setdefault(key, [0, 0]); o[0] = o[0] + w * abs(m1) ** 2; o[1] = o[1] + w * m1 * np.conj(a0)
        dA = h ** 4 / (2 * pi) ** 2; kin = float(np.sum((kin1[0] * kin1[2] + kin1[1] * kin1[3]) / Q)) * dA / 2; pot = noph = 0.0
        for key, c in {(1, 0): 2 / 3, (1, 1): 1 / 6, (1, -1): 1 / 6}.items():
            Q1, b = two[key]; lr = np.log(Q / Q1); pot += c * float(np.sum(lr * np.imag(b))) * dA                # the phases e^{ikq} and e^{-ikq} cancel
            ph = np.exp(-1j * (key[0] * q[:, None] + key[1] * q[None, :])); noph += c * float(np.sum(lr * np.imag(ph * b))) * dA
        return kin, pot, noph
    G = lambda a, b, u=0, v=0: np.exp(-(X1 - a) ** 2 / 2 - (X2 - b) ** 2 / 2 + 1j * (u * X1 + v * X2))
    ent = norm(G(1.2, 0.8, 0.5, 0) + 0.8j * G(-1.0, -0.6, 0, 0.7)); ent2 = norm((X1 * X2 + 0.5j * X1 + 0.3) * G(0.2, -0.3, 0.3, 0.2))
    for name, st in {'entangled cat (pure)': [(1.0, ent)], 'entangled polynomial state (pure)': [(1.0, ent2)], 'mixture of the two': [(0.6, ent), (0.4, ent2)]}.items():
        dt = 0.04; s = {j: S(evolve(st, j * dt, 40)) for j in (-2, -1, 1, 2)}; d = (8 * (s[1] - s[-1]) - (s[2] - s[-2])) / (12 * dt)
        kin, pot, noph = N(st); err = abs(d + kin + pot); wr = dict(zip(WRONG[:3] + WRONG[4:], (abs(d - kin - pot), abs(d + kin + pot / 2), abs(d + pot), abs(d + kin + noph)))); lo = min(wr.values())
        claim('two modes, ' + name, 'dS_W/dt %+.6f, -N %+.6f, difference %.1e; closest wrong version (%s) %.1e' % (d, -kin - pot, err, min(wr, key=wr.get), lo), err < 3e-4 and lo > 1e-3, dSdt=d, minusN=-kin - pot, difference=err, wrong=wr)


if __name__ == '__main__':
    limits(*one_mode()); two_modes()
    print('CHECK entropy rate', 'PASS' if ok else 'FAILED')
    if len(sys.argv) > 1:
        json.dump(rows, open(sys.argv[1], 'w'), indent=1)
    sys.exit(0 if ok else 1)
