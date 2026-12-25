"""Theorem 7(b) / Theorem C13 on 800 one-mode states: the largest ratios of (M_1 - 1), E(L - 1)^2 and E|G_uu|^2 to J^(2/3)
(L = 1 + d dbar ln Q), against the proved constants 25.31, 27.31, 28.31; and a bound linear in J, which must fail.
The moments of the states (J, mu2 = E|G_uu|^2, XV = E(L-1)^2) are stored in t1_states/data; the programs that computed them are in
t1_states (about 10 minutes, see t1_states/run.sh).  M_1 - 1 = 2 XV - mu2 - J by Lemma C6.
usage: python3 check_T1.py [OUT.json]"""
import sys, json, os
from math import log
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 't1_states', 'data')
load = lambda f: json.load(open(os.path.join(D, f + '.json')))
h = lambda J: J * (1 + log(1 / J)) if J > 0 else 0.0
pts = []


def add(J, mu2, XV, label):
    if J and J > 0 and mu2 == mu2 and XV == XV:
        pts.append((J, mu2, XV, label))


for k, v in load('fam1_multifreq').items():
    if isinstance(v, dict) and 'rows' in v:
        for r in v['rows']:
            add(r['J'], r['mu2'], r['XV'], 'modulated thermal: ' + k)
f2 = load('fam2_heights')
for k in ('mixtures_E1', 'fock_E2', 'near_pure_E2'):
    for r in f2[k]:
        add(r['J'], r['mu2'], r['XV'], 'mixtures: ' + k)
for r in load('fam3_lattice')['rows']:
    add(r['J'], r['mu2'], r['XV'], 'lattice %s m=%d' % (r['lattice'], r['m']))
for r in load('fam3b_smeared_zeros')['rows']:
    add(r['J'], r['mu2'], r['XV'], 'filled zeros %s m=%d' % (r['lattice'], r['m']))
for r in load('fam5_wide_mixtures')['rows']:
    add(r['J'], r.get('mu2', r['R2'] * h(r['J'])), r.get('XV', r['RV'] * h(r['J'])), 'wide mixtures')
f6 = load('fam6_adversarial')
for r in f6['6a_max_mu2_at_J'] + [f6['6a_unconstrained_R2'], f6['6a_max_RV'], f6['6a_logconvexity']] + f6['6b']:
    add(r['J'], r['mu2'], r['RV'] * h(r['J']), 'adversarial search')
for r in load('fam6c_lattice_opt')['rows']:
    J = r['J_optimized']; add(J, r['R2_optimized'] * h(J), r['RV_optimized'] * h(J), 'optimized lattice')
rows = [(J, 2 * X - m - J, X, m, lab) for J, m, X, lab in pts]
out = {'n': len(rows)}; ok = True
for name, i, C in (('M_1 - 1', 1, 25.31), ('E(L-1)^2', 2, 27.31), ('E|G|^2', 3, 28.31)):
    b = max(rows, key=lambda t: t[i] / t[0] ** (2 / 3)); s = max((t for t in rows if t[0] < 1e-6), key=lambda t: t[i] / t[0] ** (2 / 3))
    q, q6 = b[i] / b[0] ** (2 / 3), s[i] / s[0] ** (2 / 3); ok &= q <= C and q6 < q; out[name] = [q, q6]
    print('%-9s/J^(2/3): max %.4f at J = %.2e (%s); for J < 1e-6 max %.4f; proved constant %.2f' % (name, q, b[0], b[4], q6, C))
single = sorted((r['K'], (2 * r['XV'] - r['mu2'] - r['J']) / r['J']) for r in load('fam1_multifreq')['1a_single']['rows'])
last = {}
for K, z in single:
    last[K] = max(z, last.get(K, -9))
print('single frequency K: (M_1 - 1)/J =', '  '.join('%g: %.2f' % (K, z) for K, z in sorted(last.items())))
out['single'] = last; print('%d states; CHECK T1' % len(rows), 'PASS' if ok else 'FAILED')
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, 'w'), indent=1); sys.exit(0 if ok else 1)
