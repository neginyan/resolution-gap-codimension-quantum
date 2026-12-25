"""Table II of the paper, the thresholds quoted in Secs. III and VI, and the constants of the test potentials (Table IV, Appendix G).
usage: python3 table2.py [OUT.json]"""
import os, sys, json
from bounds import *

out = {}
for name in ('V_a', 'V_b'):
    p = potential(name); c = line_constants(p); H = hardy(p, alpha(p, M(0))) if p['k'] >= 3 else None
    row = {k: mp.nstr(p[k], 7) for k in ('G3', 'M4', 'delta2', 'c0', 'm4', 'm5', 'rho', 'Cperp', 'Cb', 'Ca', 'KI', 'KII')}
    row.update({k: mp.nstr(v, 7) for k, v in c.items()}); row['Hardy'] = mp.nstr(H, 7) if H else None
    out[name] = {'constants': row, 'rows': []}
    print(name, row)
    for e in (8, 20, 50, 100, 300):
        ell = e * mp.log(10)
        if p['k'] == 2:
            v = line_bound(p, c, ell); lb = min(v.values()); w = muW(p, ell); mu = max(lb, w)
            print('  sigma 1e-%d: mu_W %s  mu_LL %s (smallest term: %s)' % (e, mp.nstr(w, 6), mp.nstr(lb, 6), min(v, key=lambda x: v[x])))
        else:
            mu = mu3(p, ell)
        d, J0 = delta(p, ell, mu)
        g = (1 - d) * mu if d < 1 else None
        out[name]['rows'].append({'log10(1/sigma)': e, 'mu': mp.nstr(mu, 6), 'delta': mp.nstr(d, 5), 'J0': mp.nstr(J0, 4), 'g >=': mp.nstr(g, 6) if g else None})
        print('  sigma 1e-%d: mu %s delta %s -> g >= %s' % (e, mp.nstr(mu, 6), mp.nstr(d, 5), mp.nstr(g, 6) if g else '-'))
    a, b = M(4), M(300)
    for _ in range(60):
        m = (a + b) / 2; ell = m * mp.log(10); mu = muW(p, ell) if p['k'] == 2 else mu3(p, ell)
        a, b = (a, m) if delta(p, ell, mu)[0] <= M(1) / 4 else (m, b)
    out[name]['delta <= 1/4 for sigma <='] = mp.nstr(mp.mpf(10) ** (-b), 4)
    print('  delta <= 1/4 for sigma <=', mp.nstr(mp.mpf(10) ** (-b), 4))
p = potential('V_a'); c = line_constants(p)
a, b = M(1), M(400)
for _ in range(200):
    m = (a + b) / 2; ell = mp.exp(m)
    a, b = (a, m) if min(line_bound(p, c, ell).values()) > muW(p, ell) else (m, b)
ell = mp.exp(b)
out['crossover'] = {'ln(1/sigma) >=': mp.nstr(ell, 7), 'log10(1/sigma) >=': mp.nstr(ell / mp.log(10), 6)}
p3 = potential('V_b')
out['limits'] = {'mu_W sqrt(ln(1/sigma)) -> sqrt(c0 nu/(2d))': mp.nstr(mp.sqrt(p['c0'] / 4), 6), 'c_LL': mp.nstr(c['c_LL'], 6), 'classical sqrt(c0 nu)/4': mp.nstr(mp.sqrt(p['c0']) / 4, 6),
                 'c_LL / classical': mp.nstr(c['c_LL'] / (mp.sqrt(p['c0']) / 4), 5), 'mu_3(0) for V_b': mp.nstr(mu3(p3, M(2000)), 6)}
print(out['crossover'], out['limits'])
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, 'w'), indent=1)
