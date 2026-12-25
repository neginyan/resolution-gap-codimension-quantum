"""Proposition 8 (tool T2) in one mode: E[phi |s_v|^2] + E[phi |s_w|^2] <= E[phi + sigma^2 Lap_q phi], with equality for pure states.
Reported for number states, cat states and mixtures with a thermal state, and for weights phi centred on a grid of positions:
  'cut'        E[phi s_v^2] / E[phi + sigma^2 Lap phi]        (the unstable part alone; must be <= 1)
  'full score' E[phi (s_v^2 + s_w^2)] / E[phi + sigma^2 Lap phi]   (must be <= 1, and = 1 for pure states)
  'classical'  the same with sigma^2/2 in place of sigma^2 (the form valid for classical densities; shown for comparison)
Power check: the full inequality strengthened by 10 per cent must fail for every pure state.
Units: zeta = x + i y, sigma^2 Lap_q phi = phi_xx/4; derivatives of phi are moved to q by exact integration by parts.
usage: python3 check_T2.py [OUT.json]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
import numpy as np
from math import sqrt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import engine as E


def fields(rho, L=7.0, h=0.02):
    F = E.FockGrid(rho, L, h)
    X = []; Q = []; SV2 = []; QXX = []; S2 = []
    for a, q, dq, d2q, ddb, ddb2 in F.rows():
        G = dq / q
        sv = (G.real - G.imag) / sqrt(2)
        X.append(a.real); Q.append(q); SV2.append(sv * sv); QXX.append(2 * d2q.real + 2 * ddb); S2.append(np.abs(G) ** 2)
    return np.concatenate(X), np.concatenate(Q), np.concatenate(SV2), np.concatenate(QXX), np.concatenate(S2), h * h


def states():
    d = 40
    P = lambda v: np.outer(v, v.conj())
    out = {}
    for n in range(1, 7):
        out["|%d>" % n] = P(E.fock_vec(n, d))
    out["even cat(1.5)"] = P(E.cat_vec(1.5, d, +1)); out["odd cat(1.5)"] = P(E.cat_vec(1.5, d, -1))
    out["even cat(1.5i)"] = P(E.cat_vec(1.5j, d, +1)); out["cat(1+1i,-)"] = P(E.cat_vec(1 + 1j, d, -1))
    for w in (0.1, 1e-2, 1e-3):
        out["(1-w)|2> + w thermal(0.5), w=%g" % w] = (1 - w) * P(E.fock_vec(2, d)) + w * E.thermal_rho(0.5, d)
        out["(1-w)cat(1.5i,+) + w thermal(0.5), w=%g" % w] = (1 - w) * P(E.cat_vec(1.5j, d, +1)) + w * E.thermal_rho(0.5, d)
    out["0.5 thermal(1) + 0.5 |3>"] = 0.5 * E.thermal_rho(1.0, d) + 0.5 * P(E.fock_vec(3, d))
    out["thermal(0.5)"] = E.thermal_rho(0.5, d)
    return out


def main():
    res = {"rows": []}
    worst_cut = -np.inf; worst_cl = -np.inf
    for name, rho in states().items():
        x, q, sv2, qxx, s2, w = fields(rho)
        row = {"state": name, "max_ratio_cut": -np.inf, "max_ratio_classical": -np.inf, "max_ratio_full_score_cut": -np.inf}
        for kind in ("eta", "gauss"):
          for xi in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
            for x0 in np.linspace(-3, 3, 61):
                y = (x - x0) / xi
                if kind == "eta":
                    m = np.abs(y) < 1
                    g = (1 - y[m] ** 2) ** 2
                else:
                    m = np.abs(y) < 9
                    g = np.exp(-y[m] ** 2 / 2)
                if not m.any():
                    continue
                lhs = w * np.sum(q[m] * g * sv2[m]); lhs_full = w * np.sum(q[m] * g * s2[m])
                Eg = w * np.sum(q[m] * g); Egxx = w * np.sum(g * qxx[m])
                rc = Eg + Egxx / 4; rcl = Eg + Egxx / 8
                if lhs_full > 1e-14 and rc > 0:
                    row["max_ratio_full_score_cut"] = max(row["max_ratio_full_score_cut"], lhs_full / rc)
                if lhs > 1e-14:
                    if lhs / rc > row["max_ratio_cut"]:
                        row["max_ratio_cut"] = lhs / rc; row["at_cut"] = [float(x0), xi, kind]
                    if rcl <= 0 or lhs / rcl > row["max_ratio_classical"]:
                        row["max_ratio_classical"] = (lhs / rcl) if rcl > 0 else float("inf"); row["at_classical"] = [float(x0), xi, kind]
        worst_cut = max(worst_cut, row["max_ratio_cut"]); worst_cl = max(worst_cl, row["max_ratio_classical"])
        res["rows"].append(row)
        print("%-44s max LHS/RHS: cut %.4f (x0 %.2f, xi %.2f, %s) | classical %.4f (x0 %.2f, xi %.2f, %s)" % (
            name, row["max_ratio_cut"], *row["at_cut"], row["max_ratio_classical"], *row["at_classical"]), flush=True)
    res["max_ratio_cut_form"] = worst_cut; res["max_ratio_classical_form"] = worst_cl
    pure = [r for r in res["rows"] if r["state"].startswith("|") or "cat(" in r["state"] and not r["state"].startswith("(1-w)")]
    res["full_score_cut_form_max"] = max(r["max_ratio_full_score_cut"] for r in res["rows"])
    res["full_score_cut_form_min_over_pure_states_of_max"] = min(r["max_ratio_full_score_cut"] for r in pure)
    res["power_check_tightened_by_10pct_broken"] = bool(res["full_score_cut_form_min_over_pure_states_of_max"] > 0.9)
    print("full score |s|^2 <= E[g] + E[g trW] (cut form before dropping s_w): max ratio %.6f; on pure states the max is %.6f (V = 0: equality)" % (
        res["full_score_cut_form_max"], res["full_score_cut_form_min_over_pure_states_of_max"]))
    print("power check: the version tightened by 10%% (ratio <= 0.9) is broken by every pure state: %s" % res["power_check_tightened_by_10pct_broken"])
    print("largest LHS/RHS: cut form %.4f (must be <= 1), classical form %.4f (> 1 means the Tweedie form fails at the cut)" % (worst_cut, worst_cl))
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), indent=1)
    ok = bool(worst_cut <= 1 and res["full_score_cut_form_max"] <= 1 + 1e-6 and res["power_check_tightened_by_10pct_broken"])
    print("CHECK check_T2", "PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
