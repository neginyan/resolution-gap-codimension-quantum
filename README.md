# How closely can the entropy of a quantum state follow the stretching of the flow?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25628784.svg)](https://doi.org/10.5281/zenodo.25628784)
[![verify](https://github.com/neginyan/resolution-gap-codimension-quantum/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/resolution-gap-codimension-quantum/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Certificates and numerical checks for the paper

> Taishi Namba, *The codimension of the set of maximal strain decides how closely Gaussian coarse-graining of every quantum state can approach the maximal strain rate* (2026), doi:[`10.5281/zenodo.25628784`](https://doi.org/10.5281/zenodo.25628784).

**The result.** Look at a quantum state through its Husimi function, the finest isotropic Gaussian blur of phase space that is a probability density for every state. Per unit of Fisher information, at small resolution σ its entropy (the Wehrl entropy) can neither grow nor fall as fast as the classical flow stretches phase space. For every state with a bounded position variance the smallest shortfall, divided by the resolution σ, has an order that is decided by one number: the codimension *k* of the set on which the strain rate is maximal.

| *k* | 1 | 2 | 3 or more |
|---|---|---|---|
| order of the smallest gap | 1/√(ln(1/σ)) | 1/√(ln ln(1/σ)) | constant |

**What can be checked here.** The proofs are analytic and are in the paper. They use a few numerical constants, which `certify/` proves in exact rational or interval arithmetic. `numerics/` evaluates the proved bounds (the tables of the paper) and tests individual inequalities on families of states; no proof depends on it.

**Run it.**

```bash
pip install -r requirements.txt
bash run_all.sh          # certificates and evaluation of the bounds: about 2 minutes
bash run_all.sh full     # the same and all numerical checks: about 9 minutes
```

Each script can also be run by itself, from any folder (`python3 certify/cert_bootstrap.py`); the name of an output file is an optional argument.
`run_all.sh` prints `ok` or `FAILED` for each script; the exit status is non-zero if anything fails. Logs and JSON files go to `out/`; the logs of a full run are stored in `results/`. All times are for one core and depend on the machine (a slower one took about twice as long; most of it is `check_logconvexity.py`).

## `certify/`: constants on which the proofs depend (Table III)

| Script | Certifies | Used in | Time |
|---|---|---|---|
| `cert_landau.py` | ℳ₁ ≤ 4.0362 (Riesz mass of the first Landau level), ψ(1) ≤ 3.0362; u_jl ≤ 4·2ⁿ√(n!) for n ≤ 14; k̄₃₀ ≤ 2.004667, k̄₂₁ ≤ 0.667334; R₄(1/10) ≤ 0.0883 | Theorems C4, C7, Lemma E3, Theorem E6 | 5 s |
| `cert_bootstrap.py` | c_{≥3} ≤ 0.0123466; the constants 25.31, 27.31, 28.31 and the limit 18.32, by comparing intervals with exact rational numbers | Proposition C12, Theorem C13 (Theorem 7) | 8 s |
| `cert_a3b3.py` | a₃ ≤ 0.11689, b₃ ≤ 0.05008 | Theorem E4 | < 1 s |
| `cert_elementary.py` | c_o ≤ 5, c_s ≤ 3; 0.888; 0.325; the induction step n ≥ 15; the tail coefficient 10000 + 85 = 10085; the error sums of the upper bound | Lemma B6, Corollary D2, Theorem D13, Lemma E3, Propositions E7 and F5 | < 1 s |
| `cert_c0.py`, `cert_c0_dec.py` | c₀ ≥ 0.150 (V_a) and 0.082 (V_b), by two programs written separately | condition (P) for the test potentials | 1 s, 2 s |

Every script contains a power check: a stronger inequality that is false, or out of reach of the method, must be rejected.
Helper modules: `iv.py`, `cert_dec.py` (interval arithmetic), `potentials.py` (used by a self-test).

## `numerics/`: evaluation of proved formulas

| Script | Computes | In the paper | Time |
|---|---|---|---|
| `table2.py` (with `bounds.py`) | the explicit lower bounds, the remainder factor, the thresholds and all constants of the test potentials | Tables II and IV, Secs. III and VI | 14 s |
| `upper_states.py` | the explicit upper bound of Proposition F5 for coherent mixtures, its ratio to the lower bound, its approach to the constant c₂⁺ of Theorem F1 | Sec. VI | 60 s |

## `numerics/`: checks on families of states (`full`)

| Script | Checks | Time |
|---|---|---|
| `check_upper_states.py` | Lemma F4 and Propositions F3 and F5 by direct integration | 4 s |
| `check_T1.py` | Theorem 7(b) on 800 one-mode states (stored moments; see below) | < 1 s |
| `check_T2.py` | Proposition 8, with equality for pure states | 110 s |
| `check_heat_series.py` | Theorem 7(a) and Lemma C8 against a direct convolution | 1 s |
| `check_preblur.py` | Lemma 10(b), Lemma D3(b) and the information kept by the pre-blur, on two-mode states | 35 s |
| `check_blurred_curvature.py` | Lemma D3(a) | 6 s |
| `check_entropy_rate.py` | Proposition A4(b), dS_W/dt = −N: time differences of the Wehrl entropy of the evolved state against the two-point formula, for states with zeros, with slow tails, mixtures and two modes; five wrong versions of N must fail | 45 s |
| `check_logconvexity.py` | Theorem D4 and Corollary D7 | 170 s |

Each check also tries deliberately wrong versions, which must fail.
`numerics/t1_states/` holds the stored moments of the 800 states and the programs that computed them (`run.sh`, about 15 minutes).
Theorem, lemma and table numbers are those of the paper.

## Use of AI assistants

This work used AI assistants: Anthropic Claude, Google Gemini and OpenAI ChatGPT.
Their roles are described in the acknowledgments of the paper.

## License

MIT (see `LICENSE`).
