#!/bin/bash
# Recomputes the moments of data/ into new/ (the wide mixtures from their stored moments) (about 10 minutes on one core); then compare with data/.
cd "$(dirname "$0")"; unset PYTHONSAFEPATH; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p new
for s in fam1_multifreq fam2_heights fam3_lattice fam3b_smeared_zeros fam6_adversarial fam6c_lattice_opt; do python3 $s.py new/$s.json > new/$s.log; done
python3 fam5_wide_mixtures.py wide_mixtures/moments.json new/fam5_wide_mixtures.json > new/fam5_wide_mixtures.log
