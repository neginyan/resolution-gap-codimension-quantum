#!/bin/bash
# ./run_all.sh            certificates (about 15 s) and the evaluation of the proved bounds (about 75 s)
# ./run_all.sh full       the same and the numerical checks of Sec. VI and Appendix F (about 7 minutes more on one core; times depend on the machine)
# Logs go to out/.  The exit status is non-zero if a claim fails.
set -u
unset PYTHONSAFEPATH                    # the scripts import helper modules from their own folder
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")" || exit 1
mkdir -p out; status=0
run () { d=$1; s=$2; shift 2; t0=$SECONDS; ( cd "$d" && python3 "$s.py" "$@" ) > "out/$s.log" 2>&1; r=$?
  if [ $r -eq 0 ] && ! grep -q FAILED "out/$s.log"; then echo "ok      $d/$s.py  ($((SECONDS-t0)) s)"; else echo "FAILED  $d/$s.py"; status=1; fi; }
run certify cert_landau ../out/cert_landau.json
run certify cert_bootstrap ../out/cert_bootstrap.json
run certify cert_a3b3
run certify cert_elementary
run certify cert_c0
run certify cert_c0_dec
run numerics table2 ../out/table2.json
run numerics upper_states ../out/upper_states.json
if [ "${1:-}" = full ]; then
  run numerics check_upper_states ../out/check_upper_states.json
  for s in check_T1 check_T2 check_heat_series check_preblur check_blurred_curvature check_entropy_rate check_logconvexity; do run numerics $s ../out/$s.json; done
fi
echo "overall status: $status"; exit $status
