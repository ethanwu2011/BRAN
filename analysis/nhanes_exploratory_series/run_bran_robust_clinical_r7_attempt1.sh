#!/bin/zsh
set -euo pipefail
umask 077
cd $BRAN_WORKSPACE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPYCACHEPREFIX=/private/tmp/bran-r7-cache
case "${1:-pilot}" in
  pilot|fit)
    $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_robust_clinical_r7.py --stage "${1:-pilot}" --attempt 1
    ;;
  native|historical)
    $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_robust_clinical_evaluation_r7.py --stage "$1" --attempt 1 --fit-attempt 1
    ;;
  *) exit 2 ;;
esac
