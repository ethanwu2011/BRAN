#!/bin/zsh
set -Ceuo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONPYCACHEPREFIX=/private/tmp/bran-p1-cache
mkdir -p /private/tmp/bran-p1-cache
umask 077
log=/private/tmp/bran-r7-fixed-state-p1-attempt1.log
: > "$log"
exec $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_r7_fixed_state_p1.py --attempt 1 >> "$log" 2>&1
