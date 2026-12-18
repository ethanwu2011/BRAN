#!/bin/zsh
set -eu
cd $BRAN_WORKSPACE
export MPLCONFIGDIR=/private/tmp/bran-mpl-20260925
export LOKY_MAX_CPU_COUNT=2
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
exec >bran_community_function_d4_attempt1.safe.log 2>&1
printf 'BRAN D4 source qualification started\n'
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_community_function_d4.py --attempt 1
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_community_function_d4.py --attempt 1 --audit-only
printf 'BRAN D4 source qualification and independent audit finished\n'
