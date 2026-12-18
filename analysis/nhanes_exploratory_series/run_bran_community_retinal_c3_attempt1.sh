#!/bin/zsh
set -eu
cd $BRAN_WORKSPACE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_community_retinal_c3.py --attempt 1
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_community_retinal_c3.py --attempt 1 --audit-only
