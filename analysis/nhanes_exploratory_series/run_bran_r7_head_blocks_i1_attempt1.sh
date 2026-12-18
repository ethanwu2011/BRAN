#!/bin/zsh
set -eu
cd $BRAN_WORKSPACE
export PYTHONPYCACHEPREFIX=/private/tmp/bran-i1-cache
export MPLCONFIGDIR=/private/tmp/bran-mpl-20260925
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
exec > bran_r7_head_blocks_i1_attempt1.safe.log 2>&1
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_r7_head_blocks_i1.py --attempt 1
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_r7_head_blocks_i1.py --attempt 1 --audit
