#!/bin/zsh
set -eu
umask 077
cd $BRAN_WORKSPACE
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
exec >bran_hirid_interval_h7_attempt1.safe.log 2>&1
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_hirid_interval_h7.py
$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_hirid_interval_h7.py --replay
