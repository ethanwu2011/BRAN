#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MPLCONFIGDIR=/private/tmp/bran-mpl-20260925
cd $BRAN_WORKSPACE
exec $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_hirid_r7_h6_v2.py --attempt 2 "$@"
