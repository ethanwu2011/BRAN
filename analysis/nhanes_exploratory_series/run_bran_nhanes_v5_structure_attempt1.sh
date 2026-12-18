#!/bin/bash
set -euo pipefail
umask 077
cd $BRAN_WORKSPACE
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec /usr/bin/caffeinate -i $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_nhanes_v5_structure.py --attempt 1
