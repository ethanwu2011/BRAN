#!/bin/zsh
set -eu
cd $BRAN_WORKSPACE
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
umask 077
exec $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_matched_screening_v1.py --run --protocol-sha256 2b37788135cc2b9fbd351430b031285bfa0ee130bb1557839147f21574da44d7 > BRAN_MATCHED_SCREENING_V1.safe.log 2>&1
