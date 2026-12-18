#!/bin/zsh
set -eu
cd $BRAN_WORKSPACE
export PYTHONPYCACHEPREFIX=/private/tmp/bran-s4-cache
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_r7_clinical_s4.py
