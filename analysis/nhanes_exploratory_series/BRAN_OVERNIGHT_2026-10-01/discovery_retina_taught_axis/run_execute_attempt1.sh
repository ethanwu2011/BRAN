#!/bin/sh
# Runs the D2R analysis on real data (attempt 1). Writes aggregate outputs only.
set -eu
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/bran-mpl-d2r-20261001
cd $BRAN_WORKSPACE/BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis
exec $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run.py --execute --attempt 1 --image-quality-mode acquisition_proxy "$@"
