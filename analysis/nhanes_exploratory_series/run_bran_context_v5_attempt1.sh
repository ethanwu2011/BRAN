#!/bin/zsh
set -euo pipefail
umask 077
cd $BRAN_WORKSPACE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in diagnostic pilot fit evaluate; do
  $BRAN_DATA_HOME/brset-oculomics/.venv/bin/python run_bran_context_preservation_v5.py --stage "$stage" --attempt 1
done
