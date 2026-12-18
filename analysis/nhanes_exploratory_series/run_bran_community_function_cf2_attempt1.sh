#!/bin/zsh
set -eu
umask 077
cd $BRAN_WORKSPACE
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
PYTHON=$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python
LOG=$BRAN_WORKSPACE/bran_community_function_cf2_attempt1.safe.log
if [[ -e "$LOG" ]]; then
  exit 1
fi
"$PYTHON" run_bran_community_function_cf2.py > "$LOG" 2>&1
"$PYTHON" run_bran_community_function_cf2.py --audit >> "$LOG" 2>&1
