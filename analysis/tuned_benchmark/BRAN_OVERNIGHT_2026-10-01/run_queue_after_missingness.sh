#!/bin/zsh
# Sequential run queue. Each runner takes the shared heavy-job lock itself and writes only
# aggregate.json, report.md and protocol.json. A failed runner is logged and the queue continues.
set -u
ROOT=$BRAN_WORKSPACE/BRAN_OVERNIGHT_2026-10-01
PY=$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python
LOG=$ROOT/queue_status.log
WAIT_PID=${1:-}

if [[ -n "$WAIT_PID" ]]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
fi

run_step() {
  local name=$1; shift
  echo "$(date -u +%FT%TZ) start $name" >> $LOG
  ( cd $ROOT/$name && umask 077 && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "$@" > execute_queue.stdout.log 2>&1 )
  local rc=$?
  echo "$(date -u +%FT%TZ) end $name exit $rc" >> $LOG
  return $rc
}

run_step discovery_retina_taught_axis ./run_execute_attempt1.sh
run_step discovery_recovery_deficit $PY run.py --execute --attempt 1 || \
  run_step discovery_recovery_deficit $PY run.py --execute --attempt 2 --allow-missing-icu-context
run_step tuned_benchmark $PY run.py --execute --attempt 1
run_step undiagnosed_detection $PY run.py --execute --attempt 1
run_step knhanes_modalities $PY run.py --execute --attempt 1 --confirm-source-scope
echo "$(date -u +%FT%TZ) queue finished" >> $LOG
