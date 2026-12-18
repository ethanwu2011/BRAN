#!/bin/zsh
# Short runs first. Each step waits for a free heavy-job lock, then the runner takes it itself.
set -u
OVN=$BRAN_WORKSPACE/BRAN_OVERNIGHT_2026-10-01
PUSH=$BRAN_WORKSPACE/BRAN_NATMED_PUSH_2026-10-02
LOG=$OVN/queue_status.log
LOCKF=/private/tmp/bran_retinal_extraction_v1.lock
PY=$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python
umask 077
waitlock() { local free=0; while [ $free -lt 2 ]; do if lsof $LOCKF >/dev/null 2>&1; then free=0; else free=$((free+1)); fi; sleep 15; done; }
step() { local dir=$1 name=$2 cmd=$3; waitlock; echo "$(date -u +%FT%TZ) start $name" >> $LOG
  ( cd $dir && env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 zsh -c "$cmd" ); local rc=$?
  echo "$(date -u +%FT%TZ) end $name exit $rc" >> $LOG; }
step $OVN/discovery_retina_taught_axis/phenoage_amendment1 "phenoage_amendment1 attempt 2b" "$PY run_pa1.py --execute --attempt 2 --crp-dir $BRAN_DATA_HOME/nhanes-uv/raw/crp_amendment1 > execute_attempt2b.stdout.log 2>&1"
step $PUSH/fig4_low_hb_clinical_use "fig4_low_hb attempt 1" "$PY run.py --execute --attempt 1 > execute_attempt1b.stdout.log 2>&1"
step $PUSH/fig6_discovery_expansion "f6x parts B,C attempt 1" "$PY run_f6x.py --execute --attempt 1 --parts B,C > execute_attempt1.stdout.log 2>&1"
step $OVN/native_vs_fm "native_vs_fm attempt 3" "$PY run_native_vs_fm.py --execute --attempt 3 > execute_attempt3.stdout.log 2>&1"
step $PUSH/eye_loss_diagnostic "eye_loss attempt 1" "$PY run_eye_loss.py --execute --attempt 1 > execute_attempt1.stdout.log 2>&1"
echo "$(date -u +%FT%TZ) push queue v2 finished" >> $LOG
