#!/bin/zsh
set -u
P2=$BRAN_WORKSPACE/BRAN_NATMED_PHASE2_2026-10-05
LOG=$BRAN_WORKSPACE/BRAN_OVERNIGHT_2026-10-01/queue_status.log
LOCKF=/private/tmp/bran_retinal_extraction_v1.lock
PY=$BRAN_DATA_HOME/brset-oculomics/.venv/bin/python
umask 077
waitlock() { local free=0; while [ $free -lt 2 ]; do if lsof $LOCKF >/dev/null 2>&1; then free=0; else free=$((free+1)); fi; sleep 15; done; }
step() { local dir=$1 name=$2 cmd=$3; waitlock; echo "$(date -u +%FT%TZ) start $name" >> $LOG
  ( cd $dir && env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 zsh -c "$cmd" ); local rc=$?
  echo "$(date -u +%FT%TZ) end $name exit $rc" >> $LOG; }
step $P2/death_replication_9904 "dr99 parts R,H attempt 1" "$PY run_dr99.py --execute --attempt 1 --parts R,H --confirm-knhanes-source-scope > execute_attempt1.stdout.log 2>&1"
step $P2/knhanes_2024_grip_replication "k24 grip attempt 1" "$PY run_k24g.py --execute --attempt 1 --confirm-knhanes-source-scope > execute_attempt1.stdout.log 2>&1"
step $P2/official_test_r7/verify "official test verify attempt 1" "$PY run_verify.py --execute --attempt 1 > execute_attempt1.stdout.log 2>&1"
step $P2/official_test_r7/score "official test rehearsal attempt 1" "$PY run_score.py --rehearse --attempt 1 > rehearse_attempt1.stdout.log 2>&1"
echo "$(date -u +%FT%TZ) phase2 chain finished" >> $LOG
