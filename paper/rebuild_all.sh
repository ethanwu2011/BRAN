#!/bin/zsh
# Rebuild every BRAN figure and run every check. Runs from any folder.
#
# A figure passes only when its build exits with status 0, its check exits
# with status 0 and the last line of the check output is exactly FAILURES 0.
# Anything else (a failed build, a missing script, a nonzero check status or
# any other last line, such as FAILURES 10) fails the figure, and the script
# then exits with status 1. Logs go to BRAN_LOG_DIR, by default
# $TMPDIR/bran_figure_logs.
#
# Usage
#   zsh rebuild_all.sh
#   PYTHON=/path/to/python BRAN_LOG_DIR=/path/to/logs zsh rebuild_all.sh
cd "$(dirname "$0")" || exit 2
PY="${PYTHON:-python3}"
LOGS="${BRAN_LOG_DIR:-${TMPDIR:-/tmp}/bran_figure_logs}"
FIGURES=(fig1 fig2 fig3 fig4 fig5 fig6 ed1 ed2 ed3 ed4)
PASS_LINE='^FAILURES 0$'
mkdir -p "$LOGS" || exit 2
[[ -x "$PY" ]] || { echo "python not found at $PY" >&2; exit 2; }

fail=0
summary=()
for d in $FIGURES; do
  b="$d/build_$d.py"
  c="$d/check_$d.py"
  if [[ ! -f "$b" || ! -f "$c" ]]; then
    echo "$d  MISSING $b or $c"
    summary+=("$d build or check script missing")
    fail=1
    continue
  fi
  if ! "$PY" "$b" > "$LOGS/build_$d.log" 2>&1; then
    echo "$d  BUILD FAILED, see $LOGS/build_$d.log"
    tail -5 "$LOGS/build_$d.log"
    summary+=("$d build failed")
    fail=1
    continue
  fi
  "$PY" "$c" > "$LOGS/check_$d.log" 2>&1
  check_status=$?
  last="$(tail -1 "$LOGS/check_$d.log")"
  echo "$d  $last"
  if [[ ! "$last" =~ $PASS_LINE ]]; then
    summary+=("$d check did not end with FAILURES 0, see $LOGS/check_$d.log")
    fail=1
  elif (( check_status != 0 )); then
    summary+=("$d check exited with status $check_status, see $LOGS/check_$d.log")
    fail=1
  fi
done

echo
if (( fail == 0 )); then
  echo "ALL ${#FIGURES} FIGURES BUILT AND CHECKED, FAILURES 0"
else
  printf '%s\n' "${summary[@]}"
  echo "SOME FIGURES FAILED"
fi
exit $fail
