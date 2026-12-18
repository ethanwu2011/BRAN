#!/usr/bin/env bash
# Build the ten BRAN figure panels as editable PowerPoint slides from the
# source data tables in paper/source_data, then run the check script of each
# panel build. Each check reopens the .pptx, reads every chart series and
# printed number back, compares them with the tables and must end with
# FAILURES 0. When all ten pass, compose_final.py composes the five main
# figures and four Extended Data figures of the manuscript from the panel
# builds into $BRAN_FIGURE_OUT/final. It copies shapes, charts and
# workbooks without redrawing them and asserts that each copy is exact. The ten
# panel builds stay in $BRAN_FIGURE_OUT as intermediate files.
#
# PDF and PNG previews are rendered through LibreOffice only when soffice and
# pdftoppm are installed. Set BRAN_RENDER=0 to skip them.
#
# Usage
#   bash paper/rebuild_figures.sh
#   PYTHON=/path/to/python BRAN_FIGURE_OUT=/tmp/bran-figures bash paper/rebuild_figures.sh
set -uo pipefail

PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
FIGURES=(fig1 fig2 fig3 fig4 fig5 fig6 ed1 ed2 ed3 ed4)
export BRAN_FIGURE_OUT="${BRAN_FIGURE_OUT:-$PAPER/output}"
export PYTHONDONTWRITEBYTECODE=1
LOGS="$BRAN_FIGURE_OUT/logs"
mkdir -p "$LOGS"

echo "python  $("$PY" -c 'import sys; print(sys.version.split()[0], sys.executable)')"
if ! "$PY" -c 'import pptx, pandas, numpy, lxml, xlsxwriter, PIL, openpyxl' 2>/dev/null; then
  echo "missing Python packages. Install them with" >&2
  echo "  $PY -m pip install -r $PAPER/requirements-figures.txt" >&2
  exit 2
fi
if ! command -v rsvg-convert >/dev/null 2>&1; then
  echo "rsvg-convert (librsvg) is required to embed the Font Awesome icons" >&2
  exit 2
fi
(cd "$PAPER" && "$PY" config.py) || exit 2

echo
echo "integrity and privacy"
"$PY" "$PAPER/sync_patch.py" --verify || exit 3
"$PY" "$PAPER/privacy_scan.py" || exit 3

echo
fail=0
summary=()
for name in "${FIGURES[@]}"; do
  build="$PAPER/$name/build_$name.py"
  check="$PAPER/$name/check_$name.py"
  if ! "$PY" "$build" >"$LOGS/build_$name.log" 2>&1; then
    echo "$name  BUILD FAILED, see $LOGS/build_$name.log"
    tail -5 "$LOGS/build_$name.log"
    summary+=("$name build failed")
    fail=1
    continue
  fi
  "$PY" "$check" >"$LOGS/check_$name.log" 2>&1
  status=$?
  last="$(tail -1 "$LOGS/check_$name.log")"
  echo "$name  $last"
  if [[ ! "$last" =~ (^|[^0-9])FAILURES\ 0[[:space:]]*$ ]]; then
    summary+=("$name check did not end with FAILURES 0, see $LOGS/check_$name.log")
    fail=1
  elif [[ $status -ne 0 ]]; then
    summary+=("$name check exited with status $status")
    fail=1
  fi
done

echo
FINAL="$BRAN_FIGURE_OUT/final"
if [[ $fail -eq 0 ]]; then
  echo "composing the manuscript figures from the panel builds"
  if "$PY" "$PAPER/compose_final.py" >"$LOGS/compose_final.log" 2>&1; then
    sed 's/^/  /' "$LOGS/compose_final.log"
    count="$(find "$FINAL" -maxdepth 1 -name '*.pptx' | wc -l | tr -d ' ')"
    if [[ "$count" != 9 ]]; then
      summary+=("compose_final.py wrote $count .pptx files, expected 9")
      fail=1
    fi
  else
    echo "  COMPOSE FAILED, see $LOGS/compose_final.log"
    tail -5 "$LOGS/compose_final.log"
    summary+=("compose_final.py failed")
    fail=1
  fi
  echo
fi

echo "panel builds (intermediate) in $BRAN_FIGURE_OUT"
if [[ $fail -eq 0 ]]; then
  echo "manuscript figures (Figures 1 to 5, Extended Data Figures 1 to 4) in $FINAL"
  echo "ALL ${#FIGURES[@]} FIGURES BUILT AND CHECKED, FAILURES 0, FINAL SET COMPOSED"
else
  printf '%s\n' "${summary[@]}"
  echo "SOME FIGURES FAILED"
fi
exit $fail
