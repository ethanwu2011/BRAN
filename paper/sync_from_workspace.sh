#!/usr/bin/env bash
# Copy the current BRAN figure code, the script that composes the submission
# figure set, figure facts, Font Awesome icons, aggregate source
# data, the extract scripts and the released number ledgers of the manuscript
# from the author's workspace into this folder, patch the copies to use
# repository paths, and scan the result.
#
# BioRender artwork is licensed to the author and is never copied. Only the
# crop scripts icons/biorender/crop_anatomy.py and crop_people.py are copied.
# Licensed cut-outs and exports that a maintainer keeps in
# paper/icons/biorender/anatomy, people or exports are left in place, and Git
# ignores them.
#
# For maintainers only. A public clone already holds the synced files. The
# script reads the workspace originals and does not modify them.
#
# Usage
#   BRAN_WORKSPACE=/path/to/workspace bash paper/sync_from_workspace.sh
set -euo pipefail

PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${BRAN_WORKSPACE:?set BRAN_WORKSPACE to the workspace folder}"
PPT="$WS/BRAN_FIGURES_PPT_2026-12-12"
FINAL="$WS/BRAN_FIGURES_FINAL_2026-12-12"
FACTS="$WS/BRAN_FIGURE_1_2026-12-12/FACTS.md"
PY="${PYTHON:-python3}"
FIGURES=(fig1 fig2 fig3 fig4 fig5 fig6 ed1 ed2 ed3 ed4)
# Number ledgers of the manuscript versions that a release documents. Ledgers of
# intermediate drafts stay in the workspace.
LEDGERS=(text_numbers text_numbers_V3.3 text_numbers_V3.4 text_numbers_V3.5 text_numbers_V3.6 text_numbers_V3.14 text_numbers_V3.15 text_numbers_V3.16 text_numbers_V3.17 text_numbers_V3.18 text_numbers_V3.19 text_numbers_V3.20 text_numbers_V3.21 text_numbers_V3.28 text_numbers_V3.33)

for required in "$PPT/bran_pptx.py" "$PPT/rebuild_all.sh" "$PPT/compose_final.py" "$PPT/combine_figures_deck.py" "$PPT/icons/svg" "$PPT/icons/biorender/crop_anatomy.py" \
                "$PPT/icons/biorender/crop_people.py" \
                "$PPT/icons/FONT_AWESOME_LICENSE.txt" "$PPT/palette" "$FINAL/source_data" "$FINAL/extract" \
                "$FINAL/ledger/build_ledger.py" "$FINAL/ledger/sentence_aliases.json" "$FACTS"; do
  [[ -e "$required" ]] || { echo "missing in workspace $required" >&2; exit 1; }
done

# Report figure folders in the workspace that this release does not build.
for dir in "$PPT"/fig* "$PPT"/ed*; do
  [[ -d "$dir" ]] || continue
  name="$(basename "$dir")"
  [[ " ${FIGURES[*]} " == *" $name "* ]] || echo "note, workspace folder $name is not part of the ten released figures" >&2
done

# Remove the previous copies so files deleted in the workspace disappear here too.
# Only synced paths are removed. Repository-authored files and local BioRender
# cut-outs stay.
for name in "${FIGURES[@]}" palette icons/svg source_data extract ledger; do
  rm -rf "${PAPER:?}/$name"
done
rm -f "$PAPER/bran_pptx.py" "$PAPER/rebuild_all.sh" "$PAPER/compose_final.py" "$PAPER/combine_figures_deck.py" \
      "$PAPER/SYNC_MANIFEST.json" \
      "$PAPER/icons/FONT_AWESOME_LICENSE.txt" "$PAPER/icons/biorender/crop_anatomy.py" \
      "$PAPER/icons/biorender/crop_people.py"

cp "$PPT/bran_pptx.py" "$PPT/rebuild_all.sh" "$PPT/compose_final.py" "$PPT/combine_figures_deck.py" "$PAPER/"

for name in "${FIGURES[@]}"; do
  mkdir -p "$PAPER/$name"
  [[ -f "$PPT/$name/build_$name.py" && -f "$PPT/$name/check_$name.py" ]] \
    || { echo "missing build_$name.py or check_$name.py in the workspace" >&2; exit 1; }
  cp "$PPT/$name"/build_*.py "$PPT/$name"/check_*.py "$PAPER/$name/"
done
cp "$FACTS" "$PAPER/fig1/FACTS.md"

mkdir -p "$PAPER/palette" "$PAPER/icons/svg" "$PAPER/icons/biorender" "$PAPER/source_data" "$PAPER/extract" "$PAPER/ledger"
cp "$PPT"/palette/*.py "$PAPER/palette/"
cp "$PPT/icons/FONT_AWESOME_LICENSE.txt" "$PAPER/icons/"
cp "$PPT"/icons/svg/*.svg "$PAPER/icons/svg/"
cp "$PPT/icons/biorender/crop_anatomy.py" "$PPT/icons/biorender/crop_people.py" "$PAPER/icons/biorender/"
cp "$FINAL"/source_data/*.csv "$PAPER/source_data/"
cp "$FINAL"/extract/*.py "$PAPER/extract/"
cp "$FINAL"/ledger/*.py "$FINAL/ledger/sentence_aliases.json" "$PAPER/ledger/"
for ledger in "${LEDGERS[@]}"; do
  [[ -f "$FINAL/ledger/$ledger.csv" ]] || { echo "missing ledger $ledger.csv in the workspace" >&2; exit 1; }
  cp "$FINAL/ledger/$ledger.csv" "$PAPER/ledger/"
  if [[ -f "$FINAL/ledger/$ledger.log" ]]; then cp "$FINAL/ledger/$ledger.log" "$PAPER/ledger/"; fi
done
chmod 644 "$PAPER/rebuild_all.sh"

"$PY" "$PAPER/sync_patch.py" --workspace "$WS"
"$PY" "$PAPER/privacy_scan.py"
echo "sync complete. Run bash paper/rebuild_figures.sh to build and check the figures."
