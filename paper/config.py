"""Paths and external tools for rebuilding the BRAN paper figures from this repository.

The figure scripts were written in the author's workspace, where the source data
sit in a sibling folder and LibreOffice lives at a Homebrew path. The sync step
(paper/sync_patch.py) rewrites those references in the repository copies so they
read these settings from this module. The workspace originals are not edited.

Environment variables override the defaults.

    BRAN_SOURCE_DATA   folder of source data CSV files, default paper/source_data
    BRAN_FIGURE_OUT    folder for built .pptx, .pdf and .png files, default paper/output
    BRAN_RENDER        set to 0 to skip the LibreOffice PDF and PNG previews
    BRAN_SOFFICE       path to the LibreOffice soffice program
    BRAN_ARIAL         regular Arial (or metric-compatible) TrueType file
    BRAN_ARIAL_BOLD    bold Arial (or metric-compatible) TrueType file
    BRAN_BIORENDER_DIR folder of licensed BioRender cut-outs, default paper/icons/biorender. It holds
                       anatomy/ and people/ as the crop scripts icons/biorender/crop_anatomy.py and
                       crop_people.py write them. Figures 1 and 2 use the six anatomy cut-outs and
                       people/patient_chart.png, Extended Data Figure 4 the three cohort cut-outs
    BRAN_BIORENDER     set to 0 to build with the Font Awesome icons even when the cut-outs exist
    BRAN_WORKSPACE     the author's workspace, which holds the restricted aggregates. When set, the
                       Figure 1 check hashes the aggregate its table names instead of using the
                       hash recorded at sync

The manuscript figures use Font Awesome icons. When licensed BioRender
cut-outs are present, the build and check scripts place BioRender artwork in
Figures 1, 2 and 4 and Extended Data Figure 4 instead, and compose_final.py
carries the same icons into the composed set. The repository does not
distribute that artwork. Set BRAN_BIORENDER=0 to keep the Font Awesome icons.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

PAPER = Path(__file__).resolve().parent
SOURCE_DATA = Path(os.environ.get("BRAN_SOURCE_DATA") or PAPER / "source_data").resolve()
FIGURE_OUT = Path(os.environ.get("BRAN_FIGURE_OUT") or PAPER / "output").resolve()
FIGURE_1_FACTS = PAPER / "fig1" / "FACTS.md"
SYNC_MANIFEST = PAPER / "SYNC_MANIFEST.json"
WORKSPACE = os.environ.get("BRAN_WORKSPACE")

# Label widths are measured with Arial. Liberation Sans has the same advance
# widths, so it gives the same layout on Linux where Arial is not installed.
_ARIAL = {
    False: [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ],
    True: [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ],
}


def arial_path(bold: bool = False) -> str:
    """Return the first available Arial or Liberation Sans file."""
    override = os.environ.get("BRAN_ARIAL_BOLD" if bold else "BRAN_ARIAL")
    candidates = ([override] if override else []) + _ARIAL[bool(bold)]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "No Arial or Liberation Sans font file was found. Install Arial or the "
        "Liberation fonts, or set BRAN_ARIAL and BRAN_ARIAL_BOLD."
    )


def _find_soffice() -> str | None:
    override = os.environ.get("BRAN_SOFFICE")
    if override:
        return override if Path(override).is_file() else None
    for name in ("soffice", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in ("/opt/homebrew/bin/soffice", "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if Path(candidate).is_file():
            return candidate
    return None


SOFFICE = _find_soffice()
PDFTOPPM = shutil.which("pdftoppm")
PDFIMAGES = shutil.which("pdfimages")

# BioRender library artwork is licensed to the author and is not part of the
# repository. Git ignores the folders that hold the cut-outs.
# - anatomy/ holds six cut-outs made by icons/biorender/crop_anatomy.py from an
#   export of the BioRender Team template "Icon Pack - Anatomy, Physiology and
#   Medicine". Figure 1 uses the blood tube and the eye, Figure 2 all six.
# - people/ holds four cut-outs made by icons/biorender/crop_people.py. The
#   patient chart for Figure 1 and the HiRID and INSPIRE cohort icons for
#   Extended Data Figure 4a come from an export of the BioRender Team template
#   "Icon Pack - Patient", the KNHANES cohort icon from the author's "Icon
#   Pack - Human Icons".
BIORENDER_DIR = Path(os.environ.get("BRAN_BIORENDER_DIR") or PAPER / "icons" / "biorender").resolve()
BIORENDER_ANATOMY = BIORENDER_DIR / "anatomy"
BIORENDER_PEOPLE = BIORENDER_DIR / "people"
BIORENDER_FILES = ("blood_tube.png", "brain_lateral.png", "eye.png", "heart.png", "kidney.png", "lungs.png")
BIORENDER_CHART_FILES = ("patient_chart.png",)
BIORENDER_PEOPLE_FILES = ("hirid_icu_ventilator.png", "inspire_patient_iv.png", "knhanes_survey_clipboard.png")
# The set of Figures 1 and 2, as paths relative to BIORENDER_DIR.
BIORENDER_FIGURE_SET = tuple(f"anatomy/{name}" for name in BIORENDER_FILES) + tuple(
    f"people/{name}" for name in BIORENDER_CHART_FILES)
# The set of Extended Data Figure 4.
BIORENDER_PEOPLE_SET = tuple(f"people/{name}" for name in BIORENDER_PEOPLE_FILES)


def _complete_set(names: tuple[str, ...]) -> bool:
    """True when every file of a cut-out set is present and BRAN_BIORENDER is not 0.

    names are paths relative to BIORENDER_DIR. With none present the figure
    uses Font Awesome icons. A partial set stops the build, so a figure never
    mixes the two icon sets by accident.
    """
    if os.environ.get("BRAN_BIORENDER", "1") == "0":
        return False
    loose = BIORENDER_FILES + BIORENDER_CHART_FILES + BIORENDER_PEOPLE_FILES
    if any((BIORENDER_DIR / name).is_file() for name in loose):
        raise FileNotFoundError(
            f"{BIORENDER_DIR} holds cut-out files directly. BRAN_BIORENDER_DIR names the folder that holds "
            "the anatomy and people folders written by the crop scripts, not one of those folders."
        )
    present = [name for name in names if (BIORENDER_DIR / name).is_file()]
    if not present:
        return False
    missing = sorted(set(names) - set(present))
    if missing:
        raise FileNotFoundError(
            f"{BIORENDER_DIR} holds some BioRender cut-outs of this set but not {', '.join(missing)}. "
            "Add the missing files (crop_anatomy.py and crop_people.py write them), remove the cut-outs, "
            "or set BRAN_BIORENDER=0 to use Font Awesome icons."
        )
    return True


def biorender_icons() -> bool:
    """True when the cut-outs of Figures 1 and 2 are present and not switched off.

    The set is the six anatomy cut-outs and people/patient_chart.png. Figure 1
    places the blood tube, eye and patient chart, and Figure 2 the six anatomy
    cut-outs. Without them both figures carry the Font Awesome icons that the
    pictures replaced.
    """
    return _complete_set(BIORENDER_FIGURE_SET)


def biorender_people_icons() -> bool:
    """True when the three cohort cut-outs of Extended Data Figure 4 are present and not switched off.

    The Extended Data Figure 4 build and check apply the same rule themselves,
    reading the cut-outs from BIORENDER_PEOPLE.
    """
    return _complete_set(BIORENDER_PEOPLE_SET)


def _aggregate_record(source_file: str) -> dict | None:
    manifest = json.loads(SYNC_MANIFEST.read_text(encoding="utf-8"))
    for record in manifest.get("aggregate_sources", []):
        if record["source_file"] == source_file:
            return record
    return None


def aggregate_file(source_file: str) -> Path | None:
    """Path of a restricted aggregate in the author's workspace, or None when BRAN_WORKSPACE is unset.

    The aggregates are not in the repository. The sync records where each one
    sits in the workspace (aggregate_sources in SYNC_MANIFEST.json).
    """
    if not WORKSPACE:
        return None
    record = _aggregate_record(source_file)
    relative = record.get("workspace_path", source_file) if record else source_file
    return Path(WORKSPACE).expanduser() / relative


def sync_verified_sha256(source_file: str) -> str | None:
    """SHA-256 of a restricted aggregate as the sync verified it in the workspace, or None."""
    record = _aggregate_record(source_file)
    if record is None or not record.get("verified_at_sync"):
        return None
    return record["sha256"]


def render_enabled() -> bool:
    """True when LibreOffice, pdftoppm and pdfimages can draw and check the PDF and PNG previews."""
    if os.environ.get("BRAN_RENDER", "1") == "0":
        return False
    return SOFFICE is not None and PDFTOPPM is not None and PDFIMAGES is not None


if __name__ == "__main__":
    print(f"source data     {SOURCE_DATA}")
    print(f"figure output   {FIGURE_OUT}")
    print(f"arial           {arial_path(False)}")
    print(f"arial bold      {arial_path(True)}")
    print(f"rsvg-convert    {shutil.which('rsvg-convert')}")
    print(f"soffice         {SOFFICE}")
    print(f"pdftoppm        {PDFTOPPM}")
    print(f"pdfimages       {PDFIMAGES}")
    print(f"render previews {render_enabled()}")
    print(f"aggregate hashes {'checked in the workspace ' + WORKSPACE if WORKSPACE else 'checked against the record verified at sync (BRAN_WORKSPACE unset)'}")
    print(f"figure 1 and 2 icons {'BioRender cut-outs in ' + str(BIORENDER_DIR) if biorender_icons() else 'Font Awesome (no BioRender cut-outs found)'}")
    print(f"extended data figure 4 cohort icons {'BioRender cut-outs in ' + str(BIORENDER_PEOPLE) if biorender_people_icons() else 'Font Awesome (no BioRender cut-outs found)'}")
