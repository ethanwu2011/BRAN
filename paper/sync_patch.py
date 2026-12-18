"""Patch the synced figure code so it runs from this repository, and record what was copied.

paper/sync_from_workspace.sh copies files from the author's workspace into
paper/ and then runs this script. The copies are hashed first, and each hash is
compared with the workspace file so a file that changed during the copy stops
the sync. Then the figure scripts and the shared toolkit are patched so they
read source data, write figures and find LibreOffice and fonts through
paper/config.py. Every patch is asserted to apply the expected number of
times, so a workspace change that breaks a patch stops the sync instead of
passing silently. Last, SYNC_MANIFEST.json records each file, its workspace
origin, the hash of the original, the hash of the repository copy and the
patches applied.

Figures 1 and 2 and Extended Data Figure 4 place BioRender library artwork in
the workspace. That artwork is licensed to the author and is never copied
here. Only the two crop scripts are copied, as code. ICON_FALLBACK patches the
six scripts that use the artwork. The Figure 1 and 2 scripts read the
cut-outs through config.BIORENDER_DIR when config.biorender_icons() is True
and otherwise draw the Font Awesome icon that each BioRender picture replaced.
In Figure 1 the blood tube, eye and patient chart replace the vial, image and
stethoscope icons. In Figure 2 the eye and blood tube of panel a replace the
image and vial icons, and the organ pictures replace the family icons. In Figure 4
(build folder fig5) the eye of panel a replaces the image icon of the retinal
input. Every fallback line, and every Figure 1 line that draws one of the three icons, is
asserted to appear verbatim in the archived Font Awesome version of the same
script in the workspace (FALLBACK_ARCHIVE). The Extended Data Figure 4 build
and check carry their own Font Awesome fallback, so the patch only routes
their cut-out folder through config.BIORENDER_PEOPLE. NATIVE_FALLBACK lists the
lines of that fallback, and each must appear exactly once, so a workspace
change that drops the fallback stops the sync.

compose_final.py composes the five main and four Extended Data figures of the
manuscript from the ten panel builds, and combine_figures_deck.py combines
figures into one deck. COMPOSE_PATCH makes
both read and write the built figures in config.FIGURE_OUT instead of the
script folder and makes the LibreOffice previews of the composed set optional,
as they are for the panel builds.

Many source data tables name the restricted aggregate behind each row in
source_file and record its SHA-256 in source_sha256. The aggregates stay in
the workspace. At sync time every such pair is resolved in the workspace and
hashed, each source_file must carry one hash across all tables, and the hash
must equal the file. SYNC_MANIFEST.json lists the verified pairs under
aggregate_sources. The Figure 1 check compares its table against the
aggregate itself when BRAN_WORKSPACE points to the workspace, and otherwise
against that record (AGGREGATE_HASH_PATCH).

The number ledger of the manuscript (ledger/) is copied as provenance. Its
log names the absolute workspace folder, which the copy replaces with
<workspace>.

fig1/FACTS.md is the design fact sheet that the Figure 1 build and check
parse. FACTS_PATCH removes from the repository copy a drafting instruction at
its top and an earlier legend draft at its end, and it names fold 0 as the
training stage of the counts, as the manuscript legend and
fig1a_training_sources.csv do. None of these lines is parsed, and each patch
must apply exactly once.

With --verify the script only checks the repository copies against
SYNC_MANIFEST.json and reports files that are missing, changed or unlisted,
and tables whose source_sha256 the manifest does not record. It reads no
workspace file in that mode.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
MANIFEST = PAPER / "SYNC_MANIFEST.json"

FIGURES = ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "ed1", "ed2", "ed3", "ed4"]
PPT = "BRAN_FIGURES_PPT_2026-12-12"
FINAL = "BRAN_FIGURES_FINAL_2026-12-12"
FACTS = "BRAN_FIGURE_1_2026-12-12"
SYNCED_DIRS = FIGURES + ["palette", "icons", "source_data", "extract", "ledger"]
# Folder of the intermediate files that some source_file columns name by file name only.
FINAL_AGGREGATES = f"{FINAL}/aggregates"
SYNCED_FILES = ["bran_pptx.py", "rebuild_all.sh", "compose_final.py", "combine_figures_deck.py"]
COMPOSE_SCRIPTS = ["compose_final.py", "combine_figures_deck.py"]
# Licensed BioRender exports and cut-outs a maintainer may keep locally. They are
# never synced, listed or committed. paper/.gitignore ignores both folders.
LOCAL_ONLY = [Path("icons/biorender/anatomy"), Path("icons/biorender/exports"), Path("icons/biorender/people")]

TAG = "  # repo patch, see paper/sync_patch.py"
HERE_LINE = "HERE = Path(__file__).resolve().parent\n"

SCRIPT_SUBS = [
    ("source_data", 'HERE.parents[1] / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"',
     "bran_paper_config.SOURCE_DATA"),
    ("figure_1_facts", 'HERE.parents[1] / "BRAN_FIGURE_1_2026-12-12" / "FACTS.md"',
     "bran_paper_config.FIGURE_1_FACTS"),
    ("figure_out", 'HERE.parent / "Figure_', 'bran_paper_config.FIGURE_OUT / "Figure_'),
    ("extended_data_out", 'HERE.parent / "Extended_Data_Figure_',
     'bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_'),
]

TOOLKIT_SUBS = [
    ("soffice_path", 'SOFFICE = "/opt/homebrew/bin/soffice"', "SOFFICE = bran_paper_config.SOFFICE"),
    ("arial_path",
     '"/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"',
     "bran_paper_config.arial_path(bold)"),
    ("optional_render",
     "        if render:\n            render_pptx(path)\n",
     "        if render and bran_paper_config.render_enabled():\n            render_pptx(path)\n"),
]

# Workspace references that must not survive in patched code.
FORBIDDEN_AFTER_PATCH = [
    re.compile(r"HERE\.parents\[[1-9]\]"),
    re.compile(r"/Users/"),
    re.compile(r"/home/[A-Za-z]"),
    re.compile(r"/opt/homebrew"),
    re.compile(r"/System/Library"),
]


def tagged(lines: list[str], indent: int = 0) -> str:
    return "".join(" " * indent + line + TAG + "\n" for line in lines)


# Font Awesome fallback for the BioRender artwork. Each entry is
# (name, old text, new text). Every entry must apply exactly once.
ICON_FALLBACK = {
    "fig1/build_fig1.py": [
        ("biorender_dir",
         'BR_DIR = ICONS.parent / "biorender"\n',
         tagged(['BR_DIR = bran_paper_config.BIORENDER_DIR'])),
        ("fallback_art",
         '          "stethoscope": (BR_DIR / "people" / "patient_chart.png", 1.15, "BioRender patient chart")}\n',
         '          "stethoscope": (BR_DIR / "people" / "patient_chart.png", 1.15, "BioRender patient chart")}\n'
         + tagged(['# Without the cut-outs the Font Awesome vial, image and stethoscope icons are drawn.',
                   'if not bran_paper_config.biorender_icons():',
                   '    BR_ART = {}'])),
    ],
    "fig1/check_fig1.py": [
        ("biorender_dir",
         '_BR = HERE.parent / "icons" / "biorender"\n',
         tagged(['_BR = bran_paper_config.BIORENDER_DIR'])),
        ("fallback_check",
         'for k, f in _cut.items():\n',
         tagged(['if not bran_paper_config.biorender_icons():',
                 '    check(not br and len(svg) == len(pics), f"no BioRender cut-outs, {len(pics)} icons, all Font Awesome SVG")',
                 '    _cut = {}'])
         + 'for k, f in _cut.items():\n'),
    ],
    "fig2/build_fig2.py": [
        ("biorender_path",
         'BR = HERE.parent / "icons" / "biorender" / "anatomy"\n',
         tagged(['BR = bran_paper_config.BIORENDER_ANATOMY',
                 'BIORENDER = bran_paper_config.biorender_icons()'])),
        ("fallback_photo_vial",
         'photo = br_icon("eye", xi, src_y["retinal"] - 2.2, 4.4, "Retinal photographs")\n'
         'vial = br_icon("blood_tube", xi + 1.6, src_y["clinical"] - 2.6, 5.2, "Clinical values")\n',
         tagged(['if BIORENDER:',
                 '    photo = br_icon("eye", xi, src_y["retinal"] - 2.2, 4.4, "Retinal photographs")',
                 '    vial = br_icon("blood_tube", xi + 1.6, src_y["clinical"] - 2.6, 5.2, "Clinical values")',
                 'else:',
                 '    photo = fig.icon("image", xi, src_y["retinal"] - 2.2, 4.4, color=B.EYE, label="Retinal photographs")',
                 '    vial = fig.icon("vial", xi + 0.6, src_y["clinical"] - 2.2, 4.4, color=B.BLOOD, label="Clinical values")'])),
        ("fallback_family_names",
         'fam_icons = {"Eye": ["eye"], "Cardiometabolic and vascular": ["heart", "kidney"], "Other": ["lungs", "brain_lateral"]}\n',
         tagged(['if BIORENDER:',
                 '    fam_icons = {"Eye": ["eye"], "Cardiometabolic and vascular": ["heart", "kidney"], "Other": ["lungs", "brain_lateral"]}',
                 'else:',
                 '    fam_icons = {"Eye": ["eye"], "Cardiometabolic and vascular": ["heart-pulse"], "Other": ["lungs", "brain"]}'])),
        ("fallback_family_draw",
         '    xx = 88.5\n'
         '    for ic in fam_icons[fam]:\n'
         '        pic = br_icon(ic, xx, yc - 2.6, 5.2, f"{fam} {ic}")\n'
         '        xx += pic.width / 36000 + 1.0\n',
         tagged(['if BIORENDER:',
                 '    xx = 88.5',
                 '    for ic in fam_icons[fam]:',
                 '        pic = br_icon(ic, xx, yc - 2.6, 5.2, f"{fam} {ic}")',
                 '        xx += pic.width / 36000 + 1.0',
                 'else:',
                 '    for i, ic in enumerate(fam_icons[fam]):',
                 '        fig.icon(ic, 88.5 + i * 5.5, yc - 2.2, 4.4, color=FAM_TEXT[fam])'], 4)),
    ],
    "fig5/build_fig5.py": [
        ("biorender_eye",
         'BR_EYE = HERE.parent / "icons" / "biorender" / "anatomy" / "eye.png"\n'
         'USE_BIORENDER_EYE = os.environ.get("BRAN_BIORENDER", "1") != "0" and BR_EYE.exists()\n',
         tagged(['BR_EYE = bran_paper_config.BIORENDER_ANATOMY / "eye.png"',
                 'USE_BIORENDER_EYE = bran_paper_config.biorender_icons()'])),
    ],
    "ed4/build_ed4.py": [
        ("biorender_people_path",
         'BR_PEOPLE = HERE.parent / "icons" / "biorender" / "people"\n',
         tagged(['BR_PEOPLE = bran_paper_config.BIORENDER_PEOPLE'])),
    ],
    "ed4/check_ed4.py": [
        ("biorender_people_path",
         'BR_PEOPLE = HERE.parent / "icons" / "biorender" / "people"\n',
         tagged(['BR_PEOPLE = bran_paper_config.BIORENDER_PEOPLE'])),
    ],
}
# Lines of the Font Awesome fallback that the Extended Data Figure 4 scripts
# carry themselves. Each must appear exactly once in the patched script. They
# follow the same rules as config.biorender_icons(). They use Font Awesome when
# no cut-out is present or BRAN_BIORENDER is 0, and stop on a partial set.
NATIVE_FALLBACK = {
    "ed4/build_ed4.py": [
        '    if os.environ.get("BRAN_BIORENDER", "1") == "0":\n        return False\n',
        '    present = [f for f in BIORENDER_HEADER.values() if (BR_PEOPLE / f).is_file()]\n'
        '    if not present:\n        return False\n',
        '    missing = sorted(set(BIORENDER_HEADER.values()) - set(present))\n'
        '    if missing:\n        raise FileNotFoundError(\n',
        'BIORENDER = biorender_header()\n',
        '    if not BIORENDER:\n        return fig.icon(fa_name, x0 + FA_LEFT, FA_TOP, FA_H, color=B.INK, label=f"Icon {cohort}")\n',
    ],
    "ed4/check_ed4.py": [
        'switched_off = os.environ.get("BRAN_BIORENDER", "1") == "0"\n',
        'present = [f for f in BR_FILE.values() if (BR_PEOPLE / f).is_file()]\n',
        'report(switched_off or len(present) in (0, len(BR_FILE)), ',
        'expect_br = not switched_off and len(present) == len(BR_FILE)\n',
    ],
}
# The archived Font Awesome version of a script in the workspace, and lines that
# must appear verbatim both there and in the patched script. The archive is the
# workspace script before the BioRender change. For Figure 2 the lines are
# those of the fallback branches. For Figure 1 they are the lines that draw the
# vial, image and stethoscope icons, which the patched script draws as Font
# Awesome icons when the cut-outs are absent.
FALLBACK_ARCHIVE = {
    "fig1/build_fig1.py": ("fig1/build_fig1_v1_fontawesome.py.txt", [
        'ICON_COL = {"image": B.EYE, "vial": B.BLOOD}',
        '"Other clinical": (20.5, B.BLOOD, "stethoscope", (1, 2, 5, 7)),',
        'photo = icon_c("image", xic + 1.8, y_r, 3.6, B.EYE, label="Retinal photographs")',
        'vial = icon_c("vial", xic + 1.8, y_c, 3.6, B.BLOOD, label="Blood count values")',
        'steth = icon_c("stethoscope", xic + 6.3, y_c, 3.6, B.BLOOD, label="Other clinical values")',
    ]),
    "fig2/build_fig2.py": ("fig2/build_fig2_v2_fontawesome.py.txt", [
        'photo = fig.icon("image", xi, src_y["retinal"] - 2.2, 4.4, color=B.EYE, label="Retinal photographs")',
        'vial = fig.icon("vial", xi + 0.6, src_y["clinical"] - 2.2, 4.4, color=B.BLOOD, label="Clinical values")',
        'fam_icons = {"Eye": ["eye"], "Cardiometabolic and vascular": ["heart-pulse"], "Other": ["lungs", "brain"]}',
        'for i, ic in enumerate(fam_icons[fam]):',
        'fig.icon(ic, 88.5 + i * 5.5, yc - 2.2, 4.4, color=FAM_TEXT[fam])',
    ]),
}

# compose_final.py and combine_figures_deck.py read the built figures from
# their own folder and write there. The block below follows the import block
# and points HERE at config.FIGURE_OUT, where rebuild_figures.sh writes the
# panel builds, so the composed set goes to FIGURE_OUT/final. The previews of
# the composed set are drawn only when config.render_enabled() is True. Every
# entry must apply exactly once.
COMPOSE_HERE = tagged(["HERE = bran_paper_config.FIGURE_OUT"])
COMPOSE_PATCH = {
    "compose_final.py": [
        ("optional_preview_copy",
         "        for ext in ('pptx', 'pdf', 'png'):\n",
         tagged(["for ext in ('pptx', 'pdf', 'png') if bran_paper_config.render_enabled() else ('pptx',):"], 8)),
        ("optional_render",
         "    B.render_pptx(dst)\n",
         tagged(["if bran_paper_config.render_enabled():", "    B.render_pptx(dst)"], 4)),
    ],
    "combine_figures_deck.py": [],
}

# The Figure 1 check hashes the aggregate that fig1a_training_sources.csv names.
# The aggregate is restricted and not in the repository, so the patched check
# hashes it when BRAN_WORKSPACE points to the workspace and otherwise compares
# the table's source_sha256 with the hash the sync verified (aggregate_sources
# in SYNC_MANIFEST.json). Each entry must apply exactly once.
AGGREGATE_HASH_PATCH = {
    "fig1/check_fig1.py": [
        ("aggregate_hash",
         '    p = HERE.parents[1] / f\n'
         '    check(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == s,\n'
         '          f"a CSV source {f} has the SHA-256 the CSV records")\n',
         tagged(['p = bran_paper_config.aggregate_file(f)',
                 'if p is not None:',
                 '    check(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == s,',
                 '          f"a CSV source {f} has the SHA-256 the CSV records")',
                 'else:',
                 '    check(bran_paper_config.sync_verified_sha256(f) == s,',
                 '          f"a CSV source {f} has the SHA-256 the CSV records, as verified against the "',
                 '          "restricted aggregate at sync (aggregate not distributed, BRAN_WORKSPACE unset)")'], 4)),
    ],
}


# Edits to the repository copy of fig1/FACTS.md. The build and check parse other
# lines of the file, so these edits leave every parsed value unchanged. The
# drafting instruction is the one line whose SHA-256 is FACTS_DRAFTING_LINE, so
# its wording is not repeated here. The legend draft must be the last section.
FACTS_DRAFTING_LINE = "f94445e627e9e7bddab767d9073ae6b51d0cdfc36fe7c5a2f884a41bc30bffeb"
FACTS_LEGEND_HEADING = "\n## Current legend, for reference\n"
FACTS_PATCH = [
    ("training_fold", "contributed to one of the five folds of the final training stage.",
     "contributed to fold 0 of the final training stage."),
]

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_block(parent_expr: str) -> str:
    return (f"import sys as _bran_sys{TAG}\n"
            f"_bran_sys.path.insert(0, str({parent_expr})){TAG}\n"
            f"import config as bran_paper_config{TAG}\n")


def local_only(rel: Path) -> bool:
    return any(rel == folder or folder in rel.parents for folder in LOCAL_ONLY)


def synced_paths() -> list[Path]:
    paths = [PAPER / name for name in SYNCED_FILES]
    for folder in SYNCED_DIRS:
        paths += [p for p in (PAPER / folder).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and not local_only(p.relative_to(PAPER))]
    return sorted(paths)


def workspace_source(rel: Path) -> str:
    parts = rel.parts
    if rel == Path("fig1/FACTS.md"):
        return f"{FACTS}/FACTS.md"
    if parts[0] in ("source_data", "extract", "ledger"):
        return f"{FINAL}/{rel.as_posix()}"
    return f"{PPT}/{rel.as_posix()}"


def kind_of(rel: Path) -> str:
    name, top = rel.name, rel.parts[0]
    if rel == Path("fig1/FACTS.md"):
        return "figure_facts"
    if top in FIGURES:
        if name.startswith("build_"):
            return "figure_build_script"
        if name.startswith("check_"):
            return "figure_check_script"
        return "figure_other"
    if top == "ledger":
        return {".py": "ledger_script", ".csv": "ledger_table", ".log": "ledger_log",
                ".json": "ledger_sentence_aliases"}.get(rel.suffix, "ledger_other")
    return {"palette": "palette_script", "source_data": "source_data_table",
            "extract": "source_data_extract_script"}.get(top) or {
        "bran_pptx.py": "toolkit", "rebuild_all.sh": "workspace_rebuild_script",
        "compose_final.py": "figure_compose_script", "combine_figures_deck.py": "figure_deck_script",
        "FONT_AWESOME_LICENSE.txt": "icon_license", "crop_anatomy.py": "biorender_crop_script",
        "crop_people.py": "biorender_crop_script"}.get(name) or (
        "icon" if rel.suffix == ".svg" else "other")


def expected_pptx(figure: str) -> str:
    number = figure[-1]
    return f"Extended_Data_Figure_{number}.pptx" if figure.startswith("ed") else f"Figure_{number}.pptx"


def patch_text(text: str, subs, block: str, label: str) -> tuple[str, dict[str, int]]:
    assert text.count(HERE_LINE) == 1, f"{label}, expected one HERE line, found {text.count(HERE_LINE)}"
    text = text.replace(HERE_LINE, HERE_LINE + block, 1)
    counts = {}
    for key, old, new in subs:
        counts[key] = text.count(old)
        text = text.replace(old, new)
    return text, counts


def patch_figure_script(path: Path) -> dict[str, int]:
    rel = path.relative_to(PAPER)
    figure = rel.parts[0]
    text, counts = patch_text(path.read_text(encoding="utf-8"), SCRIPT_SUBS, import_block("HERE.parent"), str(rel))
    assert counts["source_data"] + counts["figure_1_facts"] >= 1, f"{rel}, no source data reference was patched"
    assert counts["figure_out"] + counts["extended_data_out"] >= 1, f"{rel}, no figure output path was patched"
    target = f'bran_paper_config.FIGURE_OUT / "{expected_pptx(figure)}"'
    assert target in text, f"{rel}, the patched output path does not name {expected_pptx(figure)}"
    for key, old, new in ICON_FALLBACK.get(rel.as_posix(), []):
        found = text.count(old)
        assert found == 1, f"{rel}, icon patch {key} found {found} times, expected exactly once"
        text = text.replace(old, new)
        counts[f"icon_{key}"] = 1
    for key, old, new in AGGREGATE_HASH_PATCH.get(rel.as_posix(), []):
        found = text.count(old)
        assert found == 1, f"{rel}, aggregate hash patch {key} found {found} times, expected exactly once"
        text = text.replace(old, new)
        counts[key] = 1
    for line in FALLBACK_ARCHIVE.get(rel.as_posix(), ("", []))[1]:
        assert line in text, f"{rel}, archived Font Awesome line missing from the patched script: {line}"
    for line in NATIVE_FALLBACK.get(rel.as_posix(), []):
        found = text.count(line)
        assert found == 1, f"{rel}, Font Awesome fallback line found {found} times, expected exactly once: {line!r}"
    assert '"biorender"' not in text,(f"{rel} reads BioRender artwork without a Font Awesome fallback. "
                                       "Add a patch to ICON_FALLBACK.")
    check_forbidden(text, rel)
    compile(text, str(rel), "exec")
    path.write_text(text, encoding="utf-8")
    return {k: v for k, v in counts.items() if v}


def patch_toolkit(path: Path) -> dict[str, int]:
    rel = path.relative_to(PAPER)
    text, counts = patch_text(path.read_text(encoding="utf-8"), TOOLKIT_SUBS, import_block("HERE"), str(rel))
    for key, value in counts.items():
        assert value == 1, f"{rel}, patch {key} applied {value} times, expected exactly once"
    check_forbidden(text, rel)
    compile(text, str(rel), "exec")
    path.write_text(text, encoding="utf-8")
    return counts


def patch_compose(path: Path) -> dict[str, int]:
    """Point compose_final.py or combine_figures_deck.py at config.FIGURE_OUT and make its previews optional."""
    rel = path.relative_to(PAPER)
    text, _ = patch_text(path.read_text(encoding="utf-8"), [], import_block("HERE") + COMPOSE_HERE, str(rel))
    counts = {"figure_out": 1}
    for key, old, new in COMPOSE_PATCH[rel.as_posix()]:
        found = text.count(old)
        assert found == 1, f"{rel}, patch {key} found {found} times, expected exactly once"
        text = text.replace(old, new)
        counts[key] = 1
    assert '"biorender"' not in text and "'biorender'" not in text, f"{rel} reads BioRender artwork"
    check_forbidden(text, rel)
    compile(text, str(rel), "exec")
    path.write_text(text, encoding="utf-8")
    return counts


def patch_facts(path: Path) -> dict[str, int]:
    """Remove the drafting instruction and the legend draft from fig1/FACTS.md and name fold 0."""
    rel = path.relative_to(PAPER)
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if hashlib.sha256(line.encode("utf-8")).hexdigest() == FACTS_DRAFTING_LINE]
    assert len(hits) == 1 and lines[hits[0] + 1] == "", f"{rel}, drafting instruction found {len(hits)} times, expected once"
    text = "\n".join(lines[:hits[0]] + lines[hits[0] + 2:])
    counts = {"drafting_instruction": 1}
    for key, old, new in FACTS_PATCH:
        found = text.count(old)
        assert found == 1, f"{rel}, patch {key} found {found} times, expected exactly once"
        text = text.replace(old, new)
        counts[key] = 1
    found = text.count(FACTS_LEGEND_HEADING)
    assert found == 1, f"{rel}, legend draft heading found {found} times, expected exactly once"
    head, tail = text.split(FACTS_LEGEND_HEADING)
    assert "\n## " not in tail and "\n# " not in tail, f"{rel}, the legend draft is not the last section"
    text = head.rstrip("\n") + "\n"
    counts["legend_draft"] = 1
    assert not any(hashlib.sha256(line.encode("utf-8")).hexdigest() == FACTS_DRAFTING_LINE for line in text.split("\n"))
    for phrase in ("five folds", "for reference"):
        assert phrase not in text, f"{rel}, {phrase!r} survived the patch"
    check_forbidden(text, rel)
    path.write_text(text, encoding="utf-8")
    return counts


WORKSPACE_PREFIX = re.compile(r"(?<![\w.<>/-])/[^\s'\"]*?/(?=" + re.escape(FINAL) + r"/)")


def patch_ledger_log(path: Path) -> dict[str, int]:
    """Replace the absolute workspace folder that the ledger log prints with <workspace>/."""
    rel = path.relative_to(PAPER)
    text, count = WORKSPACE_PREFIX.subn("<workspace>/", path.read_text(encoding="utf-8"))
    check_forbidden(text, rel)
    path.write_text(text, encoding="utf-8")
    return {"workspace_prefix": count} if count else {}


def table_sources(paths: list[Path]) -> dict[str, dict]:
    """Every (source_file, source_sha256) pair that the source data tables record, by source_file."""
    pairs: dict[str, dict] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not {"source_file", "source_sha256"} <= set(reader.fieldnames or []):
                continue
            for row in reader:
                name, digest = row["source_file"], row["source_sha256"]
                if not digest:
                    continue
                entry = pairs.setdefault(name, {"hashes": set(), "tables": set()})
                entry["hashes"].add(digest)
                entry["tables"].add(path.name)
    return pairs


def verify_aggregate_sources(paths: list[Path], workspace: Path | None) -> list[dict]:
    """Resolve and hash every aggregate the tables name. Returns the aggregate_sources records."""
    records = []
    for name, entry in sorted(table_sources(paths).items()):
        assert len(entry["hashes"]) == 1, f"{name}, the tables record {len(entry['hashes'])} different SHA-256 values"
        digest = next(iter(entry["hashes"]))
        record = {"source_file": name, "sha256": digest, "tables": sorted(entry["tables"])}
        if workspace is not None:
            candidates = [rel for rel in (name, f"{FINAL_AGGREGATES}/{name}") if (workspace / rel).is_file()]
            assert len(candidates) == 1, f"{name}, found {len(candidates)} matching files in the workspace, expected one"
            actual = sha256(workspace / candidates[0])
            assert actual == digest, f"{name}, workspace file has SHA-256 {actual}, the tables record {digest}"
            record["workspace_path"] = candidates[0]
            record["verified_at_sync"] = True
        else:
            record["verified_at_sync"] = False
        records.append(record)
    return records


def check_forbidden(text: str, rel: Path) -> None:
    for pattern in FORBIDDEN_AFTER_PATCH:
        match = pattern.search(text)
        assert match is None, f"{rel}, workspace reference {match.group(0)!r} survived the patch"


def check_fallback_archives(workspace: Path) -> dict[str, dict[str, str]]:
    """Confirm that every Font Awesome fallback line is a line of the archived workspace version."""
    found = {}
    for rel, (archive, lines) in FALLBACK_ARCHIVE.items():
        source = workspace / PPT / archive
        assert source.is_file(), f"{rel}, archived Font Awesome version {archive} missing in the workspace"
        archived = {line.strip() for line in source.read_text(encoding="utf-8").splitlines()}
        for line in lines:
            assert line in archived, f"{rel}, fallback line not in {archive}: {line}"
        found[rel] = {"workspace_source": f"{PPT}/{archive}", "source_sha256": sha256(source)}
    return found


def sync(workspace: Path | None) -> int:
    paths = synced_paths()
    archives = check_fallback_archives(workspace) if workspace is not None else {}
    figures_present = sorted(p.name for p in PAPER.iterdir() if p.is_dir() and re.fullmatch(r"(fig|ed)\d+", p.name))
    assert figures_present == sorted(FIGURES), f"figure folders {figures_present} differ from {FIGURES}"
    records = {}
    for path in paths:
        rel = path.relative_to(PAPER)
        source_hash = sha256(path)
        if workspace is not None:
            original = workspace / workspace_source(rel)
            assert original.is_file(), f"{rel}, workspace original missing"
            assert sha256(original) == source_hash, f"{rel}, workspace file changed during the copy, sync again"
        records[rel] = {"path": f"paper/{rel.as_posix()}", "workspace_source": workspace_source(rel),
                        "kind": kind_of(rel), "source_sha256": source_hash, "patches": {}}
    for figure in FIGURES:
        for stem in ("build", "check"):
            rel = Path(figure) / f"{stem}_{figure}.py"
            assert rel in records, f"{rel} was not synced"
    for rel, record in records.items():
        path = PAPER / rel
        if record["kind"] in ("figure_build_script", "figure_check_script"):
            record["patches"] = patch_figure_script(path)
            if rel.as_posix() in archives:
                record["font_awesome_fallback_source"] = archives[rel.as_posix()]
        elif record["kind"] == "toolkit":
            record["patches"] = patch_toolkit(path)
        elif record["kind"] in ("figure_compose_script", "figure_deck_script"):
            record["patches"] = patch_compose(path)
        elif record["kind"] == "ledger_log":
            record["patches"] = patch_ledger_log(path)
        elif record["kind"] == "figure_facts":
            record["patches"] = patch_facts(path)
        record["sha256"] = sha256(path)
    assert (PAPER / "fig1" / "FACTS.md").is_file(), "fig1/FACTS.md was not synced"
    assert any(r["kind"] == "source_data_table" for r in records.values()), "no source data tables were synced"
    assert any(r["kind"] == "ledger_table" for r in records.values()), "no ledger table was synced"
    tables = [PAPER / rel for rel, r in records.items() if r["kind"] == "source_data_table"]
    aggregate_sources = verify_aggregate_sources(tables, workspace)
    manifest = {
        "schema": "bran-paper-figure-sync-v1",
        "synced_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": ("Figure code, the scripts that compose the submission figure set, figure facts, Font Awesome "
                        "icons and disclosure-safe aggregate source data "
                        "copied from the author's workspace. source_sha256 is the workspace original. sha256 is "
                        "the repository copy after the patches listed for that file. BioRender artwork is never "
                        "copied, only the crop scripts. font_awesome_fallback_source names the archived workspace script whose lines "
                        "the icon fallback reuses. aggregate_sources lists every restricted aggregate that a "
                        "source data table names in source_file with the SHA-256 it records in source_sha256. "
                        "verified_at_sync True means the sync hashed the file at workspace_path and found that "
                        "value. The aggregates themselves are not copied."),
        "workspace_folders": [PPT, FINAL, FACTS],
        "figures": FIGURES,
        "files": [records[rel] for rel in sorted(records)],
        "aggregate_sources": aggregate_sources,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    patched = sum(1 for r in records.values() if r["patches"])
    verified = sum(1 for r in aggregate_sources if r["verified_at_sync"])
    print(f"synced {len(records)} files, patched {patched}, wrote {MANIFEST.relative_to(ROOT)}")
    print(f"aggregate sources named by the tables {len(aggregate_sources)}, SHA-256 verified in the workspace {verified}")
    return 0


def verify() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    listed = {record["path"]: record for record in manifest["files"]}
    present = {f"paper/{p.relative_to(PAPER).as_posix()}" for p in synced_paths()}
    problems = []
    for path in sorted(set(listed) - present):
        problems.append(f"missing {path}")
    for path in sorted(present - set(listed)):
        problems.append(f"unlisted {path}")
    for path in sorted(set(listed) & present):
        if sha256(ROOT / path) != listed[path]["sha256"]:
            problems.append(f"changed {path}")
    recorded = {r["source_file"]: r for r in manifest.get("aggregate_sources", [])}
    tables = [ROOT / path for path, r in listed.items() if r["kind"] == "source_data_table" and path in present]
    named = table_sources(tables)
    for name, entry in sorted(named.items()):
        record = recorded.get(name)
        if record is None or entry["hashes"] != {record["sha256"]}:
            problems.append(f"aggregate {name} hash in the tables differs from aggregate_sources")
        elif not record.get("verified_at_sync"):
            problems.append(f"aggregate {name} was not verified in the workspace at sync")
    for name in sorted(set(recorded) - set(named)):
        problems.append(f"aggregate {name} is listed in aggregate_sources but named by no table")
    for line in problems:
        print(line)
    print(f"SYNC MANIFEST {len(listed)} files, {len(recorded)} aggregate hashes, problems {len(problems)}")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, help="workspace root, used to confirm the copies")
    parser.add_argument("--verify", action="store_true", help="check the copies against SYNC_MANIFEST.json")
    args = parser.parse_args()
    return verify() if args.verify else sync(args.workspace)


if __name__ == "__main__":
    sys.exit(main())
