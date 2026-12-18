"""Scan every file under paper/ for material that must not enter a public release.

The scan allows only text files of known kinds. Source data tables may exist
only in paper/source_data, the number ledger of the manuscript and its log
only in paper/ledger, and icons only in paper/icons/svg. The one JSON file
besides SYNC_MANIFEST.json is ledger/sentence_aliases.json, which maps
manuscript sentences to their earlier wording for the ledger script. It must
be an object whose keys and values are sentences or lists of sentences, and
no sentence may hold a date-like string or an absolute path. Each table is
checked for identifier-like column names, person counts below 10, date-like
cells, long integer cells that could be record keys, absolute paths and an
implausible number of rows for an aggregate. The ledger column source_path
names the file each printed number was read from, so its name is allowed,
and its cells are still checked for absolute paths. Columns named seed or
ending in _seed hold fixed random seeds of the analysis code, which are design
constants and not record keys, so their cells are exempt from the long
integer check. Two columns of supp_exploratory_series.csv are exempt from the
column-name and date checks, because each row of that table is one analysis
and not a person. r7_fold names the encoder fold that the analysis used and
run_date the time its result was written. Every cell of those two columns must
instead match a fixed pattern (TABLE_COLUMN_EXCEPTIONS). Every file is checked
for credential patterns, personal home-folder paths and e-mail addresses.
Icons must be unmodified Font Awesome Free SVGs with no embedded raster, link
or script. The built figures in paper/output are skipped because Git ignores
them.

Licensed BioRender artwork that a maintainer keeps in icons/biorender/anatomy,
icons/biorender/people or icons/biorender/exports is not part of the release.
Those image files are counted and skipped, and any file Git tracks under
icons/biorender other than the two crop scripts is a finding. A raster image
anywhere else in paper/ is a finding too.

A clean result does not replace a manual review of the files before they are
shared.
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
SKIP_DIRS = {"output", "__pycache__", ".pytest_cache"}
LOCAL_BIORENDER = [Path("icons/biorender/anatomy"), Path("icons/biorender/exports"), Path("icons/biorender/people")]
LOCAL_BIORENDER_SUFFIXES = {".png", ".svg", ".pdf", ".jpg", ".jpeg", ".tif", ".tiff"}
TRACKED_BIORENDER_ALLOWED = {"icons/biorender/crop_anatomy.py", "icons/biorender/crop_people.py"}
TEXT_SUFFIXES = {".py", ".md", ".sh", ".txt"}
MAX_BYTES = 2_000_000
MAX_TABLE_ROWS = 1000
SMALL_CELL = 10
# Column names that would match an identifier token but are known provenance fields.
ALLOWED_COLUMNS = {"ledger": {"source_path"}}
# Columns of one named table that hold design facts about each analysis, one row
# per analysis. They skip the column-name and date checks, and every cell must
# match the pattern instead. r7_fold is the encoder fold that the analysis
# used (blank when it stopped before any model was used), and run_date is when
# the analysis wrote its result in October 2026.
TABLE_COLUMN_EXCEPTIONS = {
    Path("source_data/supp_exploratory_series.csv"): {
        "r7_fold": re.compile(r"^[0-4]?$"),
        "run_date": re.compile(r"^2026-10-[0-3]\d [0-2]\d:[0-5]\d:[0-5]\d$"),
    },
}

SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"AKIA[A-Z0-9]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|access[_-]?token)\b\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"),
]
# The literals are split so this file does not match its own patterns.
PERSONAL_PATHS = [re.compile(r"/Users" r"/[^/\s\"']+/"), re.compile(r"/home" r"/[^/\s\"']+/"),
                  re.compile(r"[A-Za-z]:\\\\?Users\\\\?")]
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

IDENTIFIER_TOKENS = {
    "subject", "patient", "participant", "person", "mrn", "hadm", "stay", "icustay", "encounter",
    "admission", "eid", "pid", "dob", "birth", "birthdate", "zip", "zipcode", "postcode", "address",
    "phone", "email", "ssn", "filename", "filepath", "path", "image", "img", "visit", "fold",
}
PERSON_COUNT = re.compile(r"(?i)^(n|n_at_least|n_people|n_persons|n_participants|n_patients|n_subjects|"
                          r"n_cases|n_events|n_controls|n_deaths|count|cases|events|deaths)$")
DATE = re.compile(r"\b(19|20)\d\d-[01]\d-[0-3]\d\b")
LONG_INTEGER = re.compile(r"^-?\d{7,}$")
SEED_COLUMN = re.compile(r"(?i)(^|_)seed$")
ABSOLUTE = re.compile(r"^(/|[A-Za-z]:\\)")
SENTENCE_ALIASES = Path("ledger/sentence_aliases.json")


def files() -> list[Path]:
    out = []
    for path in sorted(PAPER.rglob("*")):
        rel = path.relative_to(PAPER)
        if path.is_file() and not set(rel.parts) & SKIP_DIRS and not rel.parts[0].startswith(".venv"):
            out.append(path)
    return out


def local_biorender(rel: Path) -> bool:
    return rel.suffix.lower() in LOCAL_BIORENDER_SUFFIXES and any(folder in rel.parents for folder in LOCAL_BIORENDER)


def tracked_biorender(findings: list[str]) -> str:
    """Flag BioRender files that Git tracks. Returns a short status line."""
    try:
        result = subprocess.run(["git", "ls-files", "--", "icons/biorender"], cwd=PAPER,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "git not available, tracked BioRender files not checked"
    if result.returncode != 0:
        return "not a Git checkout, tracked BioRender files not checked"
    tracked = [Path(line).as_posix() for line in result.stdout.splitlines()]
    flagged = [rel for rel in tracked if rel not in TRACKED_BIORENDER_ALLOWED]
    for rel in flagged:
        findings.append(f"{rel}  BioRender file tracked by Git, it must not be committed")
    if flagged:
        return f"{len(flagged)} BioRender files tracked by Git"
    return "no BioRender artwork tracked by Git"


def allowed(rel: Path) -> bool:
    if rel.name in (".gitignore", ".gitattributes"):
        return True
    if rel.suffix == ".csv":
        return len(rel.parts) == 2 and rel.parts[0] in ("source_data", "ledger")
    if rel.suffix == ".log":
        return len(rel.parts) == 2 and rel.parts[0] == "ledger"
    if rel.suffix == ".svg":
        return rel.parts[:2] == ("icons", "svg") and len(rel.parts) == 3
    if rel.suffix == ".json":
        return rel in (Path("SYNC_MANIFEST.json"), SENTENCE_ALIASES)
    return rel.suffix in TEXT_SUFFIXES


def scan_table(rel: Path, text: str, findings: list[str]) -> int:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        findings.append(f"{rel}  empty table")
        return 0
    header, body = rows[0], rows[1:]
    exceptions = TABLE_COLUMN_EXCEPTIONS.get(rel, {})
    for column in sorted(set(exceptions) - set(header)):
        findings.append(f"{rel}  exempt column {column!r} is missing")
    if len(body) > MAX_TABLE_ROWS:
        findings.append(f"{rel}  {len(body)} rows is more than expected for an aggregate table")
    for column in header:
        if column in ALLOWED_COLUMNS.get(rel.parts[0], set()) or column in exceptions:
            continue
        tokens = set(re.split(r"[^a-z0-9]+", column.lower())) - {""}
        if tokens & IDENTIFIER_TOKENS:
            findings.append(f"{rel}  identifier-like column {column!r}")
    for line_number, row in enumerate(body, start=2):
        if len(row) != len(header):
            findings.append(f"{rel}  line {line_number} has {len(row)} cells, header has {len(header)}")
        for column, cell in zip(header, row):
            value = cell.strip()
            if column in exceptions:
                if not exceptions[column].fullmatch(cell):
                    findings.append(f"{rel}  line {line_number} cell in {column} does not match its fixed pattern")
                continue
            if PERSON_COUNT.match(column):
                try:
                    number = float(value)
                except ValueError:
                    number = None
                if number is not None and 0 < number < SMALL_CELL:
                    findings.append(f"{rel}  line {line_number} person count {column} below {SMALL_CELL}")
            if DATE.search(value):
                findings.append(f"{rel}  line {line_number} date-like cell in {column}")
            if LONG_INTEGER.match(value) and not SEED_COLUMN.search(column):
                findings.append(f"{rel}  line {line_number} long integer cell in {column}")
            if ABSOLUTE.match(value):
                findings.append(f"{rel}  line {line_number} absolute path in {column}")
    return len(body)


def scan_aliases(rel: Path, text: str, findings: list[str]) -> int:
    """Check that the sentence alias file maps sentences to lists of sentences and holds no dates or paths."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        findings.append(f"{rel}  not valid JSON")
        return 0
    if not isinstance(data, dict):
        findings.append(f"{rel}  expected an object of sentences")
        return 0
    sentences = []
    for key, value in data.items():
        values = value if isinstance(value, list) else [value]
        if not all(isinstance(v, str) for v in values):
            findings.append(f"{rel}  an alias of a sentence is not text")
            continue
        sentences += [key] + values
    for sentence in sentences:
        if DATE.search(sentence):
            findings.append(f"{rel}  date-like string in a sentence")
        if ABSOLUTE.match(sentence) or re.search(r"(^|\s)/[A-Za-z]", sentence):
            findings.append(f"{rel}  absolute path in a sentence")
    return len(data)


def scan_icon(rel: Path, text: str, findings: list[str]) -> None:
    if "Font Awesome Free" not in text:
        findings.append(f"{rel}  icon without the Font Awesome Free notice")
    for marker in ("<image", "<script", "href=", "base64"):
        if marker in text:
            findings.append(f"{rel}  icon contains {marker!r}")


def main() -> int:
    findings: list[str] = []
    counts = {"files": 0, "tables": 0, "table_rows": 0, "ledger_tables": 0, "ledger_rows": 0, "icons": 0,
              "local_biorender": 0, "aliases": 0}
    for path in files():
        rel = path.relative_to(PAPER)
        if local_biorender(rel) and not path.is_symlink():
            counts["local_biorender"] += 1
            continue
        counts["files"] += 1
        if path.is_symlink():
            findings.append(f"{rel}  symbolic link")
            continue
        if not allowed(rel):
            findings.append(f"{rel}  file type or location not allowed")
            continue
        raw = path.read_bytes()
        if len(raw) > MAX_BYTES:
            findings.append(f"{rel}  larger than {MAX_BYTES} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(f"{rel}  not UTF-8 text")
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(f"{rel}  credential pattern {pattern.pattern[:24]!r}")
        for pattern in PERSONAL_PATHS:
            if pattern.search(text):
                findings.append(f"{rel}  personal home-folder path")
        for match in EMAIL.finditer(text):
            findings.append(f"{rel}  e-mail address {match.group(0)!r}")
        if rel.suffix == ".csv" and rel.parts[0] == "ledger":
            counts["ledger_tables"] += 1
            counts["ledger_rows"] += scan_table(rel, text, findings)
        elif rel.suffix == ".csv":
            counts["tables"] += 1
            counts["table_rows"] += scan_table(rel, text, findings)
        elif rel.suffix == ".svg":
            counts["icons"] += 1
            scan_icon(rel, text, findings)
        elif rel == SENTENCE_ALIASES:
            counts["aliases"] += scan_aliases(rel, text, findings)
    tracked_status = tracked_biorender(findings)
    for line in findings:
        print("FINDING " + line)
    print(f"scanned {counts['files']} files, {counts['tables']} source data tables with "
          f"{counts['table_rows']} rows, {counts['ledger_tables']} ledger tables with {counts['ledger_rows']} rows, "
          f"{counts['icons']} icons, {counts['aliases']} ledger sentence aliases")
    print(f"skipped {counts['local_biorender']} local BioRender image files, {tracked_status}")
    print(f"PRIVACY FINDINGS {len(findings)}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
