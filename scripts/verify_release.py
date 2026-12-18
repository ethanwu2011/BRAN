"""Check that the release holds only the allowed files.

Besides code and documentation, the release holds three kinds of files. These
are the aggregate figure source data tables in paper/source_data, the number
ledger of the manuscript and its log in paper/ledger, and the Font Awesome
icons in paper/icons/svg. Each is accepted only when its hash matches
paper/SYNC_MANIFEST.json. BioRender artwork is licensed and is never accepted.
Only the two crop scripts may sit under paper/icons/biorender, and a file
whose bytes start like a raster image is rejected whatever its name. The
script also looks for credential patterns and checks the core source files
against SOURCE_MANIFEST.json. It checks the files tracked by git, or every
file on disk with --working-tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".npy", ".npz", ".parquet", ".csv", ".tsv",
    ".pkl", ".pickle", ".joblib", ".h5", ".hdf5", ".dcm", ".jpg",
    ".jpeg", ".png", ".tif", ".tiff", ".pdf", ".pptx", ".zip", ".tar",
    ".gz", ".sas7bdat", ".feather", ".arrow", ".log", ".sqlite", ".db", ".svg", ".jsonl",
}
BLOCKED_PARTS = {"private_artifacts", "data", "datasets", "checkpoints", "outputs"}
BIORENDER_DIR = ("paper", "icons", "biorender")
BIORENDER_ALLOWED = {"paper/icons/biorender/crop_anatomy.py", "paper/icons/biorender/crop_people.py"}
# Leading bytes of PNG, JPEG, GIF and TIFF files. WebP is checked in check_files.
RASTER_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"II*\x00", b"MM\x00*")
SKIP_PARTS = {".git", ".venv", "__pycache__", "build", "dist", ".pytest_cache"}
SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"AKIA[A-Z0-9]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def reviewed_paper_files() -> dict[str, str]:
    """Return the source data tables, ledger files and icons that
    paper/SYNC_MANIFEST.json lists, with their hashes. Only these files, at these
    paths, are exempt from the ban on CSV, LOG and SVG files."""
    manifest = ROOT / "paper" / "SYNC_MANIFEST.json"
    if not manifest.is_file():
        return {}
    reviewed = {}
    for record in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
        parts = Path(record["path"]).parts
        table = record["kind"] == "source_data_table" and parts[:2] == ("paper", "source_data") \
            and len(parts) == 3 and parts[2].endswith(".csv")
        icon = record["kind"] == "icon" and parts[:3] == ("paper", "icons", "svg") \
            and len(parts) == 4 and parts[3].endswith(".svg")
        ledger = (record["kind"], Path(record["path"]).suffix) in (("ledger_table", ".csv"), ("ledger_log", ".log")) \
            and parts[:2] == ("paper", "ledger") and len(parts) == 3
        if table or icon or ledger:
            reviewed[record["path"]] = record["sha256"]
    return reviewed


def check_files(paths: list[str]) -> list[dict[str, str]]:
    findings = []
    reviewed = reviewed_paper_files()
    for relative in paths:
        path = ROOT / relative
        if path.is_symlink():
            findings.append({"file": relative, "reason": "symlink_not_allowed"})
            continue
        if not path.is_file():
            findings.append({"file": relative, "reason": "missing_file"})
            continue
        if Path(relative).parts[:3] == BIORENDER_DIR and Path(relative).as_posix() not in BIORENDER_ALLOWED:
            findings.append({"file": relative, "reason": "biorender_artwork_not_allowed"})
            continue
        head = path.read_bytes()[:12]
        if head.startswith(RASTER_MAGIC) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
            findings.append({"file": relative, "reason": "raster_image_not_allowed"})
            continue
        if relative in reviewed:
            if hashlib.sha256(path.read_bytes()).hexdigest() != reviewed[relative]:
                findings.append({"file": relative, "reason": "reviewed_paper_file_hash_mismatch"})
                continue
        elif path.suffix.lower() in BLOCKED_SUFFIXES or set(Path(relative).parts) & BLOCKED_PARTS:
            findings.append({"file": relative, "reason": "data_or_binary_artifact_not_allowed"})
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append({"file": relative, "reason": "non_text_file_not_allowed"})
            continue
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            findings.append({"file": relative, "reason": "credential_pattern"})
    return findings


def check_core_hashes() -> list[dict[str, str]]:
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())
    findings = []
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            findings.append({"file": item["path"], "reason": "core_source_hash_mismatch"})
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-tree", action="store_true")
    args = parser.parse_args()
    if args.working_tree:
        paths = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                       if p.is_file() and not set(p.relative_to(ROOT).parts) & SKIP_PARTS
                       and not any(part.endswith(".egg-info") for part in p.relative_to(ROOT).parts))
    else:
        result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
        paths = [p for p in result.stdout.decode().split("\0") if p]
    findings = check_files(paths) + check_core_hashes()
    print(json.dumps({"files_checked": len(paths), "findings": findings,
                      "scope": "File types, selected credential patterns and core source hashes only",
                      "manual_privacy_review_still_required": True}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
