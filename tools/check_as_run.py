"""Check that the analysis and research code is the code that ran, and write runnable copies.

Before release 1.0.6 the analysis and research files were kept byte for byte as they ran, and analysis/MANIFEST.json
lists the SHA-256 that each run recorded. Release 1.0.6 changed these files in two ways only.

1. Folder roots of the author's machine were replaced by three placeholders. $BRAN_WORKSPACE is the project
   workspace, $BRAN_DATA_HOME the folder that holds the downloaded datasets and $BRAN_META_PYTHON a separate Python
   interpreter that one research script uses to read image metadata. Shell scripts read them as environment
   variables. Python files keep them as text, and `materialize` writes runnable copies with your own folders.
2. Comments and docstrings were rewritten. Comments are not code, and docstrings are dropped before comparing.

The public history starts at release 1.0.6. The authors keep the earlier history, with the files as they ran, in an
archive that they share on request. With that archive fetched, `check` reads each file at the given tag, puts the
placeholders into it and compares it with the current file. Python files must have the same syntax tree once
docstrings are removed. Shell files must have the same lines once whole-line comments and blank lines are removed.

  python tools/check_as_run.py check [--ref archive/v1.0.5]
  BRAN_WORKSPACE=... BRAN_DATA_HOME=... python tools/check_as_run.py materialize OUTDIR
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("analysis", "research")
_Q = r"[^/\s'\"]+"
# Order matters. The workspace and the metadata interpreter are matched before the general home folder.
PLACEHOLDERS = (
    ("$BRAN_WORKSPACE", re.compile(rf"/Users/{_Q}/Documents/{_Q}/Foresight(?=[/'\"\s]|$)", re.M)),
    ("$BRAN_META_PYTHON", re.compile(rf"/Users/{_Q}/\.cache/[^\s'\"]+/bin/python3(?=['\"\s]|$)", re.M)),
    ("$BRAN_DATA_HOME", re.compile(rf"/Users/{_Q}(?=[/'\"\s]|$)", re.M)),
)


def add_placeholders(text: str) -> str:
    for name, pattern in PLACEHOLDERS:
        text = pattern.sub(name, text)
    return text


def strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def python_code(text: str) -> str:
    return ast.dump(strip_docstrings(ast.parse(text)), include_attributes=False)


def shell_code(text: str) -> list[str]:
    lines = text.splitlines()
    kept = lines[:1] if lines and lines[0].startswith("#!") else []
    return kept + [ln.rstrip() for ln in lines[len(kept):] if ln.strip() and not ln.lstrip().startswith("#")]


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def tracked(ref: str | None) -> set[str]:
    out = git("ls-tree", "-r", "--name-only", ref, "--", *FOLDERS) if ref else git("ls-files", "--", *FOLDERS)
    return {p for p in out.decode().splitlines() if p.endswith((".py", ".sh"))}


def check(ref: str) -> int:
    old_files, new_files = tracked(ref), tracked(None)
    problems = [f"only in {ref}: {p}" for p in sorted(old_files - new_files)]
    problems += [f"not in {ref}: {p}" for p in sorted(new_files - old_files)]
    same = 0
    for path in sorted(old_files & new_files):
        old = add_placeholders(git("show", f"{ref}:{path}").decode("utf-8"))
        new = (ROOT / path).read_text(encoding="utf-8")
        if "/Users/" in new:
            problems.append(f"machine path left in {path}")
        if path.endswith(".py"):
            equal = python_code(old) == python_code(new)
        else:
            equal = shell_code(old) == shell_code(new)
        if equal:
            same += 1
        else:
            problems.append(f"code differs from {ref}: {path}")
    print(f"{same} of {len(old_files)} files run the same code as {ref}")
    for line in problems:
        print(line)
    return 1 if problems else 0


def materialize(outdir: Path) -> int:
    values = {name: os.environ.get(name[1:]) for name, _ in PLACEHOLDERS}
    missing = [name[1:] for name, value in values.items() if not value and name != "$BRAN_META_PYTHON"]
    if missing:
        sys.exit("set " + " and ".join(missing))
    for path in sorted(tracked(None)):
        text = (ROOT / path).read_text(encoding="utf-8")
        if path.endswith(".py"):
            for name, value in values.items():
                if value:
                    text = text.replace(name, value)
        target = outdir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    print(f"wrote {len(tracked(None))} files to {outdir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--ref", default="archive/v1.0.5")
    m = sub.add_parser("materialize")
    m.add_argument("outdir", type=Path)
    args = parser.parse_args()
    return check(args.ref) if args.command == "check" else materialize(args.outdir)


if __name__ == "__main__":
    sys.exit(main())
