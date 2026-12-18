"""Second run of the D93 source checks, accepting normalized nested D2R code paths.

The first run is kept unchanged. This wrapper changes only the validator for the
saved D2R code-member paths and records the final status of the first run in
the new protocol.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import run_bran_bronchodilator_source_d93 as base


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_BRONCHODILATOR_SOURCE_D93_ATTEMPT2"
AUDIT = ROOT / "BRAN_BRONCHODILATOR_SOURCE_D93_ATTEMPT2_AUDIT"
ATTEMPT1 = ROOT / "BRAN_BRONCHODILATOR_SOURCE_D93_ATTEMPT1"
ATTEMPT1_PINS = {
    "progress.json": "8be92de297e8cafd3edc7b51f553d376bb9bb6371abcc4736c0b2644d543cb93",
    "failure.json": "afc11ffccd92b50f8e8d4dfc26ad42c2b09017bb02244aa522d0aa1186b8da2a",
}
ATTEMPT1_RUNNER_SHA256 = "2ad05151f96548f69d189a816bb6caeecadd418c0248d64ff2c63c28c6bfb51f"
SOURCE_EXECUTION_ADMITTED = True
CODE = tuple(sorted({*base.CODE, "run_bran_bronchodilator_source_d93_attempt2.py",
                     "test_run_bran_bronchodilator_source_d93_attempt2.py"}))
RETRY_BINDING = {"attempt": 2, "correction": "normalized_nested_original_d2r_code_paths",
                 "attempt1_receipt_sha256": ATTEMPT1_PINS,
                 "attempt1_runner_sha256": ATTEMPT1_RUNNER_SHA256}
ORIGINAL_AUTHENTICATE = base._authenticate
ORIGINAL_PROTOCOL = base._protocol
ORIGINAL_VALIDATE_PROTOCOL = base._validate_protocol
ORIGINAL_SAVED_AUDIT_EXPECTED = base._saved_audit_expected


def require(ok: object) -> None:
    base.require(ok)


def _preflight_retry() -> None:
    require(ATTEMPT1.is_dir() and not ATTEMPT1.is_symlink()
            and {path.name for path in ATTEMPT1.iterdir()} == set(ATTEMPT1_PINS))
    for name, digest in ATTEMPT1_PINS.items():
        path = ATTEMPT1 / name
        base._regular(path)
        require(base.parent._sha(path) == digest)
    base._regular(ROOT / "run_bran_bronchodilator_source_d93.py")
    require(base.parent._sha(ROOT / "run_bran_bronchodilator_source_d93.py")
            == ATTEMPT1_RUNNER_SHA256)
    progress = base._read(ATTEMPT1 / "progress.json")
    failure = base._read(ATTEMPT1 / "failure.json")
    require(progress == {"schema": base.SCHEMA + "-progress",
                         "phase": "authentication", **base.FLAGS}
            and failure["schema"] == base.SCHEMA + "-failure"
            and failure["status"] == "closed_technical_failure"
            and failure["phase"] == "authentication"
            and failure["error_class"] == "ValueError"
            and all(failure[name] is expected for name, expected in base.FLAGS.items()))


def _safe_code_path(name: str, *, d2r_dir: Path | None = None,
                    project_dir: Path | None = None) -> Path:
    require(type(name) is str and len(name) > 0 and "\\" not in name
            and not name.startswith("/") and "//" not in name)
    d2r_dir = base.D2R_DIR if d2r_dir is None else Path(d2r_dir)
    project_dir = ROOT if project_dir is None else Path(project_dir)
    if name.startswith("project/"):
        root = Path(project_dir)
        relative = name[len("project/"):]
    else:
        root = Path(d2r_dir)
        relative = name
    parts = relative.split("/")
    require(parts and all(part not in ("", ".", "..") for part in parts)
            and not root.is_symlink())
    cursor = root
    for part in parts:
        cursor = cursor / part
        require(not cursor.is_symlink())
    require(cursor.resolve().is_relative_to(root.resolve()))
    return cursor


def _corrected_d2r_receipt() -> dict:
    protocol_path = base.D2R_OUT / "protocol.json"
    aggregate_path = base.D2R_OUT / "aggregate.json"
    for path, expected in ((protocol_path, base.parent.D2R_PROTOCOL_SHA256),
                           (aggregate_path, base.parent.D2R_AGGREGATE_SHA256)):
        base._regular(path)
        require(base.parent._sha(path) == expected)
    protocol = base._read(protocol_path)
    require(protocol["schema"] == "bran-d2r-retina-taught-axis-v1-protocol"
            and protocol["status"] == "frozen_before_any_computation"
            and protocol["mode"] == "execute")
    aggregate = base._read(aggregate_path)
    require(aggregate["schema"] == "bran-d2r-retina-taught-axis-v1-aggregate"
            and aggregate["mode"] == "execute"
            and aggregate["protocol_sha256"] == base.parent.D2R_PROTOCOL_SHA256)
    code = protocol["code_sha256"]
    require(type(code) is dict and len(code) > 0)
    for name, digest in code.items():
        require(type(name) is str and base._hex(digest))
        path = _safe_code_path(name)
        base._regular(path)
        require(base.parent._sha(path) == digest)
    receipt = protocol["authentication_receipt"]
    require(type(receipt) is dict and type(receipt["source_files"]) is dict)
    original = receipt["source_files"]
    specs = {}
    for letter, cycle in base.CYCLES.items():
        for kind in base.OLD_KINDS:
            key = kind.lower() + "_" + letter.lower()
            value = original[key]
            expected_path = Path(f"$BRAN_DATA_HOME/nhanes-uv/raw/{cycle}/{kind}_{letter}.xpt")
            require(type(value) is dict and set(value) == {"path", "sha256"}
                    and value["path"] == str(expected_path) and base._hex(value["sha256"]))
            specs[key] = {"path": value["path"], "sha256": value["sha256"],
                          "lineage": "d2r_attempt3"}
    return {"pins": {"protocol.json": base.parent.D2R_PROTOCOL_SHA256,
                     "aggregate.json": base.parent.D2R_AGGREGATE_SHA256},
            "source_specs": specs}


def _retry_authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    _preflight_retry()
    return ORIGINAL_AUTHENTICATE(expected=expected)


def _retry_protocol(auth: dict) -> dict:
    value = ORIGINAL_PROTOCOL(auth)
    require("retry_binding" not in value)
    value["retry_binding"] = RETRY_BINDING
    return value


def _retry_validate_protocol(value: dict) -> None:
    require(type(value) is dict and value.get("retry_binding") == RETRY_BINDING)
    original = dict(value)
    del original["retry_binding"]
    ORIGINAL_VALIDATE_PROTOCOL(original)


def _retry_saved_audit_expected() -> dict:
    _preflight_retry()
    return ORIGINAL_SAVED_AUDIT_EXPECTED()


@contextmanager
def _using_attempt2():
    names = ("OUT", "AUDIT", "CODE", "SOURCE_EXECUTION_ADMITTED", "_d2r_receipt",
             "_authenticate", "_protocol", "_validate_protocol", "_saved_audit_expected")
    original = {name: getattr(base, name) for name in names}
    try:
        base.OUT = OUT
        base.AUDIT = AUDIT
        base.CODE = CODE
        base.SOURCE_EXECUTION_ADMITTED = SOURCE_EXECUTION_ADMITTED
        base._d2r_receipt = _corrected_d2r_receipt
        base._authenticate = _retry_authenticate
        base._protocol = _retry_protocol
        base._validate_protocol = _retry_validate_protocol
        base._saved_audit_expected = _retry_saved_audit_expected
        yield
    finally:
        for name, value in original.items():
            setattr(base, name, value)


def run_after_main_review() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    with _using_attempt2():
        return base.run_after_main_review()


def authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    """Use the attempt 2 code-path validation for a fresh source binding."""
    require(SOURCE_EXECUTION_ADMITTED is True)
    with _using_attempt2():
        return base._authenticate(expected=expected)


def validate_saved_protocol(protocol: dict) -> None:
    with _using_attempt2():
        base._validate_protocol(protocol)


def audit_receipts() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    with _using_attempt2():
        return base.audit_receipts()


def verify_saved_audit() -> dict:
    with _using_attempt2():
        return base.verify_saved_audit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    try:
        with base.parent._locked_quiet():
            if args.audit_receipts:
                audit_receipts()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_receipt_audit"
            ok = True
    except Exception:
        status = "closed_receipt_audit_failure" if args.audit_receipts else "closed_technical_failure"
    print(json.dumps({"status": status, **base.FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
