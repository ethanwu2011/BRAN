"""Audit of the saved run records of the D13 mental-health source diagnostic."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import run_bran_d13_followthrough_queue as queue
import run_bran_mental_health_source_diagnostic_d13 as mental

ROOT = Path(__file__).resolve().parent
EXPECTED_QUEUE_PROTOCOL_SHA256 = "6ae0bf1d36f290d7a6fd024e014ce8e9e409c6d14903f45cd5fdc29f8a07efa7"
AUDIT_OUT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30" / \
    "D13_MENTAL_HEALTH_SOURCE_DIAGNOSTIC_AUDIT_ATTEMPT1.json"
AUDIT_SCHEMA = "bran-mental-health-source-diagnostic-d13-audit-v1"
ERROR = "bran_mental_health_diagnostic_receipt_audit_failed"


def require(value: Any) -> None:
    if not value:
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_sha(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def validate_source_binding_corrected(binding: dict, frozen: dict,
                                      protocol: dict) -> None:
    """Keep the queue checks while validating the nested folds."""
    expected = {"source_protocol_sha256", "dataset_description_sha256", "source_sha256",
        "source_relative_paths", "fold_hashes", "cd0_receipt_sha256",
        "mapping_receipt_sha256", "public_mapping_sha256", "spec_sha256",
        "code_sha256", "dependency_code_sha256", "original_cd0_code_sha256",
        "original_cd0_failure_sha256", "attempt1_failure_sha256"}
    require(type(binding) is dict and set(binding) == expected)
    for key in ("source_protocol_sha256", "dataset_description_sha256",
                "cd0_receipt_sha256", "mapping_receipt_sha256", "spec_sha256",
                "original_cd0_code_sha256", "original_cd0_failure_sha256",
                "attempt1_failure_sha256"):
        require(_valid_sha(binding[key]))
    for key in ("source_sha256", "public_mapping_sha256", "code_sha256",
                "dependency_code_sha256"):
        values = binding[key]
        require(type(values) is dict and bool(values)
                and all(type(name) is str and _valid_sha(value)
                        for name, value in values.items()))

    folds = binding["fold_hashes"]
    require(type(folds) is dict and set(folds) == {"outer", "inner"}
            and _valid_sha(folds["outer"])
            and type(folds["inner"]) is list and len(folds["inner"]) == 5
            and all(_valid_sha(value) for value in folds["inner"]))
    require(binding["source_relative_paths"] == {
        "participants": "participants.tsv",
        "visits": "clinical_data/visit_occurrence.csv",
        "observation": "clinical_data/observation.csv"})
    for group in ("code_sha256", "dependency_code_sha256"):
        for name, value in binding[group].items():
            if name in protocol["code_sha256"]:
                require(protocol["code_sha256"][name] == value)
    require(frozen["source_binding"] == binding)


@contextmanager
def _corrected_queue_binding_check():
    """Apply one scoped validation fix and always restore the queue code."""
    original = queue._mental_source_binding_ok
    queue._mental_source_binding_ok = validate_source_binding_corrected
    try:
        yield
    finally:
        queue._mental_source_binding_ok = original


def audit_receipts() -> dict[str, Any]:
    queue_protocol_path = queue.OUT / "protocol.json"
    require(_sha(queue_protocol_path) == EXPECTED_QUEUE_PROTOCOL_SHA256)
    queue_protocol = queue.read_json(queue_protocol_path)
    require(queue_protocol == queue.bind_code())
    queue.check_code(queue_protocol)

    before_code = {name: _sha(ROOT / name) for name in mental.CODE_FILES}
    require(before_code == {
        name: queue_protocol["code_sha256"][name] for name in mental.CODE_FILES})
    with _corrected_queue_binding_check():
        receipts = queue.mental_receipts("success", queue_protocol)
    after_code = {name: _sha(ROOT / name) for name in mental.CODE_FILES}
    require(before_code == after_code)

    out = mental.OUT
    file_hashes = {name: _sha(out / name) for name in (
        "protocol.json", "aggregate.json", "replay.json", "completed.json")}
    require(receipts == {
        "protocol_sha256": file_hashes["protocol.json"],
        "aggregate_sha256": file_hashes["aggregate.json"],
        "replay_sha256": file_hashes["replay.json"],
        "completed_sha256": file_hashes["completed.json"],
    })
    require(queue_protocol["code_sha256"] == queue.bind_code()["code_sha256"])
    return {
        "schema": AUDIT_SCHEMA,
        "status": "authenticated_receipt_only_audit_passed",
        "queue_protocol_sha256": EXPECTED_QUEUE_PROTOCOL_SHA256,
        "auditor_code_sha256": _sha(Path(__file__)),
        "queue_code_sha256": queue_protocol["code_sha256"],
        "mental_source_code_sha256": before_code,
        "mental_receipt_sha256": file_hashes,
        "nested_fold_hash_shape_validated": True,
        "queue_success_receipt_checks_reused": True,
        "source_rows_read_by_auditor": False,
        "patient_material_emitted": False,
        "diagnostic_values_reemitted": False,
    }


def write_exclusive(path: Path, value: dict[str, Any]) -> None:
    require(path.parent == ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30"
            and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args()
    if not args.audit_receipts:
        print(json.dumps({"status": "approval_required",
                          "source_rows_read_by_auditor": False}))
        return 2
    report = audit_receipts()
    write_exclusive(AUDIT_OUT, report)
    print(json.dumps({"status": report["status"],
                      "audit_sha256": _sha(AUDIT_OUT),
                      "source_rows_read_by_auditor": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
