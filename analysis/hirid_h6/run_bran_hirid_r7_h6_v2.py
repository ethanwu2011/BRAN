"""Compatibility wrapper for H6 attempt 2.

The fixed H3 selector reports the phase ``manifest_preflight`` after source
selection. The H6 list of allowed phases in attempt 1 left out that existing
callback phase. This wrapper adds that one phase for the duration of the run
and adds its own files to the hashed H6 code closure. It does not change the
H6 evaluator, readers, model or scientific parameters.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Iterator

import run_bran_hirid_r7_h6 as h6


ROOT = Path(__file__).resolve().parent
ATTEMPT1_PROTOCOL_SHA256 = "dad099a8633d9348147d86cedf3d0677c758cce3c8978ddd994738db77339caa"
ATTEMPT1_FAILURE_SHA256 = "d69415aafe964a30fb9d33b4dddde9ba6353bcab0848aa5fe94c4c01fb0a6683"
ATTEMPT1_FAILURE = {
    "error_code": "bran_hirid_r7_h6_execution_failed",
    "patient_level_output_emitted": False,
    "phase": "source_selection",
    "status": "technical_failure",
}
ATTEMPT1_FILES = frozenset({"protocol.json", "progress.json", "failure.json"})
EXTRA_CODE = (
    "run_bran_hirid_r7_h6_v2.py",
    "test_run_bran_hirid_r7_h6_v2.py",
    "BRAN_HIRID_R7_H6_ATTEMPT2_CORRECTION.md",
    "run_bran_hirid_r7_h6_attempt2.sh",
)
ORIGINAL_CODE = tuple(h6.CODE)
ORIGINAL_PHASES = tuple(h6.PHASES)
_PATCH_LOCK = threading.RLock()


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError(h6.ERROR) from None


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_json(path: Path) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 5_000_000)

    def unique(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda _value: _require(False))
    _require(type(value) is dict)
    return value


def _validate_attempt1_terminal(
    out: Path,
    *,
    expected_protocol_sha256: str,
    expected_failure_sha256: str,
    current_original_code: dict[str, str],
) -> dict[str, Any]:
    """Validate the attempt 1 failure record, which holds aggregate fields only."""
    _require(out.is_dir() and not out.is_symlink())
    entries = tuple(out.iterdir())
    _require({entry.name for entry in entries} == ATTEMPT1_FILES)
    _require(all(entry.is_file() and not entry.is_symlink() and entry.stat().st_nlink == 1
                 for entry in entries))

    protocol_path = out / "protocol.json"
    progress_path = out / "progress.json"
    failure_path = out / "failure.json"
    protocol_sha256 = _digest(protocol_path)
    failure_sha256 = _digest(failure_path)
    _require(protocol_sha256 == expected_protocol_sha256
             and failure_sha256 == expected_failure_sha256)

    protocol = _safe_json(protocol_path)
    _require(set(protocol) == {
        "schema", "binding", "source", "frozen_before_source_selection_and_fitting",
        "patient_level_output_emitted",
    } and protocol["schema"] == h6.PROTOCOL_SCHEMA
            and protocol["frozen_before_source_selection_and_fitting"] is True
            and protocol["patient_level_output_emitted"] is False)
    binding = protocol["binding"]
    _require(type(binding) is dict and set(binding) == {
        "plan_sha256", "code_sha256", "h4", "h5", "source", "h4_role_pin",
        "h5_receipt_sha256", "patient_level_output_emitted",
    } and binding["patient_level_output_emitted"] is False
            and protocol["source"] == binding["source"]
            and binding["code_sha256"] == current_original_code)

    failure = _safe_json(failure_path)
    _require(failure == ATTEMPT1_FAILURE)
    progress = _safe_json(progress_path)
    _require(progress == {
        "phase": "source_selection",
        "patient_level_output_emitted": False,
    })
    return {
        "protocol_sha256": protocol_sha256,
        "failure_sha256": failure_sha256,
        "phase": failure["phase"],
        "error_code": failure["error_code"],
        "status": failure["status"],
        "patient_level_output_emitted": False,
    }


def verify_attempt1_failure(out: Path | None = None) -> dict[str, Any]:
    """Check the exact attempt 1 failure record and that the H6 code hashes are unchanged."""
    failure_dir = h6.paths(1) if out is None else Path(out)
    current_code = {name: h6.sha(ROOT / name) for name in ORIGINAL_CODE}
    return _validate_attempt1_terminal(
        failure_dir,
        expected_protocol_sha256=ATTEMPT1_PROTOCOL_SHA256,
        expected_failure_sha256=ATTEMPT1_FAILURE_SHA256,
        current_original_code=current_code,
    )


@contextmanager
def _attempt2_compatibility_globals() -> Iterator[None]:
    """Temporarily add the missing phase and this wrapper's code files."""
    with _PATCH_LOCK:
        original_phases = h6.PHASES
        original_code = h6.CODE
        selector_phase = original_phases.index("source_selection")
        h6.PHASES = (
            original_phases[:selector_phase + 1]
            + ("manifest_preflight",)
            + original_phases[selector_phase + 1:]
        )
        h6.CODE = original_code + EXTRA_CODE
        try:
            yield
        finally:
            h6.PHASES = original_phases
            h6.CODE = original_code


def authenticate(h5_audit_receipt: Path = h6.H5_AUDIT_RECEIPT) -> dict[str, Any]:
    """Preflight without inference. The code hashes H6 returns include this wrapper."""
    verify_attempt1_failure()
    with _attempt2_compatibility_globals():
        return h6.authenticate(h5_audit_receipt)


def run(attempt: int = 2, h5_audit_receipt: Path = h6.H5_AUDIT_RECEIPT):
    _require(type(attempt) is int and attempt == 2)
    verify_attempt1_failure()
    with _attempt2_compatibility_globals():
        return h6.run(2, h5_audit_receipt)


def audit(attempt: int = 2, h5_audit_receipt: Path = h6.H5_AUDIT_RECEIPT):
    _require(type(attempt) is int and attempt == 2)
    verify_attempt1_failure()
    with _attempt2_compatibility_globals():
        return h6.audit(2, h5_audit_receipt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, default=2)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--h5-audit-receipt", type=Path, default=h6.H5_AUDIT_RECEIPT)
    args = parser.parse_args()
    try:
        value = (audit(args.attempt, args.h5_audit_receipt) if args.audit
                 else run(args.attempt, args.h5_audit_receipt))
        print(json.dumps(value, sort_keys=True))
        return 0 if value["status"] in (
            "completed_pending_separate_audit", "unsupported_pending_separate_audit",
            "aggregate_terminal_authenticated",
        ) else 1
    except BaseException:
        print(json.dumps({"status": "closed_failure", "patient_level_output_emitted": False},
                         sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
