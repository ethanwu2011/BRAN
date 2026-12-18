"""Retry wrapper for the interrupted D114 run. It changes no analysis code."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import run_bran_renal_functional_form_d114 as original


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT2"
AUDIT = ROOT / "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT2_AUDIT"
OLD_OUT = ROOT / "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT1"
OLD_AUDIT = ROOT / "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT1_AUDIT"
INTERRUPTION_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D114_INTERRUPTION_AND_RETRY.txt"

ORIGINAL_RUNNER_SHA256 = "30fa13cde226797c75b6c23283ac362e35ba6a2806b16dcd75824819907ce424"
ORIGINAL_EFFECT_SHA256 = "bb199f5708cee63e153a06d86289b13b36c437d5e5c9487e9a8653de07cacd41"
CONTRACT_SHA256 = "48d2c244c18a28084ea7d410688c0f20be5831b9e9dd2fb89c99b5944ea370b5"
ATTEMPT1_PROTOCOL_SHA256 = "762ec963bb96d9b9b2824ab3609e36d434d7e8ee12a04b80919cd4b582d9cc6a"
ATTEMPT1_PROGRESS_SHA256 = "0d40cf2dd10acf7f6bd690bcee82c85cfedafd04a6a55838e16b703d8748217c"
INTERRUPTION_NOTE_SHA256 = "8fecf85fd94ada069455b0f06d6ce904545ccd412fe186b6e8eaca92d77943a4"

RETRY_CLOSURE = (
    "run_bran_renal_functional_form_d114_attempt2.py",
    "test_run_bran_renal_functional_form_d114_attempt2.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D114_INTERRUPTION_AND_RETRY.txt",
    "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT1/protocol.json",
    "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT1/progress.json",
)
RETRY_EXECUTION_ADMITTED = True
FLAGS = original.FLAGS
SCHEMA = original.SCHEMA
CONTRACT = original.CONTRACT
D113_CLINICAL_PINS = original.D113_CLINICAL_PINS
BETA_FIELD = original.BETA_FIELD
ERROR = "bran_renal_functional_form_d114_attempt2_contract_failed"
_ORIGINAL_CODE_HASHES = original._code_hashes


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _read_json(path: Path) -> dict:
    _regular_file(path)
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    require(type(value) is dict)
    return value


def _original_code_hashes() -> dict[str, str]:
    return _ORIGINAL_CODE_HASHES()


def _verify_science_and_note() -> None:
    require(_hash(ROOT / "run_bran_renal_functional_form_d114.py")
            == ORIGINAL_RUNNER_SHA256)
    require(_hash(ROOT / "bran_renal_functional_form_effect_d114.py")
            == ORIGINAL_EFFECT_SHA256)
    require(_hash(ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D114_FUNCTIONAL_FORM_CONTRACT.txt")
            == CONTRACT_SHA256)
    require(len(INTERRUPTION_NOTE_SHA256) == 64
            and all(character in "0123456789abcdef" for character in INTERRUPTION_NOTE_SHA256))
    _regular_file(INTERRUPTION_NOTE)
    require(_hash(INTERRUPTION_NOTE) == INTERRUPTION_NOTE_SHA256)


def _verify_attempt1() -> dict:
    require(OLD_OUT.is_dir() and not OLD_OUT.is_symlink())
    require({entry.name for entry in OLD_OUT.iterdir()} == {"protocol.json", "progress.json"})
    require(not OLD_AUDIT.exists() and not OLD_AUDIT.is_symlink())
    protocol_path = OLD_OUT / "protocol.json"
    progress_path = OLD_OUT / "progress.json"
    _regular_file(protocol_path)
    _regular_file(progress_path)
    require(_hash(protocol_path) == ATTEMPT1_PROTOCOL_SHA256)
    require(_hash(progress_path) == ATTEMPT1_PROGRESS_SHA256)

    protocol = _read_json(protocol_path)
    progress = _read_json(progress_path)
    require(protocol.get("schema") == original.SCHEMA + "-protocol"
            and protocol.get("status") == "frozen_before_pair_or_AB_projection"
            and protocol == original._protocol(protocol.get("binding")))
    require(progress == {"schema": original.SCHEMA + "-progress",
                         "phase": "second_axis", **original.FLAGS})
    binding = protocol["binding"]
    code_hashes = _original_code_hashes()
    require(type(binding) is dict
            and binding.get("contract_sha256") == CONTRACT_SHA256
            and binding.get("code_sha256") == code_hashes)
    return {"protocol_sha256": ATTEMPT1_PROTOCOL_SHA256,
            "progress_sha256": ATTEMPT1_PROGRESS_SHA256,
            "phase": progress["phase"],
            "code_sha256": code_hashes}


def verify_retry_inputs() -> dict:
    """Check only the code and the two saved interruption metadata files."""
    _verify_science_and_note()
    return _verify_attempt1()


def _code_hashes() -> dict[str, str]:
    verify_retry_inputs()
    hashes = dict(_original_code_hashes())
    require(not (set(hashes) & set(RETRY_CLOSURE)))
    for name in RETRY_CLOSURE:
        path = ROOT / name
        _regular_file(path)
        hashes[name] = _hash(path)
    require("BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT2/protocol.json" not in hashes
            and "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT2/progress.json" not in hashes)
    return dict(sorted(hashes.items()))


def _bind_attempt2(*, require_fresh: bool):
    """Temporarily redirect the unchanged original runner to attempt2 paths."""
    verify_retry_inputs()
    if require_fresh:
        require(not OUT.exists() and not OUT.is_symlink()
                and not AUDIT.exists() and not AUDIT.is_symlink())
    else:
        require(OUT.is_dir() and not OUT.is_symlink()
                and not AUDIT.exists() and not AUDIT.is_symlink())
    saved = (original.OUT, original.AUDIT, original._code_hashes,
             original.EXECUTION_ADMITTED)
    original.OUT = OUT
    original.AUDIT = AUDIT
    original._code_hashes = _code_hashes
    original.EXECUTION_ADMITTED = True
    return saved


def _restore_original(saved) -> None:
    original.OUT, original.AUDIT, original._code_hashes, original.EXECUTION_ADMITTED = saved


def run_after_main_review() -> dict:
    require(RETRY_EXECUTION_ADMITTED is True)
    saved = _bind_attempt2(require_fresh=True)
    try:
        return original.run_after_main_review()
    finally:
        _restore_original(saved)


def audit_receipts() -> dict:
    saved = _bind_attempt2(require_fresh=False)
    try:
        return original.audit_receipts()
    finally:
        _restore_original(saved)


def verify_saved_audit() -> dict:
    verify_retry_inputs()
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {entry.name for entry in AUDIT.iterdir()} == {"audit.json"})
    saved = (original.OUT, original.AUDIT, original._code_hashes,
             original.EXECUTION_ADMITTED)
    original.OUT = OUT
    original.AUDIT = AUDIT
    original._code_hashes = _code_hashes
    original.EXECUTION_ADMITTED = True
    try:
        return original.verify_saved_audit()
    finally:
        _restore_original(saved)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    modes.add_argument("--verify-saved-audit", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    try:
        with original.source_run.d95run.parent._locked_quiet():
            if args.verify_saved_audit:
                verify_saved_audit()
                status = "saved_byte_audit_passed"
            elif args.audit_receipts:
                audit_receipts()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_saved_receipt_audit"
            ok = True
    except Exception:
        status = ("closed_saved_receipt_audit_failure"
                  if args.audit_receipts or args.verify_saved_audit
                  else "closed_technical_failure")
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
