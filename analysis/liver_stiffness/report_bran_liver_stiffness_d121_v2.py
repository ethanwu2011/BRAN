"""Render the D121 report, version 2, from the saved clinical run records without reopening inputs."""

from __future__ import annotations

import json
from pathlib import Path

import report_bran_liver_stiffness_d121 as original
import run_bran_liver_stiffness_d121 as clinical


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_LIVER_STIFFNESS_D121_REPORT_V2"
REPORT_ADMITTED = True
ERROR = "bran_liver_stiffness_d121_report_invalid"
_RECEIPT_NAMES = ("protocol.json", "aggregate.json", "completed.json")
_WRAPPER_CODE = (
    "report_bran_liver_stiffness_d121_v2.py",
    "tests/test_report_bran_liver_stiffness_d121_v2.py",
)


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def normalize_saved(saved: object) -> dict:
    """Copy the saved clinical result and separate its audit view of the three run records."""
    _require(type(saved) is dict and set(saved) == {"protocol", "aggregate", "pins", "audit"})
    pins = saved["pins"]
    audit = saved["audit"]
    _require(type(pins) is dict and set(pins) == original._CLINICAL_RECEIPTS)
    _require(type(audit) is dict and type(audit.get("receipts")) is dict
             and audit["receipts"] == pins)
    normalized = dict(saved)
    normalized_audit = dict(audit)
    normalized_audit["receipts"] = {name: pins[name] for name in _RECEIPT_NAMES}
    normalized["audit"] = normalized_audit
    return normalized


def run() -> dict:
    """Create a new V2 report folder after the saved outputs pass their hash checks."""
    _require(REPORT_ADMITTED is True)
    try:
        with clinical.rt.quiet_lock():
            returned = clinical.authenticate_saved(require_audit=True)
            saved = normalize_saved(returned)
            _protocol, aggregate, _pins = original._validate_saved(saved)
            artifacts = original.build_artifacts(aggregate["effects"])
            manifest = original._manifest_base(saved, {
                name: digest for name, digest in original._report_code_hashes().items()
            })
            manifest["report_wrapper_code_sha256"] = {
                name: original._hash_file(ROOT / name) for name in _WRAPPER_CODE
            }
            manifest["report_version"] = "bran-liver-stiffness-d121-report-v2"
            return original.write_bundle(OUT, artifacts, manifest)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def main() -> int:
    if REPORT_ADMITTED is not True:
        print(json.dumps({"status": "report_disabled", "patient_content_emitted": False},
                         sort_keys=True))
        return 2
    try:
        result = run()
    except Exception:
        print(json.dumps({"status": "report_failed", "patient_content_emitted": False},
                         sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
