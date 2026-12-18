"""Second run of the D112 clinical evaluation after a technical failure.

It reuses the source cache and every fixed clinical and survey rule. It changes
only the readout, which comes from bran_ogtt_triage_readout_d112_r2.py, after
the saved pre-fit diagnostic confirmed the cause of the failure.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import run_bran_ogtt_triage_d112 as sealed
import diagnose_bran_ogtt_triage_d112_prefit as diagnostic


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OGTT_TRIAGE_D112_CLINICAL_ATTEMPT2"
AUDIT = ROOT / "BRAN_OGTT_TRIAGE_D112_CLINICAL_ATTEMPT2_AUDIT"
SCHEMA = "bran-ogtt-triage-d112-clinical-attempt2-v1"
ERROR = "bran_ogtt_triage_d112_attempt2_failed"
READOUT_MODULE = "bran_ogtt_triage_readout_d112_r2"
REPAIR_CODE = (
    "run_bran_ogtt_triage_d112_attempt2.py",
    "test_run_bran_ogtt_triage_d112_attempt2.py",
    "bran_ogtt_triage_readout_d112_r2.py",
    "test_bran_ogtt_triage_readout_d112_r2.py",
    "diagnose_bran_ogtt_triage_d112_prefit.py",
    "test_diagnose_bran_ogtt_triage_d112_prefit.py",
)
PHASES = (
    "authentication", "first_clinical_pass", "between_pass_authentication",
    "second_clinical_pass", "private_replay", "post_authentication", "completed",
    "saved_byte_audit",
)
FLAGS = {"patient_content_emitted": False, "source_reprojected": False,
         "original_attempt_overwritten": False, "new_axis_fitted": False,
         "frozen_R7_fold": 0}


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _repair_code_hashes() -> dict[str, str]:
    return {name: sealed._hash(ROOT / name) for name in REPAIR_CODE}


def _readout():
    module = importlib.import_module(READOUT_MODULE)
    original = sealed.readout
    require(module is not original
            and tuple(module.STRATEGIES) == tuple(original.STRATEGIES)
            and module.TRAIN_KEYS == original.TRAIN_KEYS
            and module.EVALUATION_KEYS == original.EVALUATION_KEYS
            and module.LAB_FIELDS == original.LAB_FIELDS
            and module.LOG_FLOORS == original.LOG_FLOORS
            and module.MIN_CYCLE_ROWS == original.MIN_CYCLE_ROWS
            and module.MIN_CLASS_ROWS == original.MIN_CLASS_ROWS
            and module.LOGISTIC_C == original.LOGISTIC_C
            and module.LOGISTIC_TOL == original.LOGISTIC_TOL
            and module.LOGISTIC_MAX_ITER == original.LOGISTIC_MAX_ITER)
    return module


def _diagnostic_receipt(pins: dict[str, str]) -> dict:
    require(type(pins) is dict and set(pins) == {
        "protocol.json", "result.json", "completed.json"}
        and all(sealed._hex(value) for value in pins.values()))
    diagnostic._preflight()
    folder = diagnostic.OUT
    require(folder.is_dir() and not folder.is_symlink()
            and {path.name for path in folder.iterdir()} == set(pins)
            and all(sealed._hash(folder / name) == digest
                    for name, digest in pins.items()))
    protocol = sealed._read(folder / "protocol.json")
    result = sealed._read(folder / "result.json")
    completed = sealed._read(folder / "completed.json")
    require(protocol["schema"] == diagnostic.SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_cache_validation"
            and protocol["original_protocol_sha256"] == diagnostic.ORIGINAL_PROTOCOL_SHA256
            and protocol["original_failure_sha256"] == diagnostic.ORIGINAL_FAILURE_SHA256
            and protocol["source_receipts_sha256"] == diagnostic.SOURCE_RECEIPT_PINS
            and protocol["sealed_runner_sha256"] == diagnostic.SEALED_RUNNER_SHA256
            and protocol["sealed_readout_sha256"] == diagnostic.SEALED_READOUT_SHA256
            and protocol["diagnostic_code_sha256"]
                == sealed._hash(ROOT / "diagnose_bran_ogtt_triage_d112_prefit.py")
            and protocol["diagnostic_test_sha256"]
                == sealed._hash(ROOT / "test_diagnose_bran_ogtt_triage_d112_prefit.py")
            and protocol["private_cache_sha256"]
                == sealed._read(sealed.SOURCE_OUT / "completed.json")["private_cache_sha256"]
            and result["schema"] == diagnostic.SCHEMA + "-result"
            and result["status"] == "canonical_zero_validation_gate_confirmed"
            and diagnostic.ORIGINAL_READOUT_GATE_SITE in result["code_sites"]
            and result["canonical_floor_equivalent"] is True
            and result["corrected_common_validation_passed"] is True
            and result["patient_content_emitted"] is False
            and result["outcomes_decoded"] is False
            and result["model_read"] is False
            and result["readout_fitted"] is False
            and result["scores_computed"] is False
            and completed == {
                "schema": diagnostic.SCHEMA + "-completed",
                "status": "completed_pending_review",
                "protocol_sha256": pins["protocol.json"],
                "result_sha256": pins["result.json"],
                "patient_content_emitted": False})
    return {"receipt_sha256": dict(pins),
            "original_protocol_sha256": diagnostic.ORIGINAL_PROTOCOL_SHA256,
            "original_failure_sha256": diagnostic.ORIGINAL_FAILURE_SHA256,
            "confirmed_defect": "canonical_observed_zero_readout_gate"}


def _authentication(diagnostic_pins: dict[str, str], source_pins: dict[str, str]):
    require(source_pins == diagnostic.SOURCE_RECEIPT_PINS)
    repair = _diagnostic_receipt(diagnostic_pins)
    corrected = _readout()
    binding, bound = sealed._clinical_authentication(source_pins)
    require(binding["source_receipt_sha256"] == diagnostic.SOURCE_RECEIPT_PINS
            and binding["private_cache_sha256"]
                == sealed._read(sealed.SOURCE_OUT / "completed.json")["private_cache_sha256"]
            and binding["code_sha256"]["run_bran_ogtt_triage_d112.py"]
                == diagnostic.SEALED_RUNNER_SHA256
            and binding["code_sha256"]["bran_ogtt_triage_readout_d112.py"]
                == diagnostic.SEALED_READOUT_SHA256)
    return {"source_and_fixed_binding": binding, "technical_repair": repair,
            "repair_code_sha256": _repair_code_hashes()}, bound, corrected


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    next_path = OUT / "progress.next.json"
    sealed._write(next_path, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(next_path, OUT / "progress.json")


def _safe_sites(error: BaseException) -> list[dict]:
    allowed = {name for name in REPAIR_CODE} | {
        "run_bran_ogtt_triage_d112.py", "bran_ogtt_state_d96.py",
        "bran_ogtt_i_state_d112.py", "bran_ogtt_triage_d112.py",
        "bran_bronchodilator_state_d93.py", "bran_broad_clinical_state_v1.py",
    }
    found = []
    pending = [error]
    seen = set()
    while pending and len(found) < 16:
        item = pending.pop(0)
        if id(item) in seen:
            continue
        seen.add(id(item))
        trace = item.__traceback__
        while trace is not None and len(found) < 16:
            path = Path(trace.tb_frame.f_code.co_filename)
            if path.parent == ROOT and path.name in allowed:
                site = {"module": path.name, "line": int(trace.tb_lineno)}
                if site not in found:
                    found.append(site)
            trace = trace.tb_next
        if item.__cause__ is not None:
            pending.append(item.__cause__)
        if item.__context__ is not None:
            pending.append(item.__context__)
    return found


def _failure(folder: Path, phase: str, error: BaseException, *, audit: bool = False) -> None:
    if (not folder.is_dir() or folder.is_symlink()
            or (folder / "failure.json").exists()
            or (folder / "completed.json").exists()):
        return
    try:
        sealed._write(folder / "failure.json", {
            "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
            "status": "closed_saved_byte_audit_failure" if audit else "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "code_sites": _safe_sites(error), **FLAGS})
    except Exception:
        return


def _clinical_pass_r2(fg: dict, i: dict, bound, binding: dict, corrected):
    original = sealed.readout
    require(original is not corrected)
    sealed.readout = corrected
    try:
        return sealed._clinical_pass(fg, i, bound, binding)
    finally:
        sealed.readout = original


def _run(diagnostic_pins: dict[str, str], source_pins: dict[str, str]) -> dict:
    sealed._mkdir_exclusive(OUT)
    phase = "authentication"
    try:
        _progress(phase)
        auth, bound, corrected = _authentication(diagnostic_pins, source_pins)
        sealed._write(OUT / "protocol.json", {
            "schema": SCHEMA + "-protocol",
            "status": "frozen_before_attempt2_scoring",
            "authentication": auth,
            "scientific_protocol_sha256": sealed.CONTRACT_SHA256,
            "capacity_fraction": sealed.triage.CONFIG.capacity_fraction,
            "bootstrap_replicates": sealed.triage.CONFIG.bootstrap_replicates,
            "bootstrap_seed": sealed.triage.CONFIG.bootstrap_seed,
            "readout_strategies": list(corrected.STRATEGIES), **FLAGS})
        cache = sealed.SOURCE_OUT / "private_source_cache.npz"
        require(sealed._hash(cache)
                == auth["source_and_fixed_binding"]["private_cache_sha256"])
        fg, i = sealed._load_cache(cache)
        phase = "first_clinical_pass"
        _progress(phase)
        first, first_private = _clinical_pass_r2(
            fg, i, bound, auth["source_and_fixed_binding"], corrected)
        phase = "between_pass_authentication"
        _progress(phase)
        require(_authentication(diagnostic_pins, source_pins)[0] == auth)
        phase = "second_clinical_pass"
        _progress(phase)
        second, second_private = _clinical_pass_r2(
            fg, i, bound, auth["source_and_fixed_binding"], corrected)
        phase = "private_replay"
        _progress(phase)
        require(first == second and first_private == second_private)
        phase = "post_authentication"
        _progress(phase)
        require(_authentication(diagnostic_pins, source_pins)[0] == auth
                and sealed._hash(cache)
                    == auth["source_and_fixed_binding"]["private_cache_sha256"])
        sealed._validate_clinical_aggregate(first)
        sealed._write(OUT / "aggregate.json", first)
        phase = "completed"
        _progress(phase)
        sealed._write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_pending_saved_byte_audit",
            "protocol_sha256": sealed._hash(OUT / "protocol.json"),
            "aggregate_sha256": sealed._hash(OUT / "aggregate.json"),
            "progress_sha256": sealed._hash(OUT / "progress.json"),
            "exact_private_replay_equal": True, **FLAGS})
        return {"status": "completed_pending_saved_byte_audit",
                "clinical_status": first["status"], **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_audit_expected() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    protocol = sealed._read(OUT / "protocol.json")
    aggregate = sealed._read(OUT / "aggregate.json")
    completed = sealed._read(OUT / "completed.json")
    progress = sealed._read(OUT / "progress.json")
    fixed = protocol["authentication"]["source_and_fixed_binding"]
    repair = protocol["authentication"]["technical_repair"]
    diagnostic_pins = repair["receipt_sha256"]
    diagnostic_paths = {name: diagnostic.OUT / name
                        for name in ("protocol.json", "result.json", "completed.json")}
    source_paths = {"protocol.json": sealed.SOURCE_OUT / "protocol.json",
                    "aggregate.json": sealed.SOURCE_OUT / "aggregate.json",
                    "completed.json": sealed.SOURCE_OUT / "completed.json",
                    "audit.json": sealed.SOURCE_AUDIT / "audit.json"}
    require(set(protocol) == {"schema", "status", "authentication",
                              "scientific_protocol_sha256", "capacity_fraction",
                              "bootstrap_replicates", "bootstrap_seed",
                              "readout_strategies", *FLAGS}
            and all(protocol[name] == expected for name, expected in FLAGS.items())
            and set(protocol["authentication"]) == {
                "source_and_fixed_binding", "technical_repair", "repair_code_sha256"}
            and sealed._hash(sealed.CLINICAL_OUT / "protocol.json")
                == diagnostic.ORIGINAL_PROTOCOL_SHA256
            and sealed._hash(sealed.CLINICAL_OUT / "failure.json")
                == diagnostic.ORIGINAL_FAILURE_SHA256
            and fixed == sealed._read(sealed.CLINICAL_OUT / "protocol.json")["binding"]
            and fixed["code_sha256"] == sealed._code_hashes()
            and fixed["documents_sha256"] == sealed._document_hashes()
            and fixed["runtime_versions"] == sealed._runtime_versions()
            and fixed["source_code_sha256"]
                == sealed._read(sealed.SOURCE_OUT / "protocol.json")["authentication"]["code_sha256"]
            and set(source_paths) == set(diagnostic.SOURCE_RECEIPT_PINS)
            and all(sealed._hash(source_paths[name]) == digest
                    for name, digest in diagnostic.SOURCE_RECEIPT_PINS.items())
            and type(diagnostic_pins) is dict
            and set(diagnostic_pins) == set(diagnostic_paths)
            and all(sealed._hash(diagnostic_paths[name]) == diagnostic_pins[name]
                    for name in diagnostic_paths)
            and sealed._read(diagnostic.OUT / "protocol.json")["diagnostic_code_sha256"]
                == sealed._hash(ROOT / "diagnose_bran_ogtt_triage_d112_prefit.py")
            and sealed._read(diagnostic.OUT / "protocol.json")["diagnostic_test_sha256"]
                == sealed._hash(ROOT / "test_diagnose_bran_ogtt_triage_d112_prefit.py")
            and sealed._read(diagnostic.OUT / "result.json")["status"]
                == "canonical_zero_validation_gate_confirmed"
            and sealed._read(diagnostic.OUT / "completed.json")["status"]
                == "completed_pending_review"
            and protocol["schema"] == SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_attempt2_scoring"
            and protocol["authentication"]["repair_code_sha256"] == _repair_code_hashes()
            and repair["confirmed_defect"]
                == "canonical_observed_zero_readout_gate"
            and repair["original_protocol_sha256"] == diagnostic.ORIGINAL_PROTOCOL_SHA256
            and repair["original_failure_sha256"] == diagnostic.ORIGINAL_FAILURE_SHA256
            and fixed["source_receipt_sha256"]
                == diagnostic.SOURCE_RECEIPT_PINS
            and protocol["scientific_protocol_sha256"] == sealed.CONTRACT_SHA256
            and protocol["capacity_fraction"] == sealed.triage.CONFIG.capacity_fraction
            and protocol["bootstrap_replicates"] == sealed.triage.CONFIG.bootstrap_replicates
            and protocol["bootstrap_seed"] == sealed.triage.CONFIG.bootstrap_seed
            and protocol["readout_strategies"] == list(_readout().STRATEGIES)
            and all(aggregate[name] == expected for name, expected in sealed.FLAGS.items())
            and progress == {"schema": SCHEMA + "-progress", "phase": "completed", **FLAGS}
            and completed == {
                "schema": SCHEMA + "-completed",
                "status": "completed_pending_saved_byte_audit",
                "protocol_sha256": sealed._hash(OUT / "protocol.json"),
                "aggregate_sha256": sealed._hash(OUT / "aggregate.json"),
                "progress_sha256": sealed._hash(OUT / "progress.json"),
                "exact_private_replay_equal": True, **FLAGS})
    sealed._validate_clinical_aggregate(aggregate)
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": sealed._hash(OUT / "protocol.json"),
            "aggregate_sha256": sealed._hash(OUT / "aggregate.json"),
            "progress_sha256": sealed._hash(OUT / "progress.json"),
            "completed_sha256": sealed._hash(OUT / "completed.json"),
            "source_cache_or_checkpoint_decoded": False, **FLAGS}


def run_after_main_review(
    *, diagnostic_pins: dict[str, str], source_pins: dict[str, str], admitted: bool = False,
) -> dict:
    require(admitted is True)
    with sealed._locked_quiet():
        return _run(diagnostic_pins, source_pins)


def audit_receipts() -> dict:
    with sealed._locked_quiet():
        sealed._mkdir_exclusive(AUDIT)
        try:
            result = _saved_audit_expected()
            sealed._write(AUDIT / "audit.json", result)
            return {"status": "saved_byte_audit_passed", **FLAGS}
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            _failure(AUDIT, "saved_byte_audit", error, audit=True)
            raise ValueError(ERROR) from None


def verify_saved_audit() -> dict:
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {path.name for path in AUDIT.iterdir()} == {"audit.json"}
            and sealed._read(AUDIT / "audit.json") == _saved_audit_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def main() -> dict:
    """Command-line entry point. It only returns a not-started status."""
    return {"status": "not_started", **FLAGS}


if __name__ == "__main__":
    main()
