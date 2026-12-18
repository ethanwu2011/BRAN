"""D114 sensitivity of the D113 cystatin C effects to the form of creatinine adjustment.

Rebuilds the fixed D2R pair, projects the D113 NHANES source data, scores the BRAN and
raw axes and refits the D113 model with log creatinine entered as a five-knot restricted
cubic spline. The reference fit must reproduce the saved D113 coefficients. Two full
passes run and must agree.

    python run_bran_renal_functional_form_d114.py --run-after-main-review
    python run_bran_renal_functional_form_d114.py --audit-receipts
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

import bran_renal_functional_form_effect_d114 as effect
import bran_renal_context_source_d113 as source
import bran_cystatin_state_d95 as state
import run_bran_renal_context_source_d113 as source_run
import run_bran_renal_context_d113 as d113run
import run_bran_cystatin_d95 as d95run


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT1"
AUDIT = ROOT / "BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D114_FUNCTIONAL_FORM_CONTRACT.txt"
CONTRACT_SHA256 = "48d2c244c18a28084ea7d410688c0f20be5831b9e9dd2fb89c99b5944ea370b5"
SCHEMA = "bran-renal-functional-form-d114-run-v1"
ERROR = "bran_renal_functional_form_d114_contract_failed"
EXECUTION_ADMITTED = True
# SHA-256 of the four saved D113 clinical run files.
D113_CLINICAL_PINS = {
    "protocol.json": "9780b983114affa5cfd73f045ceb0b8ea98d3dc9c0c249d39e8e5609bea8bdd1",
    "aggregate.json": "061c6836e4574c81cb9ac3247e92328763cfadef78e5e592051ad9b144bd6f2f",
    "completed.json": "914c2fe53013a2317543f68b7697805dfad92689dd2f8eca31adc9ad58e2b426",
    "audit.json": "6627ffa14839b7c00f8bcc8c7575f2faf1179c006d820c7f9bc8f2136d1fd9a3",
}
PHASES = ("authentication", "first_axis", "first_source", "first_state", "first_effect",
          "between_pass_authentication", "second_axis", "second_source", "second_state",
          "second_effect", "private_replay", "post_authentication", "completed")
FLAGS = {"patient_content_emitted": False,
         "source_or_checkpoint_read_during_saved_audit": False,
         "old_effect_rerun": False, "private_cache_written": False,
         "new_axis_fitted": False, "frozen_R7_fold": 0}
NEW_CODE = (
    "run_bran_renal_functional_form_d114.py",
    "test_run_bran_renal_functional_form_d114.py",
    "bran_renal_functional_form_effect_d114.py",
    "test_bran_renal_functional_form_effect_d114.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D114_FUNCTIONAL_FORM_CONTRACT.txt",
)
ALLOWED_CLASSES = d95run.ALLOWED_CLASSES
BETA_FIELD = "beta_log_cystatin_per_original_AI_reference_SD"
REFERENCE_REL_TOL = 1e-10
REFERENCE_ABS_TOL = 1e-12
UNSUPPORTED_GATE_REASONS = frozenset({
    "source", "support", "input_unavailable", "design", "knot_ties", "context_aliased"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hash(path: Path) -> str:
    return source_run._hash(path)


def _read(path: Path) -> dict:
    return source_run._read(path)


def _write(path: Path, value: dict) -> None:
    source_run._write(path, value)


def _code_hashes() -> dict[str, str]:
    local = set(NEW_CODE) | set(d113run.NEW_CODE) | set(source_run.CODE) | set(d95run.OWN_CODE)
    paths = {name: ROOT / name for name in local}
    paths.update(d95run.OTHER_CODE)
    return {name: _hash(path) for name, path in sorted(paths.items())}


def _d113_receipt() -> tuple[dict, dict, dict[str, float]]:
    require(type(D113_CLINICAL_PINS) is dict and set(D113_CLINICAL_PINS) == {
        "protocol.json", "aggregate.json", "completed.json", "audit.json"}
        and all(source_run._hex(value) for value in D113_CLINICAL_PINS.values()))
    require(d113run.verify_saved_audit()["status"] == "saved_byte_audit_passed")
    paths = {"protocol.json": d113run.OUT / "protocol.json",
             "aggregate.json": d113run.OUT / "aggregate.json",
             "completed.json": d113run.OUT / "completed.json",
             "audit.json": d113run.AUDIT / "audit.json"}
    require(all(_hash(path) == D113_CLINICAL_PINS[name] for name, path in paths.items()))
    protocol, aggregate = _read(paths["protocol.json"]), _read(paths["aggregate.json"])
    require(protocol == d113run._protocol(protocol["binding"])
            and aggregate["schema"] == d113run.SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_fixed_family"
            and aggregate["protocol_sha256"] == D113_CLINICAL_PINS["protocol.json"]
            and aggregate["two_full_private_passes_equal"] is True
            and aggregate["original_bran_digest_equal"] is True
            and aggregate["original_raw_digest_equal"] is True)
    d113run.effect.validate_report(aggregate["effect"])
    original = aggregate["effect"]["family"]
    accepted = {}
    for branch in ("bran", "raw"):
        cell = original["joint_" + branch]
        value = cell[BETA_FIELD]
        require(cell["status"] == "supported"
                and type(value) is float and math.isfinite(value))
        accepted[branch] = value
    return protocol, aggregate, accepted


def _reference_match(report: dict, accepted: dict[str, float]) -> None:
    require(type(accepted) is dict and set(accepted) == {"bran", "raw"})
    effect.validate_report(report)
    reference = report["descriptive_reference"]
    require(type(reference) is dict and set(reference) == set(accepted))
    statuses = {reference[branch]["status"] for branch in ("bran", "raw")}
    if statuses == {"unsupported"}:
        cells = list(reference.values()) + list(report["family"].values())
        reasons = {cell["reason"] for cell in cells}
        require(all(cell["status"] == "unsupported" for cell in cells)
                and len(reasons) == 1 and next(iter(reasons)) in UNSUPPORTED_GATE_REASONS)
        return
    require(statuses == {"supported"})
    for branch in ("bran", "raw"):
        cell = reference[branch]
        value = cell[BETA_FIELD]
        require(cell["status"] == "supported" and cell["reason"] is None
                and type(value) is float and math.isfinite(value)
                and math.isclose(value, accepted[branch],
                                 rel_tol=REFERENCE_REL_TOL, abs_tol=REFERENCE_ABS_TOL))


def preflight(*, live_source: bool) -> dict:
    require(EXECUTION_ADMITTED is True and _hash(CONTRACT) == CONTRACT_SHA256)
    old_protocol, _old_aggregate, accepted = _d113_receipt()
    old_binding = old_protocol["binding"]
    source_protocol, source_aggregate = d113run._source_receipt()
    bound = d95run._d2r_binding()
    i1, model, receipt = d95run._original_bindings(bound)
    require(old_binding["source_receipt_sha256"] == d113run.SOURCE_PINS
            and old_binding["source_files"] == source_protocol["source_files"]
            and old_binding["source_code_sha256"] == source_protocol["code_sha256"]
            and old_binding["source_combined_support"] is source_aggregate["combined_source_support"] is True
            and old_binding["d2r_protocol_sha256"] == bound.protocol_sha256
            and old_binding["d2r_aggregate_sha256"] == bound.aggregate_sha256
            and old_binding["d2r_frozen_sha256"] == bound.frozen_sha256
            and old_binding["d2r_raw_sha256"] == bound.raw_sha256
            and old_binding["d2r_image_quality_mode"] == bound.image_quality_mode
            and old_binding["i1_binding"] == i1
            and old_binding["model_binding_R7"] == model["R7"]
            and old_binding["model_receipt"] == receipt)
    if live_source:
        for key in sorted(source_protocol["source_files"]):
            source_run.d95run.parent._verify_one_source(source_protocol["source_files"], key)
    return {"d113_clinical_receipt_sha256": dict(D113_CLINICAL_PINS),
            "d113_source_receipt_sha256": dict(d113run.SOURCE_PINS),
            "d113_clinical_code_sha256": old_binding["code_sha256"],
            "d113_source_code_sha256": source_protocol["code_sha256"],
            "source_files": source_protocol["source_files"],
            "source_combined_support": True,
            "accepted_d113_joint_beta": accepted,
            "d2r_protocol_sha256": bound.protocol_sha256,
            "d2r_aggregate_sha256": bound.aggregate_sha256,
            "d2r_frozen_sha256": bound.frozen_sha256,
            "d2r_raw_sha256": bound.raw_sha256,
            "d2r_image_quality_mode": bound.image_quality_mode,
            "i1_binding": i1, "model_binding_R7": model["R7"],
            "model_receipt": receipt, "contract_sha256": CONTRACT_SHA256,
            "code_sha256": _code_hashes()}


def _protocol(binding: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_pair_or_AB_projection",
            "binding": binding, "question": "terminal_serum_creatinine_functional_form",
            "comparison": "flexible_minus_original_D113_joint_same_person",
            "four_effect_family": list(effect.FAMILY_KEYS),
            "reference_rel_tol": REFERENCE_REL_TOL,
            "reference_abs_tol": REFERENCE_ABS_TOL,
            "R7_frame": "fold0_clinical_only_19_fields_plus_typed_age", **FLAGS}


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _effect_inputs(projected, scored: state.PrivateCystatinStateScores) -> dict:
    require(type(scored) is state.PrivateCystatinStateScores)
    fields = source.effect_arrays(projected)
    inputs = {key: np.array(fields[key], copy=True)
              for key in effect.INPUT_KEYS - {"bran_score", "raw_score", "age_spline4"}}
    inputs.update(bran_score=np.array(scored.bran_score, copy=True),
                  raw_score=np.array(scored.raw_score, copy=True),
                  age_spline4=np.array(scored.age_spline4, copy=True))
    require(set(inputs) == effect.INPUT_KEYS)
    return inputs


def _pass(bound, binding: dict, *, phase_prefix: str):
    require(phase_prefix in ("first", "second"))
    _progress(phase_prefix + "_axis")
    backend = d95run._backend(bound, binding)
    original = backend.stage_a(d95run._QuietPhase())
    fixed = state.reconstruct_pair(original, bound.parameters,
                                   binding["d2r_frozen_sha256"], binding["d2r_raw_sha256"])
    del original
    _progress(phase_prefix + "_source")
    deps = source_run.d95run.parent._dependencies(ROOT)
    projected = source_run._project({"source_files": binding["source_files"]}, deps)
    require(projected.report["combined_support"] is True)
    _progress(phase_prefix + "_state")
    model, transform, snapshot = backend._models[0]
    scored = state.infer_and_score(
        source.effect_arrays(projected.projection), fixed, model, transform,
        binding["model_binding_R7"]["binding"]["transform_sha256"])
    backend._unchanged(model, transform, snapshot)
    _progress(phase_prefix + "_effect")
    analysis = effect.analyze_family(_effect_inputs(projected.projection, scored))
    _reference_match(analysis.aggregate, binding["accepted_d113_joint_beta"])
    return fixed, projected, scored, analysis


def _replay_equal(first, second) -> bool:
    return (bool(d95run._pair_equal(first[0], second[0]))
            and source_run._private_equal(first[1], second[1])
            and state.private_equal(first[2], second[2])
            and effect.same_private_analysis(first[3], second[3])
            and first[3].aggregate == second[3].aggregate)


def _safe_trace(error: BaseException) -> list[dict]:
    permitted = {Path(name).name for name in NEW_CODE} | {
        Path(name).name for name in d113run.NEW_CODE} | {
        Path(name).name for name in source_run.CODE} | {
        Path(name).name for name in d95run.OWN_CODE} | set(d95run.OTHER_CODE)
    frames = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen and len(seen) < 6:
        seen.add(id(current))
        trace = current.__traceback__
        while trace is not None:
            path = Path(trace.tb_frame.f_code.co_filename)
            if path.name in permitted and path.parent in (ROOT, d95run._D2R,
                                                            d95run._F6X, d95run._DR99):
                name = type(current).__name__
                frames.append({"module": path.name, "line": int(trace.tb_lineno),
                               "error_class": name if name in ALLOWED_CLASSES else "other"})
            trace = trace.tb_next
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return frames[-12:]


def _last_progress_phase(fallback: str) -> str:
    try:
        progress = _read(OUT / "progress.json")
        if (progress.get("schema") == SCHEMA + "-progress"
                and progress.get("phase") in PHASES):
            return progress["phase"]
    except Exception:
        pass
    return fallback if fallback in PHASES else "authentication"


def _failure(folder: Path, phase: str, error: BaseException, *, audit=False) -> None:
    if not folder.is_dir() or folder.is_symlink():
        return
    marker = folder / "failure.json"
    if marker.exists() or (folder / "completed.json").exists() or (folder / "audit.json").exists():
        return
    try:
        trace = _safe_trace(error)
        _write(marker, {"schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
                        "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
                        "phase": phase if audit else _last_progress_phase(phase),
                        "error_class": type(error).__name__ if type(error).__name__ in ALLOWED_CLASSES else "other",
                        "code_site": trace[-1] if trace else None,
                        "safe_code_trace": trace, **FLAGS})
    except Exception:
        pass


def run_after_main_review() -> dict:
    require(EXECUTION_ADMITTED is True and type(D113_CLINICAL_PINS) is dict)
    require(not OUT.exists() and not OUT.is_symlink()
            and not AUDIT.exists() and not AUDIT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        binding = preflight(live_source=True)
        _write(OUT / "protocol.json", _protocol(binding))
        pin = _hash(OUT / "protocol.json")
        bound = d95run._d2r_binding()
        phase = "first_axis"
        first = _pass(bound, binding, phase_prefix="first")
        phase = "between_pass_authentication"
        _progress(phase)
        require(preflight(live_source=True) == binding and _hash(OUT / "protocol.json") == pin)
        phase = "second_axis"
        second = _pass(bound, binding, phase_prefix="second")
        phase = "private_replay"
        _progress(phase)
        require(_replay_equal(first, second))
        phase = "post_authentication"
        _progress(phase)
        require(preflight(live_source=True) == binding and _hash(OUT / "protocol.json") == pin)
        aggregate = {"schema": SCHEMA + "-aggregate", "status": "completed_fixed_family",
                     "protocol_sha256": pin, "effect": first[3].aggregate,
                     "two_full_private_passes_equal": True,
                     "same_person_source_and_profile_replay_equal": True, **FLAGS}
        _reference_match(aggregate["effect"], binding["accepted_d113_joint_beta"])
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_saved_receipt_audit",
            "protocol_sha256": pin, "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_saved_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_audit_expected() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    old_protocol, _old_aggregate, accepted = _d113_receipt()
    source_protocol, source_aggregate = d113run._source_receipt()
    p = _read(OUT / "protocol.json")
    require(p["schema"] == SCHEMA + "-protocol"
            and p["status"] == "frozen_before_pair_or_AB_projection"
            and p == _protocol(p["binding"]))
    binding = p["binding"]
    prior = old_protocol["binding"]
    bound = d95run._d2r_binding()
    require(type(binding) is dict
            and set(binding) == {"d113_clinical_receipt_sha256", "d113_source_receipt_sha256",
                "d113_clinical_code_sha256", "d113_source_code_sha256", "source_files",
                "source_combined_support", "accepted_d113_joint_beta",
                "d2r_protocol_sha256", "d2r_aggregate_sha256", "d2r_frozen_sha256",
                "d2r_raw_sha256", "d2r_image_quality_mode", "i1_binding",
                "model_binding_R7", "model_receipt", "contract_sha256", "code_sha256"}
            and binding["d113_clinical_receipt_sha256"] == D113_CLINICAL_PINS
            and binding["d113_source_receipt_sha256"] == d113run.SOURCE_PINS
            and binding["d113_clinical_code_sha256"] == prior["code_sha256"]
            and binding["d113_source_code_sha256"] == source_protocol["code_sha256"]
            and binding["source_files"] == prior["source_files"] == source_protocol["source_files"]
            and binding["source_combined_support"] is source_aggregate["combined_source_support"] is True
            and binding["accepted_d113_joint_beta"] == accepted
            and binding["d2r_protocol_sha256"] == bound.protocol_sha256
            and binding["d2r_aggregate_sha256"] == bound.aggregate_sha256
            and binding["d2r_frozen_sha256"] == bound.frozen_sha256
            and binding["d2r_raw_sha256"] == bound.raw_sha256
            and binding["d2r_image_quality_mode"] == bound.image_quality_mode
            and binding["i1_binding"] == prior["i1_binding"] == bound.receipt["i1_binding"]
            and binding["model_binding_R7"] == prior["model_binding_R7"] == bound.receipt["model_binding_checkpoint"]
            and binding["model_receipt"] == prior["model_receipt"] == bound.receipt["model_receipt"]
            and binding["contract_sha256"] == CONTRACT_SHA256 == _hash(CONTRACT)
            and binding["code_sha256"] == _code_hashes())
    pin = _hash(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256", "effect",
            "two_full_private_passes_equal", "same_person_source_and_profile_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_fixed_family"
            and aggregate["protocol_sha256"] == pin
            and aggregate["two_full_private_passes_equal"] is True
            and aggregate["same_person_source_and_profile_replay_equal"] is True
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    _reference_match(aggregate["effect"], accepted)
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_saved_receipt_audit",
        "protocol_sha256": pin, "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": pin, "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "completed_sha256": _hash(OUT / "completed.json"), **FLAGS}


def verify_saved_audit() -> dict:
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
    require(_read(AUDIT / "audit.json") == _saved_audit_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def audit_receipts() -> dict:
    require(EXECUTION_ADMITTED is True and type(D113_CLINICAL_PINS) is dict)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_audit_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error, audit=True)
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    try:
        with source_run.d95run.parent._locked_quiet():
            if args.audit_receipts:
                audit_receipts()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_saved_receipt_audit"
            ok = True
    except Exception:
        status = "closed_saved_receipt_audit_failure" if args.audit_receipts else "closed_technical_failure"
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
