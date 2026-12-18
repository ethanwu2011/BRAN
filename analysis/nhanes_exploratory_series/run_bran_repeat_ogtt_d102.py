"""Runner for the D102 repeat-OGTT analysis in the selected NHANES III cohort."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_repeat_ogtt_effect_d102 as effect
import bran_repeat_ogtt_source_d102_v2 as source
import bran_repeat_ogtt_state_d102 as state
import run_bran_glucose_erasure_d100 as sealed
import run_bran_cystatin_d95 as original
import run_bran_ogtt_d96 as d96
import run_bran_repeat_ogtt_source_d102 as source_run


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_REPEAT_OGTT_D102_ATTEMPT1"
AUDIT = ROOT / "BRAN_REPEAT_OGTT_D102_ATTEMPT1_AUDIT"
SCHEMA = "bran-repeat-ogtt-d102-v1"
ERROR = "bran_repeat_ogtt_d102_contract_failed"
MAIN_ADMITTED = True
SOURCE_PINS = {
    "protocol.json": "236c4dcfb5cd3beedb3927763df386ddb680dcf3c5ee82421e16ac5feefc85aa",
    "aggregate.json": "40407cd0739d0d8859f6842225fdf68cce38db4e4f9d5dcfc85ebe7d420e33fb",
    "completed.json": "7837bcb9d163550f0631c257388c7b9216c78d1e04b0eef52238337b7b265c69",
    "audit.json": "ccfe5124fe9432c70772577d3dc20ccdcf2688f6ca211d580a43d13252e53912",
    "private_cache.npz": "84f219c11549b14f2aaf3d3e20fd28324e2769ee22dab5f9fb0860f18869a83e",
    "private_cache_manifest.json": "8488dfc1cc91f9e2754f7b545e2a8a36cd275202331bd347f567e92646ee1e1a",
}
SOURCE_CONTRACT = "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_REPEAT_OGTT_SOURCE_CONTRACT.txt"
SOURCE_CONTRACT_SHA256 = "ff3df360ae070e3836ca753526fabdb84e9700c4b0064c4d9f561533c3ea65cc"
EFFECT_CONTRACT = "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_REPEAT_OGTT_EFFECT_CONTRACT.txt"
EFFECT_CONTRACT_SHA256 = "fc44982651c7f3119640f7864f6e827927d174b865e5a6eef67137e2c46bca7b"
FRAMING_ADDENDUM = "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_RECORD_FRAMING_TECHNICAL_ADDENDUM_2026-10-08.txt"
FRAMING_ADDENDUM_SHA256 = "09a15a31a0baf52b5349dc67fafc9e6e9108767eaa69f2592e22addb5ab9c5b0"
D96_PINS = {
    "protocol.json": "684a6ab0a69b3ba4b2f1c4e30678d1740efee870302d557429b69acdfac9a48d",
    "aggregate.json": "2ccaa60551e589a34f892390c6d1fd3ebaab9e22a5e5b9e95c7459e05b1c683f",
    "completed.json": "43ff25969cd28e1afc11f96b2a933bdb6552c107ae7146dfc859ef88dd659121",
    "audit.json": "700957b4f2091c0e0e7bcb25d586119a2c40eeee3af3c8ab09e3f4560faf62ce",
}
D96_RUNNER_SHA256 = "f7f90e1aa581b5b1bdb2017ffecd5dc1c844a77b02a6eace83bb1af5bf1f7643"
PHASES = ("authentication", "first_axis", "first_source", "first_state",
          "first_effect", "between_pass_authentication", "second_axis",
          "second_source", "second_state", "second_effect", "private_replay",
          "post_authentication", "completed")
FLAGS = {"patient_content_emitted": False,
         "raw_source_or_checkpoint_read_during_saved_audit": False,
         "old_D2R_D96_D100_effect_rerun": False,
         "new_axis_fitted": False, "frozen_R7_fold": 0,
         "repeat_selected_cohort_profile": True,
         "source_family_survey_inference_used": False}
CODE = tuple(sorted(set(d96.CODE) | set(source_run.CODE) | {
    "run_bran_repeat_ogtt_d102.py", "test_run_bran_repeat_ogtt_d102.py",
    "bran_repeat_ogtt_source_d102_v2.py", "test_bran_repeat_ogtt_source_d102_v2.py",
    "bran_repeat_ogtt_state_d102.py", "test_bran_repeat_ogtt_state_d102.py",
    "bran_repeat_ogtt_effect_d102.py", "test_bran_repeat_ogtt_effect_d102.py",
    "test_bran_repeat_ogtt_composition_d102.py", SOURCE_CONTRACT, EFFECT_CONTRACT,
    FRAMING_ADDENDUM,
    "run_bran_glucose_erasure_d100.py", "test_run_bran_glucose_erasure_d100.py",
}))
OTHER_CODE = original.OTHER_CODE
ALLOWED_CLASSES = original.ALLOWED_CLASSES


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hash(path: Path) -> str:
    return sealed._hash(path)


def _read(path: Path) -> dict:
    return sealed._read(path)


def _write(path: Path, value: dict) -> None:
    sealed._write(path, value)


def _code_hashes() -> dict[str, str]:
    files = {name: ROOT / name for name in CODE}
    files.update(OTHER_CODE)
    return {name: _hash(path) for name, path in sorted(files.items())}


def _source_receipt() -> tuple[dict, dict]:
    require(type(SOURCE_PINS) is dict and set(SOURCE_PINS) == {
        "protocol.json", "aggregate.json", "completed.json", "audit.json",
        "private_cache.npz", "private_cache_manifest.json"})
    require(all(type(value) is str and len(value) == 64 for value in SOURCE_PINS.values()))
    require(source_run.verify_saved_audit()["status"] == "saved_byte_audit_passed")
    paths = {"protocol.json": source_run.OUT / "protocol.json",
             "aggregate.json": source_run.OUT / "aggregate.json",
             "completed.json": source_run.OUT / "completed.json",
             "audit.json": source_run.AUDIT / "audit.json",
             "private_cache.npz": source_run.OUT / "private_cache.npz",
             "private_cache_manifest.json": source_run.OUT / "private_cache_manifest.json"}
    require(all(_hash(path) == SOURCE_PINS[name] for name, path in paths.items()))
    protocol, aggregate = _read(paths["protocol.json"]), _read(paths["aggregate.json"])
    source_run._validate_protocol(protocol)
    require(aggregate["schema"] == source_run.SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == SOURCE_PINS["protocol.json"]
            and aggregate["cache_sha256"] == SOURCE_PINS["private_cache.npz"]
            and aggregate["cache_manifest_sha256"] ==
            SOURCE_PINS["private_cache_manifest.json"]
            and aggregate["combined_source_support"] is True)
    return protocol, aggregate


def _sealed_d96() -> tuple[dict, dict]:
    require(_hash(ROOT / "run_bran_ogtt_d96.py") == D96_RUNNER_SHA256)
    require(D96_PINS == sealed.D96_PINS)
    return sealed._d96_saved_receipt()


def _original_bindings():
    return sealed._original_bindings()


def _same_axis(binding: dict, saved: dict) -> None:
    require(all(binding[name] == saved[name] for name in (
        "d2r_protocol_sha256", "d2r_aggregate_sha256", "d2r_frozen_sha256",
        "d2r_raw_sha256", "d2r_image_quality_mode", "i1_binding",
        "model_binding_R7", "model_receipt")))


def _bound_matches(bound, binding: dict) -> None:
    require(bound.protocol_sha256 == binding["d2r_protocol_sha256"]
            and bound.aggregate_sha256 == binding["d2r_aggregate_sha256"]
            and bound.frozen_sha256 == binding["d2r_frozen_sha256"]
            and bound.raw_sha256 == binding["d2r_raw_sha256"]
            and bound.image_quality_mode == binding["d2r_image_quality_mode"])


def preflight(*, live_source: bool) -> dict:
    require(MAIN_ADMITTED is True and SOURCE_PINS is not None)
    require(_hash(ROOT / SOURCE_CONTRACT) == SOURCE_CONTRACT_SHA256)
    require(_hash(ROOT / EFFECT_CONTRACT) == EFFECT_CONTRACT_SHA256)
    require(_hash(ROOT / FRAMING_ADDENDUM) == FRAMING_ADDENDUM_SHA256)
    source_p, source_a = _source_receipt()
    d96_p, _ = _sealed_d96()
    bound, i1, model, receipt = _original_bindings()
    axis = {"d2r_protocol_sha256": bound.protocol_sha256,
            "d2r_aggregate_sha256": bound.aggregate_sha256,
            "d2r_frozen_sha256": bound.frozen_sha256,
            "d2r_raw_sha256": bound.raw_sha256,
            "d2r_image_quality_mode": bound.image_quality_mode,
            "i1_binding": i1, "model_binding_R7": model["R7"],
            "model_receipt": receipt}
    _same_axis(axis, d96_p["binding"])
    if live_source:
        expected = {key: source_p[key] for key in (
            "source_contract_sha256", "effect_contract_sha256",
            "framing_addendum_sha256", "source_schema_sha256",
            "parent_source_schema_sha256", "unit_binding_sha256",
            "layout_sha256", "acquisition_receipt_sha256", "source_files",
            "code_sha256")}
        source_run._authenticate(expected=expected)
    source_auth = {key: source_p[key] for key in (
        "source_contract_sha256", "effect_contract_sha256",
        "framing_addendum_sha256", "source_schema_sha256",
        "parent_source_schema_sha256", "unit_binding_sha256",
        "layout_sha256", "acquisition_receipt_sha256", "source_files",
        "code_sha256")}
    return {"source_receipt_sha256": dict(SOURCE_PINS),
            "source_auth": source_auth,
            "source_code_sha256": source_p["code_sha256"],
            "source_files": source_p["source_files"],
            "source_combined_support": source_a["combined_source_support"],
            "sealed_D96_receipt_sha256": dict(D96_PINS),
            "sealed_D96_code_sha256": d96_p["binding"]["code_sha256"],
            "source_contract_sha256": SOURCE_CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
            "framing_addendum_sha256": FRAMING_ADDENDUM_SHA256,
            **axis, "code_sha256": _code_hashes()}


def _protocol(binding: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_repeat_projection",
            "binding": binding, "question": "selected_repeat_OGTT",
            "source_gate": "repeat_common_support_boolean",
            "effect_family": list(effect.EFFECT_KEYS),
            "no_H_label_or_survey_weight": True,
            "score_units": "original_AI_READI_reference_SD_each_axis",
            "R7_frame": "fold0_clinical_only_15_baseline_fields_plus_typed_age", **FLAGS}


def _progress(phase: str) -> None:
    require(phase in PHASES)
    next_path = OUT / "progress.next.json"
    _write(next_path, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(next_path, OUT / "progress.json")


def _effect_inputs(projected: source.PrivateRepeatOgttSourceD102,
                   scored: state.PrivateRepeatOgttState) -> dict:
    require(type(projected) is source.PrivateRepeatOgttSourceD102
            and type(scored) is state.PrivateRepeatOgttState)
    fields = source.effect_arrays(projected)
    emitted = state.effect_arrays(scored)
    require(state._same(fields, scored.source_arrays))
    require(set(effect.INPUT_KEYS) <= set(fields) | set(emitted))
    result = {key: np.array(emitted[key] if key in (
        "bran_score", "raw_score", "age_spline4", "state_available") else fields[key], copy=True)
        for key in effect.INPUT_KEYS}
    require(set(result) == effect.INPUT_KEYS)
    effect._validate_input(result)
    return result


def _pass(bound, binding: dict, *, prefix: str):
    require(prefix in ("first", "second"))
    _bound_matches(bound, binding)
    _progress(prefix + "_axis")
    backend = original._backend(bound, binding)
    stage = backend.stage_a(original._QuietPhase())
    fixed = state.original_pair.reconstruct_pair(
        stage, bound.parameters, binding["d2r_frozen_sha256"],
        binding["d2r_raw_sha256"])
    del stage
    _progress(prefix + "_source")
    auth = source_run._authenticate(expected=binding["source_auth"])
    projected = source_run._project(auth)
    require(projected.report["combined_support"] is True)
    _progress(prefix + "_state")
    model, transform, snapshot = backend._models[0]
    scored = state.infer_and_score(
        source.effect_arrays(projected.projection), fixed, model, transform,
        binding["model_binding_R7"]["binding"]["transform_sha256"])
    backend._unchanged(model, transform, snapshot)
    _progress(prefix + "_effect")
    analysis = effect.analyze_family(_effect_inputs(projected.projection, scored))
    effect.validate_report(analysis.aggregate)
    return fixed, projected, scored, analysis


def _replay_equal(first, second) -> bool:
    return (original._pair_equal(first[0], second[0])
            and source_run._private_equal(first[1], second[1])
            and state.private_equal(first[2], second[2])
            and effect.same_private_analysis(first[3], second[3])
            and first[3].aggregate == second[3].aggregate)


def _safe_trace(error: BaseException) -> list[dict]:
    permitted = {Path(name).name for name in CODE} | set(OTHER_CODE)
    result = []
    current = error.__traceback__
    while current is not None:
        path = Path(current.tb_frame.f_code.co_filename)
        if path.name in permitted and path.parent in (
                ROOT, original._D2R, original._F6X, original._DR99):
            result.append({"module": path.name, "line": int(current.tb_lineno)})
        current = current.tb_next
    return result[:12]


def _failure(folder: Path, phase: str, error: BaseException) -> None:
    if not folder.is_dir() or folder.is_symlink():
        return
    if any((folder / name).exists() for name in (
            "failure.json", "completed.json", "audit.json")):
        return
    try:
        _write(folder / "failure.json", {
            "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "exception_class": type(error).__name__ if
            type(error).__name__ in ALLOWED_CLASSES else "OtherException",
            "safe_code_trace": _safe_trace(error), **FLAGS})
    except OSError:
        pass


def run_after_main_review() -> dict:
    require(MAIN_ADMITTED is True and SOURCE_PINS is not None)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        with threadpool_limits(limits=2):
            _progress(phase)
            binding = preflight(live_source=True)
            _write(OUT / "protocol.json", _protocol(binding))
            protocol_sha = _hash(OUT / "protocol.json")
            bound = original._d2r_binding()
            _bound_matches(bound, binding)
            phase = "first_axis"
            first = _pass(bound, binding, prefix="first")
            phase = "between_pass_authentication"
            _progress(phase)
            require(preflight(live_source=True) == binding
                    and _hash(OUT / "protocol.json") == protocol_sha)
            phase = "second_axis"
            second = _pass(bound, binding, prefix="second")
            phase = "private_replay"
            _progress(phase)
            require(_replay_equal(first, second))
            phase = "post_authentication"
            _progress(phase)
            require(preflight(live_source=True) == binding
                    and _hash(OUT / "protocol.json") == protocol_sha)
            aggregate = {"schema": SCHEMA + "-aggregate",
                         "status": "completed_repeat_ogtt_family",
                         "protocol_sha256": protocol_sha,
                         "effect": first[3].aggregate,
                         "two_full_private_passes_equal": True,
                         "original_bran_digest_equal": True,
                         "original_raw_digest_equal": True, **FLAGS}
            effect.validate_report(aggregate["effect"])
            _write(OUT / "aggregate.json", aggregate)
            phase = "completed"
            _progress(phase)
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed",
                "status": "completed_pending_saved_receipt_audit",
                "protocol_sha256": protocol_sha,
                "aggregate_sha256": _hash(OUT / "aggregate.json"),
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
    source_p, source_a = _source_receipt()
    d96_p, _ = _sealed_d96()
    protocol = _read(OUT / "protocol.json")
    require(protocol == _protocol(protocol["binding"]))
    binding = protocol["binding"]
    require(type(binding) is dict and set(binding) == {
        "source_receipt_sha256", "source_auth", "source_code_sha256", "source_files",
        "source_combined_support", "sealed_D96_receipt_sha256",
        "sealed_D96_code_sha256", "source_contract_sha256",
        "effect_contract_sha256", "framing_addendum_sha256", "d2r_protocol_sha256",
        "d2r_aggregate_sha256", "d2r_frozen_sha256", "d2r_raw_sha256",
        "d2r_image_quality_mode", "i1_binding", "model_binding_R7",
        "model_receipt", "code_sha256"})
    require(binding["source_receipt_sha256"] == SOURCE_PINS
            and binding["source_auth"] == {key: source_p[key] for key in (
                "source_contract_sha256", "effect_contract_sha256",
                "framing_addendum_sha256", "source_schema_sha256",
                "parent_source_schema_sha256", "unit_binding_sha256",
                "layout_sha256", "acquisition_receipt_sha256", "source_files",
                "code_sha256")}
            and binding["source_code_sha256"] == source_p["code_sha256"]
            and binding["source_files"] == source_p["source_files"]
            and binding["source_combined_support"] is
            source_a["combined_source_support"] is True
            and binding["sealed_D96_receipt_sha256"] == D96_PINS
            and binding["sealed_D96_code_sha256"] == d96_p["binding"]["code_sha256"]
            and binding["source_contract_sha256"] == SOURCE_CONTRACT_SHA256
            and binding["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
            and binding["framing_addendum_sha256"] == FRAMING_ADDENDUM_SHA256
            and _hash(ROOT / SOURCE_CONTRACT) == SOURCE_CONTRACT_SHA256
            and _hash(ROOT / EFFECT_CONTRACT) == EFFECT_CONTRACT_SHA256
            and _hash(ROOT / FRAMING_ADDENDUM) == FRAMING_ADDENDUM_SHA256
            and binding["code_sha256"] == _code_hashes())
    _same_axis(binding, d96_p["binding"])
    protocol_sha = _hash(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256", "effect",
                               "two_full_private_passes_equal", "original_bran_digest_equal",
                               "original_raw_digest_equal", *FLAGS})
    require(aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_repeat_ogtt_family"
            and aggregate["protocol_sha256"] == protocol_sha
            and aggregate["two_full_private_passes_equal"] is True
            and aggregate["original_bran_digest_equal"] is True
            and aggregate["original_raw_digest_equal"] is True)
    effect.validate_report(aggregate["effect"])
    require(all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed",
        "status": "completed_pending_saved_receipt_audit",
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "completed_sha256": _hash(OUT / "completed.json"), **FLAGS}


def audit_receipts() -> dict:
    require(MAIN_ADMITTED is True and SOURCE_PINS is not None)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_audit_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error)
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    success = False
    try:
        with source_run.parent._locked_quiet():
            if args.audit_receipts:
                audit_receipts()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_saved_receipt_audit"
            success = True
    except Exception:
        status = ("closed_saved_receipt_audit_failure" if args.audit_receipts
                  else "closed_technical_failure")
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
