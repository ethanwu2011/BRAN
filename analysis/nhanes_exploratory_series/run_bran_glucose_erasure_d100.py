"""Runner for the D100 sensitivity analysis that erases ordinary glucose from the inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_glucose_erasure_effect_d100 as effect
import bran_ogtt_effect_d96 as baseline_effect
import bran_ogtt_source_d96 as source
import bran_glucose_erasure_state_d100 as state
import run_bran_ogtt_source_d96 as source_run
import run_bran_ogtt_d96 as prior
import run_bran_cystatin_d95 as original


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_GLUCOSE_ERASURE_D100_ATTEMPT1"
AUDIT = ROOT / "BRAN_GLUCOSE_ERASURE_D100_ATTEMPT1_AUDIT"
SCHEMA = "bran-glucose-erasure-d100-v1"
ERROR = "bran_glucose_erasure_d100_contract_failed"
EXECUTION_ADMITTED = True
SOURCE_PINS = {
    "protocol.json": "0ada1966e06301736ba4e5665a00c342a10cd4de37d2c20bf581fd2628a17527",
    "aggregate.json": "20ee31027c6e3238e106eb6b1a55f64403b056dbc3f1e926f61396c4c336800b",
    "completed.json": "f5315b829fb920ffe0c58e406ab4c207c6da23f580ae595c51d65db5faf0f34b",
    "audit.json": "e263c2bfe6ff43ea16e8d8e883f04adb046929caaaab551bd7121364879c21c3",
}
SEALED_SOURCE_PINS = {
    "protocol.json": "0ada1966e06301736ba4e5665a00c342a10cd4de37d2c20bf581fd2628a17527",
    "aggregate.json": "20ee31027c6e3238e106eb6b1a55f64403b056dbc3f1e926f61396c4c336800b",
    "completed.json": "f5315b829fb920ffe0c58e406ab4c207c6da23f580ae595c51d65db5faf0f34b",
    "audit.json": "e263c2bfe6ff43ea16e8d8e883f04adb046929caaaab551bd7121364879c21c3",
}
D96_PINS = {
    "protocol.json": "684a6ab0a69b3ba4b2f1c4e30678d1740efee870302d557429b69acdfac9a48d",
    "aggregate.json": "2ccaa60551e589a34f892390c6d1fd3ebaab9e22a5e5b9e95c7459e05b1c683f",
    "completed.json": "43ff25969cd28e1afc11f96b2a933bdb6552c107ae7146dfc859ef88dd659121",
    "audit.json": "700957b4f2091c0e0e7bcb25d586119a2c40eeee3af3c8ab09e3f4560faf62ce",
}
D96_RUNNER_SHA256 = "f7f90e1aa581b5b1bdb2017ffecd5dc1c844a77b02a6eace83bb1af5bf1f7643"
CONTRACT = "BRAN_CLINICAL_DISCOVERY_2026-10-06/D100_GLUCOSE_ERASURE_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "aeced6fb5d5cc53d8031dc16de148497038ba685ed28ec497958d697a1efed9d"
PHASES = ("authentication", "first_axis", "first_source", "first_state",
          "first_effect", "between_pass_authentication", "second_axis",
          "second_source", "second_state", "second_effect", "private_replay",
          "post_authentication", "completed")
FLAGS = {"patient_content_emitted": False,
         "raw_source_or_checkpoint_read_during_saved_audit": False,
         "old_D2R_or_D95_effect_rerun": False, "new_axis_fitted": False,
         "D96_baseline_reconstructed_for_paired_reference": True,
         "D96_result_replaced": False,
         "frozen_R7_fold": 0}
CODE = tuple(sorted(set(prior.CODE) | {
    "run_bran_glucose_erasure_d100.py", "test_run_bran_glucose_erasure_d100.py",
    "bran_glucose_erasure_state_d100.py", "test_bran_glucose_erasure_state_d100.py",
    "bran_glucose_erasure_effect_d100.py", "test_bran_glucose_erasure_effect_d100.py",
    CONTRACT,
}))
OTHER_CODE = original.OTHER_CODE
ALLOWED_CLASSES = original.ALLOWED_CLASSES


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hash(path: Path) -> str:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    return source_run.parent._sha(path)


def _read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size <= 8_000_000)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=unique,
                           parse_constant=lambda _value: require(False))
    require(type(result) is dict)
    return result


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _code_hashes() -> dict[str, str]:
    paths = {name: ROOT / name for name in CODE}
    paths.update(OTHER_CODE)
    return {name: _hash(path) for name, path in sorted(paths.items())}


def _source_receipt() -> tuple[dict, dict]:
    require(type(SOURCE_PINS) is dict and set(SOURCE_PINS) == {
        "protocol.json", "aggregate.json", "completed.json", "audit.json"})
    require(SOURCE_PINS == SEALED_SOURCE_PINS)
    require(all(type(value) is str and len(value) == 64 for value in SOURCE_PINS.values()))
    require(source_run.verify_saved_audit()["status"] == "saved_byte_audit_passed")
    paths = {"protocol.json": source_run.OUT / "protocol.json",
             "aggregate.json": source_run.OUT / "aggregate.json",
             "completed.json": source_run.OUT / "completed.json",
             "audit.json": source_run.AUDIT / "audit.json"}
    require(all(_hash(path) == SOURCE_PINS[name] for name, path in paths.items()))
    p, a = _read(paths["protocol.json"]), _read(paths["aggregate.json"])
    source_run._validate_protocol(p)
    require(a["schema"] == source_run.SCHEMA + "-aggregate"
            and a["status"] == "source_qualification_completed"
            and a["protocol_sha256"] == SOURCE_PINS["protocol.json"]
            and a["combined_source_support"] is True)
    return p, a


def _d96_saved_receipt() -> tuple[dict, dict]:
    """Check the completed D96 result using saved files and code only."""
    require(_hash(ROOT / "run_bran_ogtt_d96.py") == D96_RUNNER_SHA256)
    paths = {"protocol.json": prior.OUT / "protocol.json",
             "aggregate.json": prior.OUT / "aggregate.json",
             "completed.json": prior.OUT / "completed.json",
             "audit.json": prior.AUDIT / "audit.json"}
    require(all(_hash(path) == D96_PINS[name] for name, path in paths.items()))
    p = _read(paths["protocol.json"])
    a = _read(paths["aggregate.json"])
    completed = _read(paths["completed.json"])
    audit = _read(paths["audit.json"])
    require(p == prior._protocol(p["binding"]))
    require(p["binding"]["source_receipt_sha256"] == SEALED_SOURCE_PINS)
    current_prior_code = {name: _hash(ROOT / name) for name in prior.CODE}
    current_prior_code.update({name: _hash(path) for name, path in OTHER_CODE.items()})
    require(p["binding"]["code_sha256"] == current_prior_code)
    require(set(a) == {"schema", "status", "protocol_sha256", "effect",
                       "two_full_private_passes_equal", "original_bran_digest_equal",
                       "original_raw_digest_equal", *prior.FLAGS})
    require(a["schema"] == prior.SCHEMA + "-aggregate"
            and a["status"] == "completed_fixed_family"
            and a["protocol_sha256"] == D96_PINS["protocol.json"]
            and a["two_full_private_passes_equal"] is True
            and a["original_bran_digest_equal"] is True
            and a["original_raw_digest_equal"] is True)
    require(all(a[key] is value for key, value in prior.FLAGS.items()))
    baseline_effect.validate_report(a["effect"])
    require(completed == {
        "schema": prior.SCHEMA + "-completed",
        "status": "completed_pending_saved_receipt_audit",
        "protocol_sha256": D96_PINS["protocol.json"],
        "aggregate_sha256": D96_PINS["aggregate.json"],
        "progress_sha256": _hash(prior.OUT / "progress.json"), **prior.FLAGS})
    require(audit == {
        "schema": prior.SCHEMA + "-audit", "status": "saved_byte_audit_passed",
        "protocol_sha256": D96_PINS["protocol.json"],
        "aggregate_sha256": D96_PINS["aggregate.json"],
        "completed_sha256": D96_PINS["completed.json"], **prior.FLAGS})
    return p, a


def _original_bindings():
    bound = original._d2r_binding()
    i1, model, receipt = original._original_bindings(bound)
    return bound, i1, model, receipt


def preflight(*, live_source: bool) -> dict:
    require(EXECUTION_ADMITTED is True)
    require(_hash(ROOT / CONTRACT) == CONTRACT_SHA256)
    p, a = _source_receipt()
    d96_p, _d96_a = _d96_saved_receipt()
    bound, i1, model, receipt = _original_bindings()
    sealed = d96_p["binding"]
    require(bound.protocol_sha256 == sealed["d2r_protocol_sha256"]
            and bound.aggregate_sha256 == sealed["d2r_aggregate_sha256"]
            and bound.frozen_sha256 == sealed["d2r_frozen_sha256"]
            and bound.raw_sha256 == sealed["d2r_raw_sha256"]
            and bound.image_quality_mode == sealed["d2r_image_quality_mode"]
            and i1 == sealed["i1_binding"]
            and model["R7"] == sealed["model_binding_R7"]
            and receipt == sealed["model_receipt"])
    if live_source:
        for key in sorted(p["source_files"]):
            source_run.parent._verify_one_source(p["source_files"], key)
    return {"source_receipt_sha256": dict(SOURCE_PINS),
            "sealed_D96_receipt_sha256": dict(D96_PINS),
            "sealed_D96_code_sha256": d96_p["binding"]["code_sha256"],
            "D100_contract_sha256": CONTRACT_SHA256,
            "source_code_sha256": p["code_sha256"],
            "source_files": p["source_files"],
            "source_combined_support": a["combined_source_support"],
            "d2r_protocol_sha256": bound.protocol_sha256,
            "d2r_aggregate_sha256": bound.aggregate_sha256,
            "d2r_frozen_sha256": bound.frozen_sha256,
            "d2r_raw_sha256": bound.raw_sha256,
            "d2r_image_quality_mode": bound.image_quality_mode,
            "i1_binding": i1, "model_binding_R7": model["R7"],
            "model_receipt": receipt, "code_sha256": _code_hashes()}


def _protocol(binding: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_pair_or_FG_projection",
            "binding": binding, "question": "ordinary_BIOPRO_glucose_erasure_paired_D96",
            "source_gate": "one_combined_FG_support_boolean",
            "eight_effect_family": list(effect.EFFECT_KEYS),
            "sealed_D96_baseline_exact_equality_required": True,
            "score_units": "original_AI_READI_reference_SD_each_axis",
            "R7_frame": "fold0_clinical_only_19_fields_plus_typed_age", **FLAGS}


def _progress(phase: str) -> None:
    require(phase in PHASES)
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _effect_inputs(projected: source.PrivateOgttSourceD96,
                   scored: state.PrivateGlucoseErasureD100) -> dict:
    require(type(projected) is source.PrivateOgttSourceD96
            and type(scored) is state.PrivateGlucoseErasureD100)
    fields = source.effect_arrays(projected)
    data = {key: np.array(fields[key], copy=True)
            for key in effect.INPUT_KEYS - {"bran_score", "raw_score",
                                            "bran_erased_score", "raw_erased_score",
                                            "age_spline4"}}
    data.update(bran_score=np.array(scored.baseline.bran_score, copy=True),
                raw_score=np.array(scored.baseline.raw_score, copy=True),
                bran_erased_score=np.array(scored.erased.bran_score, copy=True),
                raw_erased_score=np.array(scored.erased.raw_score, copy=True),
                age_spline4=np.array(scored.baseline.age_spline4, copy=True))
    require(set(data) == effect.INPUT_KEYS)
    return data


def _pass(bound, binding: dict, *, phase_prefix: str):
    require(phase_prefix in ("first", "second"))
    _progress(phase_prefix + "_axis")
    backend = original._backend(bound, binding)
    original_data = backend.stage_a(original._QuietPhase())
    fixed = state.d96.reconstruct_pair(original_data, bound.parameters,
                                       binding["d2r_frozen_sha256"],
                                       binding["d2r_raw_sha256"])
    del original_data
    _progress(phase_prefix + "_source")
    auth, deps = source_run._authenticate(expected=None)
    require(auth["source_files"] == binding["source_files"]
            and auth["code_sha256"] == binding["source_code_sha256"])
    projected = source_run._project(auth, deps)
    require(projected.report["combined_support"] is True)
    _progress(phase_prefix + "_state")
    model, transform, snapshot = backend._models[0]
    scored = state.infer_and_score(
        source.effect_arrays(projected.projection), fixed, model, transform,
        binding["model_binding_R7"]["binding"]["transform_sha256"])
    backend._unchanged(model, transform, snapshot)
    _progress(phase_prefix + "_effect")
    analysis = effect.analyze_family(_effect_inputs(projected.projection, scored))
    sealed_effect = _d96_saved_receipt()[1]["effect"]
    require(analysis.baseline_aggregate == sealed_effect)
    effect.validate_report(analysis.aggregate)
    return fixed, projected, scored, analysis


def _replay_equal(first, second) -> bool:
    return (original._pair_equal(first[0], second[0])
            and source_run._private_equal(first[1], second[1])
            and state.private_equal(first[2], second[2])
            and effect.same_private_analysis(first[3], second[3])
            and first[3].baseline_aggregate == second[3].baseline_aggregate
            and first[3].aggregate == second[3].aggregate)


def _safe_trace(error: BaseException) -> list[dict]:
    permitted = {Path(name).name for name in CODE} | set(OTHER_CODE)
    frames = []
    current = error.__traceback__
    while current is not None:
        path = Path(current.tb_frame.f_code.co_filename)
        if path.name in permitted and path.parent in (ROOT, original._D2R,
                                                       original._F6X, original._DR99):
            frames.append({"module": path.name, "line": int(current.tb_lineno)})
        current = current.tb_next
    return frames[:12]


def _failure(folder: Path, phase: str, error: BaseException) -> None:
    if not folder.is_dir() or folder.is_symlink():
        return
    if any((folder / name).exists() for name in ("failure.json", "completed.json", "audit.json")):
        return
    try:
        _write(folder / "failure.json", {
            "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "exception_class": type(error).__name__ if type(error).__name__ in ALLOWED_CLASSES
            else "OtherException", "safe_code_trace": _safe_trace(error), **FLAGS})
    except OSError:
        pass


def run_after_main_review() -> dict:
    require(EXECUTION_ADMITTED is True and SOURCE_PINS is not None)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        with threadpool_limits(limits=2):
            _progress(phase)
            binding = preflight(live_source=True)
            _write(OUT / "protocol.json", _protocol(binding))
            protocol_pin = _hash(OUT / "protocol.json")
            bound = original._d2r_binding()
            phase = "first_axis"
            first = _pass(bound, binding, phase_prefix="first")
            phase = "between_pass_authentication"
            _progress(phase)
            require(preflight(live_source=True) == binding
                    and _hash(OUT / "protocol.json") == protocol_pin)
            phase = "second_axis"
            second = _pass(bound, binding, phase_prefix="second")
            phase = "private_replay"
            _progress(phase)
            require(_replay_equal(first, second))
            phase = "post_authentication"
            _progress(phase)
            require(preflight(live_source=True) == binding
                    and _hash(OUT / "protocol.json") == protocol_pin)
            aggregate = {"schema": SCHEMA + "-aggregate", "status": "completed_fixed_family",
                         "protocol_sha256": protocol_pin, "effect": first[3].aggregate,
                         "sealed_D96_baseline_exact_equal": True,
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
                "protocol_sha256": protocol_pin,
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
    d96_p, d96_a = _d96_saved_receipt()
    p = _read(OUT / "protocol.json")
    require(p == _protocol(p["binding"]))
    b = p["binding"]
    require(type(b) is dict and set(b) == {
        "source_receipt_sha256", "source_code_sha256", "source_files",
        "source_combined_support", "d2r_protocol_sha256", "d2r_aggregate_sha256",
        "d2r_frozen_sha256", "d2r_raw_sha256", "d2r_image_quality_mode",
        "i1_binding", "model_binding_R7", "model_receipt", "code_sha256",
        "sealed_D96_receipt_sha256", "sealed_D96_code_sha256",
        "D100_contract_sha256"})
    sealed = d96_p["binding"]
    require(b["source_receipt_sha256"] == SOURCE_PINS
            and b["source_files"] == source_p["source_files"]
            and b["source_code_sha256"] == source_p["code_sha256"]
            and b["source_combined_support"] is source_a["combined_source_support"] is True
            and b["sealed_D96_receipt_sha256"] == D96_PINS
            and b["sealed_D96_code_sha256"] == sealed["code_sha256"]
            and b["D100_contract_sha256"] == CONTRACT_SHA256
            and _hash(ROOT / CONTRACT) == CONTRACT_SHA256
            and all(b[key] == sealed[key] for key in (
                "d2r_protocol_sha256", "d2r_aggregate_sha256", "d2r_frozen_sha256",
                "d2r_raw_sha256", "d2r_image_quality_mode", "i1_binding",
                "model_binding_R7", "model_receipt"))
            and b["code_sha256"] == _code_hashes())
    psha = _hash(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256", "effect",
                               "sealed_D96_baseline_exact_equal",
                               "two_full_private_passes_equal", "original_bran_digest_equal",
                               "original_raw_digest_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_fixed_family"
            and aggregate["protocol_sha256"] == psha
            and aggregate["sealed_D96_baseline_exact_equal"] is True
            and aggregate["two_full_private_passes_equal"] is True
            and aggregate["original_bran_digest_equal"] is True
            and aggregate["original_raw_digest_equal"] is True)
    effect.validate_report(aggregate["effect"])
    baseline_effect.validate_report(d96_a["effect"])
    require(aggregate["effect"]["original_slopes_descriptive_only"] == {
        key: d96_a["effect"]["effects"][key][
            "beta_mg_dl_per_original_AI_reference_SD"] for key in effect.BASE_KEYS})
    require(all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_saved_receipt_audit",
        "protocol_sha256": psha, "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": psha,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "completed_sha256": _hash(OUT / "completed.json"), **FLAGS}


def audit_receipts() -> dict:
    require(EXECUTION_ADMITTED is True and SOURCE_PINS is not None)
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
    ok = False
    try:
        with source_run.parent._locked_quiet():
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
