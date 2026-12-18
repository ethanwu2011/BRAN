"""Runner for the D95 association of the original D2R axis with cystatin C."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

import bran_cystatin_effect_d95 as effect
import bran_cystatin_source_d95 as source
import bran_cystatin_state_d95 as state
import run_bran_cystatin_source_d95 as source_run

ROOT = Path(__file__).resolve().parent
_D2R = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis"
_F6X = ROOT / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion"
_DR99 = ROOT / "BRAN_NATMED_PHASE2_2026-10-05" / "death_replication_9904"
for folder in (_D2R, _F6X, _DR99):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import d2r_real_backend as real_backend
import dr99_protocol
import f6x_bindings
import f6x_protocol


OUT = ROOT / "BRAN_CYSTATIN_D95_ATTEMPT1"
AUDIT = ROOT / "BRAN_CYSTATIN_D95_ATTEMPT1_AUDIT"
SCHEMA = "bran-cystatin-d95-v1"
ERROR = "bran_cystatin_d95_contract_failed"
EXECUTION_ADMITTED = True
SOURCE_PINS = {
    "protocol.json": "ed40c270d4507ed2c3bfa79f233eb6d72e9819a5b86801cb9f3d2a38d9dc80e6",
    "aggregate.json": "cbb8d9de618cdc7696bb2e4d4f7ac17246a085ff8b1c1987bbeac8602ddcb893",
    "completed.json": "7c77edac50c988cfb66c924c0f0be2c06d547d906127a6390803feae8940331a",
    "audit.json": "d10801b0435dc018599f26cded9bf9de733c1d8f89c9c0bb0c55dd56bfffd70f",
}
PHASES = ("authentication", "first_axis", "first_source", "first_state", "first_effect",
          "between_pass_authentication", "second_axis", "second_source", "second_state",
          "second_effect", "private_replay", "post_authentication", "completed")
FLAGS = {"patient_content_emitted": False, "source_or_checkpoint_read_during_saved_audit": False,
         "old_D2R_or_DR99_effect_rerun": False, "new_axis_fitted": False, "frozen_R7_fold": 0}
OWN_CODE = (
    "bran_cystatin_state_d95.py", "test_bran_cystatin_state_d95.py",
    "run_bran_cystatin_d95.py", "test_run_bran_cystatin_d95.py",
    "bran_cystatin_source_d95.py", "test_bran_cystatin_source_d95.py",
    "run_bran_cystatin_source_d95.py", "test_run_bran_cystatin_source_d95.py",
    "bran_cystatin_effect_d95.py", "test_bran_cystatin_effect_d95.py",
    "bran_bronchodilator_state_d93.py", "bran_broad_clinical_state_v1.py",
    "bran_nhanes_v5_state.py", "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_source_reader_v1.py", "bran_fatigue_grip_effect_d80.py",
    "bran_grip_lean_joint_effect_d87.py", "bran_clinical_semantics_v1.py",
    "bran_knhanes_input_kernel_v1.py", "bran_joint_lab_task_contract_v1.py",
    "bran_multisource_age_v2.py", "bran_multisource_batches_v2.py",
    "bran_multisource_profiles_v3.py", "bran_v5_state_routes.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D95_CYSTATIN_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D95_CYSTATIN_EFFECT_CONTRACT.txt",
)
OTHER_CODE = {
    "f6x_bindings.py": _F6X / "f6x_bindings.py",
    "f6x_stage_a.py": _F6X / "f6x_stage_a.py",
    "f6x_kernel.py": _F6X / "f6x_kernel.py",
    "f6x_paths.py": _F6X / "f6x_paths.py",
    "f6x_protocol.py": _F6X / "f6x_protocol.py",
    "dr99_protocol.py": _DR99 / "dr99_protocol.py",
    "d2r_kernel.py": _D2R / "d2r_kernel.py",
    "d2r_pipeline.py": _D2R / "d2r_pipeline.py",
    "d2r_real_backend.py": _D2R / "d2r_real_backend.py",
    "d2r_nhanes.py": _D2R / "d2r_nhanes.py",
    "d2r_survey.py": _D2R / "d2r_survey.py",
}
ALLOWED_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                             "PermissionError", "RuntimeError", "MemoryError",
                             "FileNotFoundError", "UnicodeError", "AssertionError",
                             "ImportError", "IndexError", "OverflowError", "AttributeError"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _hash(path: Path) -> str:
    _regular(path)
    return source_run.parent._sha(path)


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 8_000_000)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _code_hashes() -> dict[str, str]:
    paths = {name: ROOT / name for name in OWN_CODE}
    paths.update(OTHER_CODE)
    return {name: _hash(path) for name, path in sorted(paths.items())}


def _source_receipt() -> tuple[dict, dict]:
    require(type(SOURCE_PINS) is dict and set(SOURCE_PINS) == {
        "protocol.json", "aggregate.json", "completed.json", "audit.json"})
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


def _d2r_binding():
    bound = f6x_bindings.bind_d2r(
        source_run.ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/EXECUTE_ATTEMPT3/aggregate.json",
        source_run.ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/EXECUTE_ATTEMPT3/protocol.json",
        f6x_protocol.D2R_ATTEMPT3_AGGREGATE_SHA256,
        f6x_protocol.D2R_ATTEMPT3_FROZEN_SHA256)
    require(bound.protocol_sha256 == dr99_protocol.D2R_ATTEMPT3_PROTOCOL_SHA256
            and bound.raw_sha256 == dr99_protocol.D2R_ATTEMPT3_RAW_SHA256)
    f6x_bindings.check_d2r_code(bound, _D2R, ROOT, include_project=True)
    return bound


def _original_bindings(bound) -> tuple[dict, dict, dict]:
    backend = real_backend.RealBackend(bound.image_quality_mode)
    backend.import_modules()
    modules = backend.modules
    i1 = modules["run_bran_r7_head_blocks_i1"].authenticate()
    model, receipt = modules["run_bran_community_retinal_c3"].model_binding()
    require(i1 == bound.receipt["i1_binding"]
            and model["R7"] == bound.receipt["model_binding_checkpoint"]
            and receipt == bound.receipt["model_receipt"]
            and i1["checkpoint_manifest"]["folds"][0] == model["R7"]
            and model["R7"]["fold"] == 0)
    return i1, model, receipt


def preflight(*, live_source: bool) -> dict:
    require(EXECUTION_ADMITTED is True)
    p, a = _source_receipt()
    bound = _d2r_binding()
    require(p["dr99_receipt_sha256"] == source_run.DR99_PINS)
    i1, model, receipt = _original_bindings(bound)
    if live_source:
        for key in sorted(p["source_files"]):
            source_run.parent._verify_one_source(p["source_files"], key)
    return {"source_receipt_sha256": dict(SOURCE_PINS),
            "source_code_sha256": p["code_sha256"],
            "source_files": p["source_files"],
            "source_combined_support": a["combined_source_support"],
            "dr99_receipt_sha256": p["dr99_receipt_sha256"],
            "d2r_protocol_sha256": bound.protocol_sha256,
            "d2r_aggregate_sha256": bound.aggregate_sha256,
            "d2r_frozen_sha256": bound.frozen_sha256,
            "d2r_raw_sha256": bound.raw_sha256,
            "d2r_image_quality_mode": bound.image_quality_mode,
            "i1_binding": i1, "model_binding_R7": model["R7"],
            "model_receipt": receipt, "code_sha256": _code_hashes()}


def _protocol(binding: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_pair_or_AB_projection",
            "binding": binding, "question": "fixed_D2R_pair1_observed_cystatin_AB",
            "source_gate": "one_combined_AB_support_boolean",
            "two_effect_family": list(effect.EFFECT_KEYS),
            "score_units": "original_AI_READI_reference_SD_each_axis",
            "R7_frame": "fold0_clinical_only_19_fields_plus_typed_age", **FLAGS}


def _progress(phase: str) -> None:
    require(phase in PHASES)
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


class _QuietPhase:
    def progress(self, *_args) -> None:
        return None


def _backend(bound, binding: dict):
    backend = real_backend.RealBackend(bound.image_quality_mode)
    backend.import_modules()
    i1, model, receipt = _original_bindings(bound)
    require(i1 == binding["i1_binding"] and model["R7"] == binding["model_binding_R7"]
            and receipt == binding["model_receipt"])
    backend.i1_binding = i1
    backend.model_binding = model
    backend.model_receipt = receipt
    return backend


def _effect_inputs(projected: source.PrivateCystatinSourceD95,
                   scored: state.PrivateCystatinStateScores) -> dict:
    require(type(projected) is source.PrivateCystatinSourceD95
            and type(scored) is state.PrivateCystatinStateScores)
    source_fields = source.effect_arrays(projected)
    inputs = {key: np.array(source_fields[key], copy=True)
              for key in effect.INPUT_KEYS - {"bran_score", "raw_score", "age_spline4"}}
    inputs.update(bran_score=np.array(scored.bran_score, copy=True),
                  raw_score=np.array(scored.raw_score, copy=True),
                  age_spline4=np.array(scored.age_spline4, copy=True))
    require(set(inputs) == effect.INPUT_KEYS)
    return inputs


def _pass(bound, binding: dict, *, phase_prefix: str):
    require(phase_prefix in ("first", "second"))
    _progress(phase_prefix + "_axis")
    backend = _backend(bound, binding)
    original = backend.stage_a(_QuietPhase())
    fixed = state.reconstruct_pair(original, bound.parameters,
                                   binding["d2r_frozen_sha256"], binding["d2r_raw_sha256"])
    del original
    _progress(phase_prefix + "_source")
    deps = source_run.parent._dependencies(ROOT)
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
    effect.validate_report(analysis.aggregate)
    return fixed, projected, scored, analysis


def _pair_equal(first, second) -> bool:
    if (type(first) is not state.original_pair.PrivateFixedPair
            or type(second) is not state.original_pair.PrivateFixedPair):
        return False
    def axis_equal(left, right):
        return (type(left) is type(right) is state.original_pair.d2r.FrozenAxis
                and all(np.array_equal(getattr(left, name), getattr(right, name))
                        for name in ("bx", "mx", "wx", "site_mean_dummies"))
                and all(getattr(left, name) == getattr(right, name)
                        for name in ("site_levels", "sign", "sha256", "reference_sd",
                                     "reference_q01", "reference_q99", "reference_iqr")))
    return (first.frozen_sha256 == second.frozen_sha256
            and first.raw_sha256 == second.raw_sha256
            and first.bran_reference_sd == second.bran_reference_sd
            and first.raw_reference_sd == second.raw_reference_sd
            and axis_equal(first.axes.frozen[0], second.axes.frozen[0])
            and axis_equal(first.axes.raw_frozen[0], second.axes.raw_frozen[0])
            and np.array_equal(first.axes.scaler.center, second.axes.scaler.center)
            and np.array_equal(first.axes.scaler.scale, second.axes.scaler.scale))


def _replay_equal(first, second) -> bool:
    return (bool(_pair_equal(first[0], second[0]))
            and source_run._private_equal(first[1], second[1])
            and state.private_equal(first[2], second[2])
            and effect.same_private_analysis(first[3], second[3])
            and first[3].aggregate == second[3].aggregate)


def _safe_trace(error: BaseException) -> list[dict]:
    permitted = {Path(name).name for name in OWN_CODE} | set(OTHER_CODE)
    frames = []
    current = error.__traceback__
    while current is not None:
        path = Path(current.tb_frame.f_code.co_filename)
        if path.name in permitted and path.parent in (ROOT, _D2R, _F6X, _DR99):
            frames.append({"module": path.name, "line": int(current.tb_lineno)})
        current = current.tb_next
    return frames[:12]


def _failure(folder: Path, phase: str, error: BaseException) -> None:
    if not folder.is_dir() or folder.is_symlink():
        return
    marker = folder / "failure.json"
    if marker.exists() or (folder / "completed.json").exists() or (folder / "audit.json").exists():
        return
    try:
        _write(marker, {"schema": SCHEMA + "-failure", "status": "closed_technical_failure",
                        "phase": phase if phase in PHASES else "authentication",
                        "exception_class": type(error).__name__ if type(error).__name__ in
                        ALLOWED_CLASSES else "OtherException",
                        "safe_code_trace": _safe_trace(error), **FLAGS})
    except OSError:
        pass


def run_after_main_review() -> dict:
    require(EXECUTION_ADMITTED is True and SOURCE_PINS is not None)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        binding = preflight(live_source=True)
        frozen = _protocol(binding)
        _write(OUT / "protocol.json", frozen)
        protocol_pin = _hash(OUT / "protocol.json")
        bound = _d2r_binding()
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
                     "two_full_private_passes_equal": True,
                     "original_bran_digest_equal": True, "original_raw_digest_equal": True, **FLAGS}
        effect.validate_report(aggregate["effect"])
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_saved_receipt_audit",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_saved_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def audit_receipts() -> dict:
    require(EXECUTION_ADMITTED is True and SOURCE_PINS is not None)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        require(OUT.is_dir() and not OUT.is_symlink()
                and {path.name for path in OUT.iterdir()} == {
                    "protocol.json", "aggregate.json", "progress.json", "completed.json"})
        source_p, source_a = _source_receipt()
        bound = _d2r_binding()
        p = _read(OUT / "protocol.json")
        require(p["schema"] == SCHEMA + "-protocol"
                and p["status"] == "frozen_before_pair_or_AB_projection"
                and p == _protocol(p["binding"]))
        b = p["binding"]
        require(type(b) is dict and set(b) == {
                    "source_receipt_sha256", "source_code_sha256", "source_files",
                    "source_combined_support", "dr99_receipt_sha256",
                    "d2r_protocol_sha256", "d2r_aggregate_sha256", "d2r_frozen_sha256",
                    "d2r_raw_sha256", "d2r_image_quality_mode", "i1_binding",
                    "model_binding_R7", "model_receipt", "code_sha256"}
                and b["source_receipt_sha256"] == SOURCE_PINS
                and b["source_files"] == source_p["source_files"]
                and b["source_code_sha256"] == source_p["code_sha256"]
                and b["source_combined_support"] is source_a["combined_source_support"] is True
                and b["dr99_receipt_sha256"] == source_run.DR99_PINS
                and b["d2r_protocol_sha256"] == bound.protocol_sha256
                and b["d2r_aggregate_sha256"] == bound.aggregate_sha256
                and b["d2r_frozen_sha256"] == bound.frozen_sha256
                and b["d2r_raw_sha256"] == bound.raw_sha256
                and b["d2r_image_quality_mode"] == bound.image_quality_mode
                and b["i1_binding"] == bound.receipt["i1_binding"]
                and b["model_binding_R7"] == bound.receipt["model_binding_checkpoint"]
                and b["model_receipt"] == bound.receipt["model_receipt"]
                and b["code_sha256"] == _code_hashes())
        protocol_pin = _hash(OUT / "protocol.json")
        a = _read(OUT / "aggregate.json")
        require(set(a) == {"schema", "status", "protocol_sha256", "effect",
                           "two_full_private_passes_equal", "original_bran_digest_equal",
                           "original_raw_digest_equal", *FLAGS}
                and a["schema"] == SCHEMA + "-aggregate"
                and a["status"] == "completed_fixed_family"
                and a["protocol_sha256"] == protocol_pin
                and a["two_full_private_passes_equal"] is True
                and a["original_bran_digest_equal"] is True
                and a["original_raw_digest_equal"] is True)
        effect.validate_report(a["effect"])
        require(all(a[key] is value for key, value in FLAGS.items()))
        require(_read(OUT / "progress.json") == {
            "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
        require(_read(OUT / "completed.json") == {
            "schema": SCHEMA + "-completed",
            "status": "completed_pending_saved_receipt_audit",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
        result = {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": protocol_pin,
                  "aggregate_sha256": _hash(OUT / "aggregate.json"),
                  "completed_sha256": _hash(OUT / "completed.json"), **FLAGS}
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
