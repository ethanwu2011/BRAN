"""Source-only feasibility check of MI and stroke history (D11), with a full source replay."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cardiovascular_history_d11 as kernel
import patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer as materializer
import run_bran_community_function_support_v2 as source
import run_bran_r7_head_blocks_i1 as r7_identity
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CARDIOVASCULAR_HISTORY_D11_PREFLIGHT_ATTEMPT1"
REPLAY = OUT / "audit_receipt.json"
AUDIT_FAILURE = OUT / "audit_failure.json"
CODE = (
    "bran_cardiovascular_history_d11.py",
    "test_bran_cardiovascular_history_d11.py",
    "run_bran_cardiovascular_history_d11_preflight.py",
    "test_run_bran_cardiovascular_history_d11_preflight.py",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D11_CARDIOVASCULAR_READY.txt",
    "patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer.py",
    "run_bran_community_function_support_v2.py",
    "run_bran_r7_head_blocks_i1.py",
    "bran_disease_structure_experiment_v1.py",
    "bran_september_push_io_v1.py",
    "PATIENT_ATLAS_FEATURE_REGISTRY.json",
)
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False,
         "model_or_state_loaded": False, "outcome_readout_fitted": False,
         "performance_inspected": False, "unit_interpreted": False,
         "future_event_claim": False, "independent_validation_claim": False}
ERROR = "bran_cardiovascular_history_d11_preflight_failed"


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def read_json(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text())
    require(type(value) is dict)
    return value


def write_exclusive(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())


def authenticate():
    require(not OUT.exists() or OUT.is_dir())
    p, paths, pins = source.authenticate()
    dataset = Path(p["data_roots"]["dataset_root"])
    _, materializer_pin = materializer.validate_support_materializer_protocol(
        project_root=ROOT, verify_bindings=True, verify_frozen_receipt=True)
    canonical_sources = dict(materializer.authenticate_canonical_dataset_sources(dataset))
    require(canonical_sources["participants_tsv"] == pins["participants"]
            and canonical_sources["visit_occurrence_csv"] == pins["visits"]
            and p["authentication"]["outer_fold_sha256"] == materializer.V62_OUTER_FOLD_SHA256)
    r7 = r7_identity.authenticate()
    require(r7["source_binding"]["outer_fold_sha256"] ==
            p["authentication"]["outer_fold_sha256"])
    return canonical({"source_protocol_sha256": source.SOURCE_PIN,
            "source_file_sha256": pins,
            "canonical_observation_sources_sha256": canonical_sources,
            "materializer_protocol_sha256": materializer_pin,
            "outer_fold_sha256": p["authentication"]["outer_fold_sha256"],
            "inner_fold_sha256": p["authentication"]["inner_fold_sha256"],
            "r7_source_binding": r7["source_binding"],
            "r7_checkpoint_sha256": [item["checkpoint_sha256"] for item in
                                     r7["checkpoint_manifest"]["folds"]],
            "registry_sha256": sha(ROOT / "PATIENT_ATLAS_FEATURE_REGISTRY.json")})


def protocol(binding):
    require(type(binding) is dict)
    return canonical({"schema": "bran-cardiovascular-history-d11-preflight-protocol-v1",
            "status": "frozen_before_index_history_source_reprojection",
            "binding": binding,
            "code_sha256": {name: sha(ROOT / name) for name in CODE},
            "histories": list(kernel.HISTORIES),
            "history_interpretation": "index_linked_ever_told_not_incident_event",
            "source_parser": "pinned_index_observation_explicit_binary_duplicate_fail_closed",
            "context": list(kernel.CONTEXT),
            "raw_clinical_width": kernel.RAW_WIDTH,
            "missing_context_policy": "preserve_observation_masks_no_complete_case_gate",
            "common_source_support": "retinal_observed_age_diabetes_observed_and_any_eligible_raw",
            "minimum_overall_observed": kernel.MIN_TOTAL,
            "minimum_pooled_each_class": kernel.MIN_CLASS_POOLED,
            "minimum_each_class_outer_training_complement": kernel.MIN_TRAIN_COMPLEMENT,
            "heldout_fold_class_floor": False,
            "interaction_measured_subset": dict(kernel.MEASURED_INTERACTION),
            "source_stage_only": True,
            "units_status": "unresolved_no_original_unit_interaction_claim",
            "smoking_status": "unqualified_not_adjusted",
            **FLAGS})


def freeze_code(p):
    frozen = OUT / "frozen_code"
    frozen.mkdir(mode=0o700)
    for name, digest in p["code_sha256"].items():
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        target.chmod(0o600)
        require(sha(target) == digest)


def verify_code(p):
    frozen = OUT / "frozen_code"
    require(frozen.is_dir() and not frozen.is_symlink())
    require({path.relative_to(frozen).as_posix() for path in frozen.rglob("*") if path.is_file()}
            == set(p["code_sha256"]))
    for name, digest in p["code_sha256"].items():
        target = frozen / name
        require(target.is_file() and not target.is_symlink()
                and target.stat().st_mode & 0o777 == 0o600 and sha(target) == digest)


def evaluate_source(binding):
    from bran_disease_structure_experiment_v1 import _context, prior
    import bran_september_push_io_v1 as native

    p, paths, pins = source.authenticate()
    require(pins == binding["source_file_sha256"])
    dataset = Path(p["data_roots"]["dataset_root"])
    require(dict(materializer.authenticate_canonical_dataset_sources(dataset)) ==
            binding["canonical_observation_sources_sha256"])
    context, folds, ids, _ = _context(ROOT, p)
    old_context, old_folds, clinical, observed, eligible, retinal, retinal_mask, ages, names = native.load_context()
    cohort = old_context["raw_cohort"]
    old_ids = prior.coverage.original._local_canonical_ids(cohort.patient_ids)
    require(ids == old_ids and np.array_equal(folds, old_folds))
    r7 = r7_identity.authenticate()
    require(canonical(r7["source_binding"]) == binding["r7_source_binding"])
    bound = r7_identity.sources(r7)
    paired = bound.paired
    require(np.array_equal(folds, paired.folds)
            and tuple(names) == tuple(paired.names)
            and np.array_equal(paired.c, clinical, equal_nan=True)
            and np.array_equal(paired.cm, observed)
            and np.array_equal(paired.r, retinal, equal_nan=True)
            and np.array_equal(paired.rm, retinal_mask)
            and np.array_equal(paired.age_value, ages, equal_nan=True))
    raw_indices = tuple(map(int, np.flatnonzero(eligible[0])))
    require(eligible.shape == clinical.shape
            and np.array_equal(eligible, np.broadcast_to(eligible[0], eligible.shape))
            and raw_indices == tuple(paired.eligible_indices)
            and len(raw_indices) == kernel.RAW_WIDTH)
    require(tuple(cohort.patient_ids) == tuple(context["raw_cohort"].patient_ids))
    fold_assignment = dict(zip(cohort.patient_ids, map(int, folds.tolist())))
    fold_map = SimpleNamespace(as_mapping=lambda: fold_assignment)
    participants = materializer._load_dataset_participants(dataset, cohort=cohort,
                                                           fold_map=fold_map)
    visits = materializer._load_dataset_visit_dates(dataset)
    histories = materializer._load_dataset_observations(
        dataset, participants=participants, visit_dates=visits)
    private = kernel.qualify(tuple(cohort.patient_ids), tuple(cohort.split_labels),
                             folds, histories, ages, tuple(names), clinical,
                             observed, raw_indices, retinal_mask)
    report = kernel.summarize_support(private)
    kernel.validate_support(report)
    require(report["stage"] == "source_upper_bound")
    require(source.authenticate() == (p, paths, pins)
            and dict(materializer.authenticate_canonical_dataset_sources(dataset)) ==
            binding["canonical_observation_sources_sha256"]
            and r7_identity.authenticate() == r7)
    return {"schema": "bran-cardiovascular-history-d11-preflight-aggregate-v1",
            "support": report,
            "source_postauthenticated": True,
            "r7_original_five_fold_frame_aligned": True,
            "index_linked_binary_parser_reused": True,
            "retinal_state_or_native_head_not_loaded": True,
            **FLAGS}


def validate_aggregate(value):
    require(type(value) is dict and set(value) == {
        "schema", "support", "source_postauthenticated",
        "r7_original_five_fold_frame_aligned", "index_linked_binary_parser_reused",
        "retinal_state_or_native_head_not_loaded", *FLAGS})
    require(value["schema"] == "bran-cardiovascular-history-d11-preflight-aggregate-v1"
            and value["source_postauthenticated"] is True
            and value["r7_original_five_fold_frame_aligned"] is True
            and value["index_linked_binary_parser_reused"] is True
            and value["retinal_state_or_native_head_not_loaded"] is True
            and all(value[name] is expected for name, expected in FLAGS.items()))
    kernel.validate_support(value["support"])
    require(value["support"]["stage"] == "source_upper_bound")


def run():
    require(not OUT.exists() and not OUT.is_symlink())
    binding = authenticate()
    p = protocol(binding)
    OUT.mkdir(mode=0o700)
    write_exclusive(OUT / "protocol.json", p)
    freeze_code(p)
    aggregate = evaluate_source(binding)
    validate_aggregate(aggregate)
    require(authenticate() == binding and protocol(binding) == p)
    verify_code(p)
    write_exclusive(OUT / "aggregate.json", aggregate)
    write_exclusive(OUT / "completed.json", {
        "status": "completed_source_only_preflight",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})


def audit():
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "completed.json", "frozen_code"})
    p = read_json(OUT / "protocol.json")
    binding = authenticate()
    require(p == protocol(binding))
    verify_code(p)
    aggregate = read_json(OUT / "aggregate.json")
    validate_aggregate(aggregate)
    require(aggregate == evaluate_source(binding))
    completed = read_json(OUT / "completed.json")
    require(completed == {"status": "completed_source_only_preflight",
                          "protocol_sha256": sha(OUT / "protocol.json"),
                          "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    require(authenticate() == binding and p == protocol(binding))
    return {"status": "independent_full_source_history_projection_replay_passed",
            "protocol_sha256": sha(OUT / "protocol.json"),
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            "completed_sha256": sha(OUT / "completed.json"),
            "source_rows_reread": True, **FLAGS}


def sanitized_failure(error, phase, target):
    trace = []
    current = error.__traceback__
    allowed_code = {Path(name).name for name in CODE}
    while current:
        path = Path(current.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in allowed_code:
            trace.append({"code_file": path.name, "line": current.tb_lineno})
        current = current.tb_next
    allowed = {"ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
               "MemoryError", "PermissionError", "ImportError", "FileNotFoundError"}
    kind = type(error).__name__
    write_exclusive(target, {"status": "technical_failure", "phase": phase,
                             "exception_class": kind if kind in allowed else "other_exception",
                             "code_only_trace": trace, **FLAGS})


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute-approved", action="store_true")
    group.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not args.execute_approved and not args.audit:
        print(json.dumps({"status": "approval_required", **FLAGS}))
        return 2
    ok = False
    owned = False
    audit_started = False
    phase = "authentication"
    with quiet():
        try:
            with LOCK.open("a+b") as handle, threadpool_limits(limits=2):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit:
                    require(OUT.is_dir() and not OUT.is_symlink()
                            and (OUT / "completed.json").is_file()
                            and not REPLAY.exists() and not AUDIT_FAILURE.exists()
                            and not (OUT / "failure.json").exists())
                    audit_started = True
                    phase = "independent_source_replay"
                    write_exclusive(REPLAY, audit())
                else:
                    require(not OUT.exists() and not OUT.is_symlink())
                    phase = "source_preflight"
                    owned = True
                    run()
                ok = True
        except BaseException as error:
            if owned and OUT.is_dir() and not (OUT / "completed.json").exists():
                try:
                    sanitized_failure(error, phase, OUT / "failure.json")
                except BaseException:
                    pass
            elif audit_started:
                try:
                    sanitized_failure(error, phase, AUDIT_FAILURE)
                except BaseException:
                    pass
    print(json.dumps({"status": "completed" if ok and args.execute_approved else
                      "audit_passed" if ok else "closed_failure_or_busy", **FLAGS}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
