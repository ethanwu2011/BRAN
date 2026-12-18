"""Metadata-only check of the study-visit keys recorded in the source (D19)."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_mental_health_visit_d19 as kernel
import run_bran_mental_health_linkage_d15 as d15
import run_bran_mental_health_source_diagnostic_d13 as d13
from run_bran_multisource_retinal_features_v2 import LOCK, quiet

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_MENTAL_HEALTH_VISIT_D19_ATTEMPT1"
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D19_RECORDED_VISIT_SOURCE_CONTRACT.txt"
ERROR = "bran_mental_health_visit_d19_runner_failed"
SCHEMA = "bran-mental-health-visit-d19-aggregate-v1"
OLD_D15_FILES = ("protocol.json", "aggregate.json", "progress.json", "replay.json", "completed.json")
CODE = (
    "bran_mental_health_visit_d19.py",
    "test_bran_mental_health_visit_d19.py",
    "run_bran_mental_health_visit_d19.py",
    "test_run_bran_mental_health_visit_d19.py",
    "bran_mental_health_linkage_d15.py",
    "test_bran_mental_health_linkage_d15.py",
    "run_bran_mental_health_linkage_d15.py",
    "test_run_bran_mental_health_linkage_d15.py",
    "bran_mental_health_source_diagnostic_d13.py",
    "test_bran_mental_health_source_diagnostic_d13.py",
    "run_bran_mental_health_source_diagnostic_d13.py",
    "audit_bran_mental_health_source_diagnostic_d13.py",
    "test_audit_bran_mental_health_source_diagnostic_d13.py",
    "run_bran_d13_followthrough_queue.py",
    "bran_cesd_calculated_cd3.py",
    "bran_cesd_source_cd1.py",
    "bran_paid5_source_d11.py",
    "run_bran_cesd_source_cd1_v2.py",
)
FLAGS = {
    "patient_level_output_emitted": False,
    "exact_counts_emitted": False,
    "small_cells_emitted": False,
    "row_values_emitted": False,
    "identifiers_or_dates_emitted": False,
    "target_values_read": False,
    "clinical_score_admitted": False,
    "same_day_inference": False,
    "exact_date_gate_changed": False,
    "prior_exact_date_failure_preserved": True,
    "labels_read_only_for_original_fold_reconstruction": True,
    "clinical_outcome_relationships_inspected": False,
    "models_fitted": 0,
}
PHASES = (
    "authentication", "canonical_context", "metadata_projection",
    "independent_metadata_projection", "context_recheck", "post_authentication",
    "completed",
)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink())
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    require(type(value) is dict)
    return value


def write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent == OUT and OUT.is_dir()
            and not OUT.is_symlink() and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = ROOT / name
        require(path.parent == ROOT and not path.is_symlink())
        result[name] = sha(path)
    return result


def _prior_d15_receipt(parent: dict) -> dict:
    old = d15.OUT
    require(old.is_dir() and not old.is_symlink()
            and {path.name for path in old.iterdir()} == set(OLD_D15_FILES))
    protocol = read(old / "protocol.json")
    d15._validate_protocol(protocol, parent)
    protocol_hash = sha(old / "protocol.json")
    aggregate = read(old / "aggregate.json")
    d15.validate_aggregate(aggregate, protocol_hash)
    require(aggregate["independent_projection_replay_passed"] is True
            and aggregate["source_and_code_hashes_rechecked"] is True)
    classification = aggregate["classification"]
    validate_historical_exact_date_failure(classification)
    expected_flags = {**d15.FLAGS}
    replay = read(old / "replay.json")
    require(replay == {
        "status": "independent_metadata_projection_replay_passed",
        "protocol_sha256": protocol_hash,
        "aggregate_sha256": sha(old / "aggregate.json"), **expected_flags,
    })
    completed = read(old / "completed.json")
    require(completed == {
        "status": "completed_linkage_metadata_diagnostic_only",
        "protocol_sha256": protocol_hash,
        "aggregate_sha256": sha(old / "aggregate.json"),
        "replay_sha256": sha(old / "replay.json"), **expected_flags,
    })
    require(read(old / "progress.json") == {"phase": "completed", **expected_flags})
    return {
        "protocol_sha256": protocol_hash,
        "aggregate_sha256": sha(old / "aggregate.json"),
        "progress_sha256": sha(old / "progress.json"),
        "replay_sha256": sha(old / "replay.json"),
        "completed_sha256": sha(old / "completed.json"),
    }


def validate_historical_exact_date_failure(classification: object) -> None:
    require(type(classification) is dict
            and set(classification.get("instruments", {})) == set(kernel.INSTRUMENTS))
    for instrument in kernel.INSTRUMENTS:
        support = classification["instruments"][instrument]["exact_key_support"]
        require(type(support) is dict and set(support) == {
            "overall_at_least_100", "every_outer_fold_at_least_20"})
        require(not (support["overall_at_least_100"]
                     and support["every_outer_fold_at_least_20"]))


def source_receipt() -> tuple[dict, dict]:
    binding, _d13_aggregate, parent = d15.source_receipt()
    prior_d15 = _prior_d15_receipt(parent)
    require(set(binding["paths"]) == {"participants", "visits", "observation"})
    return binding, {
        "source_binding": d15.prior.cd1._binding_record(binding),
        "source_sha256": dict(binding["source_sha256"]),
        "fold_hashes": dict(binding["fold_hashes"]),
        "d13_parent": parent,
        "prior_d15": prior_d15,
    }


def protocol(binding: dict, parent: dict) -> dict:
    require(type(binding) is dict and set(binding["paths"]) == {
        "participants", "visits", "observation"})
    require(d15.prior.cd1._binding_record(binding) == parent["source_binding"]
            and dict(binding["source_sha256"]) == parent["source_sha256"]
            and dict(binding["fold_hashes"]) == parent["fold_hashes"])
    return {
        "schema": "bran-mental-health-visit-d19-protocol-v1",
        "status": "frozen_before_recorded_visit_projection",
        "spec_sha256": sha(SPEC),
        "code_sha256": code_hashes(),
        **parent,
        "canonical_population_and_folds": "exact_authenticated_original_D13_context",
        "recognition": "existing_exact_D15_CESD10_and_PAID5_concept_and_source_mappings",
        "source_projection": list(kernel.METADATA_COLUMNS),
        "required_item_identities": {
            "cesd10": list(kernel.ITEMS["cesd10"]),
            "paid5": list(kernel.ITEMS["paid5"]),
        },
        "visit_key_rule": "exact_source_person_id_and_canonical_visit_occurrence_id",
        "observation_date_must_match_exam_date": False,
        "observation_date_or_datetime_changed": False,
        "unique_recorded_date_per_person_instrument_visit": True,
        "reject_duplicate_item_even_if_metadata_identical": True,
        "reject_source_concept_conflicts": True,
        "reject_crossperson_visit_ownership": True,
        "reject_date_datetime_inconsistency": True,
        "answer_values_or_totals_projected": False,
        "overall_minimum": kernel.MIN_OVERALL,
        "each_original_fold_minimum": kernel.MIN_FOLD,
        "five_original_folds": True,
        "complementary_suppression": "null_when_noncategory_complement_is_1_to_19",
        "named_column_and_independent_positional_projection": True,
        "exact_private_eligibility_and_report_equality_required": True,
        "canonical_context_reconstructed_and_compared": True,
        "source_and_code_hashes_rechecked": True,
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def _validate_protocol(value: object, expected: dict) -> None:
    require(type(value) is dict and value == expected)


def _progress(state: dict, phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    state["phase"] = phase
    temp = OUT / "progress.next.json"
    write(temp, {"phase": phase, **FLAGS})
    os.replace(temp, OUT / "progress.json")


def _named_projection(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        require(type(header) is list and len(header) == len(set(header))
                and set(kernel.METADATA_COLUMNS) <= set(header))
        for row in reader:
            require(None not in row and all(row[name] is not None
                                            for name in kernel.METADATA_COLUMNS))
            yield {name: row[name] for name in kernel.METADATA_COLUMNS}


def _positional_projection(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        require(type(header) is list and len(header) == len(set(header))
                and set(kernel.METADATA_COLUMNS) <= set(header))
        positions = tuple(header.index(name) for name in kernel.METADATA_COLUMNS)
        for values in reader:
            require(len(values) == len(header))
            yield {name: values[position] for name, position in
                   zip(kernel.METADATA_COLUMNS, positions)}


def _context_equal(left, right) -> bool:
    try:
        left_folds, left_ids, left_visits = left
        right_folds, right_ids, right_visits = right
        return (np.array_equal(left_folds, right_folds)
                and left_ids == right_ids and left_visits == right_visits)
    except (TypeError, ValueError):
        return False


def _aggregate(report: dict, frozen_hash: str) -> dict:
    kernel.validate_report(report)
    return {
        "schema": SCHEMA,
        "status": "completed_recorded_visit_source_qualification_only",
        "protocol_sha256": frozen_hash,
        "qualification": report,
        "independent_projection_replay_passed": True,
        "private_eligibility_replay_passed": True,
        "canonical_context_replay_passed": True,
        "source_and_code_hashes_rechecked": True,
        **FLAGS,
    }


def validate_aggregate(value: object, frozen_hash: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "qualification",
        "independent_projection_replay_passed", "private_eligibility_replay_passed",
        "canonical_context_replay_passed", "source_and_code_hashes_rechecked", *FLAGS}
        and value["schema"] == SCHEMA
        and value["status"] == "completed_recorded_visit_source_qualification_only"
        and value["protocol_sha256"] == frozen_hash
        and value["independent_projection_replay_passed"] is True
        and value["private_eligibility_replay_passed"] is True
        and value["canonical_context_replay_passed"] is True
        and value["source_and_code_hashes_rechecked"] is True
        and all(value[key] is expected for key, expected in FLAGS.items()))
    kernel.validate_report(value["qualification"])


def audit_receipts() -> dict:
    """Validate the chain of saved D19 run records without reading questionnaire rows."""
    binding, parent = source_receipt()
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "replay.json", "completed.json"})
    paths = {name: OUT / name for name in (
        "protocol.json", "aggregate.json", "progress.json", "replay.json", "completed.json")}
    before = {name: sha(path) for name, path in paths.items()}
    protocol_value = read(paths["protocol.json"])
    expected_protocol = protocol(binding, parent)
    _validate_protocol(protocol_value, expected_protocol)
    protocol_hash = before["protocol.json"]
    aggregate = read(paths["aggregate.json"])
    validate_aggregate(aggregate, protocol_hash)
    require(read(paths["progress.json"]) == {"phase": "completed", **FLAGS})
    expected_flags = {**FLAGS}
    replay = read(paths["replay.json"])
    require(replay == {
        "status": "independent_recorded_visit_projection_replay_passed",
        "protocol_sha256": protocol_hash,
        "aggregate_sha256": before["aggregate.json"],
        "private_eligibility_replay_passed": True,
        "canonical_context_replay_passed": True,
        **expected_flags,
    })
    terminal = read(paths["completed.json"])
    require(terminal == {
        "status": "completed_recorded_visit_source_qualification_only",
        "protocol_sha256": protocol_hash,
        "aggregate_sha256": before["aggregate.json"],
        "replay_sha256": before["replay.json"], **expected_flags,
    })
    require({name: sha(path) for name, path in paths.items()} == before)
    return {
        "status": "recorded_visit_receipts_authenticated_without_source_projection",
        "protocol_sha256": protocol_hash,
        "aggregate_sha256": before["aggregate.json"],
        "replay_sha256": before["replay.json"],
        "completed_sha256": before["completed.json"],
        "source_rows_reprojected": False,
        **FLAGS,
    }


def run(state: dict) -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    binding, parent = source_receipt()
    frozen = protocol(binding, parent)
    _validate_protocol(frozen, protocol(binding, parent))
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    state["owned"] = True
    write(OUT / "protocol.json", frozen)
    _progress(state, "authentication")
    source_before = d15.prior._binding_hashes(binding)
    require(source_before == {
        "participants": binding["source_sha256"]["participants_tsv"],
        "visits": binding["source_sha256"]["visit_occurrence_csv"],
        "observation": binding["source_sha256"]["observation_csv"],
    })
    code_before = code_hashes()
    require(code_before == frozen["code_sha256"])
    old_before = source_receipt()[1]["prior_d15"]
    require(old_before == parent["prior_d15"])

    _progress(state, "canonical_context")
    context_before = d13._context(binding)
    folds, ids, visits = context_before
    _progress(state, "metadata_projection")
    first_report, first_private = kernel.classify(
        _named_projection(binding["paths"]["observation"]), visits, ids, folds)
    _progress(state, "independent_metadata_projection")
    second_report, second_private = kernel.classify(
        _positional_projection(binding["paths"]["observation"]), visits, ids, folds)
    require(first_report == second_report and kernel.private_equal(first_private, second_private))

    _progress(state, "context_recheck")
    context_after = d13._context(binding)
    require(_context_equal(context_before, context_after))
    _progress(state, "post_authentication")
    binding_after, parent_after = source_receipt()
    require(parent_after == parent
            and d15.prior.cd1._binding_record(binding_after)
            == d15.prior.cd1._binding_record(binding)
            and d15.prior._binding_hashes(binding_after) == source_before
            and code_hashes() == code_before
            and protocol(binding_after, parent_after) == frozen)
    aggregate = _aggregate(first_report, sha(OUT / "protocol.json"))
    validate_aggregate(aggregate, sha(OUT / "protocol.json"))
    write(OUT / "aggregate.json", aggregate)
    write(OUT / "replay.json", {
        "status": "independent_recorded_visit_projection_replay_passed",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "private_eligibility_replay_passed": True,
        "canonical_context_replay_passed": True,
        **FLAGS,
    })
    _progress(state, "completed")
    terminal = {
        "status": "completed_recorded_visit_source_qualification_only",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "replay_sha256": sha(OUT / "replay.json"), **FLAGS,
    }
    write(OUT / "completed.json", terminal)
    return terminal


def _sites(error: BaseException) -> list[dict[str, object]]:
    result = []
    tb = error.__traceback__
    while tb:
        path = Path(tb.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in CODE:
            item = {"module": path.name, "line": tb.tb_lineno}
            if item not in result:
                result.append(item)
        tb = tb.tb_next
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args()
    if args.audit_receipts:
        with quiet():
            try:
                result = audit_receipts()
            except BaseException:
                result = {"status": "closed_receipt_audit_failure", "error": ERROR}
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0 if result["status"] == "recorded_visit_receipts_authenticated_without_source_projection" else 1
    if not args.run_after_main_review:
        print(json.dumps({"status": "awaiting_main_review", **FLAGS}, sort_keys=True))
        return 2
    state = {"owned": False, "phase": "authentication"}
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with threadpool_limits(limits=2):
                    result = run(state)
        except BaseException as error:
            result = {"status": "closed_failure", "phase": state["phase"],
                      "error": ERROR, "code_sites": _sites(error), **FLAGS}
            if state["owned"] and OUT.is_dir() and not (OUT / "completed.json").exists():
                try:
                    write(OUT / "failure.json", result)
                except BaseException:
                    pass
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "completed_recorded_visit_source_qualification_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
