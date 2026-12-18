"""Metadata-only questionnaire linkage diagnostic (D15)."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

import audit_bran_mental_health_source_diagnostic_d13 as prior_audit
import bran_mental_health_linkage_d15 as kernel
import run_bran_mental_health_source_diagnostic_d13 as prior
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_MENTAL_HEALTH_LINKAGE_D15_ATTEMPT1"
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D15_MENTAL_HEALTH_LINKAGE_CONTRACT.txt"
ERROR = "bran_mental_health_linkage_d15_runner_failed"
SCHEMA = "bran-mental-health-linkage-d15-aggregate-v1"
CODE = (
    "bran_mental_health_linkage_d15.py",
    "test_bran_mental_health_linkage_d15.py",
    "run_bran_mental_health_linkage_d15.py",
    "test_run_bran_mental_health_linkage_d15.py",
    "audit_bran_mental_health_source_diagnostic_d13.py",
    "run_bran_d13_followthrough_queue.py",
)
FLAGS = {
    "patient_level_output_emitted": False,
    "exact_counts_emitted": False,
    "small_cells_emitted": False,
    "row_values_emitted": False,
    "identifiers_or_dates_emitted": False,
    "answers_or_scores_read": False,
    "labels_read_only_for_original_fold_reconstruction": True,
    "clinical_outcome_relationships_inspected": False,
    "relinked_cohort_created": False,
    "model_fitted": False,
    "study_admitted": False,
}
PHASES = (
    "authentication", "canonical_context", "metadata_projection",
    "independent_metadata_projection", "post_authentication", "completed",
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
        result = json.load(handle)
    require(type(result) is dict)
    return result


def write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent == OUT
            and OUT.is_dir() and not OUT.is_symlink()
            and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE}


def source_receipt():
    """Require the unchanged D13 source binding and its audited replay."""
    require(prior.OUT.is_dir() and not prior.OUT.is_symlink()
            and {item.name for item in prior.OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "replay.json", "completed.json"})
    binding = prior.cd1.authenticate(ROOT)
    saved_protocol = read(prior.OUT / "protocol.json")
    require(saved_protocol == prior._protocol(binding, ROOT))
    saved_audit = read(prior_audit.AUDIT_OUT)
    require(saved_audit == prior_audit.audit_receipts()
            and saved_audit["status"] == "authenticated_receipt_only_audit_passed")
    aggregate = read(prior.OUT / "aggregate.json")
    require(aggregate["schema"] == prior.SCHEMA
            and aggregate["protocol_sha256"] == sha(prior.OUT / "protocol.json")
            and aggregate["independent_projection_replay_passed"] is True
            and set(aggregate["diagnostics"]) == set(kernel.INSTRUMENTS))
    return binding, aggregate, {
        "d13_protocol_sha256": sha(prior.OUT / "protocol.json"),
        "d13_aggregate_sha256": sha(prior.OUT / "aggregate.json"),
        "d13_replay_sha256": sha(prior.OUT / "replay.json"),
        "d13_completed_sha256": sha(prior.OUT / "completed.json"),
        "d13_receipt_audit_sha256": sha(prior_audit.AUDIT_OUT),
    }


def protocol(parent: dict[str, str]) -> dict:
    return {
        "schema": "bran-mental-health-linkage-d15-protocol-v1",
        "status": "frozen_before_linkage_metadata_rows",
        "parent": parent,
        "spec_sha256": sha(SPEC),
        "code_sha256": code_hashes(),
        "canonical_population_and_folds": "exact_authenticated_D13_context",
        "recognition": "exact_D13_CESD10_and_PAID5_public_source_or_concept_vocabulary",
        "observation_projection": list(kernel.METADATA_COLUMNS),
        "categories": list(kernel.CATEGORIES),
        "category_minimum": kernel.MIN_CATEGORY,
        "exact_key_overall_minimum": kernel.MIN_OVERALL,
        "exact_key_each_original_fold_minimum": kernel.MIN_FOLD,
        "complementary_suppression": "null_when_noncategory_complement_is_1_to_19",
        "two_independent_input_projections": True,
        "source_or_code_changed_between_passes_is_failure": True,
        "date_normalization_or_relinking": False,
        "threads": 2,
        **FLAGS,
    }


def _validate_protocol(value: object, parent: dict[str, str]) -> None:
    require(type(value) is dict and value == protocol(parent))


def _progress(state: dict, phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    state["phase"] = phase
    next_path = OUT / "progress.next.json"
    write(next_path, {"phase": phase, **FLAGS})
    os.replace(next_path, OUT / "progress.json")


def _dict_projection(path: Path):
    """First physical projection uses named DictReader fields only."""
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
    """Replay independently maps CSV positions and rejects ragged records."""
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


def _same_prior_exact_stage(report: dict, prior_aggregate: dict) -> None:
    kernel.validate_report(report)
    for name in kernel.INSTRUMENTS:
        require(report["instruments"][name]["exact_key_support"] ==
                prior_aggregate["diagnostics"][name]["stages"]["exact_canonical_visit_row"])


def _aggregate(report: dict, frozen_hash: str) -> dict:
    kernel.validate_report(report)
    return {
        "schema": SCHEMA,
        "status": "completed_linkage_metadata_diagnostic_only",
        "protocol_sha256": frozen_hash,
        "classification": report,
        "independent_projection_replay_passed": True,
        "source_and_code_hashes_rechecked": True,
        **FLAGS,
    }


def validate_aggregate(value: object, frozen_hash: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "classification",
        "independent_projection_replay_passed", "source_and_code_hashes_rechecked", *FLAGS}
        and value["schema"] == SCHEMA
        and value["status"] == "completed_linkage_metadata_diagnostic_only"
        and value["protocol_sha256"] == frozen_hash
        and value["independent_projection_replay_passed"] is True
        and value["source_and_code_hashes_rechecked"] is True
        and all(value[name] is expected for name, expected in FLAGS.items()))
    kernel.validate_report(value["classification"])


def run(state: dict) -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    binding, prior_aggregate, parent = source_receipt()
    frozen = protocol(parent)
    _validate_protocol(frozen, parent)
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    state["owned"] = True
    write(OUT / "protocol.json", frozen)
    _progress(state, "authentication")
    source_before = prior._binding_hashes(binding)
    require(source_before == {
        "participants": binding["source_sha256"]["participants_tsv"],
        "visits": binding["source_sha256"]["visit_occurrence_csv"],
        "observation": binding["source_sha256"]["observation_csv"],
    })
    code_before = code_hashes()
    require(code_before == frozen["code_sha256"])

    _progress(state, "canonical_context")
    folds, ids, canonical = prior._context(binding)
    _progress(state, "metadata_projection")
    first = kernel.classify(_dict_projection(binding["paths"]["observation"]),
                            canonical, ids, folds)
    _same_prior_exact_stage(first, prior_aggregate)
    _progress(state, "independent_metadata_projection")
    second = kernel.classify(_positional_projection(binding["paths"]["observation"]),
                             canonical, ids, folds)
    require(first == second)
    _same_prior_exact_stage(second, prior_aggregate)

    _progress(state, "post_authentication")
    again_binding, again_aggregate, again_parent = source_receipt()
    require(again_parent == parent and again_aggregate == prior_aggregate
            and prior.cd1._binding_record(again_binding) == prior.cd1._binding_record(binding)
            and prior._binding_hashes(again_binding) == source_before
            and code_hashes() == code_before and protocol(again_parent) == frozen)
    aggregate = _aggregate(first, sha(OUT / "protocol.json"))
    validate_aggregate(aggregate, sha(OUT / "protocol.json"))
    write(OUT / "aggregate.json", aggregate)
    write(OUT / "replay.json", {
        "status": "independent_metadata_projection_replay_passed",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS,
    })
    _progress(state, "completed")
    terminal = {
        "status": "completed_linkage_metadata_diagnostic_only",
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
            location = {"module": path.name, "line": tb.tb_lineno}
            if location not in result:
                result.append(location)
        tb = tb.tb_next
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-after-main-review", action="store_true")
    args = parser.parse_args()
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
    return 0 if result["status"] == "completed_linkage_metadata_diagnostic_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
