"""Threshold-only source-stage diagnostic runner for CES-D-10 and PAID-5 (D13).

Its output is a row-free technical diagnostic and never creates a repaired cohort.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import bran_mental_health_source_diagnostic_d13 as diagnostic
import bran_cesd_source_cd1 as cesd_source
import run_bran_cesd_source_cd1_v2 as cd1
import bran_community_function_support_v1 as visit_kernel
from run_bran_multisource_retinal_features_v2 import LOCK, quiet

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_MENTAL_HEALTH_SOURCE_DIAGNOSTIC_D13_ATTEMPT1"
SCHEMA = "bran-mental-health-source-diagnostic-d13-aggregate-v1"
PROTOCOL_SCHEMA = "bran-mental-health-source-diagnostic-d13-protocol-v1"
ERROR = "mental_health_source_diagnostic_d13_runner_failed"
FLAGS = {
    "patient_level_output_emitted": False,
    "small_cells_emitted": False,
    "exact_counts_emitted": False,
    "row_values_emitted": False,
    "identifiers_emitted": False,
    "scores_emitted": False,
    "labels_read_for_original_fold_reconstruction": True,
    "clinical_outcomes_used_in_diagnostic": False,
    "models_fitted": 0,
    "repaired_cohort_created": False,
    "study_admitted": False,
}
CODE_FILES = (
    "run_bran_mental_health_source_diagnostic_d13.py",
    "bran_mental_health_source_diagnostic_d13.py",
    "test_bran_mental_health_source_diagnostic_d13.py",
    "bran_cesd_calculated_cd3.py",
    "bran_cesd_source_cd1.py",
    "bran_paid5_source_d11.py",
    "run_bran_cesd_source_cd1_v2.py",
    "run_bran_paid5_source_d11.py",
    "patient_atlas_disease_targets.py",
    "patient_atlas_disease_folds.py",
    "patient_atlas_real_data.py",
    "patient_atlas_prospective_policy.py",
    "patient_atlas_aireadi_v5_evaluation.py",
    "patient_atlas_aireadi_internal_crossfit.py",
    "patient_atlas_aireadi_v6_2_evaluation.py",
    "patient_atlas_v6_2_expanded_endpoint_atlas.py",
    "patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer.py",
    "run_patient_atlas_v6_2_screening.py",
    "run_patient_atlas_v6_2_expanded_endpoint_evaluation.py",
    "bran_community_function_support_v1.py",
    "run_bran_community_function_support_v3.py",
    "bran_disease_structure_experiment_v1.py",
    "run_bran_multisource_retinal_features_v2.py",
)


def require(value: Any) -> None:
    if not value:
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_hashes(root: Path) -> dict[str, str]:
    result = {}
    for name in CODE_FILES:
        path = root / name
        require(path.parent == root and not path.is_symlink())
        result[name] = _sha(path)
    return result


def _write(path: Path, value: dict[str, Any]) -> None:
    require(type(value) is dict and not path.exists() and not path.is_symlink())
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_projection(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        require(type(header) is list and len(header) == len(set(header))
                and set(cesd_source.OBSERVATION_COLUMNS) <= set(header))
        for row in reader:
            require(None not in row)
            projected = {name: row[name] for name in cesd_source.OBSERVATION_COLUMNS}
            if (diagnostic._relevant("cesd10", projected)
                    or diagnostic._relevant("paid5", projected)):
                yield projected


def _read_projection_replay(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        require(type(header) is list and len(header) == len(set(header))
                and set(cesd_source.OBSERVATION_COLUMNS) <= set(header))
        positions = {name: header.index(name) for name in cesd_source.OBSERVATION_COLUMNS}
        for values in reader:
            require(len(values) == len(header))
            projected = {name: values[positions[name]] for name in cesd_source.OBSERVATION_COLUMNS}
            if (diagnostic._relevant("cesd10", projected)
                    or diagnostic._relevant("paid5", projected)):
                yield projected


def _binding_hashes(binding: dict[str, Any]) -> dict[str, str]:
    paths = binding["paths"]
    require(set(paths) == {"participants", "visits", "observation"})
    return {name: _sha(path) for name, path in sorted(paths.items())}


def _protocol(binding: dict[str, Any], root: Path) -> dict[str, Any]:
    return {
        "schema": PROTOCOL_SCHEMA,
        "status": "frozen_before_observation_projection",
        "source_binding": cd1._binding_record(binding),
        "code_sha256": _code_hashes(root),
        "instruments": ["cesd10", "paid5"],
        "population": "authenticated_original_canonical_development_population",
        "canonical_visit_rule": "unique_indexed_visit_on_canonical_study_date",
        "stage_schema": [*diagnostic.STAGES, "original_vs_visit_local_difference"],
        "visit_local_rule": "ignore_only_other_date_and_other_visit_without_crossperson_owner",
        "partial_key_conflicts_remain_invalid": True,
        "crossperson_visit_conflicts_remain_invalid": True,
        "overall_minimum": diagnostic.MINIMUM_TOTAL,
        "each_original_fold_minimum": diagnostic.MINIMUM_FOLD,
        "five_original_folds": True,
        "outcome_blind_scope": "no_new_outcome_relationships_inspected_or_selected",
        "models_fitted": 0,
        **FLAGS,
    }


def _context(binding: dict[str, Any]):
    context, folds_raw, ids, _baseline = cd1._context(ROOT, binding["source_protocol"])
    require(type(ids) is tuple and len(ids) == len(set(ids)))
    folds = np.asarray(folds_raw, dtype=np.int64)
    require(folds.shape == (len(ids),) and set(folds.tolist()) == set(range(5)))
    with binding["paths"]["participants"].open(newline="", encoding="utf-8-sig") as p, \
         binding["paths"]["visits"].open(newline="", encoding="utf-8-sig") as v:
        canonical = visit_kernel.index_visits(p, v, ids)
    require(type(canonical) is tuple)
    # The upstream context reads labels only to rebuild the
    # original disease-stratified folds. The diagnostic receives no context.
    return _projection_only_inputs(context, _baseline, folds, ids, canonical)


def _projection_only_inputs(context, baseline, folds, ids, canonical):
    del context, baseline
    return folds, ids, canonical


def _project(rows, instrument: str, canonical, ids, folds):
    result = diagnostic.project(instrument, rows, canonical, ids, folds)
    diagnostic.validate_report(result, instrument)
    return result


def _execute_lifecycle(out: Path, protocol: dict[str, Any],
                       source_hashes, code_hashes, prepare, scan, reauthenticate):
    """Run the full lifecycle with injectable parts, also used by synthetic tests."""
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    phase = "protocol"
    try:
        _write(out / "protocol.json", protocol)
        protocol_sha = _sha(out / "protocol.json")
        source_before = source_hashes()
        code_before = code_hashes()
        require(code_before == protocol["code_sha256"])
        phase = "canonical_context"
        prepared = prepare()
        phase = "source_projection"
        first = scan(prepared, False)
        phase = "independent_reprojection"
        replay = scan(prepared, True)
        require(first == replay)
        phase = "post_authentication"
        source_after, code_after = reauthenticate()
        require(source_before == source_after and code_before == code_after)
        aggregate = {
            "schema": SCHEMA,
            "protocol_sha256": protocol_sha,
            "diagnostics": first,
            "source_hashes_rechecked": True,
            "code_hashes_rechecked": True,
            "independent_projection_replay_passed": True,
            **FLAGS,
        }
        require(set(aggregate) == {"schema", "protocol_sha256", "diagnostics",
            "source_hashes_rechecked", "code_hashes_rechecked",
            "independent_projection_replay_passed", *FLAGS})
        _write(out / "aggregate.json", aggregate)
        _write(out / "replay.json", {"schema": SCHEMA + "-replay",
            "protocol_sha256": protocol_sha, "aggregate_sha256": _sha(out / "aggregate.json"),
            "independent_projection_replay_passed": True, **FLAGS})
        _write(out / "completed.json", {"status": "completed_diagnostic_only",
            "protocol_sha256": protocol_sha, "aggregate_sha256": _sha(out / "aggregate.json"), **FLAGS})
        return {"status": "completed_diagnostic_only", "protocol_sha256": protocol_sha, **FLAGS}
    except BaseException:
        if not (out / "completed.json").exists() and not (out / "failure.json").exists():
            try:
                _write(out / "failure.json", {"schema": SCHEMA + "-failure",
                    "status": "closed_failure", "phase": phase,
                    "exception_contents_emitted": False, **FLAGS})
            except BaseException:
                pass
        return {"status": "closed_failure", "phase": phase, **FLAGS}


def _run_locked(root: Path) -> dict[str, Any]:
    require(root == ROOT and not OUT.exists() and not OUT.is_symlink())
    binding = cd1.authenticate(root)
    require(type(binding) is dict and set(binding["paths"]) == {
        "participants", "visits", "observation"})
    protocol = _protocol(binding, root)
    require(protocol["code_sha256"] == _code_hashes(root))

    def prepare():
        return _context(binding)

    def scan(prepared, replay_mode):
        folds, ids, canonical = prepared
        rows = tuple((_read_projection_replay if replay_mode else _read_projection)(
            binding["paths"]["observation"]))
        return {instrument: _project(rows, instrument, canonical, ids, folds)
                for instrument in ("cesd10", "paid5")}

    def reauthenticate():
        after = cd1.authenticate(root)
        require(cd1._binding_record(after) == cd1._binding_record(binding))
        return _binding_hashes(after), _code_hashes(root)

    return _execute_lifecycle(OUT, protocol,
        lambda: _binding_hashes(binding), lambda: _code_hashes(root),
        prepare, scan, reauthenticate)


def run(root: Path = ROOT) -> dict[str, Any]:
    try:
        with quiet():
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", "phase": "lock", **FLAGS}
                with threadpool_limits(limits=2):
                    return _run_locked(root)
    except BaseException:
        return {"status": "closed_failure_or_busy", "phase": "diagnostic", **FLAGS}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-source-after-main-review", action="store_true",
                        help="required to scan local source after parent code review")
    args = parser.parse_args()
    if not args.run_source_after_main_review:
        print(json.dumps({"status": "awaiting_main_review", **FLAGS}, sort_keys=True))
        return 2
    result = run()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "completed_diagnostic_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
