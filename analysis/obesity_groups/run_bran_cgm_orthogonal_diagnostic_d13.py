"""Run the D13 stage-by-stage CGM file diagnostic on the AI-READI Dexcom G6 files.

Each file is scanned twice with bran_cgm_orthogonal_diagnostic_d13.diagnose, once from
an open file handle and once from text read into memory. The two passes must agree, and
only support flags per cohort, stage and fold role are saved.

    python run_bran_cgm_orthogonal_diagnostic_d13.py --run-source-after-main-review
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import traceback
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cgm_orthogonal_diagnostic_d13 as diagnostic
import bran_independent_phenotype_preflight_v1 as raw
import bran_phenotype_whitelist_diagnostic_v1 as upstream
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CGM_ORTHOGONAL_D13_ATTEMPT1"
SCHEMA = "bran-cgm-orthogonal-d13-aggregate-v1"
PROTOCOL_SCHEMA = "bran-cgm-orthogonal-d13-protocol-v1"
ERROR = "bran_cgm_orthogonal_d13_runner_failed"
UPSTREAM_PROTOCOL_SHA256 = "33909f6aa0dc3bc2524542c9a123da565951252ae3f0ec6e50431f35ae96f7bb"
UPSTREAM_SUCCESS_SHA256 = "9a5a296ba2fc97488ef0aaa3a0a7ddcfb002d536c5feecbbd85fbd0ce15f4a42"
CODE_FILES = (
    "run_bran_cgm_orthogonal_diagnostic_d13.py",
    "bran_cgm_orthogonal_diagnostic_d13.py",
    "test_bran_cgm_orthogonal_diagnostic_d13.py",
    "test_run_bran_cgm_orthogonal_diagnostic_d13.py",
    "bran_independent_phenotype_preflight_v1.py",
    "bran_independent_phenotype_preflight_io_v1.py",
    "bran_phenotype_whitelist_diagnostic_v1.py",
    "bran_cgm_added_value_kernel_v1.py",
    "bran_fixed_subgroup_experiment_v1.py",
    "bran_other_disease_panel_experiment_v1.py",
    "run_bran_multisource_retinal_features_v2.py",
)
FLAGS = {
    "patient_level_output_emitted": False,
    "exact_counts_emitted": False,
    "target_values_computed": False,
    "clinical_effect_run": False,
    "new_endpoint_admitted": False,
    "models_fitted": 0,
    "header_aliases_accepted": False,
    "old_acceptance_gate_changed": False,
    "labels_read_only_for_original_folds_and_cohort_membership": True,
    "clinical_outcome_association_computed": False,
}
PHASES = (
    "protocol", "first_projection", "independent_reprojection",
    "post_authentication", "aggregate", "replay", "completed",
)
EXCEPTION_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
    "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError",
})


def require(condition: bool) -> None:
    if not condition:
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
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read(path: Path) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def _upstream(root: Path) -> tuple[dict[str, Any], str]:
    require(_sha(root / upstream.PROTOCOL) == UPSTREAM_PROTOCOL_SHA256)
    require(_sha(root / upstream.PATHS["success"]) == UPSTREAM_SUCCESS_SHA256)
    protocol = upstream.validate_protocol(root)
    receipt = _read(root / upstream.PATHS["success"])
    audit = upstream.audit(root)
    require(audit["status"] == "authenticated_success"
            and audit["artifact_sha256"] == UPSTREAM_SUCCESS_SHA256)
    fingerprint = receipt["raw_cgm_joint_snapshot_sha256"]
    require(raw.valid_sha(fingerprint)
            and fingerprint == protocol["prior_raw_cgm_joint_snapshot_sha256"])
    return protocol, fingerprint


def _protocol(upstream_protocol: dict[str, Any], snapshot: str, root: Path) -> dict[str, Any]:
    require(diagnostic.SOURCE_LAYOUT == raw.io.PARAMETERS["cgm_layout"])
    require(diagnostic.SOURCE_MAX_FILE_BYTES == 33554432
            and diagnostic.ORIGINAL_WINDOW_DAYS == 10
            and diagnostic.ORIGINAL_MINIMUM_SLOTS == 2016
            and diagnostic.ORIGINAL_SLOT_SECONDS == 300)
    authentication = upstream_protocol["authentication"]
    return {
        "schema": PROTOCOL_SCHEMA,
        "status": "frozen_before_source_projection",
        "upstream_protocol_sha256": UPSTREAM_PROTOCOL_SHA256,
        "upstream_success_sha256": UPSTREAM_SUCCESS_SHA256,
        "raw_cgm_joint_snapshot_sha256": snapshot,
        "source_hashes": authentication["canonical_source_hashes"],
        "support_receipt_sha256": authentication["support_receipt_sha256"],
        "outer_fold_sha256": authentication["outer_fold_sha256"],
        "inner_fold_sha256": authentication["inner_fold_sha256"],
        "cgm_manifest_sha256": upstream_protocol["manifest_hashes"]["cgm"],
        "measurement_sha256": upstream_protocol["measurement_sha256"],
        "source_layout": diagnostic.SOURCE_LAYOUT,
        "source_max_file_bytes": diagnostic.SOURCE_MAX_FILE_BYTES,
        "window_days": diagnostic.ORIGINAL_WINDOW_DAYS,
        "minimum_occupied_slots": diagnostic.ORIGINAL_MINIMUM_SLOTS,
        "slot_seconds": diagnostic.ORIGINAL_SLOT_SECONDS,
        "stages": list(diagnostic.STAGES),
        "cohorts": list(raw.io.COHORTS),
        "support_flags": list(diagnostic.FLAGS),
        "canonical_population": "original_1928_development_people_and_five_folds",
        "label_use": "only_original_fold_reconstruction_and_recorded_cohort_membership",
        "clinical_outcome_association": "none",
        "normal_and_replay_full_source_projection": True,
        "code_sha256": _code_hashes(root),
        **FLAGS,
    }


def _validate_protocol(value: dict[str, Any], root: Path) -> None:
    prior, snapshot = _upstream(root)
    require(value == _protocol(prior, snapshot, root))


def _context(root: Path, p: dict[str, Any]):
    context, outer_raw, ids, old_members = raw.prior.prior._context(root, p)
    require(type(ids) is tuple and len(ids) == 1928 and len(ids) == len(set(ids)))
    outer = np.asarray(outer_raw)
    require(outer.shape == (len(ids),) and outer.dtype.kind in "iu"
            and set(outer.tolist()) == set(range(5)))
    observed = np.asarray(context["observed_by_source"]["mhterm_dm2"])
    label = np.asarray(context["labels_by_source"]["mhterm_dm2"])
    memberships = {
        "canonical": np.ones(len(ids), dtype=bool),
        "t2d_history": observed & (label == 1),
        "high_cholesterol_history": np.asarray(old_members["mhoccur_clsh"]),
        "osteoporosis_history": np.asarray(old_members["mhoccur_oa"]),
    }
    require(set(memberships) == set(raw.io.COHORTS))
    require(all(item.shape == (len(ids),) and item.dtype == np.dtype(bool)
                for item in memberships.values()))
    return ids, outer, memberships


def _source_binding(p: dict[str, Any], ids: tuple[str, ...]):
    manifest = Path(p["data_roots"]["dataset_root"]) / "wearable_blood_glucose/manifest.tsv"
    manifest_sha = _sha(manifest)
    measurement_sha = raw._measurement_binding(p)
    paths, fingerprint = raw.raw_snapshot(p, ids)
    return paths, {
        "cgm_manifest_sha256": manifest_sha,
        "measurement_sha256": measurement_sha,
        "raw_cgm_joint_snapshot_sha256": fingerprint,
    }


def _scan_file(path: Path, person_id: str, replay: bool) -> tuple[bool, ...]:
    require(path.is_file())
    require(path.stat().st_size <= diagnostic.SOURCE_MAX_FILE_BYTES)
    if replay:
        raw_text = path.read_text(encoding="utf-8")
        return diagnostic.diagnose(io.StringIO(raw_text), person_id)
    with path.open("r", encoding="utf-8") as handle:
        return diagnostic.diagnose(handle, person_id)


def _project(root: Path, p: dict[str, Any], protocol: dict[str, Any], replay: bool):
    ids, outer, memberships = _context(root, p)
    paths, source = _source_binding(p, ids)
    require(source == {
        "cgm_manifest_sha256": protocol["cgm_manifest_sha256"],
        "measurement_sha256": protocol["measurement_sha256"],
        "raw_cgm_joint_snapshot_sha256": protocol["raw_cgm_joint_snapshot_sha256"],
    })
    require(len(paths) == len(ids))
    directory = Path(p["data_roots"]["dataset_root"]) / "wearable_blood_glucose/continuous_glucose_monitoring/dexcom_g6"
    masks = np.zeros((len(ids), len(diagnostic.STAGES)), dtype=bool)
    for index, path in enumerate(paths):
        if path is None:
            continue
        expected = directory / ids[index] / (ids[index] + "_DEX.json")
        require(path == expected and path.resolve().is_relative_to(directory.resolve()))
        masks[index, :] = _scan_file(path, ids[index], replay)
    report = diagnostic.support_report(masks, memberships, outer)
    _, source_after = _source_binding(p, ids)
    require(source_after == source)
    return report, (ids, outer, memberships), source


def _private_roles_equal(first, second) -> bool:
    ids_a, folds_a, members_a = first
    ids_b, folds_b, members_b = second
    return (ids_a == ids_b and np.array_equal(folds_a, folds_b)
            and set(members_a) == set(members_b)
            and all(np.array_equal(members_a[key], members_b[key]) for key in members_a))


def _validate_aggregate(aggregate: dict[str, Any], protocol: dict[str, Any], protocol_sha: str) -> None:
    require(type(aggregate) is dict and set(aggregate) == {
        "schema", "status", "protocol_sha256", "diagnostics",
        "source_hashes_rechecked", "code_hashes_rechecked",
        "independent_source_reprojection_passed", *FLAGS,
    })
    require(aggregate["schema"] == SCHEMA
            and aggregate["status"] == "completed_diagnostic_only"
            and aggregate["protocol_sha256"] == protocol_sha)
    diagnostic.validate_report(aggregate["diagnostics"])
    require(all(aggregate[key] is True for key in (
        "source_hashes_rechecked", "code_hashes_rechecked",
        "independent_source_reprojection_passed",
    )))
    require(all(aggregate[key] == value and type(aggregate[key]) is type(value)
                for key, value in FLAGS.items()))
    require(protocol["stages"] == list(diagnostic.STAGES))


def _failure(out: Path, phase: str, error: BaseException) -> None:
    if (out / "completed.json").exists() or (out / "failure.json").exists():
        return
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in CODE_FILES:
            frames.append({"file": path.name, "line": frame.lineno})
    kind = type(error).__name__
    value = {
        "schema": SCHEMA + "-failure",
        "status": "closed_failure",
        "phase": phase if phase in PHASES else "protocol",
        "error_class": kind if kind in EXCEPTION_CLASSES else "other",
        "code_only_frames": frames[:8],
        "exception_text_emitted": False,
        **FLAGS,
    }
    try:
        _write(out / "failure.json", value)
    except BaseException:
        pass


def _execute_lifecycle(out: Path, protocol: dict[str, Any], project, reauthenticate):
    """Run the two projections, compare them and write the outputs.

    project and reauthenticate are passed in so that tests can supply synthetic data.
    """
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    phase = "protocol"
    try:
        _write(out / "protocol.json", protocol)
        protocol_sha = _sha(out / "protocol.json")
        phase = "first_projection"
        first, first_roles, first_binding = project(False)
        diagnostic.validate_report(first)
        phase = "independent_reprojection"
        replay, replay_roles, replay_binding = project(True)
        diagnostic.validate_report(replay)
        require(first == replay and first_binding == replay_binding
                and _private_roles_equal(first_roles, replay_roles))
        phase = "post_authentication"
        reauthenticate(first_roles, first_binding)
        phase = "aggregate"
        aggregate = {
            "schema": SCHEMA,
            "status": "completed_diagnostic_only",
            "protocol_sha256": protocol_sha,
            "diagnostics": first,
            "source_hashes_rechecked": True,
            "code_hashes_rechecked": True,
            "independent_source_reprojection_passed": True,
            **FLAGS,
        }
        _validate_aggregate(aggregate, protocol, protocol_sha)
        _write(out / "aggregate.json", aggregate)
        phase = "replay"
        _write(out / "replay.json", {
            "schema": SCHEMA + "-replay",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _sha(out / "aggregate.json"),
            "independent_source_reprojection_passed": True,
            **FLAGS,
        })
        phase = "completed"
        _write(out / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_diagnostic_only",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _sha(out / "aggregate.json"),
            "replay_sha256": _sha(out / "replay.json"),
            **FLAGS,
        })
        return {"status": "completed_diagnostic_only", **FLAGS}
    except BaseException as error:
        _failure(out, phase, error)
        return {"status": "closed_failure", "phase": phase, **FLAGS}


def _run_locked(root: Path) -> dict[str, Any]:
    require(root == ROOT and not OUT.exists() and not OUT.is_symlink())
    upstream_protocol, snapshot = _upstream(root)
    protocol = _protocol(upstream_protocol, snapshot, root)

    def project(replay: bool):
        return _project(root, upstream_protocol, protocol, replay)

    def reauthenticate(first_roles, first_binding):
        after_protocol, after_snapshot = _upstream(root)
        require(after_snapshot == snapshot
                and _protocol(after_protocol, after_snapshot, root) == protocol)
        require(_code_hashes(root) == protocol["code_sha256"])
        _, after_source = _source_binding(after_protocol, first_roles[0])
        require(after_source == first_binding)

    return _execute_lifecycle(OUT, protocol, project, reauthenticate)


def run(root: Path = ROOT) -> dict[str, Any]:
    try:
        with quiet():
            with LOCK.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                with threadpool_limits(limits=2):
                    return _run_locked(root)
    except BaseException:
        return {"status": "closed_failure_or_busy", **FLAGS}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-source-after-main-review", action="store_true")
    args = parser.parse_args()
    if not args.run_source_after_main_review:
        print(json.dumps({"status": "awaiting_main_review", **FLAGS}, sort_keys=True))
        return 2
    result = run()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "completed_diagnostic_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
