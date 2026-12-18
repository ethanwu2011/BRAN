"""Source check for same-day HbA1c and CGM data in the F6 glycemic analysis.

For AI-READI participants with an obesity or type 2 diabetes history, selects the study
day with an HbA1c and summarizes the Dexcom G6 readings after it with
bran_cgm_date_linked_f6. The clinical tables are read twice, by column name and by
column position, and the passes must agree. Only support flags are saved.

    python run_bran_cgm_date_linked_f6.py --run-after-main-review
    python run_bran_cgm_date_linked_f6.py --audit-receipts
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cgm_date_linked_f6 as f6
import run_bran_cgm_observed_source_d40 as d40
import run_bran_joint_source_diagnostic_d44 as d44
import run_bran_cgm_orthogonal_diagnostic_d13 as d13_source
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CGM_DATE_LINKED_F6_ATTEMPT1"
SCHEMA = "bran-cgm-date-linked-source-f6-v1"
ERROR = "bran_cgm_date_linked_f6_runner_failed"
SPEC = "BRAN_FIGURE6_GLYCEMIC_DISCORDANCE_2026-10-05/SOURCE_CONTRACT.txt"
CODE = tuple(sorted(set(d44.CODE) | {
    "bran_cgm_date_linked_f6.py", "test_bran_cgm_date_linked_f6.py",
    "run_bran_cgm_date_linked_f6.py", "test_run_bran_cgm_date_linked_f6.py",
    "bran_other_disease_panel_experiment_v1.py",
    "bran_disease_structure_experiment_v1.py", SPEC,
    "run_bran_cgm_orthogonal_diagnostic_d13.py",
    "bran_fixed_subgroup_experiment_v1.py",
    "bran_cgm_added_value_experiment_v1.py",
    "bran_other_disease_panel_evaluation_v1.py",
    "patient_atlas_v6_2_expanded_endpoint_evaluation.py",
    "run_patient_atlas_v6_2_expanded_endpoint_evaluation.py",
    "patient_atlas_raw_audit.py",
}))
METADATA_SHA256 = {
    "participants.json": "870118912c848757dce2009e68230f7d265ee1fe2e206c2e742cdbdd719c0741",
    "dataset_description.json": "adda335b85853cb91aa49f4830d18cb0da6466c7eafeb9550c79dd71972e43fb",
    "README.md": "67b7d6e3167643ddcb25014011b126c1525d115d6785b5c684fc22e3f85eab4d",
}
PHASES = (
    "authentication", "protocol", "first_projection", "independent_projection",
    "post_authentication", "aggregate", "completed",
)
ERROR_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
    "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError", "UnicodeError", "OverflowError", "IndexError",
})
ROLE_FLAGS = d40.ROLE_FLAGS
COHORTS = ("obesity", "t2d")
FLAGS = {
    "identifiers_dates_values_metrics_or_person_predicates_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "clinical_effect_computed": False,
    "models_fitted": 0,
    "D40_D44_D47_gates_changed_or_claimed_passed": False,
    "sensor_insertion_or_shared_encounter_time_claimed": False,
}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size < 8_000_000)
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


def write_new(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent == OUT and OUT.is_dir()
            and not OUT.is_symlink() and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress(phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    path = OUT / "progress.next.json"
    write_new(path, {"schema": SCHEMA + "-progress", "phase": phase,
                     "status": status, **FLAGS})
    os.replace(path, OUT / "progress.json")


def parent_paths() -> dict[str, Path]:
    paths = dict(d44.parent_paths())
    for name in ("protocol", "progress", "aggregate", "completed"):
        paths["d44_" + name] = d44.OUT / (name + ".json")
    return paths


def receipt_hashes() -> dict[str, str]:
    paths = parent_paths()
    require(all(path.is_file() and not path.is_symlink()
                and path.stat().st_nlink == 1 for path in paths.values()))
    return {name: sha(path) for name, path in paths.items()}


def parent_receipts() -> tuple[dict, dict[str, str]]:
    audit = d44.audit_receipts()
    require(audit.get("status") == "receipt_audit_passed_without_source_projection"
            and audit.get("protocol_sha256") ==
                "6e9fe4046a016aeddddf7fccb3ce1c073ac6e259613f34001a2ee0da880ea52a"
            and audit.get("aggregate_sha256") ==
                "c7227558491fc5ac298bee1acaf980438f14a07bc685ff179e72d1a889b335bf")
    hashes = receipt_hashes()
    require(hashes["d44_protocol"] == audit["protocol_sha256"]
            and hashes["d44_aggregate"] == audit["aggregate_sha256"])
    return audit, hashes


def code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE}


def metadata_hashes(upstream: dict) -> dict[str, str]:
    dataset = Path(upstream["data_roots"]["dataset_root"])
    return {name: sha(dataset / name) for name in METADATA_SHA256}


def source_context():
    """Load the D40 source context and the obesity and type 2 diabetes history flags.

    Also checks the hashes of the release metadata files.
    """
    original = d40.source_context()
    (frozen, history, ids, outer, memberships, paths, components), _clinical = original
    raw, raw_outer, raw_ids, _old_members = (
        d13_source.raw.prior.prior._context(ROOT, history["upstream"]))
    require(raw_ids == ids and np.array_equal(raw_outer, outer)
            and len(paths) == len(ids) and components == frozen["component_bindings"])
    result = {}
    for name, code in (("obesity", "mhoccur_obs"), ("t2d", "mhterm_dm2")):
        observed = np.asarray(raw["observed_by_source"][code])
        labels = np.asarray(raw["labels_by_source"][code])
        require(observed.shape == labels.shape == outer.shape
                and observed.dtype == np.dtype(bool)
                and labels.dtype.kind in "biuf"
                and np.all(np.isfinite(labels[observed]))
                and np.all((labels[observed] == 0) | (labels[observed] == 1)))
        result[name] = observed & (labels == 1)
    require(np.array_equal(result["t2d"], memberships["t2d_history"]))
    metadata = metadata_hashes(history["upstream"])
    require(metadata == METADATA_SHA256)
    return original, result, metadata


def context_equal(left, right) -> bool:
    try:
        a, ma, ha = left
        b, mb, hb = right
        return (d40.context_equal(a, b) and ha == hb
                and set(ma) == set(mb) == set(COHORTS)
                and all(np.array_equal(ma[key], mb[key]) for key in COHORTS))
    except (TypeError, ValueError, KeyError):
        return False


def context_binding(context) -> dict:
    (frozen, _history, _ids, _outer, _old, _paths, components), clinical = context[0]
    return {
        "d17_component_bindings": components,
        "d17_fold_hashes": frozen["fold_hashes"],
        "d17_canonical_population": frozen["canonical_population"],
        "clinical_source_sha256": clinical,
        "release_metadata_sha256": context[2],
    }


def protocol(audit: dict, parents: dict, context, codes: dict) -> dict:
    require(set(codes) == set(CODE) and set(parents) == set(parent_paths()))
    old = read(d40.OUT / "protocol.json")
    require({name: old[name] for name in (
        "d17_component_bindings", "d17_fold_hashes", "d17_canonical_population",
        "clinical_source_sha256")} == {name: context_binding(context)[name] for name in (
        "d17_component_bindings", "d17_fold_hashes", "d17_canonical_population",
        "clinical_source_sha256")})
    require(context[2] == METADATA_SHA256)
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_date_linked_source_projection",
        "parent_audit": audit,
        "parent_sha256": parents,
        "code_sha256": codes,
        "context_binding": context_binding(context),
        "source_contract": f6.CONTRACT,
        "cohorts": list(COHORTS),
        "roles": "original_discovery_0_1_2_scale_3_test_4",
        "support_floors": {"discovery": 80, "scale": 40, "test": 40,
                           "each_discovery_fold": 10},
        "named_and_positional_projection": True,
        "independent_cgm_reads": True,
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def project(context, positional: bool):
    (frozen, history, ids, outer, _old, paths, _components), _clinical = context[0]
    groups = context[1]
    require(type(positional) is bool and set(groups) == set(COHORTS))
    participants, visits, hba1c, _days = d40._clinical_projection(
        history["upstream"], ids, positional)
    directory = (Path(history["upstream"]["data_roots"]["dataset_root"])
                 / d40.source.d17.d17.SOURCE_RELATIVE)
    eligible = np.zeros(len(ids), dtype=bool)
    metrics = {}
    for index, person in enumerate(ids):
        if not (groups["obesity"][index] or groups["t2d"][index]):
            continue
        path = paths[index]
        if path is None:
            continue
        expected = directory / person / (person + "_DEX.json")
        require(path == expected and not path.is_symlink()
                and path.resolve().is_relative_to(directory.resolve()))
        selected = f6.select_day(participants[person], visits[person], hba1c[person], person)
        if selected is None:
            continue
        require(path.stat().st_size <= d40.d40.d13.SOURCE_MAX_FILE_BYTES)
        try:
            cgm = f6.characterize(path.read_text(encoding="utf-8"), selected)
        except (f6.CGMDateLinkedF6Error, UnicodeError):
            continue
        eligible[index] = True
        metrics[index] = (selected, cgm)
    require(set(metrics) == set(np.flatnonzero(eligible)))
    return ids, outer, groups, eligible, metrics


def private_equal(first, second) -> bool:
    try:
        ids_a, outer_a, groups_a, eligible_a, metrics_a = first
        ids_b, outer_b, groups_b, eligible_b, metrics_b = second
        return (ids_a == ids_b and np.array_equal(outer_a, outer_b)
                and set(groups_a) == set(groups_b) == set(COHORTS)
                and all(np.array_equal(groups_a[key], groups_b[key]) for key in COHORTS)
                and np.array_equal(eligible_a, eligible_b)
                and set(metrics_a) == set(metrics_b)
                and all(f6.private_equal(metrics_a[key][0], metrics_b[key][0])
                        and metrics_a[key][1] == metrics_b[key][1]
                        for key in metrics_a))
    except (TypeError, ValueError, KeyError, IndexError):
        return False


def _cohort_support(name: str, outer: np.ndarray, group: np.ndarray,
                    eligible: np.ndarray) -> dict:
    require(name in COHORTS and outer.shape == group.shape == eligible.shape
            and group.dtype == eligible.dtype == np.dtype(bool))
    original = d40._support_flags(group & eligible, outer)
    require(set(original) == set(ROLE_FLAGS))
    roles = {
        "discovery_at_least_80": np.isin(outer, (0, 1, 2)),
        "validation_at_least_40": outer == 3,
        "replication_at_least_40": outer == 4,
    }
    result = {}
    for key, role in roles.items():
        complement = int(np.sum(group & role & ~eligible))
        result[key] = None if 0 < complement < 20 else original[key]
    suppressed = any(0 < int(np.sum(group & (outer == fold) & ~eligible)) < 20
                     for fold in (0, 1, 2))
    key = "each_discovery_inner_fold_at_least_10"
    result[key] = None if suppressed else original[key]
    return {"cohort": "original_recorded_" + name,
            "status": "supported" if all(result[key] is True for key in ROLE_FLAGS)
                      else "unsupported", "role_flags": result}


def support(private) -> dict:
    _ids, outer, groups, eligible, _metrics = private
    value = {name: _cohort_support(name, outer, groups[name], eligible)
             for name in COHORTS}
    validate_support(value)
    return value


def validate_support(value: object) -> None:
    require(type(value) is dict and set(value) == set(COHORTS))
    for name in COHORTS:
        row = value[name]
        require(type(row) is dict and set(row) == {"cohort", "status", "role_flags"}
                and row["cohort"] == "original_recorded_" + name
                and row["status"] in {"supported", "unsupported"})
        role = row["role_flags"]
        require(type(role) is dict and set(role) == set(ROLE_FLAGS)
                and all(item is None or type(item) is bool for item in role.values())
                and row["status"] == (
                    "supported" if all(role[key] is True for key in ROLE_FLAGS)
                    else "unsupported"))


def aggregate(first: dict, second: dict, frozen_pin: str) -> dict:
    validate_support(first)
    require(first == second)
    value = {
        "schema": SCHEMA + "-aggregate",
        "status": "completed_source_qualification_only",
        "protocol_sha256": frozen_pin,
        "date_linked_source_support": first,
        "independent_private_metrics_replay": True,
        "independent_aggregate_replay": True,
        "sources_and_receipts_reauthenticated": True,
        **FLAGS,
    }
    validate_aggregate(value, frozen_pin)
    return value


def validate_aggregate(value: object, frozen_pin: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "date_linked_source_support",
        "independent_private_metrics_replay", "independent_aggregate_replay",
        "sources_and_receipts_reauthenticated", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed_source_qualification_only"
        and value["protocol_sha256"] == frozen_pin
        and all(value[key] is True for key in (
            "independent_private_metrics_replay", "independent_aggregate_replay",
            "sources_and_receipts_reauthenticated"))
        and all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in FLAGS.items()))
    validate_support(value["date_linked_source_support"])


def _failure(phase: str, error: BaseException) -> None:
    require(OUT.is_dir() and not (OUT / "completed.json").exists()
            and not (OUT / "failure.json").exists())
    safe_phase = phase if phase in PHASES else "authentication"
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in CODE:
            item = {"file": path.name, "line": frame.lineno}
            if item not in frames:
                frames.append(item)
    kind = type(error).__name__
    write_new(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": safe_phase, "error": ERROR,
        "error_class": kind if kind in ERROR_CLASSES else "other",
        "code_only_frames": frames[:8], "exception_text_emitted": False, **FLAGS,
    })
    progress(safe_phase, "failed")


def _run_locked() -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    state = {"phase": "authentication"}
    try:
        progress("authentication")
        audit, parents = parent_receipts()
        context = source_context()
        codes = code_hashes()
        state["phase"] = "protocol"
        frozen = protocol(audit, parents, context, codes)
        write_new(OUT / "protocol.json", frozen)
        frozen_pin = sha(OUT / "protocol.json")
        progress("protocol")
        state["phase"] = "first_projection"
        progress("first_projection")
        first = project(context, positional=False)
        first_support = support(first)
        state["phase"] = "independent_projection"
        progress("independent_projection")
        second = project(context, positional=True)
        second_support = support(second)
        require(private_equal(first, second) and first_support == second_support)
        state["phase"] = "post_authentication"
        progress("post_authentication")
        require(context_equal(context, source_context())
                and receipt_hashes() == parents and code_hashes() == codes
                and sha(OUT / "protocol.json") == frozen_pin)
        state["phase"] = "aggregate"
        progress("aggregate")
        value = aggregate(first_support, second_support, frozen_pin)
        write_new(OUT / "aggregate.json", value)
        state["phase"] = "completed"
        progress("completed", "completed")
        write_new(OUT / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_source_qualification_only",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS,
        })
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except BaseException as error:
        try:
            _failure(state["phase"], error)
        except BaseException:
            pass
        return {"status": "closed_failure", "phase": state["phase"], **FLAGS}


def run() -> dict:
    try:
        require(not OUT.exists() and not OUT.is_symlink())
        with quiet():
            with LOCK.open("a+b") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                with threadpool_limits(limits=2):
                    return _run_locked()
    except BaseException:
        return {"status": "closed_failure_without_output", **FLAGS}


def audit_receipts() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    frozen = read(OUT / "protocol.json")
    audit, parents = parent_receipts()
    require(type(frozen) is dict and set(frozen) == {
        "schema", "status", "parent_audit", "parent_sha256", "code_sha256",
        "context_binding", "source_contract", "cohorts", "roles", "support_floors",
        "named_and_positional_projection", "independent_cgm_reads",
        "shared_lock", "threads", *FLAGS}
        and frozen["schema"] == SCHEMA + "-protocol"
        and frozen["status"] == "frozen_before_date_linked_source_projection"
        and frozen["parent_audit"] == audit
        and frozen["parent_sha256"] == parents
        and frozen["code_sha256"] == code_hashes()
        and frozen["source_contract"] == f6.CONTRACT
        and frozen["cohorts"] == list(COHORTS)
        and frozen["roles"] == "original_discovery_0_1_2_scale_3_test_4"
        and frozen["support_floors"] == {
            "discovery": 80, "scale": 40, "test": 40, "each_discovery_fold": 10}
        and frozen["named_and_positional_projection"] is True
        and frozen["independent_cgm_reads"] is True
        and frozen["shared_lock"] is True and frozen["threads"] == 2
        and all(type(frozen[key]) is type(expected) and frozen[key] == expected
                for key, expected in FLAGS.items()))
    binding = frozen["context_binding"]
    old = read(d40.OUT / "protocol.json")
    require(type(binding) is dict and set(binding) == {
        "d17_component_bindings", "d17_fold_hashes", "d17_canonical_population",
        "clinical_source_sha256", "release_metadata_sha256"}
        and all(binding[key] == old[key] for key in (
            "d17_component_bindings", "d17_fold_hashes", "d17_canonical_population",
            "clinical_source_sha256"))
        and binding["release_metadata_sha256"] == METADATA_SHA256
        and all(_hex(value) for value in binding["clinical_source_sha256"].values()))
    d40.validate_protocol_bindings(binding)
    frozen_pin = sha(OUT / "protocol.json")
    validate_aggregate(read(OUT / "aggregate.json"), frozen_pin)
    require(read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed",
        "status": "completed", **FLAGS}
        and read(OUT / "completed.json") == {
            "schema": SCHEMA + "-completed",
            "status": "completed_source_qualification_only",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    return {"status": "receipt_audit_passed_without_source_projection",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args()
    if args.run_after_main_review:
        result = run()
    else:
        try:
            with quiet():
                result = audit_receipts()
        except BaseException:
            result = {"status": "closed_receipt_audit_failure", **FLAGS}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in {
        "completed_pending_receipt_audit",
        "receipt_audit_passed_without_source_projection"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
