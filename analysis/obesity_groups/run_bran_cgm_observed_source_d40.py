"""D40 source check for CGM data around the study visit, using observed timestamps.

The runner first checks the saved runs it builds on (D13, D17, D19, D34 and D35, D38 and
D39) by hash. For AI-READI participants with a recorded type 2 diabetes history, it then
finds the study visit, its HbA1c and the Dexcom G6 file, and summarizes the CGM readings
around the visit with bran_cgm_observed_visit_d40. The clinical tables are read twice,
once by column name and once by column position, and the two passes must match. Only
support flags for the original fold roles are saved. No model is fitted.

    python run_bran_cgm_observed_source_d40.py --run-after-main-review
    python run_bran_cgm_observed_source_d40.py --audit-receipts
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

import bran_cgm_observed_visit_d40 as d40
import run_bran_cgm_visit_source_d30 as old
import run_bran_format_resolution_d38_d39 as prior
import run_bran_source_format_d34_d35 as source
from bran_cgm_added_value_kernel_v1 import _support_flags
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CGM_OBSERVED_SOURCE_D40_ATTEMPT1"
DESIGN = "BRAN_CLINICAL_DISCOVERY_2026-09-30/D40_OBSERVED_CGM_SOURCE_DESIGN.txt"
REVIEW = "BRAN_CLINICAL_DISCOVERY_2026-09-30/D40_OBSERVED_CGM_CONTRACT_REVIEW.txt"
REUSE = "BRAN_CLINICAL_DISCOVERY_2026-09-30/D40_D41_RUNNER_REUSE_NOTE.txt"
CODE = (
    "bran_cgm_observed_visit_d40.py", "test_bran_cgm_observed_visit_d40.py",
    "run_bran_cgm_observed_source_d40.py", "test_run_bran_cgm_observed_source_d40.py",
    "bran_cgm_visit_window_d30.py", "test_bran_cgm_visit_window_d30.py",
    "run_bran_cgm_visit_source_d30.py", "test_run_bran_cgm_visit_source_d30.py",
    "bran_cgm_snapshot_d17.py", "run_bran_cgm_snapshot_d17.py",
    "bran_cgm_orthogonal_diagnostic_d13.py", "bran_cgm_reader_d27.py",
    "bran_cgm_clinical_ready_d22.py", "bran_cgm_added_value_kernel_v1.py",
    "run_bran_format_resolution_d38_d39.py", "run_bran_source_format_d34_d35.py",
    "run_bran_multisource_retinal_features_v2.py", DESIGN, REVIEW, REUSE,
)
PRIOR_PROTOCOL_SHA256 = "245d69b0e81ed90e8b729956dc6b09507af63aa89323268532f2ce5fb4be5b1b"
PRIOR_AGGREGATE_SHA256 = "b9a8c261238b82d24cd5bd67acc6cca9b527ac708cd9dd79f90c2cf9c802e615"
SCHEMA = "bran-cgm-observed-source-d40-v1"
ERROR = "bran_cgm_observed_source_d40_runner_failed"
PHASES = ("authentication", "protocol", "first_projection",
          "independent_projection", "post_authentication", "aggregate", "completed")
ERROR_CLASSES = frozenset(("ValueError", "TypeError", "KeyError", "RuntimeError",
    "OSError", "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError", "UnicodeError", "OverflowError"))
ROLE_FLAGS = ("discovery_at_least_80", "validation_at_least_40",
              "replication_at_least_40", "each_discovery_inner_fold_at_least_10")
FLAGS = {
    "patient_ids_dates_values_or_metrics_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "clinical_effect_computed": False,
    "models_fitted": 0,
    "historical_D13_D17_gates_modified_or_claimed_passed": False,
}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def write_new(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent == OUT and OUT.is_dir()
            and not OUT.is_symlink() and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size < 8_000_000)
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    require(type(value) is dict)
    return value


def code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE}


def _receipt_paths() -> dict[str, Path]:
    d17 = source.d17
    d19 = source.d19
    paths = {}
    for prefix, directory, names in (
        ("d38_d39", prior.OUT, ("protocol", "progress", "aggregate", "completed")),
        ("d34_d35", source.OUT, ("protocol", "progress", "aggregate", "completed")),
        ("d17", d17.OUT, ("protocol", "progress", "aggregate", "completed")),
        ("d19", d19.OUT, ("protocol", "progress", "aggregate", "replay", "completed")),
        ("d13", d17.d13.OUT, ("protocol", "failure")),
    ):
        for name in names:
            paths[prefix + "_" + name] = directory / (name + ".json")
    paths["d17_frozen_protocol"] = d17.PROTOCOL_PATH
    paths["upstream_protocol"] = ROOT / d17.upstream.PROTOCOL
    paths["upstream_success"] = ROOT / d17.upstream.PATHS["success"]
    return paths


def receipt_hashes() -> dict[str, str]:
    return {name: sha(path) for name, path in _receipt_paths().items()}


def parent_receipts() -> dict[str, str]:
    audited = prior.audit_receipts()
    require(audited["status"] == "receipt_audit_passed_without_source_projection"
            and audited["protocol_sha256"] == PRIOR_PROTOCOL_SHA256
            and audited["aggregate_sha256"] == PRIOR_AGGREGATE_SHA256)
    frozen = prior.read(prior.OUT / "protocol.json")
    parent = frozen.get("parent_receipts")
    require(type(parent) is dict and type(parent.get("original_parent_receipts")) is dict)
    hashes = receipt_hashes()
    require(hashes["d38_d39_protocol"] == PRIOR_PROTOCOL_SHA256
            and hashes["d38_d39_aggregate"] == PRIOR_AGGREGATE_SHA256
            and hashes["d34_d35_protocol"] == parent["d34_d35_protocol_sha256"]
            and hashes["d34_d35_aggregate"] == parent["d34_d35_aggregate_sha256"]
            and hashes["d34_d35_completed"] == parent["d34_d35_completed_sha256"])
    original = parent["original_parent_receipts"]
    for name in ("d17_protocol", "d17_aggregate", "d17_completed",
                 "d19_protocol", "d19_aggregate", "d19_replay", "d19_completed"):
        require(hashes[name] == original[name + "_sha256"])
    require(hashes["d17_frozen_protocol"] == hashes["d17_protocol"]
            and hashes["d13_protocol"] == source.d17.HISTORY_PROTOCOL_SHA256
            and hashes["d13_failure"] == source.d17.HISTORY_FAILURE_SHA256
            and hashes["upstream_protocol"] == source.d17.UPSTREAM_PROTOCOL_SHA256
            and hashes["upstream_success"] == source.d17.UPSTREAM_SUCCESS_SHA256)
    return hashes


def validate_protocol_bindings(frozen: dict) -> None:
    """Check the D40 protocol hashes against the D17 protocol and the upstream run."""
    d17 = source.d17._read(source.d17.PROTOCOL_PATH)
    upstream = source.d17._read(ROOT / source.d17.upstream.PROTOCOL)
    canonical = upstream["authentication"]["canonical_source_hashes"]
    clinical = frozen["clinical_source_sha256"]
    require(frozen["d17_component_bindings"] == d17["component_bindings"]
            and frozen["d17_fold_hashes"] == d17["fold_hashes"]
            and frozen["d17_canonical_population"] == d17["canonical_population"]
            and clinical["participants_tsv"] == canonical["participants_tsv"]
            and clinical["visit_occurrence_csv"] == canonical["visit_occurrence_csv"]
            and clinical["measurement_csv"] == upstream["measurement_sha256"]
            and clinical["measurement_csv"] == d17["measurement_sha256"])


def source_context():
    context = source.cgm_context()
    frozen, history, ids, outer, memberships, paths, components = context
    require(len(paths) == len(ids) and components == frozen["component_bindings"])
    clinical = old._clinical_hashes(history["upstream"])
    return context, clinical


def context_equal(left, right) -> bool:
    try:
        (a, clinical_a), (b, clinical_b) = left, right
        return (clinical_a == clinical_b and a[0] == b[0] and a[1] == b[1]
                and a[2] == b[2] and np.array_equal(a[3], b[3])
                and set(a[4]) == set(b[4])
                and all(np.array_equal(a[4][key], b[4][key]) for key in a[4])
                and a[5] == b[5] and a[6] == b[6])
    except (TypeError, ValueError, KeyError, IndexError):
        return False


def protocol(parents: dict, context, codes: dict) -> dict:
    (frozen, _history, _ids, _outer, _memberships, _paths, components), clinical = context
    require(type(parents) is dict and type(codes) is dict and set(codes) == set(CODE))
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_observed_source_projection",
        "parent_receipts": parents,
        "code_sha256": codes,
        "d17_component_bindings": components,
        "d17_fold_hashes": frozen["fold_hashes"],
        "d17_canonical_population": frozen["canonical_population"],
        "clinical_source_sha256": clinical,
        "source_contract": d40.CONTRACT,
        "cohort": "original_recorded_t2d_history",
        "roles": "original_discovery_folds_0_1_2_scale_3_test_4",
        "support_floors": {"discovery": 80, "scale": 40, "test": 40,
                           "each_discovery_fold": 10},
        "named_and_positional_clinical_projection": True,
        "independent_cgm_reads": True,
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def progress(phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    path = OUT / "progress.next.json"
    write_new(path, {"schema": SCHEMA + "-progress", "phase": phase,
                     "status": status, **FLAGS})
    os.replace(path, OUT / "progress.json")


def _clinical_projection(upstream: dict, ids: tuple[str, ...], positional: bool):
    """Read each clinical file once and keep the participant, visit and HbA1c rows."""
    paths = old._clinical_paths(upstream)
    wanted = set(ids)
    participants = {person: [] for person in ids}
    for row in old._csv_rows(paths["participants_tsv"], old.PARTICIPANT_COLUMNS,
                             "\t", positional):
        if row["person_id"] in wanted:
            participants[row["person_id"]].append(row)
    days = {person: (values[0]["study_visit_date"] if len(values) == 1 else None)
            for person, values in participants.items()}
    recorded_days = {}
    for person, raw_day in days.items():
        try:
            recorded_days[person] = d40.d30._day(raw_day) if raw_day is not None else None
        except d40.d30.CGMVisitWindowD30Error:
            recorded_days[person] = None
    visits = {person: [] for person in ids}
    seen_nonzero = set()
    for row in old._csv_rows(paths["visit_occurrence_csv"], old.VISIT_COLUMNS,
                             ",", positional):
        visit_id = row["visit_occurrence_id"]
        if visit_id not in {"", "0"}:
            require(visit_id not in seen_nonzero)
            seen_nonzero.add(visit_id)
        person = row["person_id"]
        if person in wanted and days[person] is not None \
                and row["visit_start_date"] == days[person]:
            visits[person].append(row)
    hba1c = {person: [] for person in ids}
    for row in old._csv_rows(paths["measurement_csv"], old.MEASUREMENT_COLUMNS,
                             ",", positional, old.OPTIONAL_MEASUREMENT_COLUMNS):
        person = row["person_id"]
        if person in wanted and d40.d30._hba1c_source(row["measurement_source_value"]):
            hba1c[person].append(row)
    return participants, visits, hba1c, recorded_days


def _qualify_person(person: str, path: Path | None, participant_rows,
                    visit_rows, hba1c_rows, directory: Path):
    if path is None:
        return None
    expected = directory / person / (person + "_DEX.json")
    require(path == expected and not path.is_symlink()
            and path.resolve().is_relative_to(directory.resolve()))
    try:
        identity = d40.select_canonical_visit(participant_rows, visit_rows, person)
        hb = d40.admit_visit_hba1c(hba1c_rows, identity)
        if hb is None:
            return None
        require(path.stat().st_size <= d40.d13.SOURCE_MAX_FILE_BYTES)
        cgm = d40.characterize_observed_visit(path.read_text(encoding="utf-8"), identity)
        return identity, cgm, hb
    except (d40.CGMObservedVisitD40Error, UnicodeError):
        return None


def project(context, positional: bool):
    (frozen, history, ids, outer, memberships, paths, _components), _clinical = context
    upstream = history["upstream"]
    participants, visits, hba1c, recorded_days = _clinical_projection(
        upstream, ids, positional)
    directory = Path(upstream["data_roots"]["dataset_root"]) / source.d17.d17.SOURCE_RELATIVE
    eligible = np.zeros(len(ids), dtype=bool)
    metrics = {}
    for index, person in enumerate(ids):
        if not memberships["t2d_history"][index]:
            continue
        pair = _qualify_person(person, paths[index], participants[person], visits[person],
                               hba1c[person], directory)
        if pair is not None:
            eligible[index] = True
            metrics[index] = pair
    return ids, outer, memberships, eligible, metrics, recorded_days


def private_equal(first, second) -> bool:
    try:
        ids_a, outer_a, members_a, eligible_a, metrics_a, days_a = first
        ids_b, outer_b, members_b, eligible_b, metrics_b, days_b = second
        return (ids_a == ids_b and np.array_equal(outer_a, outer_b)
                and set(members_a) == set(members_b)
                and all(np.array_equal(members_a[key], members_b[key]) for key in members_a)
                and np.array_equal(eligible_a, eligible_b) and metrics_a == metrics_b
                and days_a == days_b)
    except (TypeError, ValueError):
        return False


def support(private) -> dict:
    _ids, outer, members, eligible, _metrics, _recorded_days = private
    group = np.asarray(members["t2d_history"], dtype=bool)
    target = group & eligible
    original = _support_flags(target, outer)
    require(set(original) == set(ROLE_FLAGS))
    roles = {
        "discovery_at_least_80": np.isin(outer, (0, 1, 2)),
        "validation_at_least_40": outer == 3,
        "replication_at_least_40": outer == 4,
    }
    role_flags = {}
    for key, role in roles.items():
        complement = int(np.sum(group & role & ~eligible))
        role_flags[key] = None if 0 < complement < 20 else original[key]
    suppressed = any(0 < int(np.sum(group & (outer == fold) & ~eligible)) < 20
                     for fold in (0, 1, 2))
    key = "each_discovery_inner_fold_at_least_10"
    role_flags[key] = None if suppressed else original[key]
    result = {
        "cohort": "original_recorded_t2d_history",
        "status": "supported" if all(role_flags[key] is True for key in ROLE_FLAGS)
                  else "unsupported",
        "role_flags": role_flags,
        "suppressed_flags_have_null_value": True,
        **FLAGS,
    }
    validate_support(result)
    return result


def validate_support(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "cohort", "status", "role_flags", "suppressed_flags_have_null_value", *FLAGS}
        and value["cohort"] == "original_recorded_t2d_history"
        and value["status"] in {"supported", "unsupported"}
        and value["suppressed_flags_have_null_value"] is True)
    role = value["role_flags"]
    require(type(role) is dict and set(role) == set(ROLE_FLAGS)
            and all(item is None or type(item) is bool for item in role.values()))
    require(value["status"] == (
        "supported" if all(role[key] is True for key in ROLE_FLAGS) else "unsupported"))
    require(all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in FLAGS.items()))


def aggregate(first: dict, second: dict, frozen_pin: str) -> dict:
    validate_support(first)
    validate_support(second)
    require(first == second)
    value = {
        "schema": SCHEMA + "-aggregate",
        "status": "completed_source_qualification_only",
        "protocol_sha256": frozen_pin,
        "observed_source_support": first,
        "independent_private_metrics_replay": True,
        "independent_aggregate_replay": True,
        "sources_and_receipts_reauthenticated": True,
        **FLAGS,
    }
    validate_aggregate(value, frozen_pin)
    return value


def validate_aggregate(value: object, frozen_pin: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "observed_source_support",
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
    validate_support(value["observed_source_support"])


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
    error_class = type(error).__name__
    write_new(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": safe_phase, "error": ERROR,
        "error_class": error_class if error_class in ERROR_CLASSES else "other",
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
        parents = parent_receipts()
        context = source_context()
        codes = code_hashes()
        state["phase"] = "protocol"
        frozen = protocol(parents, context, codes)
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
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            **FLAGS,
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
    parents = parent_receipts()
    require(set(frozen) == {
        "schema", "status", "parent_receipts", "code_sha256",
        "d17_component_bindings", "d17_fold_hashes", "d17_canonical_population",
        "clinical_source_sha256", "source_contract", "cohort", "roles",
        "support_floors", "named_and_positional_clinical_projection",
        "independent_cgm_reads", "shared_lock", "threads", *FLAGS}
            and frozen["parent_receipts"] == parents
            and frozen["code_sha256"] == code_hashes()
            and frozen["source_contract"] == d40.CONTRACT
            and frozen["schema"] == SCHEMA + "-protocol"
            and frozen["status"] == "frozen_before_observed_source_projection"
            and frozen["cohort"] == "original_recorded_t2d_history"
            and frozen["roles"] == "original_discovery_folds_0_1_2_scale_3_test_4"
            and frozen["support_floors"] == {
                "discovery": 80, "scale": 40, "test": 40,
                "each_discovery_fold": 10}
            and type(frozen["d17_component_bindings"]) is dict
            and type(frozen["d17_fold_hashes"]) is dict
            and frozen["d17_canonical_population"] ==
                "original_1928_development_people_and_five_folds"
            and type(frozen["clinical_source_sha256"]) is dict
            and set(frozen["clinical_source_sha256"]) == {
                "participants_tsv", "visit_occurrence_csv", "measurement_csv"}
            and all(type(value) is str and len(value) == 64
                    and all(char in "0123456789abcdef" for char in value)
                    for value in frozen["clinical_source_sha256"].values())
            and frozen["shared_lock"] is True and frozen["threads"] == 2
            and frozen["named_and_positional_clinical_projection"] is True
            and frozen["independent_cgm_reads"] is True
            and all(type(frozen[key]) is type(expected) and frozen[key] == expected
                    for key, expected in FLAGS.items()))
    validate_protocol_bindings(frozen)
    frozen_pin = sha(OUT / "protocol.json")
    value = read(OUT / "aggregate.json")
    validate_aggregate(value, frozen_pin)
    require(read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed",
        "status": "completed", **FLAGS})
    require(read(OUT / "completed.json") == {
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
