"""D30 source check for CGM data in a calendar window around the AI-READI study visit.

For participants with a type 2 diabetes history, finds the single study visit, the HbA1c
measured at that visit and the Dexcom G6 file, and summarizes the CGM readings in the
visit window with bran_cgm_visit_window_d30. The clinical tables are read twice, once by
column name and once by column position, and the two passes must agree. Only support
flags are saved and no model is fitted.

    python run_bran_cgm_visit_source_d30.py --freeze-after-main-review
    python run_bran_cgm_visit_source_d30.py --run-after-main-review
    python run_bran_cgm_visit_source_d30.py --audit-receipts
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import traceback
from typing import Any, Iterator

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cgm_snapshot_d17 as d17
import bran_cgm_visit_window_d30 as d30
import run_bran_cgm_snapshot_d17 as d17_runner
from bran_cgm_added_value_kernel_v1 import _support_flags
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "BRAN_CGM_VISIT_SOURCE_D30_PROTOCOL_V1.json"
OUT = ROOT / "BRAN_CGM_VISIT_SOURCE_D30_ATTEMPT1"
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D30_VISIT_CGM_SOURCE_DESIGN.txt"
SCHEMA = "bran-cgm-visit-source-d30-v1"
ERROR = "bran_cgm_visit_source_d30_runner_failed"
CODE_FILES = (
    "bran_cgm_visit_window_d30.py",
    "test_bran_cgm_visit_window_d30.py",
    "run_bran_cgm_visit_source_d30.py",
    "test_run_bran_cgm_visit_source_d30.py",
    "bran_cgm_reader_d27.py",
    "bran_cgm_clinical_ready_d22.py",
    "patient_atlas_raw_audit.py",
    "bran_cgm_added_value_kernel_v1.py",
    "bran_cgm_snapshot_d17.py",
    "run_bran_cgm_snapshot_d17.py",
)
CLINICAL_RELATIVE = {
    "participants_tsv": Path("participants.tsv"),
    "visit_occurrence_csv": Path("clinical_data/visit_occurrence.csv"),
    "measurement_csv": Path("clinical_data/measurement.csv"),
}
PHASES = (
    "parent_authentication", "protocol", "first_projection",
    "independent_projection", "post_authentication", "aggregate", "completed",
)
ROLE_FLAGS = (
    "discovery_at_least_80", "validation_at_least_40",
    "replication_at_least_40", "each_discovery_inner_fold_at_least_10",
)
FLAGS = {
    "patient_ids_dates_values_or_metrics_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "clinical_effect_computed": False,
    "models_fitted": 0,
    "historical_D13_D17_gates_modified": False,
}
ERROR_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
    "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError", "UnicodeError", "OverflowError",
})
PARTICIPANT_COLUMNS = ("person_id", "study_visit_date")
VISIT_COLUMNS = ("person_id", "visit_occurrence_id", "visit_start_date")
MEASUREMENT_COLUMNS = (
    "person_id", "measurement_source_value", "value_as_number",
    "measurement_date", "visit_occurrence_id", "unit_source_value",
    "unit_concept_id",
)
OPTIONAL_MEASUREMENT_COLUMNS = (
    "measurement_concept_id", "measurement_datetime", "measurement_time",
)


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _error_class(error: BaseException) -> str:
    name = type(error).__name__
    return name if name in ERROR_CLASSES else "other"


def _sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def _code_hashes(root: Path) -> dict[str, str]:
    return {name: _sha(root / name) for name in CODE_FILES}


def _clinical_paths(upstream: dict) -> dict[str, Path]:
    dataset = Path(upstream["data_roots"]["dataset_root"])
    return {key: dataset / relative for key, relative in CLINICAL_RELATIVE.items()}


def _clinical_hashes(upstream: dict) -> dict[str, str]:
    expected = upstream["authentication"]["canonical_source_hashes"]
    require(type(expected) is dict and {"participants_tsv", "visit_occurrence_csv"} <= set(expected))
    actual = {key: _sha(path) for key, path in _clinical_paths(upstream).items()}
    require(actual["participants_tsv"] == expected["participants_tsv"]
            and actual["visit_occurrence_csv"] == expected["visit_occurrence_csv"])
    require(actual["measurement_csv"] == upstream["measurement_sha256"])
    return actual


def _parent(root: Path, *, scan_current: bool) -> tuple[dict, dict, tuple | None]:
    require(root == ROOT)
    audit = d17_runner.audit_receipts(root)
    require(audit.get("status") == "authenticated_completed")
    old_protocol, history = d17_runner._validate_protocol_without_raw_scan(root)
    if scan_current:
        context = d17_runner._context(root, history["upstream"])
        _paths, components = d17._component_snapshot(history["upstream"], context[0])
        require(components == old_protocol["component_bindings"])
    else:
        context = None
    upstream = history["upstream"]
    clinical = _clinical_hashes(upstream)
    parent = {
        "d17_protocol_sha256": _sha(d17_runner.PROTOCOL_PATH),
        "d17_aggregate_sha256": _sha(d17_runner.OUT / "aggregate.json"),
        "d17_completed_sha256": _sha(d17_runner.OUT / "completed.json"),
        "d17_current_components": old_protocol["component_bindings"],
        "canonical_source_hashes": upstream["authentication"]["canonical_source_hashes"],
        "clinical_source_sha256": clinical,
        "fold_hashes": old_protocol["fold_hashes"],
        "canonical_population": old_protocol["canonical_population"],
    }
    return parent, upstream, context


def _make_protocol(parent: dict, root: Path) -> dict:
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_visit_source_projection",
        "design_sha256": _sha(SPEC),
        "code_sha256": _code_hashes(root),
        "parent": parent,
        "cohort": "original_recorded_t2d_history_from_D13_context",
        "roles": "original_discovery_folds_0_1_2_validation_3_replication_4",
        "support_floors": {"discovery": 80, "validation": 40, "replication": 40,
                           "each_discovery_fold": 10},
        "calendar_and_hba1c_contract": d30.CONTRACT,
        "independent_projection": True,
        "complementary_suppression": "null_if_ineligible_complement_1_to_19_in_role",
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def _frozen(root: Path, *, scan_current: bool) -> tuple[dict, dict, tuple | None]:
    parent, upstream, context = _parent(root, scan_current=scan_current)
    frozen = _read(PROTOCOL_PATH)
    require(frozen == _make_protocol(parent, root))
    return frozen, upstream, context


def _csv_rows(path: Path, required: tuple[str, ...], delimiter: str,
              positional: bool, optional: tuple[str, ...] = ()) -> Iterator[dict[str, str]]:
    """Yield CSV rows as dicts, reading columns by name or, if positional, by position."""
    require(path.is_file() and not path.is_symlink())
    with path.open("r", encoding="utf-8", newline="") as handle:
        if positional:
            reader = csv.reader(handle, delimiter=delimiter, strict=True)
            header = next(reader, None)
            require(type(header) is list and len(header) == len(set(header))
                    and len(header) <= 256 and set(required) <= set(header))
            names = required + tuple(name for name in optional if name in header)
            positions = tuple(header.index(name) for name in names)
            for number, values in enumerate(reader, 1):
                require(number <= 10_000_000 and len(values) == len(header))
                yield dict(zip(names, (values[index] for index in positions), strict=True))
        else:
            reader = csv.DictReader(handle, delimiter=delimiter, strict=True)
            header = reader.fieldnames
            require(type(header) is list and len(header) == len(set(header))
                    and len(header) <= 256 and set(required) <= set(header))
            names = required + tuple(name for name in optional if name in header)
            for number, row in enumerate(reader, 1):
                require(number <= 10_000_000 and None not in row
                        and all(row[name] is not None for name in names))
                yield {name: row[name] for name in names}


def _clinical_projection(upstream: dict, ids: tuple[str, ...], positional: bool):
    paths = _clinical_paths(upstream)
    wanted = set(ids)
    days: dict[str, str] = {}
    for row in _csv_rows(paths["participants_tsv"], PARTICIPANT_COLUMNS, "\t", positional):
        person = row["person_id"]
        if person in wanted:
            require(person not in days)
            days[person] = row["study_visit_date"]
    require(set(days) == wanted)
    visit_ids: dict[str, set[str]] = {person: set() for person in ids}
    owners: dict[str, tuple[str, str]] = {}
    for row in _csv_rows(paths["visit_occurrence_csv"], VISIT_COLUMNS, ",", positional):
        person, visit_id = row["person_id"], row["visit_occurrence_id"]
        if visit_id not in {"", "0"}:
            signature = (person, row["visit_start_date"])
            require(visit_id not in owners or owners[visit_id] == signature)
            owners[visit_id] = signature
        if person in wanted and row["visit_start_date"] == days[person]:
            visit_ids[person].add(visit_id)
    hba1c: dict[str, list[dict[str, str]]] = {person: [] for person in ids}
    for row in _csv_rows(paths["measurement_csv"], MEASUREMENT_COLUMNS, ",", positional,
                         OPTIONAL_MEASUREMENT_COLUMNS):
        person = row["person_id"]
        if person in wanted and d30._hba1c_source(row["measurement_source_value"]):
            hba1c[person].append(row)
    return days, visit_ids, hba1c


def _qualify_person(person: str, path: Path | None, day: str, choices: set[str],
                    rows: list[dict[str, str]], directory: Path):
    """Return the CGM summary and visit HbA1c for one person.

    Returns None if either is unavailable. Path errors still raise.
    """
    if len(choices) != 1 or not day or path is None:
        return None
    visit_id = next(iter(choices))
    expected = directory / person / (person + "_DEX.json")
    require(path == expected and not path.is_symlink()
            and path.resolve().is_relative_to(directory.resolve()))
    try:
        hb = d30.admit_visit_hba1c(
            rows, expected_person_id=person, study_visit_date=day,
            unique_canonical_visit=True, index_visit_id=visit_id,
        )
    except d30.CGMVisitWindowD30Error:
        return None
    if hb is None:
        return None
    try:
        cgm = d30.characterize_visit_window(
            path.read_text(encoding="utf-8"), person, day,
            d17_status="authenticated_completed",
        )
    except (d30.CGMVisitWindowD30Error, UnicodeError):
        return None
    return cgm, hb


def _project(root: Path, protocol: dict, upstream: dict, positional: bool):
    ids, outer, memberships = d17_runner._context(root, upstream)
    require(type(ids) is tuple and set(memberships) == {
        "canonical", "t2d_history", "high_cholesterol_history", "osteoporosis_history"})
    paths, before = d17._component_snapshot(upstream, ids)
    require(before == protocol["parent"]["d17_current_components"])
    require(_clinical_hashes(upstream) == protocol["parent"]["clinical_source_sha256"])
    days, visit_ids, hba1c_rows = _clinical_projection(upstream, ids, positional)
    directory = Path(upstream["data_roots"]["dataset_root"]) / d17.SOURCE_RELATIVE
    eligible = np.zeros(len(ids), dtype=bool)
    private_metrics: dict[int, tuple[d30.LocalVisitCGM, d30.LocalVisitHbA1c]] = {}
    for index, person in enumerate(ids):
        if not memberships["t2d_history"][index]:
            continue
        pair = _qualify_person(person, paths[index], days[person], visit_ids[person],
                               hba1c_rows[person], directory)
        if pair is None:
            continue
        eligible[index] = True
        private_metrics[index] = pair
    _unused, after = d17._component_snapshot(upstream, ids)
    require(after == before)
    require(_clinical_hashes(upstream) == protocol["parent"]["clinical_source_sha256"])
    require(d17_runner.audit_receipts(root).get("status") == "authenticated_completed")
    return ids, outer, memberships, eligible, private_metrics


def _private_equal(first, second) -> bool:
    try:
        ids_a, outer_a, members_a, eligible_a, metrics_a = first
        ids_b, outer_b, members_b, eligible_b, metrics_b = second
        return (ids_a == ids_b and np.array_equal(outer_a, outer_b)
                and set(members_a) == set(members_b)
                and all(np.array_equal(members_a[key], members_b[key]) for key in members_a)
                and np.array_equal(eligible_a, eligible_b)
                and metrics_a == metrics_b)
    except (TypeError, ValueError):
        return False


def _support(private) -> dict:
    _ids, outer, members, eligible, _metrics = private
    group = np.asarray(members["t2d_history"], dtype=bool)
    target = group & eligible
    original = _support_flags(target, outer)
    require(set(original) == set(ROLE_FLAGS))
    role_masks = {
        "discovery_at_least_80": np.isin(outer, (0, 1, 2)),
        "validation_at_least_40": outer == 3,
        "replication_at_least_40": outer == 4,
    }
    flags: dict[str, bool | None] = {}
    for key, role in role_masks.items():
        complement = int(np.sum(group & role & ~eligible))
        flags[key] = None if 0 < complement < 20 else original[key]
    inner_suppressed = any(
        0 < int(np.sum(group & (outer == fold) & ~eligible)) < 20
        for fold in (0, 1, 2)
    )
    flags["each_discovery_inner_fold_at_least_10"] = (
        None if inner_suppressed else original["each_discovery_inner_fold_at_least_10"])
    result = {
        "cohort": "original_recorded_t2d_history",
        "status": "supported" if all(flags[key] is True for key in ROLE_FLAGS) else "unsupported",
        "role_flags": flags,
        "suppressed_flags_have_null_value": True,
        **FLAGS,
    }
    _validate_support(result)
    return result


def _validate_support(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "cohort", "status", "role_flags", "suppressed_flags_have_null_value", *FLAGS})
    require(value["cohort"] == "original_recorded_t2d_history"
            and value["status"] in {"supported", "unsupported"}
            and value["suppressed_flags_have_null_value"] is True)
    role = value["role_flags"]
    require(type(role) is dict and set(role) == set(ROLE_FLAGS)
            and all(item is None or type(item) is bool for item in role.values()))
    require(value["status"] == (
        "supported" if all(role[key] is True for key in ROLE_FLAGS) else "unsupported"))
    require(all(value[key] == expected and type(value[key]) is type(expected)
                for key, expected in FLAGS.items()))


def _progress(out: Path, phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    temporary = out / "progress.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump({"schema": SCHEMA + "-progress", "phase": phase, "status": status}, handle,
                  sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, out / "progress.json")


def _failure(out: Path, phase: str, error: BaseException) -> None:
    if (out / "completed.json").exists() or (out / "failure.json").exists():
        return
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in CODE_FILES:
            frames.append({"file": path.name, "line": frame.lineno})
    _write(out / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": phase if phase in PHASES else "protocol",
        "error_class": _error_class(error), "code_only_frames": frames[:8],
        "exception_text_emitted": False, **FLAGS,
    })
    _progress(out, phase if phase in PHASES else "protocol", "failed")


def _execute_lifecycle(out: Path, protocol: dict, project, reauthenticate) -> dict:
    """Run the two projections, compare them and write the outputs.

    project and reauthenticate are passed in so that tests can supply generated data.
    """
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    phase = "protocol"
    try:
        _write(out / "protocol.json", protocol)
        _progress(out, phase)
        protocol_sha = _sha(out / "protocol.json")
        phase = "first_projection"
        _progress(out, phase)
        first = project(False)
        report = _support(first)
        phase = "independent_projection"
        _progress(out, phase)
        second = project(True)
        require(_private_equal(first, second) and report == _support(second))
        phase = "post_authentication"
        _progress(out, phase)
        reauthenticate()
        phase = "aggregate"
        _progress(out, phase)
        aggregate = {
            "schema": SCHEMA + "-aggregate",
            "status": "completed_source_qualification_only",
            "protocol_sha256": protocol_sha,
            "support": report,
            "independent_private_replay_equal": True,
            "sources_and_code_rechecked": True,
            **FLAGS,
        }
        _write(out / "aggregate.json", aggregate)
        phase = "completed"
        _progress(out, phase, "completed")
        _write(out / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_source_qualification_only",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _sha(out / "aggregate.json"),
            **FLAGS,
        })
        return {"status": "completed_source_qualification_only", "support": report, **FLAGS}
    except BaseException as error:
        try:
            _failure(out, phase, error)
        except BaseException:
            pass
        return {"status": "closed_failure", "phase": phase, **FLAGS}


def freeze(root: Path = ROOT) -> dict:
    try:
        require(Path(root) == ROOT and not PROTOCOL_PATH.exists()
                and not PROTOCOL_PATH.is_symlink()
                and not OUT.exists() and not OUT.is_symlink())
        with quiet():
            with LOCK.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                with threadpool_limits(limits=2):
                    parent, _upstream, _context = _parent(ROOT, scan_current=True)
                    protocol = _make_protocol(parent, ROOT)
                    _write(PROTOCOL_PATH, protocol)
                    return {"status": "frozen_for_main_review",
                            "protocol_sha256": _sha(PROTOCOL_PATH), **FLAGS}
    except BaseException as error:
        return {"status": "blocked_without_disclosure", "error_class": _error_class(error),
                **FLAGS}


def run(root: Path = ROOT) -> dict:
    try:
        require(Path(root) == ROOT)
        with quiet():
            with LOCK.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                with threadpool_limits(limits=2):
                    protocol, upstream, _context = _frozen(ROOT, scan_current=True)
                    require(not OUT.exists() and not OUT.is_symlink())

                    def project(positional: bool):
                        return _project(ROOT, protocol, upstream, positional)

                    def reauthenticate():
                        again, _upstream, _context2 = _frozen(ROOT, scan_current=True)
                        require(again == protocol and _code_hashes(ROOT) == protocol["code_sha256"])

                    return _execute_lifecycle(OUT, protocol, project, reauthenticate)
    except BaseException as error:
        return {"status": "closed_failure_or_busy", "error_class": _error_class(error), **FLAGS}


def audit_receipts(root: Path = ROOT) -> dict:
    require(Path(root) == ROOT and PROTOCOL_PATH.is_file() and not PROTOCOL_PATH.is_symlink())
    protocol, _upstream, _context = _frozen(ROOT, scan_current=False)
    protocol_sha = _sha(PROTOCOL_PATH)
    if not OUT.exists():
        return {"status": "frozen_not_run", "protocol_sha256": protocol_sha, **FLAGS}
    require(OUT.is_dir() and not OUT.is_symlink())
    allowed = {"protocol.json", "aggregate.json", "completed.json", "failure.json", "progress.json"}
    require({item.name for item in OUT.iterdir()} <= allowed)
    require(_read(OUT / "protocol.json") == protocol)
    require(_sha(OUT / "protocol.json") == protocol_sha)
    success, failure = (OUT / "completed.json").exists(), (OUT / "failure.json").exists()
    require(not (success and failure))
    progress = _read(OUT / "progress.json") if (OUT / "progress.json").exists() else None
    if progress is not None:
        require(set(progress) == {"schema", "phase", "status"}
                and progress["schema"] == SCHEMA + "-progress"
                and progress["phase"] in PHASES
                and progress["status"] in {"running", "failed", "completed"})
    if success:
        require({item.name for item in OUT.iterdir()} == allowed - {"failure.json"})
        require(progress == {"schema": SCHEMA + "-progress", "phase": "completed",
                             "status": "completed"})
        aggregate = _read(OUT / "aggregate.json")
        require(set(aggregate) == {
            "schema", "status", "protocol_sha256", "support",
            "independent_private_replay_equal", "sources_and_code_rechecked", *FLAGS})
        require(aggregate["schema"] == SCHEMA + "-aggregate"
                and aggregate["status"] == "completed_source_qualification_only"
                and aggregate["protocol_sha256"] == protocol_sha
                and aggregate["independent_private_replay_equal"] is True
                and aggregate["sources_and_code_rechecked"] is True)
        _validate_support(aggregate["support"])
        require(all(aggregate[key] == expected and type(aggregate[key]) is type(expected)
                    for key, expected in FLAGS.items()))
        terminal = _read(OUT / "completed.json")
        require(terminal == {
            "schema": SCHEMA + "-completed",
            "status": "completed_source_qualification_only",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _sha(OUT / "aggregate.json"),
            **FLAGS,
        })
        return {"status": "authenticated_completed", "support": aggregate["support"],
                "protocol_sha256": protocol_sha, **FLAGS}
    if failure:
        require(progress is not None and progress["status"] == "failed")
        if (OUT / "aggregate.json").exists():
            require(progress["phase"] == "completed")
            unfinished = _read(OUT / "aggregate.json")
            require(set(unfinished) == {
                "schema", "status", "protocol_sha256", "support",
                "independent_private_replay_equal", "sources_and_code_rechecked", *FLAGS})
            require(unfinished["schema"] == SCHEMA + "-aggregate"
                    and unfinished["status"] == "completed_source_qualification_only"
                    and unfinished["protocol_sha256"] == protocol_sha
                    and unfinished["independent_private_replay_equal"] is True
                    and unfinished["sources_and_code_rechecked"] is True)
            _validate_support(unfinished["support"])
        record = _read(OUT / "failure.json")
        require(set(record) == {"schema", "status", "phase", "error_class",
                                "code_only_frames", "exception_text_emitted", *FLAGS}
                and record["schema"] == SCHEMA + "-failure"
                and record["status"] == "closed_failure"
                and record["phase"] in PHASES
                and record["error_class"] in ERROR_CLASSES | {"other"}
                and record["exception_text_emitted"] is False
                and type(record["code_only_frames"]) is list
                and len(record["code_only_frames"]) <= 8)
        require(all(set(frame) == {"file", "line"} and frame["file"] in CODE_FILES
                    and type(frame["line"]) is int and frame["line"] > 0
                    for frame in record["code_only_frames"]))
        require(all(record[key] == expected and type(record[key]) is type(expected)
                    for key, expected in FLAGS.items()))
        return {"status": "authenticated_closed_failure", "phase": record["phase"], **FLAGS}
    require(progress is None or progress["status"] == "running")
    return {"status": "in_progress", "phase": progress["phase"] if progress else "protocol", **FLAGS}


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-after-main-review", action="store_true")
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args()
    if args.freeze_after_main_review:
        result = freeze()
    elif args.run_after_main_review:
        result = run()
    else:
        try:
            with quiet():
                result = audit_receipts()
        except BaseException as error:
            result = {"status": "receipt_audit_failed", "error_class": _error_class(error), **FLAGS}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result.get("status") in {
        "frozen_for_main_review", "completed_source_qualification_only",
        "authenticated_completed", "authenticated_closed_failure",
        "frozen_not_run", "in_progress",
    } else 1


if __name__ == "__main__":
    raise SystemExit(main())
