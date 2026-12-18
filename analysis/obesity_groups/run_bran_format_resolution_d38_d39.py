"""Runner for the D38 date grammar and D39 CGM header shape diagnostics."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import traceback

from threadpoolctl import threadpool_limits

import bran_cgm_header_shape_d39 as d39
import bran_source_grammar_d38 as d38
import run_bran_source_format_d34_d35 as prior
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FORMAT_RESOLUTION_D38_D39_ATTEMPT1"
DESIGN = "BRAN_CLINICAL_DISCOVERY_2026-09-30/D38_D39_FORMAT_RESOLUTION_DESIGN.txt"
CODE = (
    "bran_source_grammar_d38.py", "test_bran_source_grammar_d38.py",
    "bran_cgm_header_shape_d39.py", "test_bran_cgm_header_shape_d39.py",
    "run_bran_format_resolution_d38_d39.py",
    "test_run_bran_format_resolution_d38_d39.py", DESIGN,
)
PRIOR_PROTOCOL_SHA256 = "eeaa1aa16a4be913662f9d3317e9b9675ac12680605edef6f66dab33f12b88a7"
PRIOR_AGGREGATE_SHA256 = "118ac67b1ab210c9214941a07995a46d5f70c684827d3614b33b6296a4e17a68"
ERROR = "bran_format_resolution_d38_d39_runner_failed"
SCHEMA = "bran-format-resolution-d38-d39-v1"
PHASES = (
    "authentication", "protocol", "cgm_first", "cgm_second", "mh_first",
    "mh_second", "post_authentication", "aggregate", "completed",
)
ERROR_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
    "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError",
})
FLAGS = {
    "patient_level_output_emitted": False,
    "source_strings_dates_or_identifiers_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "questionnaire_answers_read": False,
    "clinical_values_analyzed": False,
    "clinical_content_emitted": False,
    "clinical_effect_computed": False,
    "source_gates_changed": False,
    "models_fitted": 0,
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


def parent_receipts() -> dict:
    audited = prior.audit_receipts()
    require(audited["status"] == "receipt_audit_passed_without_source_projection"
            and audited["protocol_sha256"] == PRIOR_PROTOCOL_SHA256
            and audited["aggregate_sha256"] == PRIOR_AGGREGATE_SHA256
            and sha(prior.OUT / "protocol.json") == PRIOR_PROTOCOL_SHA256
            and sha(prior.OUT / "aggregate.json") == PRIOR_AGGREGATE_SHA256)
    frozen = prior.read(prior.OUT / "protocol.json")
    require(type(frozen.get("parent_receipts")) is dict)
    return {
        "d34_d35_protocol_sha256": PRIOR_PROTOCOL_SHA256,
        "d34_d35_aggregate_sha256": PRIOR_AGGREGATE_SHA256,
        "d34_d35_completed_sha256": sha(prior.OUT / "completed.json"),
        "original_parent_receipts": frozen["parent_receipts"],
    }


def protocol(parents: dict, codes: dict) -> dict:
    require(type(parents) is dict and type(codes) is dict and set(codes) == set(CODE))
    return {
        "schema": SCHEMA,
        "status": "frozen_before_format_resolution_projection",
        "parent_receipts": parents,
        "code_sha256": codes,
        "scope": "D38_recorded_date_grammar_and_D39_CGM_header_shape_only",
        "source_gates": "unchanged_D17_D19_D34_D35",
        "named_and_positional_questionnaire_projection": True,
        "independent_cgm_header_reads": True,
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def progress(phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    path = OUT / "progress.next.json"
    write_new(path, {"schema": SCHEMA + "-progress", "status": status,
                     "phase": phase, **FLAGS})
    os.replace(path, OUT / "progress.json")


def cgm_context():
    return prior.cgm_context()


def mh_context():
    return prior.mh_context()


def cgm_pass(paths, ids, memberships, outer, independent=False):
    require(len(paths) == len(ids))
    empty = d39.LocalShapeFlags(tuple(False for _ in d39.STAGES))
    flags = []
    for path, person in zip(paths, ids):
        if path is None:
            flags.append(empty)
            continue
        if independent:
            with path.open("r", encoding="utf-8") as stream:
                source_text = stream.read()
        else:
            source_text = path.read_text(encoding="utf-8")
        flags.append(d39.classify_header_shape(source_text, person))
    report = d39.aggregate_support(tuple(flags), memberships, outer)
    d39.validate_report(report)
    return report, tuple(flags)


def mh_pass(binding, context, positional=False):
    folds, ids, visits = context
    reader = prior.d19._positional_projection if positional else prior.d19._named_projection
    report, private = d38.classify(reader(binding["paths"]["observation"]),
                                   visits, ids, folds)
    d38.validate_report(report)
    return report, private


def _cgm_context_equal(left, right) -> bool:
    try:
        return (left[0] == right[0] and left[1] == right[1]
                and left[2] == right[2] and (left[3] == right[3]).all()
                and set(left[4]) == set(right[4])
                and all((left[4][name] == right[4][name]).all() for name in left[4])
                and left[5] == right[5]
                and left[6] == right[6])
    except (TypeError, ValueError, KeyError, IndexError):
        return False


def _mh_context_equal(left, right) -> bool:
    try:
        return (left[1] == right[1] and left[2] == right[2]
                and prior.d19.d15.prior.cd1._binding_record(left[0])
                == prior.d19.d15.prior.cd1._binding_record(right[0])
                and prior.d19._context_equal(left[3], right[3]))
    except (TypeError, ValueError, KeyError, IndexError):
        return False


def aggregate(first_cgm: dict, second_cgm: dict,
              first_mh: dict, second_mh: dict, frozen_pin: str) -> dict:
    d39.validate_report(first_cgm)
    d39.validate_report(second_cgm)
    d38.validate_report(first_mh)
    d38.validate_report(second_mh)
    require(first_cgm == second_cgm and first_mh == second_mh)
    value = {
        "schema": SCHEMA + "-aggregate",
        "status": "completed_diagnostic_only",
        "protocol_sha256": frozen_pin,
        "d38": first_mh,
        "d39": first_cgm,
        "independent_private_flag_replay": True,
        "independent_aggregate_replay": True,
        "sources_and_receipts_reauthenticated": True,
        **FLAGS,
    }
    validate_aggregate(value, frozen_pin)
    return value


def validate_aggregate(value: object, frozen_pin: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "d38", "d39",
        "independent_private_flag_replay", "independent_aggregate_replay",
        "sources_and_receipts_reauthenticated", *FLAGS,
    } and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed_diagnostic_only"
        and value["protocol_sha256"] == frozen_pin
        and all(value[key] is True for key in (
            "independent_private_flag_replay", "independent_aggregate_replay",
            "sources_and_receipts_reauthenticated"))
        and all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in FLAGS.items()))
    d38.validate_report(value["d38"])
    d39.validate_report(value["d39"])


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
        "schema": SCHEMA + "-failure",
        "status": "closed_failure",
        "phase": safe_phase,
        "error": ERROR,
        "error_class": error_class if error_class in ERROR_CLASSES else "other",
        "code_only_frames": frames[:8],
        "exception_text_emitted": False,
        **FLAGS,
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
        codes = code_hashes()
        state["phase"] = "protocol"
        frozen = protocol(parents, codes)
        write_new(OUT / "protocol.json", frozen)
        frozen_pin = sha(OUT / "protocol.json")
        progress("protocol")
        cg = cgm_context()
        mh = mh_context()
        require(parent_receipts() == parents and code_hashes() == codes)

        state["phase"] = "cgm_first"
        progress("cgm_first")
        first_cgm, first_cgm_private = cgm_pass(cg[5], cg[2], cg[4], cg[3])
        state["phase"] = "cgm_second"
        progress("cgm_second")
        second_cgm, second_cgm_private = cgm_pass(
            cg[5], cg[2], cg[4], cg[3], independent=True)
        require(first_cgm == second_cgm
                and len(first_cgm_private) == len(second_cgm_private)
                and all(d39.private_equal(left, right) for left, right in
                        zip(first_cgm_private, second_cgm_private)))

        state["phase"] = "mh_first"
        progress("mh_first")
        first_mh, first_mh_private = mh_pass(mh[0], mh[3])
        state["phase"] = "mh_second"
        progress("mh_second")
        second_mh, second_mh_private = mh_pass(mh[0], mh[3], positional=True)
        require(first_mh == second_mh and d38.private_equal(first_mh_private, second_mh_private))

        state["phase"] = "post_authentication"
        progress("post_authentication")
        require(_cgm_context_equal(cg, cgm_context())
                and _mh_context_equal(mh, mh_context())
                and parent_receipts() == parents and code_hashes() == codes
                and sha(OUT / "protocol.json") == frozen_pin)
        state["phase"] = "aggregate"
        progress("aggregate")
        value = aggregate(first_cgm, second_cgm, first_mh, second_mh, frozen_pin)
        write_new(OUT / "aggregate.json", value)
        state["phase"] = "completed"
        progress("completed", "completed")
        write_new(OUT / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_diagnostic_only",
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
    require(not OUT.exists() and not OUT.is_symlink())
    try:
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
    require(frozen == protocol(parent_receipts(), code_hashes()))
    frozen_pin = sha(OUT / "protocol.json")
    value = read(OUT / "aggregate.json")
    validate_aggregate(value, frozen_pin)
    require(read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "status": "completed",
        "phase": "completed", **FLAGS})
    terminal = read(OUT / "completed.json")
    require(terminal == {
        "schema": SCHEMA + "-completed", "status": "completed_diagnostic_only",
        "protocol_sha256": frozen_pin,
        "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    return {
        "status": "receipt_audit_passed_without_source_projection",
        "protocol_sha256": frozen_pin,
        "aggregate_sha256": terminal["aggregate_sha256"],
        **FLAGS,
    }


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
