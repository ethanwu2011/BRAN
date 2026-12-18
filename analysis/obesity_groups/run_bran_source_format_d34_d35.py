"""D34 and D35 source-format diagnostics for AI-READI CGM headers and questionnaire dates.

D34 checks which CGM header requirements of the D13 and D17 check each file meets. D35
checks the date format of the D19 recorded visit rows. Each diagnostic runs twice and
the passes must agree. The source checks themselves are unchanged, and only support
flags are saved.

    python run_bran_source_format_d34_d35.py --run-after-main-review
    python run_bran_source_format_d34_d35.py --audit-receipts
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import traceback

from threadpoolctl import threadpool_limits

import bran_cgm_header_diagnostic_d34 as d34
import bran_questionnaire_date_diagnostic_d35 as d35
import run_bran_cgm_snapshot_d17 as d17
import run_bran_mental_health_visit_d19 as d19
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_SOURCE_FORMAT_D34_D35_ATTEMPT1"
DESIGN = "BRAN_CLINICAL_DISCOVERY_2026-09-30/D34_D35_SOURCE_FORMAT_DESIGN.txt"
CODE = ("bran_cgm_header_diagnostic_d34.py", "test_bran_cgm_header_diagnostic_d34.py",
        "bran_questionnaire_date_diagnostic_d35.py",
        "test_bran_questionnaire_date_diagnostic_d35.py",
        "run_bran_source_format_d34_d35.py", "test_run_bran_source_format_d34_d35.py",
        DESIGN)
SCHEMA = "bran-source-format-d34-d35-v1"
PHASES = ("authentication", "protocol", "cgm_first", "cgm_second", "mh_first",
          "mh_second", "post_authentication", "aggregate", "completed")
ERROR_CLASSES = frozenset(("ValueError", "TypeError", "KeyError", "RuntimeError",
    "OSError", "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError"))
FLAGS = {"patient_level_output_emitted": False, "source_strings_or_dates_emitted": False,
         "exact_counts_or_small_cells_emitted": False, "questionnaire_answers_read": False,
         "clinical_effect_computed": False, "source_gates_changed": False,
         "models_fitted": 0}


def require(ok):
    if not ok:
        raise ValueError("bran_source_format_d34_d35_runner_failed") from None


def write_new(path: Path, value: dict):
    require(type(value) is dict and path.parent == OUT and OUT.is_dir()
            and not OUT.is_symlink() and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def read(path: Path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size < 8_000_000)
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    require(type(value) is dict)
    return value


def code_hashes():
    return {name: sha(ROOT / name) for name in CODE}


def parent_receipts():
    cg = d17.audit_receipts(ROOT)
    mh = d19.audit_receipts()
    require(cg["status"] == "authenticated_completed"
            and mh["status"] == "recorded_visit_receipts_authenticated_without_source_projection"
            and all(cg[key] == value for key, value in d17.d17.FLAGS.items())
            and all(mh[key] == value for key, value in d19.FLAGS.items()))
    return {"d17_protocol_sha256": sha(d17.OUT / "protocol.json"),
            "d17_aggregate_sha256": sha(d17.OUT / "aggregate.json"),
            "d17_completed_sha256": sha(d17.OUT / "completed.json"),
            "d19_protocol_sha256": sha(d19.OUT / "protocol.json"),
            "d19_aggregate_sha256": sha(d19.OUT / "aggregate.json"),
            "d19_replay_sha256": sha(d19.OUT / "replay.json"),
            "d19_completed_sha256": sha(d19.OUT / "completed.json")}


def protocol(parents: dict, codes: dict):
    return {"schema": SCHEMA, "status": "frozen_before_format_projection",
            "parent_receipts": parents, "code_sha256": codes,
            "scope": "D34_CGM_header_and_D35_recorded_visit_dates_only",
            "source_gates": "unchanged_D17_and_D19",
            "shared_lock": True, "threads": 2, **FLAGS}


def progress(phase: str, status="running"):
    require(phase in PHASES and status in ("running", "completed", "failed"))
    path = OUT / "progress.next.json"
    write_new(path, {"schema": SCHEMA + "-progress", "status": status,
                     "phase": phase, **FLAGS})
    os.replace(path, OUT / "progress.json")


def cgm_context():
    frozen, history = d17._validate_protocol_without_raw_scan(ROOT)
    ids, outer, memberships = d17._context(ROOT, history["upstream"])
    paths, components = d17.d17._component_snapshot(history["upstream"], ids)
    require(components == frozen["component_bindings"] and len(paths) == len(ids))
    return frozen, history, ids, outer, memberships, paths, components


def cgm_pass(paths, ids, memberships, outer):
    require(len(paths) == len(ids))
    empty = d34.LocalHeaderFlags(tuple(False for _ in d34.STAGES))
    flags = tuple(empty if path is None else
                  d34.classify_header(path.read_text(encoding="utf-8"), person)
                  for path, person in zip(paths, ids))
    report = d34.aggregate_support(flags, memberships, outer)
    d34.validate_report(report)
    return report, tuple(item.flags for item in flags)


def mh_context():
    binding, parent = d19.source_receipt()
    hashes = d19.d15.prior._binding_hashes(binding)
    require(hashes == {
        "participants": binding["source_sha256"]["participants_tsv"],
        "visits": binding["source_sha256"]["visit_occurrence_csv"],
        "observation": binding["source_sha256"]["observation_csv"]})
    context = d19.d13._context(binding)
    return binding, parent, hashes, context


def mh_pass(binding, context, positional=False):
    folds, ids, visits = context
    reader = d19._positional_projection if positional else d19._named_projection
    report, private = d35.classify(reader(binding["paths"]["observation"]),
                                   visits, ids, folds)
    d35.validate_report(report)
    return report, private


def aggregate(first_cgm, second_cgm, first_mh, second_mh, frozen_pin):
    d34.validate_report(first_cgm)
    d34.validate_report(second_cgm)
    d35.validate_report(first_mh)
    d35.validate_report(second_mh)
    require(first_cgm == second_cgm and first_mh == second_mh)
    value = {"schema": SCHEMA + "-aggregate", "status": "completed_diagnostic_only",
             "protocol_sha256": frozen_pin, "d34": first_cgm, "d35": first_mh,
             "independent_private_flag_replay": True,
             "independent_aggregate_replay": True,
             "sources_and_receipts_reauthenticated": True, **FLAGS}
    validate_aggregate(value, frozen_pin)
    return value


def validate_aggregate(value, frozen_pin):
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "d34", "d35",
        "independent_private_flag_replay", "independent_aggregate_replay",
        "sources_and_receipts_reauthenticated", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed_diagnostic_only"
        and value["protocol_sha256"] == frozen_pin
        and all(value[key] is True for key in (
            "independent_private_flag_replay", "independent_aggregate_replay",
            "sources_and_receipts_reauthenticated"))
        and all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in FLAGS.items()))
    d34.validate_report(value["d34"])
    d35.validate_report(value["d35"])


def _run_locked():
    require(not OUT.exists() and not OUT.is_symlink())
    parents = parent_receipts()
    codes = code_hashes()
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    state = {"phase": "protocol"}
    try:
        frozen = protocol(parents, codes)
        write_new(OUT / "protocol.json", frozen)
        frozen_pin = sha(OUT / "protocol.json")
        progress("protocol")
        state["phase"] = "authentication"
        cg = cgm_context()
        mh = mh_context()
        require(code_hashes() == codes and parent_receipts() == parents)

        state["phase"] = "cgm_first"
        progress("cgm_first")
        first_cgm, first_private = cgm_pass(cg[5], cg[2], cg[4], cg[3])
        state["phase"] = "cgm_second"
        progress("cgm_second")
        second_cgm, second_private = cgm_pass(cg[5], cg[2], cg[4], cg[3])
        require(first_private == second_private and first_cgm == second_cgm)

        state["phase"] = "mh_first"
        progress("mh_first")
        first_mh, first_mh_private = mh_pass(mh[0], mh[3])
        state["phase"] = "mh_second"
        progress("mh_second")
        second_mh, second_mh_private = mh_pass(mh[0], mh[3], positional=True)
        require(first_mh == second_mh and d35.private_equal(first_mh_private, second_mh_private))

        state["phase"] = "post_authentication"
        progress("post_authentication")
        again = cgm_context()
        require(again[0] == cg[0] and again[1] == cg[1]
                and again[2] == cg[2] and (again[3] == cg[3]).all()
                and all((again[4][name] == cg[4][name]).all() for name in cg[4])
                and again[6] == cg[6])
        mh_again = mh_context()
        require(mh_again[1] == mh[1] and mh_again[2] == mh[2]
                and d19.d15.prior.cd1._binding_record(mh_again[0])
                == d19.d15.prior.cd1._binding_record(mh[0])
                and d19._context_equal(mh_again[3], mh[3])
                and parent_receipts() == parents and code_hashes() == codes
                and sha(OUT / "protocol.json") == frozen_pin)
        state["phase"] = "aggregate"
        progress("aggregate")
        value = aggregate(first_cgm, second_cgm, first_mh, second_mh, frozen_pin)
        write_new(OUT / "aggregate.json", value)
        state["phase"] = "completed"
        progress("completed", "completed")
        terminal = {"schema": SCHEMA + "-completed", "status": "completed_diagnostic_only",
                    "protocol_sha256": frozen_pin, "aggregate_sha256": sha(OUT / "aggregate.json"),
                    **FLAGS}
        write_new(OUT / "completed.json", terminal)
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except BaseException as error:
        try:
            _failure(state["phase"], error)
        except BaseException:
            pass
        return {"status": "closed_failure", "phase": state["phase"], **FLAGS}


def _failure(phase, error):
    require(OUT.is_dir() and not (OUT / "completed.json").exists()
            and not (OUT / "failure.json").exists())
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in CODE:
            frames.append({"file": path.name, "line": frame.lineno})
    kind = type(error).__name__
    write_new(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": phase if phase in PHASES else "authentication",
        "error_class": kind if kind in ERROR_CLASSES else "other",
        "code_only_frames": frames[:8], "exception_text_emitted": False, **FLAGS})
    progress(phase if phase in PHASES else "authentication", "failed")


def run():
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


def audit_receipts():
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    frozen = read(OUT / "protocol.json")
    parents = parent_receipts()
    require(frozen == protocol(parents, code_hashes()))
    pin = sha(OUT / "protocol.json")
    value = read(OUT / "aggregate.json")
    validate_aggregate(value, pin)
    require(read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "status": "completed", "phase": "completed", **FLAGS})
    terminal = read(OUT / "completed.json")
    require(terminal == {"schema": SCHEMA + "-completed", "status": "completed_diagnostic_only",
                         "protocol_sha256": pin, "aggregate_sha256": sha(OUT / "aggregate.json"),
                         **FLAGS})
    return {"status": "receipt_audit_passed_without_source_projection",
            "protocol_sha256": pin, "aggregate_sha256": terminal["aggregate_sha256"], **FLAGS}


def main():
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
        "completed_pending_receipt_audit", "receipt_audit_passed_without_source_projection"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
