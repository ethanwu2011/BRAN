"""D99 joint cognitive-domain source qualification. Run with --run-after-main-review, or check saved outputs with --audit-receipts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from numbers import Real
import os
from pathlib import Path
from types import MappingProxyType

import numpy as np

import bran_cognitive_domain_source_d99 as adapter
import bran_cognitive_source_d89 as old_adapter
import run_bran_cognitive_source_d89 as prior
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_COGNITIVE_DOMAIN_SOURCE_D99_ATTEMPT1"
AUDIT = ROOT / "BRAN_COGNITIVE_DOMAIN_SOURCE_D99_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D99_COGNITIVE_DOMAIN_SOURCE_CONTRACT.txt"
EFFECT_CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D99_COGNITIVE_DOMAIN_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "03e7ffd24433594709e9a1f0f802e78e730aa353343506362cca12b6c8388c5c"
EFFECT_CONTRACT_SHA256 = "0ec6c3f9ad4bc7097ed948d2561f1741ed5e7c1aff1640db54ab62743bfa9bff"
SOURCE_EXECUTION_ADMITTED = True
D89_OUT = ROOT / "BRAN_COGNITIVE_SOURCE_D89_ATTEMPT1"
D89_AUDIT = ROOT / "BRAN_COGNITIVE_SOURCE_D89_ATTEMPT1_AUDIT"
D89_PINS = {
    "protocol.json": "ed3a9567ade5134a22003119a51b6699764cba03359b58643cf938093c6685a8",
    "aggregate.json": "1d7361a132928109fe7497ad040b15340547b1320bb6557f6b1eb3f022e5da4e",
    "completed.json": "74432ccf43521d2b92ae9a21792d351195ce91e3e01a8ddf5c057bdf1c24c716",
    "audit.json": "e3f211e1448bfb8df53f0712f2ad14db93825ea1a330f11ea84da5d486e58ec1",
}
D89_RUNNER_SHA256 = "bc3b794e1797a0da6e359b714580b1777a1e082eb67f2768e81719857ef4cc0e"
ALL_KEYS = tuple(prior.OLD_KEYS) + ("cfq_g", "cfq_h")
SCHEMA = "bran-cognitive-domain-source-d99-run-v1"
ERROR = "bran_cognitive_domain_source_d99_failed"
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "grip_or_dxa_source_read": False, "model_or_checkpoint_loaded": False,
         "clinical_effect_estimated": False, "prior_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
CODE = tuple(sorted({
    "run_bran_cognitive_domain_source_d99.py", "test_run_bran_cognitive_domain_source_d99.py",
    "bran_cognitive_domain_source_d99.py", "test_bran_cognitive_domain_source_d99.py",
    "run_bran_cognitive_source_d89.py", "bran_cognitive_source_d89.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_fatigue_grip_source_d79.py",
    "bran_nhanes_fatigue_source_d50_v2.py", "bran_nhanes_source_reader_v1.py",
    "bran_nhanes_header_extension_v1.py", "audit_bran_nhanes_subtype_headers_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D99_COGNITIVE_DOMAIN_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D99_COGNITIVE_DOMAIN_EFFECT_CONTRACT.txt",
}))


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _read(path: Path) -> dict:
    return prior._read(path)


def _write(path: Path, value: dict) -> None:
    prior._write(path, value)


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = ROOT / name
        _regular(path)
        result[name] = parent._sha(path)
    return result


def _d89_receipt() -> dict:
    runner_path = ROOT / "run_bran_cognitive_source_d89.py"
    _regular(runner_path)
    require(parent._sha(runner_path) == D89_RUNNER_SHA256)
    require(D89_OUT.is_dir() and not D89_OUT.is_symlink()
            and {path.name for path in D89_OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "completed.json", "progress.json"}
            and D89_AUDIT.is_dir() and not D89_AUDIT.is_symlink()
            and {path.name for path in D89_AUDIT.iterdir()} == {"audit.json"})
    for name, digest in D89_PINS.items():
        path = (D89_AUDIT if name == "audit.json" else D89_OUT) / name
        _regular(path)
        require(parent._sha(path) == digest)
    acquired = prior._acquisition_receipt()
    require(acquired["pins"] == prior.ACQUISITION_PINS)
    parents = prior._parent_receipts()
    require(parents["pins"] == prior.PARENT_PINS
            and set(parents["source_specs"]) == set(prior.OLD_KEYS))
    protocol = _read(D89_OUT / "protocol.json")
    prior._validate_protocol(protocol)
    aggregate = _read(D89_OUT / "aggregate.json")
    completed = _read(D89_OUT / "completed.json")
    progress = _read(D89_OUT / "progress.json")
    audit = _read(D89_AUDIT / "audit.json")
    require(protocol["code_sha256"] == prior._code_hashes()
            and protocol["code_sha256"]["run_bran_cognitive_source_d89.py"] == D89_RUNNER_SHA256
            and protocol["parent_receipt_sha256"] == parents["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"])
    psha = D89_PINS["protocol.json"]
    require(aggregate["schema"] == prior.SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and aggregate["combined_source_support"] is True
            and aggregate["exact_private_replay_equal"] is True)
    require(completed["schema"] == prior.SCHEMA + "-completed"
            and completed["status"] == "completed_pending_receipt_audit"
            and completed["protocol_sha256"] == psha
            and completed["aggregate_sha256"] == D89_PINS["aggregate.json"]
            and completed["progress_sha256"] == parent._sha(D89_OUT / "progress.json")
            and progress == {"schema": prior.SCHEMA + "-progress",
                             "phase": "completed", **prior.FLAGS})
    require(audit["schema"] == prior.SCHEMA + "-audit"
            and audit["status"] == "saved_byte_audit_passed"
            and audit["protocol_sha256"] == psha
            and audit["aggregate_sha256"] == D89_PINS["aggregate.json"]
            and audit["completed_sha256"] == D89_PINS["completed.json"]
            and audit["progress_sha256"] == parent._sha(D89_OUT / "progress.json")
            and audit["raw_source_bytes_rehashed"] is False)
    for record in (protocol, aggregate, completed, audit):
        require(all(record[name] is value for name, value in prior.FLAGS.items()))
    specs = protocol["source_files"]
    require(type(specs) is dict and set(specs) == set(ALL_KEYS))
    for key in prior.OLD_KEYS:
        require(specs[key] == parents["source_specs"][key])
    for key, item in specs.items():
        require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                and type(item["path"]) is str and _hex(item["sha256"]))
        if key.startswith("cfq_"):
            name = "CFQ_" + key[-1].upper() + ".xpt"
            require(item == {"path": str(prior.acquisition.OUT / name),
                             "sha256": prior.CFQ_PINS[name],
                             "lineage": "d89_official_acquisition"})
    return {"pins": dict(D89_PINS), "acquisition_pins": dict(acquired["pins"]),
            "source_specs": {key: dict(item) for key, item in specs.items()}}


def _columns(deps: tuple) -> dict[str, tuple[str, ...]]:
    result = prior._columns(deps[0], deps[1])
    require(set(result) == set(ALL_KEYS)
            and tuple(adapter.CFQ_COLUMNS) == tuple(old_adapter.COLUMNS["cfq"]) + (
                "CFDCSR", "CFDCCS", "CFDCRNC"))
    for cycle in ("g", "h"):
        result["cfq_" + cycle] = tuple(adapter.CFQ_COLUMNS)
    return result


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True)
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256)):
        _regular(path)
        require(parent._sha(path) == digest)
    saved = _d89_receipt()
    deps = (parent._dependencies(ROOT), old_adapter)
    specs = saved["source_specs"]
    columns = _columns(deps)
    for key in ALL_KEYS:
        item = specs[key]
        parent._verify_one_source(specs, key)
        parent._header_numeric(Path(item["path"]), columns[key], deps[0][3], deps[0][4])
        parent._verify_one_source(specs, key)
    auth = {"source_contract_sha256": CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
            "d89_receipt_sha256": saved["pins"],
            "acquisition_receipt_sha256": saved["acquisition_pins"],
            "source_files": specs,
            "header_numeric_checks": {key: True for key in sorted(specs)},
            "code_sha256": _code_hashes()}
    if expected is not None:
        require(auth == expected)
    return auth, deps


def _number(value: object) -> float:
    if value is None:
        return math.nan
    require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real))
    number = float(value)
    require(not math.isinf(number))
    return number


def _private_fields(tables: dict, columns: dict) -> MappingProxyType:
    fields = {}
    for key in ALL_KEYS:
        arrays = {}
        for column in columns[key]:
            values = np.asarray([_number(row[column]) for row in tables[key]], dtype=np.float64)
            arrays[column] = np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype=np.float64)
        fields[key] = MappingProxyType(arrays)
    return MappingProxyType(fields)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object
    frame: object
    source_fields: MappingProxyType

    def __repr__(self):
        return "<D99 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, deps: tuple) -> PrivatePass:
    N, fatigue, _old, _reader, _types = deps[0]
    specs = auth["source_files"]
    columns = _columns(deps)
    tables = {}
    for key in ALL_KEYS:
        parent._verify_one_source(specs, key)
        tables[key] = fatigue._read_corrected_table(
            Path(specs[key]["path"]), columns[key], positional=False)
        parent._verify_one_source(specs, key)
        require(len(tables[key]) <= 25_000)
    builds = {}
    roster_seqn_parts = {}
    dpq, cfq, bmx, demos = {}, {}, {}, {}
    for letter in adapter.CYCLES:
        suffix = letter.lower()
        demo = tables["demo_" + suffix]
        builds[letter] = N.build_cycle_0918(
            letter, demo, tables["cbc_" + suffix],
            tables["biopro_" + suffix], tables["smq_" + suffix], n_cycles=2)
        roster_seqn_parts[letter] = np.asarray([
            int(N.nhanes_numeric_key(row["SEQN"])) for row in demo
            if (weight := N._finite(row["WTMEC2YR"])) is not None and weight > 0
        ], dtype=np.int64)
        require(len(roster_seqn_parts[letter]) == len(builds[letter].design_weight))
        demos[letter] = [{"SEQN": row["SEQN"]} for row in demo]
        demo_keys = {N.nhanes_numeric_key(row["SEQN"]) for row in demo}
        for kind, target in (("dpq", dpq), ("cfq", cfq), ("bmx", bmx)):
            target[letter] = tables[kind + "_" + suffix]
            require(all(N.nhanes_numeric_key(row["SEQN"]) in demo_keys
                        for row in target[letter]))
    ordered_builds = (builds["G"], builds["H"])
    frame = parent._pack_gh(ordered_builds, N)
    roster_cycle = parent._roster_cycle_gh(ordered_builds, N)
    roster_seqn = np.concatenate((roster_seqn_parts["G"], roster_seqn_parts["H"]))
    roster_weight = np.concatenate([build.design_weight for build in ordered_builds])
    require(len(frame.seqn) <= 25_000 and len(roster_seqn) <= 25_000)
    report, private = adapter.build(
        frame, roster_cycle, dpq, cfq, bmx, demos,
        roster_seqn=roster_seqn, roster_weight=roster_weight)
    adapter.validate_report(report)
    return PrivatePass(report, private, frame, _private_fields(tables, columns))


def _private_equal(first: PrivatePass, second: PrivatePass) -> bool:
    require(type(first) is type(second) is PrivatePass)
    if (first.report != second.report
            or not adapter.private_equal(first.projection, second.projection)
            or not prior._frame_equal(first.frame, second.frame)):
        return False
    if set(first.source_fields) != set(second.source_fields) or set(first.source_fields) != set(ALL_KEYS):
        return False
    for key in ALL_KEYS:
        left, right = first.source_fields[key], second.source_fields[key]
        columns = _columns_for_private(key)
        if set(left) != set(right) or set(left) != set(columns):
            return False
        for column in columns:
            a, b = left[column], right[column]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
    return True


def _columns_for_private(key: str) -> tuple[str, ...]:
    if key.startswith("cfq_"):
        return tuple(adapter.CFQ_COLUMNS)
    if key.startswith("dpq_"):
        return tuple(old_adapter.COLUMNS["dpq"])
    if key.startswith("bmx_"):
        return tuple(old_adapter.COLUMNS["bmx"])
    if key.startswith("demo_"):
        return tuple(parent._dependencies(ROOT)[0].DEMO_COLUMNS)
    if key.startswith("cbc_"):
        return tuple(parent._dependencies(ROOT)[0].CBC_COLUMNS)
    if key.startswith("biopro_"):
        return tuple(parent._dependencies(ROOT)[0].BIOPRO_COLUMNS)
    if key.startswith("smq_"):
        return tuple(parent._dependencies(ROOT)[0].SMQ_COLUMNS)
    raise ValueError(ERROR) from None


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "source_contract_sha256",
        "effect_contract_sha256", "d89_receipt_sha256",
        "acquisition_receipt_sha256", "source_files", "header_numeric_checks",
        "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
            and value["d89_receipt_sha256"] == D89_PINS
            and value["acquisition_receipt_sha256"] == prior.ACQUISITION_PINS
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(ALL_KEYS)
            and value["header_numeric_checks"] == {
                key: True for key in sorted(ALL_KEYS)}
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[name] is expected for name, expected in FLAGS.items()))
    for key in ALL_KEYS:
        item = value["source_files"][key]
        require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                and type(item["path"]) is str and len(item["path"]) > 0
                and _hex(item["sha256"]))
        if key.startswith("cfq_"):
            name = "CFQ_" + key[-1].upper() + ".xpt"
            require(item == {"path": str(prior.acquisition.OUT / name),
                             "sha256": prior.CFQ_PINS[name],
                             "lineage": "d89_official_acquisition"})


def _safe_trace(error: BaseException) -> list[dict]:
    allowed = {Path(name).name for name in CODE}
    result = []
    trace = error.__traceback__
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in allowed:
            result.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return result[-8:]


def _failure(folder: Path, phase: str, error: BaseException, audit: bool = False) -> None:
    terminal = folder / ("audit.json" if audit else "completed.json")
    if folder.is_dir() and not terminal.exists() and not (folder / "failure.json").exists():
        trace = _safe_trace(error)
        name = type(error).__name__
        _write(folder / "failure.json", {
            "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
            "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "error_class": name if name in ERROR_CLASSES else "other",
            "code_site": trace[-1] if trace else None,
            "safe_code_trace": trace, **FLAGS})


def run_after_main_review() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        auth, deps = _authenticate()
        protocol = _protocol(auth)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        psha = parent._sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, deps)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent._sha(OUT / "protocol.json") == psha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, deps)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent._sha(OUT / "protocol.json") == psha)
        aggregate = {"schema": SCHEMA + "-aggregate", "status": "source_qualification_completed",
                     "protocol_sha256": psha,
                     "combined_source_support": first.report["combined_support"],
                     "exact_private_replay_equal": True, **FLAGS}
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": psha,
            "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent._sha(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_audit_expected() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256)):
        _regular(path)
        require(parent._sha(path) == digest)
    saved = _d89_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["d89_receipt_sha256"] == saved["pins"]
            and protocol["acquisition_receipt_sha256"] == saved["acquisition_pins"]
            and protocol["source_files"] == saved["source_specs"]
            and protocol["code_sha256"] == _code_hashes())
    psha = parent._sha(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256",
                               "combined_source_support", "exact_private_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": psha,
        "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
        "progress_sha256": parent._sha(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": psha,
            "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent._sha(OUT / "progress.json"),
            "completed_sha256": parent._sha(OUT / "completed.json"),
            "raw_source_bytes_rehashed": False, **FLAGS}


def verify_saved_audit() -> dict:
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
    require(_read(AUDIT / "audit.json") == _saved_audit_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def audit_receipts() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_audit_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error, audit=True)
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    try:
        with parent._locked_quiet():
            if args.audit_receipts:
                audit_receipts()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_receipt_audit"
            ok = True
    except Exception:
        status = "closed_receipt_audit_failure" if args.audit_receipts else "closed_technical_failure"
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
