"""Source checks for the D97 paired first-morning urine samples."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import MappingProxyType

import numpy as np

import bran_first_morning_source_d97 as adapter
import run_bran_fatigue_grip_source_d79 as parent
import run_bran_ogtt_source_d96 as prior


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FIRST_MORNING_SOURCE_D97_ATTEMPT1"
AUDIT = ROOT / "BRAN_FIRST_MORNING_SOURCE_D97_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D97_FIRST_MORNING_SOURCE_CONTRACT.txt"
EFFECT_CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D97_FIRST_MORNING_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "95dbedffb3114b2675d0a3df57f9a4396100ab5eef60c60ba04dd4f199c4906c"
EFFECT_CONTRACT_SHA256 = "dba9df7e7de1e4e1c5a8eadaa234b05d99b6efa5bce7bbabeb6f3f8747b38f4e"
SOURCE_EXECUTION_ADMITTED = True
D96_OUT = ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1"
D96_AUDIT = ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1_AUDIT"
D96_PINS = {
    "protocol.json": "0ada1966e06301736ba4e5665a00c342a10cd4de37d2c20bf581fd2628a17527",
    "aggregate.json": "20ee31027c6e3238e106eb6b1a55f64403b056dbc3f1e926f61396c4c336800b",
    "completed.json": "f5315b829fb920ffe0c58e406ab4c207c6da23f580ae595c51d65db5faf0f34b",
    "audit.json": "e263c2bfe6ff43ea16e8d8e883f04adb046929caaaab551bd7121364879c21c3",
}
D96_RUNNER_SHA256 = "d51888881daff70b6a1fe3b5097eca6708bb30aaeaca6102617e79ba208b0a29"
RAW_DIR = Path("$BRAN_DATA_HOME/nhanes-uv/raw/2009-2010")
NEW_NAMES = {"alb_cr_f": "ALB_CR_F.xpt", "bpx_f": "BPX_F.xpt"}
NEW_URLS = {key: f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/{name}"
            for key, name in NEW_NAMES.items()}
SCHEMA = "bran-first-morning-source-d97-run-v1"
ERROR = "bran_first_morning_source_d97_failed"
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_or_checkpoint_loaded": False, "effect_or_profile_fitted": False,
         "old_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
CODE = tuple(sorted({
    "run_bran_first_morning_source_d97.py", "test_run_bran_first_morning_source_d97.py",
    "bran_first_morning_source_d97.py", "test_bran_first_morning_source_d97.py",
    "run_bran_ogtt_source_d96.py", "bran_ogtt_source_d96.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "bran_nhanes_joint_labs_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D97_FIRST_MORNING_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D97_FIRST_MORNING_EFFECT_CONTRACT.txt",
}))


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return prior._hex(value)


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


def _d2r_receipt() -> dict:
    _regular(ROOT / "run_bran_ogtt_source_d96.py")
    require(parent._sha(ROOT / "run_bran_ogtt_source_d96.py") == D96_RUNNER_SHA256)
    saved = prior._d2r_receipt()
    require(saved["pins"] == {"protocol.json": parent.D2R_PROTOCOL_SHA256,
                              "aggregate.json": parent.D2R_AGGREGATE_SHA256})
    specs = {key: saved["source_specs"][key] for key in adapter.OLD_KEYS}
    require(len(specs) == 4)
    return {"pins": saved["pins"], "source_specs": specs}


def _d96_receipt() -> dict:
    require(D96_OUT.is_dir() and not D96_OUT.is_symlink()
            and {path.name for path in D96_OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "completed.json", "progress.json"}
            and D96_AUDIT.is_dir() and not D96_AUDIT.is_symlink()
            and {path.name for path in D96_AUDIT.iterdir()} == {"audit.json"})
    for name, digest in D96_PINS.items():
        path = (D96_AUDIT if name == "audit.json" else D96_OUT) / name
        _regular(path)
        require(parent._sha(path) == digest)
    protocol = _read(D96_OUT / "protocol.json")
    aggregate = _read(D96_OUT / "aggregate.json")
    completed = _read(D96_OUT / "completed.json")
    progress = _read(D96_OUT / "progress.json")
    audit = _read(D96_AUDIT / "audit.json")
    require(protocol["schema"] == prior.SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_source_projection"
            and protocol["source_contract_sha256"] == prior.CONTRACT_SHA256
            and protocol["effect_contract_sha256"] == prior.EFFECT_CONTRACT_SHA256
            and protocol["d2r_receipt_sha256"] == {
                "protocol.json": parent.D2R_PROTOCOL_SHA256,
                "aggregate.json": parent.D2R_AGGREGATE_SHA256}
            and protocol["code_sha256"] == prior._code_hashes()
            and protocol["code_sha256"]["run_bran_ogtt_source_d96.py"] == D96_RUNNER_SHA256)
    psha = D96_PINS["protocol.json"]
    require(aggregate["schema"] == prior.SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True)
    require(completed["schema"] == prior.SCHEMA + "-completed"
            and completed["status"] == "completed_pending_receipt_audit"
            and completed["protocol_sha256"] == psha
            and completed["aggregate_sha256"] == D96_PINS["aggregate.json"]
            and completed["progress_sha256"] == parent._sha(D96_OUT / "progress.json")
            and progress == {"schema": prior.SCHEMA + "-progress",
                             "phase": "completed", **prior.FLAGS})
    require(audit["schema"] == prior.SCHEMA + "-audit"
            and audit["status"] == "saved_byte_audit_passed"
            and audit["protocol_sha256"] == psha
            and audit["aggregate_sha256"] == D96_PINS["aggregate.json"]
            and audit["completed_sha256"] == D96_PINS["completed.json"]
            and audit["progress_sha256"] == parent._sha(D96_OUT / "progress.json")
            and audit["raw_source_bytes_rehashed"] is False)
    for record in (protocol, aggregate, completed, audit):
        require(all(record[name] is value for name, value in prior.FLAGS.items()))
    specs = {}
    for key in ("ghb_f", "bmx_f"):
        item = protocol["source_files"][key]
        name = key.upper() + ".xpt"
        require(type(item) is dict and set(item) == {
            "path", "sha256", "lineage", "source_url"}
            and item["path"] == str(RAW_DIR / name)
            and item["source_url"] == prior.SOURCE_URLS[key]
            and item["lineage"] == "d96_local_new_projection"
            and _hex(item["sha256"]))
        specs[key] = dict(item)
    return {"pins": dict(D96_PINS), "source_specs": specs}


def _specs(d2r: dict, d96: dict, *, live_new: bool) -> dict:
    specs = {**d2r["source_specs"], **d96["source_specs"]}
    for key, name in NEW_NAMES.items():
        path = RAW_DIR / name
        if live_new:
            _regular(path)
        digest = parent._sha(path) if live_new else None
        specs[key] = {"path": str(path), "sha256": digest,
                      "lineage": "d97_local_new_projection", "source_url": NEW_URLS[key]}
    require(set(specs) == set(adapter.ALL_KEYS))
    return specs


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True)
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256)):
        _regular(path)
        require(parent._sha(path) == digest)
    d2r, d96 = _d2r_receipt(), _d96_receipt()
    deps = parent._dependencies(ROOT)
    original = deps[0]
    require(tuple(adapter.COLUMNS["demo_f"]) == tuple(original.DEMO_COLUMNS) + ("RIDEXPRG",))
    for kind, columns in (("cbc", original.CBC_COLUMNS),
                          ("biopro", original.BIOPRO_COLUMNS),
                          ("smq", original.SMQ_COLUMNS)):
        require(tuple(adapter.COLUMNS[f"{kind}_f"]) == tuple(columns))
    require(tuple(adapter.COLUMNS["ghb_f"]) == ("SEQN", "LBXGH")
            and tuple(adapter.COLUMNS["bmx_f"]) == ("SEQN", "BMXBMI"))
    specs = _specs(d2r, d96, live_new=True)
    for key in adapter.ALL_KEYS:
        item = specs[key]
        expected_keys = ({"path", "sha256", "lineage"} if key in adapter.OLD_KEYS else
                         {"path", "sha256", "lineage", "source_url"})
        require(type(item) is dict and set(item) == expected_keys and _hex(item["sha256"]))
        parent._verify_one_source(specs, key)
        prior._header(Path(item["path"]), tuple(adapter.COLUMNS[key]), deps[3], deps[4])
        parent._verify_one_source(specs, key)
    auth = {"source_contract_sha256": CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
            "d2r_receipt_sha256": d2r["pins"],
            "d96_receipt_sha256": d96["pins"],
            "source_files": specs,
            "header_numeric_checks": {key: True for key in sorted(specs)},
            "code_sha256": _code_hashes()}
    if expected is not None:
        require(auth == expected)
    return auth, deps


def _private_fields(tables: dict) -> MappingProxyType:
    fields = {}
    for key in adapter.ALL_KEYS:
        arrays = {}
        for column in adapter.COLUMNS[key]:
            values = np.asarray([prior._number(row[column]) for row in tables[key]], dtype=np.float64)
            arrays[column] = np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype=np.float64)
        fields[key] = MappingProxyType(arrays)
    return MappingProxyType(fields)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object
    source_fields: MappingProxyType

    def __repr__(self):
        return "<D97 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, deps: tuple) -> PrivatePass:
    specs = auth["source_files"]
    tables = {}
    reader = deps[1]
    for key in adapter.ALL_KEYS:
        parent._verify_one_source(specs, key)
        tables[key] = reader._read_corrected_table(
            Path(specs[key]["path"]), tuple(adapter.COLUMNS[key]), positional=False)
        parent._verify_one_source(specs, key)
    report, private = adapter.project_tables(tables)
    adapter.validate_aggregate(report)
    require(len(private.seqn) <= 25_000)
    return PrivatePass(report, private, _private_fields(tables))


def _private_equal(first: PrivatePass, second: PrivatePass) -> bool:
    require(type(first) is type(second) is PrivatePass)
    if first.report != second.report or not adapter.private_equal(first.projection, second.projection):
        return False
    if set(first.source_fields) != set(second.source_fields) or set(first.source_fields) != set(adapter.ALL_KEYS):
        return False
    for key in adapter.ALL_KEYS:
        left, right = first.source_fields[key], second.source_fields[key]
        if set(left) != set(right) or set(left) != set(adapter.COLUMNS[key]):
            return False
        for column in adapter.COLUMNS[key]:
            a, b = left[column], right[column]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
    return True


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "source_contract_sha256",
        "effect_contract_sha256", "d2r_receipt_sha256", "d96_receipt_sha256",
        "source_files", "header_numeric_checks", "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
            and value["d2r_receipt_sha256"] == {
                "protocol.json": parent.D2R_PROTOCOL_SHA256,
                "aggregate.json": parent.D2R_AGGREGATE_SHA256}
            and value["d96_receipt_sha256"] == D96_PINS
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(adapter.ALL_KEYS)
            and value["header_numeric_checks"] == {
                key: True for key in sorted(adapter.ALL_KEYS)}
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[name] is expected for name, expected in FLAGS.items()))
    for key in adapter.ALL_KEYS:
        item = value["source_files"][key]
        if key in adapter.OLD_KEYS:
            require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                    and item["lineage"] == "d2r_attempt3")
        else:
            require(type(item) is dict and set(item) == {
                "path", "sha256", "lineage", "source_url"}
                and item["lineage"] == ("d97_local_new_projection" if key in NEW_NAMES
                                        else "d96_local_new_projection"))
        require(type(item["path"]) is str and len(item["path"]) > 0
                and _hex(item["sha256"]))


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
    d2r, d96 = _d2r_receipt(), _d96_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["d2r_receipt_sha256"] == d2r["pins"]
            and protocol["d96_receipt_sha256"] == d96["pins"]
            and protocol["code_sha256"] == _code_hashes())
    expected_specs = _specs(d2r, d96, live_new=False)
    for key, item in expected_specs.items():
        observed = protocol["source_files"][key]
        expected_keys = ({"path", "sha256", "lineage"} if key in adapter.OLD_KEYS else
                         {"path", "sha256", "lineage", "source_url"})
        require(type(observed) is dict and set(observed) == expected_keys
                and observed["path"] == item["path"]
                and observed["lineage"] == item["lineage"]
                and _hex(observed["sha256"])
                and (item["sha256"] is None or observed["sha256"] == item["sha256"])
                and (key in adapter.OLD_KEYS or observed["source_url"] == item["source_url"]))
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
