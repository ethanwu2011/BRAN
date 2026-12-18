"""Source checks for the D81 DXA lean-mass extension. Importing the module runs nothing."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import traceback

import run_bran_fatigue_grip_source_d79 as parent

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FATIGUE_LEAN_SOURCE_D81_ATTEMPT1"
SCHEMA = "bran-fatigue-lean-source-d81-v1"
ERROR = "d81_source_failed"
DESIGN = "BRAN_CLINICAL_DISCOVERY_2026-10-06/D81_SOURCE_CONTRACT.txt"
PARENT_OUT = ROOT / "BRAN_FATIGUE_GRIP_SOURCE_D79_ATTEMPT1"
PARENT_AUDIT = ROOT / "BRAN_FATIGUE_GRIP_SOURCE_D79_AUDIT/audit.json"
PINS = {
    "protocol.json": "3225668b2e442185743b496fa85096c104f878a6341b7e55472b2a3ef24e1b8f",
    "aggregate.json": "3dd715b7e40f5bed9bf34773e2c64bfeb9ddef86941c4546b72455db6c535147",
}
AUDIT_SHA = "877c8516438b3805704b86d537605ec255847924304439ee6ecf3884c26f962f"
PATHS = {
    "dxx_g": Path("$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/DXX_G.xpt"),
    "dxx_h": Path("$BRAN_DATA_HOME/nhanes-uv/raw/2013-2014/DXX_H.xpt"),
}
CODE = ("run_bran_fatigue_lean_source_d81.py", "test_run_bran_fatigue_lean_source_d81.py",
        "bran_fatigue_lean_source_d81.py", "test_bran_fatigue_lean_source_d81.py",
        "test_d81_independent_review.py", DESIGN)
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_loaded": False, "score_fitted": False, "clinical_effect_estimated": False}
PHASES = ("protocol_frozen", "first_projection", "independent_replay", "completed")


def require(value):
    if not bool(value):
        raise ValueError(ERROR) from None


def sha(path):
    return parent._sha(Path(path))


def read(path):
    return parent._read_json(Path(path))


def write(out, name, value):
    require(name in {"protocol.json", "progress.json", "aggregate.json", "completed.json",
                     "failure.json", "audit.json", "audit_failure.json"})
    parent._write_json(out / name, value, replace=(name == "progress.json"))


def code_hashes():
    result = {}
    for name in CODE:
        path = ROOT / name
        require(path.is_file() and not path.is_symlink())
        result[name] = sha(path)
    return result


def parent_receipts():
    import bran_fatigue_grip_source_d79 as old_adapter
    require(PARENT_OUT.is_dir() and not PARENT_OUT.is_symlink())
    require({p.name for p in PARENT_OUT.iterdir()} == {
        "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    require(all(sha(PARENT_OUT / k) == v for k, v in PINS.items())
            and sha(PARENT_AUDIT) == AUDIT_SHA)
    protocol = read(PARENT_OUT / "protocol.json")
    aggregate = read(PARENT_OUT / "aggregate.json")
    audit = read(PARENT_AUDIT)
    require(aggregate["source_support"]["combined_support"] is True
            and audit["status"] == "saved_receipt_audit_passed"
            and audit["protocol_sha256"] == PINS["protocol.json"]
            and audit["aggregate_sha256"] == PINS["aggregate.json"])
    parent._validate_saved_terminal(PARENT_OUT, old_adapter)
    require(audit["completed_sha256"] == sha(PARENT_OUT / "completed.json"))
    require(parent._code_hashes() == protocol["code_sha256"])
    return protocol


def binding(*, expected=None):
    p = parent_receipts()
    legacy = parent._authenticate(initial_specs=p["source_files"],
                                  expected_code=p["code_sha256"])
    dxx = {}
    for key, path in PATHS.items():
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
        dxx[key] = {"path": str(path), "sha256": sha(path), "lineage": "d81_dxx"}
    value = {"parent_receipts": {**PINS, "audit.json": AUDIT_SHA},
             "parent_binding": legacy, "dxx_sources": dxx, "code_sha256": code_hashes()}
    if expected is not None:
        require(value == expected)
    return value


def dependencies():
    import bran_fatigue_lean_source_d81 as adapter
    return parent._dependencies(), adapter


def headers(bound, deps):
    old, adapter = deps
    _N, _fatigue, _old_adapter, reader, types = old
    for spec in bound["dxx_sources"].values():
        parent._header_numeric(Path(spec["path"]), tuple(adapter.COLUMNS), reader, types)
    return {key: True for key in PATHS}


@dataclass(frozen=True, repr=False)
class PrivatePass:
    legacy: object
    frame: object
    lean: object

    def __repr__(self):
        return "<D81 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def project(bound, deps):
    old, adapter = deps
    N, fatigue, old_adapter, _reader, _types = old
    specs = bound["parent_binding"]["source_files"]
    _old_report, legacy, frame = parent._project_pass(specs, old)
    dxx, demo_keys = {}, {}
    for letter in ("G", "H"):
        key = "dxx_" + letter.lower()
        parent._verify_one_source(bound["dxx_sources"], key)
        dxx[letter] = fatigue._read_corrected_table(
            Path(bound["dxx_sources"][key]["path"]), tuple(adapter.COLUMNS), positional=False)
        parent._verify_one_source(bound["dxx_sources"], key)
        demo_key = "demo_" + letter.lower()
        parent._verify_one_source(specs, demo_key)
        rows = fatigue._read_corrected_table(Path(specs[demo_key]["path"]),
                                             ("SEQN",), positional=False)
        parent._verify_one_source(specs, demo_key)
        keys = [N.nhanes_numeric_key(row["SEQN"]) for row in rows]
        require(len(keys) == len(set(keys)))
        demo_keys[letter] = set(keys)
    report, lean = adapter.build(legacy, frame, dxx, demo_keys_by_cycle=demo_keys)
    adapter.validate_report(report)
    return report, PrivatePass(legacy, frame, lean)


def private_equal(a, b, deps):
    return (type(a) is type(b) is PrivatePass
            and deps[0][2].private_equal(a.legacy, b.legacy)
            and parent._frame_equal(a.frame, b.frame)
            and deps[1].private_equal(a.lean, b.lean))


def validate_protocol(value):
    require(type(value) is dict and set(value) == {"schema", "status", "binding",
            "header_numeric_checks", "flags"}
            and value["schema"] == SCHEMA and value["status"] == "frozen_before_projection"
            and value["flags"] == FLAGS and value["header_numeric_checks"] == {
                key: True for key in PATHS})
    b = value["binding"]
    require(type(b) is dict and set(b) == {"parent_receipts", "parent_binding",
                                         "dxx_sources", "code_sha256"})
    require(b["parent_receipts"] == {**PINS, "audit.json": AUDIT_SHA}
            and set(b["dxx_sources"]) == set(PATHS)
            and set(b["code_sha256"]) == set(CODE))
    for key, path in PATHS.items():
        spec = b["dxx_sources"][key]
        require(set(spec) == {"path", "sha256", "lineage"}
                and spec["path"] == str(path) and spec["lineage"] == "d81_dxx"
                and parent._hex_digest(spec["sha256"]))
    require(all(parent._hex_digest(v) for v in b["code_sha256"].values()))


def validate_aggregate(value, protocol_sha, adapter):
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "source_support", "flags"}
        and value["schema"] == SCHEMA and value["protocol_sha256"] == protocol_sha
        and value["flags"] == FLAGS)
    adapter.validate_report(value["source_support"])
    require(value["status"] == value["source_support"]["status"])


def progress(out, phase):
    require(phase in PHASES)
    write(out, "progress.json", {"schema": SCHEMA, "phase": phase, **FLAGS})


def lifecycle(out, frozen, *, authenticate, projector, equal, adapter):
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    try:
        validate_protocol(frozen)
        write(out, "protocol.json", frozen)
        progress(out, "protocol_frozen")
        authenticate()
        first, private1 = projector()
        adapter.validate_report(first)
        progress(out, "first_projection")
        authenticate()
        second, private2 = projector()
        adapter.validate_report(second)
        require(first == second and equal(private1, private2))
        progress(out, "independent_replay")
        authenticate()
        psha = sha(out / "protocol.json")
        aggregate = {"schema": SCHEMA, "status": first["status"], "protocol_sha256": psha,
                     "source_support": first, "flags": dict(FLAGS)}
        validate_aggregate(aggregate, psha, adapter)
        write(out, "aggregate.json", aggregate)
        progress(out, "completed")
        write(out, "completed.json", {"schema": SCHEMA, "status": "completed",
              "protocol_sha256": psha, "aggregate_sha256": sha(out / "aggregate.json"),
              **FLAGS})
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except Exception as error:
        if not (out / "completed.json").exists() and not (out / "failure.json").exists():
            sites = [{"file": Path(f.filename).name, "line": f.lineno}
                     for f in traceback.extract_tb(error.__traceback__)
                     if Path(f.filename).resolve().parent == ROOT]
            write(out, "failure.json", {"schema": SCHEMA, "status": "failed",
                  "error_code": ERROR, "code_sites": sites[-6:], **FLAGS})
        raise ValueError(ERROR) from None


def qualify():
    require(not OUT.exists() and not OUT.is_symlink())
    deps = dependencies()
    bound = binding()
    frozen = {"schema": SCHEMA, "status": "frozen_before_projection", "binding": bound,
              "header_numeric_checks": headers(bound, deps), "flags": dict(FLAGS)}
    return lifecycle(OUT, frozen, authenticate=lambda: binding(expected=bound),
                     projector=lambda: project(bound, deps),
                     equal=lambda a, b: private_equal(a, b, deps), adapter=deps[1])


def saved_terminal(out, adapter):
    require(out.is_dir() and not out.is_symlink()
            and {p.name for p in out.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    protocol, aggregate = read(out / "protocol.json"), read(out / "aggregate.json")
    validate_protocol(protocol)
    psha, asha = sha(out / "protocol.json"), sha(out / "aggregate.json")
    validate_aggregate(aggregate, psha, adapter)
    require(read(out / "progress.json") == {"schema": SCHEMA, "phase": "completed", **FLAGS})
    require(read(out / "completed.json") == {"schema": SCHEMA, "status": "completed",
            "protocol_sha256": psha, "aggregate_sha256": asha, **FLAGS})
    return protocol, aggregate


def audit():
    """Check the saved files only. No source hashing or projection."""
    import bran_fatigue_lean_source_d81 as adapter
    protocol, aggregate = saved_terminal(OUT, adapter)
    old = parent_receipts()
    require(protocol["binding"]["parent_binding"]["source_files"] == old["source_files"]
            and protocol["binding"]["parent_binding"]["code_sha256"] == old["code_sha256"]
            and protocol["binding"]["code_sha256"] == code_hashes())
    audit_dir = OUT.with_name(OUT.name + "_AUDIT")
    require(not audit_dir.exists() and not audit_dir.is_symlink())
    audit_dir.mkdir(mode=0o700)
    value = {"schema": SCHEMA, "status": "saved_receipt_audit_passed",
             "protocol_sha256": sha(OUT / "protocol.json"),
             "aggregate_sha256": sha(OUT / "aggregate.json"),
             "completed_sha256": sha(OUT / "completed.json"),
             "source_bytes_rehashed": False, **FLAGS}
    write(audit_dir, "audit.json", value)
    return {"status": value["status"],
            "combined_support": aggregate["source_support"]["combined_support"],
            "source_bytes_rehashed": False, **FLAGS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--qualify", action="store_true")
    group.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    try:
        with parent._locked_quiet():
            result = qualify() if args.qualify else audit()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except Exception:
        print(json.dumps({"status": "failed", "error_code": ERROR, **FLAGS}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
