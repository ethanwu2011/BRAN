"""D79 source qualification for fatigue and grip in NHANES G and H.

Nothing runs on import. Run with --qualify, or check saved outputs with
--audit-receipts. It reads only the fixed fourteen G and H NHANES XPORT files,
after the saved F6X run records, source hashes, headers and code hashes have
been checked. It does no model or effect computation and never writes
patient-level arrays.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parent
F6X_DIR = ROOT / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion"
F6X_OUT = F6X_DIR / "EXECUTE_ATTEMPT2"
D2R_DIR = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis"
F6X_PROTOCOL_SHA256 = "7c858f9dc7e5bf81d64485460dbadb0fc6220c5bbfa6d2ee048c90f3ab7227a8"
F6X_AGGREGATE_SHA256 = "9ec254055d7b0bcd68a4a0bc1437f30f195d117fbdfffdf7a4f2e31c98b72898"
D2R_PROTOCOL_SHA256 = "d728769bf78b53b542ba32d4929817992f0a4ccf3a2e640121b9f444853ebcfe"
D2R_AGGREGATE_SHA256 = "aad5fd29c523460868ab39bff7aa7ffbce33d6e1391be9e0d8ddcdfa205bc8b4"
F6X_D2R_KEYS = ("demo_g", "demo_h", "cbc_g", "cbc_h", "biopro_g", "biopro_h", "smq_g", "smq_h")
F6X_NEW_KEYS = ("bmx_g", "bmx_h", "mgx_g", "mgx_h")
DPQ_PATHS = {
    "dpq_g": Path("$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/DPQ_G.xpt"),
    "dpq_h": Path("$BRAN_DATA_HOME/nhanes-uv/raw/2013-2014/DPQ_H.xpt"),
}
OUT_NAME = "BRAN_FATIGUE_GRIP_SOURCE_D79_ATTEMPT1"
AUDIT_NAME = "BRAN_FATIGUE_GRIP_SOURCE_D79_AUDIT"
SCHEMA = "bran-fatigue-grip-source-d79-run-v1"
ERROR = "bran_fatigue_grip_source_d79_runner_failed"
SAFE_FAILURE_CODES = frozenset({
    ERROR, "d79_output_exists", "d79_audit_exists", "d79_parent_receipt_invalid",
    "d79_source_contract_invalid", "d79_source_changed", "d79_header_invalid",
    "d79_code_changed", "d79_parser_binding_invalid", "d79_private_replay_mismatch",
    "d79_report_invalid", "d79_protocol_invalid", "d79_terminal_invalid",
    "d79_lock_held", "d79_unknown_failure",
})
FLAGS = {
    "patient_level_output_emitted": False,
    "private_cache_written": False,
    "model_loaded": False,
    "model_inference_performed": False,
    "readout_fitted": False,
    "clinical_effect_estimated": False,
}


def _require(ok: object, code: str = ERROR) -> None:
    if not bool(ok):
        raise ValueError(code) from None


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path) -> dict:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
             "d79_protocol_invalid")

    def unique(items):
        result = {}
        for key, value in items:
            _require(key not in result, "d79_protocol_invalid")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                           parse_constant=lambda _value: (_ for _ in ()).throw(
                               ValueError("d79_protocol_invalid")))
        _require(type(value) is dict, "d79_protocol_invalid")
        return value
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError("d79_protocol_invalid") from None


def _write_json(path: Path, value: dict, *, replace: bool = False) -> None:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    temp = path.with_name(path.name + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(temp, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temp, path)
        else:
            _require(not path.exists() and not path.is_symlink(), "d79_terminal_invalid")
            os.replace(temp, path)
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _progress(out: Path, phase: str) -> None:
    _require(phase in {"protocol_frozen", "first_projection", "independent_replay",
                       "post_authentication", "completed"}, "d79_terminal_invalid")
    _write_json(out / "progress.json", {"schema": SCHEMA, "phase": phase, **FLAGS},
                replace=(out / "progress.json").exists())


def _safe_code(error: BaseException) -> str:
    text = str(error)
    if text in SAFE_FAILURE_CODES:
        return text
    return "d79_unknown_failure"


def _safe_sites(error: BaseException) -> list[dict[str, Any]]:
    sites = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.resolve().parent in (ROOT.resolve(), F6X_DIR.resolve(), D2R_DIR.resolve()):
            sites.append({"file": path.name, "line": int(frame.lineno)})
    return sites[-6:]


def _code_paths(root: Path) -> dict[str, Path]:
    d2r = root / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis"
    project = root
    files = {
        "runner": root / "run_bran_fatigue_grip_source_d79.py",
        "runner_tests": root / "test_run_bran_fatigue_grip_source_d79.py",
        "quiet_lock": root / "run_bran_multisource_retinal_features_v2.py",
        "adapter": root / "bran_fatigue_grip_source_d79.py",
        "adapter_tests": root / "test_bran_fatigue_grip_source_d79.py",
        "source_contract": root / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D79_SOURCE_CONTRACT.txt",
        "public_schema_review": root / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D79_PUBLIC_SCHEMA_REVIEW.txt",
        "d2r_nhanes": d2r / "d2r_nhanes.py",
        "fatigue_source_v2": project / "bran_nhanes_fatigue_source_d50_v2.py",
        "fatigue_source": project / "bran_nhanes_fatigue_source_d50.py",
        "source_reader": project / "bran_nhanes_source_reader_v1.py",
        "clinical_semantics": project / "bran_clinical_semantics_v1.py",
        "chemistry_semantics": project / "bran_clinical_chemistry_semantics_v1.py",
        "chemistry_binding": project / "bran_nhanes_chemistry_binding_v1.py",
        "joint_labs": project / "bran_nhanes_joint_labs_v1.py",
        "subtype_bridge": project / "bran_nhanes_v5_subtype_bridge_v1.py",
        "clinical_snapshot": project / "bran_clinical_snapshot_v1.py",
        "chemistry_observation": project / "bran_nhanes_chemistry_observation_v2.py",
        "header_reader": project / "bran_nhanes_header_extension_v1.py",
        "header_types": project / "audit_bran_nhanes_subtype_headers_v1.py",
        "schema_preflight": project / "bran_six_source_schema_preflight_v1.py",
    }
    return files


PARENT_CODE_KEYS = {
    "d2r_nhanes": "d2r/d2r_nhanes.py",
    "source_reader": "project/bran_nhanes_source_reader_v1.py",
    "clinical_semantics": "project/bran_clinical_semantics_v1.py",
    "chemistry_semantics": "project/bran_clinical_chemistry_semantics_v1.py",
    "chemistry_binding": "project/bran_nhanes_chemistry_binding_v1.py",
    "joint_labs": "project/bran_nhanes_joint_labs_v1.py",
    "subtype_bridge": "project/bran_nhanes_v5_subtype_bridge_v1.py",
    "clinical_snapshot": "project/bran_clinical_snapshot_v1.py",
    "chemistry_observation": "project/bran_nhanes_chemistry_observation_v2.py",
    "header_reader": "project/bran_nhanes_header_extension_v1.py",
    "header_types": "project/audit_bran_nhanes_subtype_headers_v1.py",
    "schema_preflight": "project/bran_six_source_schema_preflight_v1.py",
}


def _load_parent_receipts(root: Path = ROOT) -> tuple[dict, dict, str, str]:
    f6x_out = root / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion" / "EXECUTE_ATTEMPT2"
    protocol_path, aggregate_path = f6x_out / "protocol.json", f6x_out / "aggregate.json"
    _require(_sha(protocol_path) == F6X_PROTOCOL_SHA256
             and _sha(aggregate_path) == F6X_AGGREGATE_SHA256,
             "d79_parent_receipt_invalid")
    protocol, aggregate = _read_json(protocol_path), _read_json(aggregate_path)
    _require(protocol.get("schema") == "bran-f6x-discovery-expansion-v1-protocol"
             and protocol.get("status") == "frozen_before_any_computation"
             and protocol.get("mode") == "execute"
             and protocol.get("parts") == ["A", "D"]
             and aggregate.get("schema") == "bran-f6x-discovery-expansion-v1-aggregate"
             and aggregate.get("status") == "completed"
             and aggregate.get("protocol_sha256") == F6X_PROTOCOL_SHA256
             and aggregate.get("mode") == "execute"
             and aggregate.get("patient_level_output_emitted") is False
             and aggregate.get("encoder_updated") is False,
             "d79_parent_receipt_invalid")
    _require(protocol.get("d2r_attempt3_binding", {}).get("protocol_sha256") == D2R_PROTOCOL_SHA256
             and protocol.get("d2r_attempt3_binding", {}).get("aggregate_sha256") == D2R_AGGREGATE_SHA256,
             "d79_parent_receipt_invalid")
    receipt = protocol.get("authentication_receipt")
    _require(type(receipt) is dict and type(receipt.get("d2r")) is dict
             and type(receipt.get("d2r", {}).get("source_files")) is dict
             and type(receipt.get("new_public_files")) is dict,
             "d79_parent_receipt_invalid")
    _require(protocol.get("code_sha256") is not None, "d79_parent_receipt_invalid")
    return protocol, aggregate, _sha(protocol_path), _sha(aggregate_path)


def _parent_source_specs(protocol: dict) -> dict[str, dict[str, str]]:
    receipt = protocol["authentication_receipt"]
    legacy = receipt["d2r"]["source_files"]
    new = receipt["new_public_files"]
    specs = {}
    for key in F6X_D2R_KEYS:
        item = legacy.get(key)
        _require(type(item) is dict and type(item.get("path")) is str
                 and type(item.get("sha256")) is str, "d79_parent_receipt_invalid")
        specs[key] = {"path": item["path"], "sha256": item["sha256"], "lineage": "f6x_d2r"}
    for key in F6X_NEW_KEYS:
        item = new.get(key)
        _require(type(item) is dict and type(item.get("path")) is str
                 and type(item.get("sha256")) is str, "d79_parent_receipt_invalid")
        specs[key] = {"path": item["path"], "sha256": item["sha256"], "lineage": "f6x_public"}
    _require(len(specs) == 12, "d79_parent_receipt_invalid")
    return specs


def _source_specs(protocol: dict, *, root: Path = ROOT,
                  hash_file=_sha) -> dict[str, dict[str, str]]:
    specs = _parent_source_specs(protocol)
    for key, path in DPQ_PATHS.items():
        _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                 "d79_source_contract_invalid")
        specs[key] = {"path": str(path), "sha256": hash_file(path), "lineage": "local_dpq"}
    _require(len(specs) == 14, "d79_source_contract_invalid")
    return specs


def _parent_code_auth(protocol: dict, paths: dict[str, Path]) -> dict[str, str]:
    parent_pins = protocol.get("code_sha256")
    _require(type(parent_pins) is dict, "d79_parent_receipt_invalid")
    result = {}
    for local_name, parent_key in PARENT_CODE_KEYS.items():
        path = paths[local_name]
        expected = parent_pins.get(parent_key)
        _require(type(expected) is str and _sha(path) == expected, "d79_code_changed")
        result[local_name] = expected
    return result


def _code_hashes(root: Path = ROOT, *, include_external: bool = True) -> dict[str, str]:
    paths = _code_paths(root)
    result = {}
    for name, path in paths.items():
        _require(path.is_file() and not path.is_symlink(), "d79_code_changed")
        result[name] = _sha(path)
    if include_external:
        import pandas as pd
        from pandas.io.sas import sas_xport

        _require(pd.__version__ == "3.0.3", "d79_parser_binding_invalid")
        parser = Path(sas_xport.__file__)
        _require(parser.is_file() and not parser.is_symlink(), "d79_parser_binding_invalid")
        result["pandas_version"] = pd.__version__
        result["pandas_xport_sha256"] = _sha(parser)
    return result


def _authenticate(root: Path = ROOT, *, initial_specs: dict | None = None,
                  expected_code: dict | None = None) -> dict:
    protocol, aggregate, protocol_sha, aggregate_sha = _load_parent_receipts(root)
    parent_code = _parent_code_auth(protocol, _code_paths(root))
    code = _code_hashes(root)
    for key, digest in parent_code.items():
        _require(code.get(key) == digest, "d79_code_changed")
    specs = _source_specs(protocol, root=root)
    if initial_specs is not None:
        _require(specs == initial_specs, "d79_source_changed")
    for spec in specs.values():
        path = Path(spec["path"])
        _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
                 and _sha(path) == spec["sha256"], "d79_source_changed")
    if expected_code is not None:
        _require(code == expected_code, "d79_code_changed")
    return {"parent_protocol_sha256": protocol_sha,
            "parent_aggregate_sha256": aggregate_sha,
            "source_files": specs, "code_sha256": code}


def _insert_paths(root: Path = ROOT) -> None:
    for path in (root, root / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis",
                 root / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion"):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def _dependencies(root: Path = ROOT):
    _insert_paths(root)
    import d2r_nhanes as N
    import bran_nhanes_fatigue_source_d50_v2 as fatigue
    import bran_fatigue_grip_source_d79 as adapter
    from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
    from audit_bran_nhanes_subtype_headers_v1 import _header_types
    return N, fatigue, adapter, HeaderOnlyXportReader, _header_types


def _source_path(specs: dict, key: str) -> Path:
    _require(key in specs, "d79_source_contract_invalid")
    return Path(specs[key]["path"])


def _verify_one_source(specs: dict, key: str) -> None:
    spec = specs[key]
    path = Path(spec["path"])
    _require(path.is_file() and not path.is_symlink()
             and path.stat().st_nlink == 1 and _sha(path) == spec["sha256"],
             "d79_source_changed")


def _header_numeric(path: Path, columns: tuple[str, ...], reader_cls, header_types) -> None:
    try:
        with reader_cls(path) as reader:
            types = header_types(reader)
        _require(all(types.get(name) == "numeric" for name in columns), "d79_header_invalid")
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError("d79_header_invalid") from None


def _source_columns(N, adapter):
    return {
        "demo_g": tuple(N.DEMO_COLUMNS) + ("RIDEXPRG",),
        "demo_h": tuple(N.DEMO_COLUMNS) + ("RIDEXPRG",),
        "cbc_g": tuple(N.CBC_COLUMNS), "cbc_h": tuple(N.CBC_COLUMNS),
        "biopro_g": tuple(N.BIOPRO_COLUMNS), "biopro_h": tuple(N.BIOPRO_COLUMNS),
        "smq_g": tuple(N.SMQ_COLUMNS), "smq_h": tuple(N.SMQ_COLUMNS),
        "mgx_g": tuple(adapter.COLUMNS["mgx"]), "mgx_h": tuple(adapter.COLUMNS["mgx"]),
        "bmx_g": tuple(adapter.COLUMNS["bmx"]), "bmx_h": tuple(adapter.COLUMNS["bmx"]),
        "dpq_g": tuple(adapter.COLUMNS["dpq"]), "dpq_h": tuple(adapter.COLUMNS["dpq"]),
    }


def _check_headers(specs: dict, columns: dict, reader_cls, header_types) -> dict:
    _require(set(specs) == set(columns), "d79_source_contract_invalid")
    for key, names in columns.items():
        _header_numeric(Path(specs[key]["path"]), names, reader_cls, header_types)
    return {key: True for key in sorted(columns)}


def _pack_gh(builds, N):
    """Pack only the G and H CycleBuilds while keeping the original five-cycle codes."""
    import numpy as np

    builds = tuple(builds)
    letters = ("G", "H")
    _require(tuple(build.cycle for build in builds) == letters, "d79_source_contract_invalid")
    offset = 0
    parts = {key: [] for key in (
        "seqn", "values", "observed", "av", "al", "au", "ak", "ae", "female", "race",
        "education", "pir", "smoking", "cycle", "weight", "drow", "dstr", "dpsu")}
    for build in builds:
        parts["seqn"].append(build.seqn)
        parts["values"].append(build.values21)
        parts["observed"].append(build.observed21)
        for key, age_array in zip(("av", "al", "au", "ak", "ae"), build.age):
            parts[key].append(age_array)
        for key in ("female", "race", "education", "pir", "smoking"):
            parts[key].append(build.covariates[key])
        cycle_code = tuple(N.CYCLES_0918).index(build.cycle)
        parts["cycle"].append(np.full(len(build.seqn), cycle_code, dtype=np.int64))
        parts["weight"].append(build.weight)
        parts["drow"].append(np.where(build.design_row >= 0,
                                      build.design_row + offset, -1))
        parts["dstr"].append(build.design_stratum)
        parts["dpsu"].append(build.design_psu)
        offset += len(build.design_stratum)
    cat = {key: np.concatenate(value) for key, value in parts.items()}
    _require(len(np.unique(cat["seqn"])) == len(cat["seqn"]), "d79_source_contract_invalid")
    years, top = N._age_years(cat["av"], cat["al"], cat["ak"])
    n = len(cat["seqn"])
    return N.CohortFrame(
        "nhanes_2011_2014_d79", tuple(N.CYCLES_0918[c][0] for c in N.CYCLES_0918),
        cat["values"], cat["observed"], cat["av"], cat["al"], cat["au"], cat["ak"], cat["ae"],
        years, top, cat["female"].astype(np.int8), cat["race"].astype(np.int8),
        cat["education"].astype(np.int8), cat["pir"].astype(np.int8), cat["smoking"].astype(np.int8),
        cat["cycle"].astype(np.int8), cat["weight"], cat["drow"], cat["dstr"], cat["dpsu"],
        cat["seqn"], np.full(n, np.nan), np.full(n, -1, np.int8), False)


def _roster_cycle_gh(builds, N):
    """Return cycle codes for the full positive-weight survey roster."""
    import numpy as np

    builds = tuple(builds)
    _require(tuple(build.cycle for build in builds) == ("G", "H"),
             "d79_source_contract_invalid")
    return np.concatenate([
        np.full(len(build.design_stratum), tuple(N.CYCLES_0918).index(build.cycle),
                dtype=np.int8)
        for build in builds
    ])


def _frame_equal(left, right) -> bool:
    import numpy as np

    if type(left) is not type(right) or not is_dataclass(left):
        return False
    for item in fields(left):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True):
                return False
        elif a != b:
            return False
    return True


def _project_pass(specs: dict, deps=None):
    N, fatigue, adapter, _HeaderReader, _header_types = deps or _dependencies()
    import numpy as np

    columns = _source_columns(N, adapter)
    cycle_rows = {}
    roster_seqn_parts = {}
    dpq_by_cycle, mgx_by_cycle, bmx_by_cycle, demo_extra_by_cycle = {}, {}, {}, {}
    for letter in ("G", "H"):
        suffix = letter.lower()
        def read(key):
            _verify_one_source(specs, key)
            rows = fatigue._read_corrected_table(
                _source_path(specs, key), columns[key], positional=False)
            _verify_one_source(specs, key)
            return rows
        demo = read("demo_" + suffix)
        cbc = read("cbc_" + suffix)
        biopro = read("biopro_" + suffix)
        smq = read("smq_" + suffix)
        cycle_rows[letter] = N.build_cycle_0918(letter, demo, cbc, biopro, smq, n_cycles=2)
        roster_seqn_parts[letter] = np.asarray([
            int(N.nhanes_numeric_key(row["SEQN"])) for row in demo
            if (mec_weight := N._finite(row["WTMEC2YR"])) is not None and mec_weight > 0
        ], dtype=np.int64)
        _require(len(roster_seqn_parts[letter]) == len(cycle_rows[letter].design_weight),
                 "d79_source_contract_invalid")
        demo_extra_by_cycle[letter] = [
            {"SEQN": row["SEQN"], "RIDEXPRG": row["RIDEXPRG"]} for row in demo]
        demo_keys = {str(int(row["SEQN"])) for row in demo}
        for kind, target in (("dpq", dpq_by_cycle), ("mgx", mgx_by_cycle), ("bmx", bmx_by_cycle)):
            target[letter] = read(kind + "_" + suffix)
            # Every component key must be on its complete DEMO cycle roster.
            _require(all(str(int(row["SEQN"])) in demo_keys for row in target[letter]),
                     "d79_source_contract_invalid")
        del demo, cbc, biopro, smq
    builds = (cycle_rows["G"], cycle_rows["H"])
    frame = _pack_gh(builds, N)
    roster_cycle = _roster_cycle_gh(builds, N)
    roster_seqn = np.concatenate([roster_seqn_parts[letter] for letter in ("G", "H")])
    roster_weight = np.concatenate([build.design_weight for build in builds])
    report, private = adapter.build(frame, roster_cycle, dpq_by_cycle, mgx_by_cycle,
                                    bmx_by_cycle, demo_extra_by_cycle,
                                    roster_seqn=roster_seqn, roster_weight=roster_weight)
    adapter.validate_report(report)
    return report, private, frame


def _validate_protocol(protocol: dict) -> None:
    expected_keys = {"schema", "status", "parents", "source_file_count", "source_files",
                     "header_numeric_checks", "parser_binding", "code_sha256",
                     "source_support_policy", "private_cache_written",
                     "model_inference_performed", "clinical_effect_estimated", "flags"}
    source_keys = set(F6X_D2R_KEYS + F6X_NEW_KEYS + tuple(DPQ_PATHS))
    code_keys = set(_code_paths(ROOT)) | {"pandas_version", "pandas_xport_sha256"}
    _require(type(protocol) is dict and set(protocol) == expected_keys
             and protocol.get("schema") == SCHEMA
             and protocol.get("status") == "frozen_before_source_projection"
             and protocol.get("source_file_count") == 14
             and set(protocol.get("source_files", {})) == source_keys
             and protocol.get("parents") == {
                 "f6x_attempt2_protocol_sha256": F6X_PROTOCOL_SHA256,
                 "f6x_attempt2_aggregate_sha256": F6X_AGGREGATE_SHA256,
                 "d2r_attempt3_protocol_sha256": D2R_PROTOCOL_SHA256,
                 "d2r_attempt3_aggregate_sha256": D2R_AGGREGATE_SHA256,
             }
             and set(protocol.get("header_numeric_checks", {})) ==
                 set(protocol.get("source_files", {}))
             and all(value is True for value in protocol.get("header_numeric_checks", {}).values())
             and type(protocol.get("parser_binding")) is dict
             and set(protocol["parser_binding"]) == {
                 "pandas_version", "pandas_xport_sha256", "zero_rule"}
             and protocol["parser_binding"].get("pandas_version") == "3.0.3"
             and _hex_digest(protocol["parser_binding"].get("pandas_xport_sha256"))
             and protocol["parser_binding"].get("zero_rule") ==
                 "exact_all_eight_raw_bytes_zero_all_D50_tables"
             and type(protocol.get("code_sha256")) is dict
             and set(protocol["code_sha256"]) == code_keys
             and protocol["code_sha256"].get("pandas_version") == "3.0.3"
             and _hex_digest(protocol["code_sha256"].get("pandas_xport_sha256"))
             and all(_hex_digest(protocol["code_sha256"].get(key))
                     for key in code_keys - {"pandas_version", "pandas_xport_sha256"})
             and protocol.get("flags") == FLAGS,
             "d79_protocol_invalid")
    for key, item in protocol["source_files"].items():
        _require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                 and type(item.get("path")) is str and item["path"]
                 and _hex_digest(item.get("sha256"))
                 and item.get("lineage") == ("f6x_d2r" if key in F6X_D2R_KEYS else
                                              "f6x_public" if key in F6X_NEW_KEYS else "local_dpq"),
                 "d79_protocol_invalid")
    _require(protocol.get("source_support_policy") == "single_combined_boolean_only"
             and protocol.get("private_cache_written") is False
             and protocol.get("model_inference_performed") is False
             and protocol.get("clinical_effect_estimated") is False,
             "d79_protocol_invalid")


def _hex_digest(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _protocol(binding: dict, header_checks: dict) -> dict:
    return {
        "schema": SCHEMA,
        "status": "frozen_before_source_projection",
        "parents": {
            "f6x_attempt2_protocol_sha256": binding["parent_protocol_sha256"],
            "f6x_attempt2_aggregate_sha256": binding["parent_aggregate_sha256"],
            "d2r_attempt3_protocol_sha256": D2R_PROTOCOL_SHA256,
            "d2r_attempt3_aggregate_sha256": D2R_AGGREGATE_SHA256,
        },
        "source_file_count": len(binding["source_files"]),
        "source_files": binding["source_files"],
        "header_numeric_checks": header_checks,
        "code_sha256": binding["code_sha256"],
        "source_support_policy": "single_combined_boolean_only",
        "private_cache_written": False,
        "model_inference_performed": False,
        "clinical_effect_estimated": False,
        "flags": dict(FLAGS),
    }


def _validate_aggregate(value: dict, protocol_sha: str, adapter) -> None:
    _require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "source_support", "flags"}
        and value.get("schema") == SCHEMA
        and value.get("protocol_sha256") == protocol_sha
        and type(value.get("source_support")) is dict,
        "d79_report_invalid")
    adapter.validate_report(value["source_support"])
    _require(value["status"] == value["source_support"]["status"]
             and value["flags"] == FLAGS, "d79_report_invalid")


def _same_private(first, second, adapter) -> bool:
    return adapter.private_equal(first, second)


def _lifecycle(out: Path, frozen: dict, initial_binding: dict, *, authenticate,
               project_pass, adapter, frame_equal=_frame_equal) -> dict:
    _require(not out.exists() and not out.is_symlink(), "d79_output_exists")
    out.mkdir(mode=0o700)
    owner = True
    try:
        _write_json(out / "protocol.json", frozen)
        _progress(out, "protocol_frozen")
        _require(authenticate() == initial_binding, "d79_source_changed")
        first_report, first_private, first_frame = project_pass(initial_binding["source_files"])
        adapter.validate_report(first_report)
        _progress(out, "first_projection")
        _require(authenticate() == initial_binding, "d79_source_changed")
        second_report, second_private, second_frame = project_pass(initial_binding["source_files"])
        adapter.validate_report(second_report)
        _progress(out, "independent_replay")
        _require(_same_private(first_private, second_private, adapter)
                 and frame_equal(first_frame, second_frame)
                 and first_report == second_report,
                 "d79_private_replay_mismatch")
        _require(authenticate() == initial_binding, "d79_source_changed")
        _progress(out, "post_authentication")
        protocol_sha = _sha(out / "protocol.json")
        aggregate = {"schema": SCHEMA, "status": first_report["status"],
                     "protocol_sha256": protocol_sha, "source_support": first_report,
                     "flags": dict(FLAGS)}
        _validate_aggregate(aggregate, protocol_sha, adapter)
        _write_json(out / "aggregate.json", aggregate)
        _progress(out, "completed")
        completed = {"schema": SCHEMA, "status": "completed",
                     "protocol_sha256": protocol_sha,
                     "aggregate_sha256": _sha(out / "aggregate.json"), **FLAGS}
        _write_json(out / "completed.json", completed)
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if owner and not (out / "completed.json").exists() and not (out / "failure.json").exists():
            failure = {"schema": SCHEMA, "status": "failed",
                       "error_code": _safe_code(error), "code_sites": _safe_sites(error), **FLAGS}
            _write_json(out / "failure.json", failure)
        raise ValueError(_safe_code(error)) from None


def _validate_saved_terminal(out: Path, adapter) -> tuple[dict, dict, dict, dict]:
    _require(out.is_dir() and not out.is_symlink(), "d79_terminal_invalid")
    names = {path.name for path in out.iterdir()}
    expected = {"protocol.json", "aggregate.json", "progress.json", "completed.json"}
    _require(names == expected, "d79_terminal_invalid")
    protocol = _read_json(out / "protocol.json")
    aggregate = _read_json(out / "aggregate.json")
    progress = _read_json(out / "progress.json")
    completed = _read_json(out / "completed.json")
    _validate_protocol(protocol)
    parent_protocol, _parent_aggregate, parent_protocol_sha, parent_aggregate_sha = \
        _load_parent_receipts(ROOT)
    _require(protocol["parents"]["f6x_attempt2_protocol_sha256"] == parent_protocol_sha
             and protocol["parents"]["f6x_attempt2_aggregate_sha256"] == parent_aggregate_sha
             and type(protocol["source_files"]) is dict,
             "d79_parent_receipt_invalid")
    expected_parent = _parent_source_specs(parent_protocol)
    for key, item in expected_parent.items():
        saved = protocol["source_files"].get(key)
        _require(type(saved) is dict and saved.get("path") == item["path"]
                 and saved.get("sha256") == item["sha256"]
                 and saved.get("lineage") == item["lineage"],
                 "d79_parent_receipt_invalid")
    for key, path in DPQ_PATHS.items():
        saved = protocol["source_files"].get(key)
        _require(type(saved) is dict and saved.get("path") == str(path)
                 and type(saved.get("sha256")) is str and len(saved["sha256"]) == 64
                 and all(char in "0123456789abcdef" for char in saved["sha256"])
                 and saved.get("lineage") == "local_dpq",
                 "d79_source_contract_invalid")
    protocol_sha = _sha(out / "protocol.json")
    aggregate_sha = _sha(out / "aggregate.json")
    _validate_aggregate(aggregate, protocol_sha, adapter)
    _require(progress == {"schema": SCHEMA, "phase": "completed", **FLAGS}
             and completed == {"schema": SCHEMA, "status": "completed",
                               "protocol_sha256": protocol_sha,
                               "aggregate_sha256": aggregate_sha, **FLAGS},
             "d79_terminal_invalid")
    return protocol, aggregate, progress, completed


def audit_receipts(root: Path = ROOT, *, adapter=None) -> dict:
    """Verify only the saved D79 outputs. This function never hashes source files."""
    root = Path(root)
    _require(not (root / AUDIT_NAME).exists() and not (root / AUDIT_NAME).is_symlink(),
             "d79_audit_exists")
    if adapter is None:
        adapter = _dependencies(root)[2]
    out = root / OUT_NAME
    protocol, aggregate, _progress_value, completed = _validate_saved_terminal(out, adapter)
    code_now = _code_hashes(ROOT)
    _require(code_now == protocol["code_sha256"], "d79_code_changed")
    audit = {
        "schema": SCHEMA, "status": "saved_receipt_audit_passed",
        "protocol_sha256": _sha(out / "protocol.json"),
        "aggregate_sha256": _sha(out / "aggregate.json"),
        "completed_sha256": _sha(out / "completed.json"),
        "source_bytes_rehashed": False,
        "fresh_source_authentication_performed": False,
        "patient_level_output_emitted": False,
    }
    audit_dir = root / AUDIT_NAME
    audit_dir.mkdir(mode=0o700)
    _write_json(audit_dir / "audit.json", audit)
    return {"status": audit["status"],
            "source_support": aggregate["source_support"]["combined_support"],
            "source_bytes_rehashed": False,
            "fresh_source_authentication_performed": False}


def qualify(root: Path = ROOT, *, dependencies=None) -> dict:
    root = Path(root)
    out = root / OUT_NAME
    _require(not out.exists() and not out.is_symlink(), "d79_output_exists")
    N, fatigue, adapter, HeaderReader, header_types = dependencies or _dependencies(root)
    parent_protocol, _aggregate, parent_psha, parent_asha = _load_parent_receipts(root)
    specs = _source_specs(parent_protocol, root=root)
    _require(len(specs) == 14, "d79_source_contract_invalid")
    for spec in specs.values():
        path = Path(spec["path"])
        _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
                 and _sha(path) == spec["sha256"], "d79_source_changed")
    columns = _source_columns(N, adapter)
    header_checks = _check_headers(specs, columns, HeaderReader, header_types)
    parser = fatigue.parser_binding()
    _require(parser["zero_rule"] == "exact_all_eight_raw_bytes_zero_all_D50_tables",
             "d79_parser_binding_invalid")
    initial = _authenticate(root, initial_specs=specs)
    _require(initial["parent_protocol_sha256"] == parent_psha
             and initial["parent_aggregate_sha256"] == parent_asha,
             "d79_parent_receipt_invalid")
    _require(initial["code_sha256"] == _code_hashes(root), "d79_code_changed")
    frozen = _protocol(initial, header_checks)
    frozen["parser_binding"] = parser
    _validate_protocol(frozen)
    return _lifecycle(
        out, frozen, initial,
        authenticate=lambda: _authenticate(root, initial_specs=specs,
                                             expected_code=initial["code_sha256"]),
        project_pass=lambda frozen_specs: _project_pass(frozen_specs,
                                                         (N, fatigue, adapter,
                                                          HeaderReader, header_types)),
        adapter=adapter)


@contextmanager
def _locked_quiet():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    from threadpoolctl import threadpool_limits
    from run_bran_multisource_retinal_features_v2 import LOCK, quiet

    with quiet():
        with LOCK.open("a+b") as lock, threadpool_limits(limits=2):
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("d79_lock_held") from None
            yield


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--qualify", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    try:
        with _locked_quiet():
            result = qualify() if args.qualify else audit_receipts()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        print(json.dumps({"status": "failed", "error_code": _safe_code(error), **FLAGS},
                         sort_keys=True, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
