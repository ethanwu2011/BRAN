"""Source-only D85 intersection on KNHANES, with an audit of the saved run records.

Patient arrays stay local and are never printed. The audit never rereads or
rehashes the KNHANES source.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

import bran_obesity_function_source_d85 as bridge
import run_bran_community_function_d4 as source
import run_bran_community_function_d5 as binding
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OBESITY_FUNCTION_SOURCE_D85_ATTEMPT1"
AUDIT = ROOT / "BRAN_OBESITY_FUNCTION_SOURCE_D85_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D85_OBESITY_FUNCTION_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "448ce3bddf90f5ed050428cd65123b0ca465dd255060460dbace70e33f21a388"
PLAN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D13_DIABETES_OBESITY_FOLLOWTHROUGH.txt"
PLAN_SHA256 = "4a91c8ada8bc3c097f0ac458e0e286a51a20be0c54686761cee717a9faf7be77"
ERROR = "bran_obesity_function_source_d85_runner_failed"
SCHEMA = "bran-obesity-function-source-d85-v1"
PARENTS = {
    "d4_protocol": ("BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT1/protocol.json", "32e6f2c00891cde3bba8dd112fda862c0b2c07ab91eba638af34a1f37a9225af"),
    "d4_aggregate": ("BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT1/aggregate.json", "534158762226a371350eff510b2a28f5dc767fdf74ef78f4e0ffb43584544411"),
    "d4_audit": ("BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT1/audit_receipt.json", "059eb091bf6945e459a406ea8ec6759fd557a5e89376592b1849c995d8ac92b5"),
    "d4_manifest": ("BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT1/manifest.json", "5ed33003f01e303bc78c4415dc6a4cb9e1f8e3c14bcca8365ee0a19de1bfff6a"),
    "d4_completed": ("BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT1/completed.json", "47b49e4a9424cc58fcef040b32aad0bdf5646f2015fce73cb01f3dbc45d24d44"),
    "cq4_protocol": ("bran_community_cq4_obesity_attempt1/protocol.json", "27d4e8a4921eafd31ee1f61711c15f59c0e942335d147196012dd35ce681be4b"),
    "cq4_aggregate": ("bran_community_cq4_obesity_attempt1/aggregate.json", "ab0d666a6573b4f403b53d3764f546a74c529765e0dc5e96a4acef9f7145c95c"),
    "cq4_audit": ("bran_community_cq4_obesity_attempt1/audit_receipt.json", "5da200bd4e389e6ad66d10cc1f1102fac1818ad98a2e281347a78fa6c11dd528"),
    "cq4_manifest": ("bran_community_cq4_obesity_attempt1/manifest.json", "08e26b97587081ebb0dc6ca320f34001df97a9c171f8fe95d2f8c4b3c7e7bc77"),
    "cq4_completed": ("bran_community_cq4_obesity_attempt1/completed.json", "0cf01088f56ee59eb12bab09a8ea4223ece4eecdeea07b3047d6c9c6eb092598"),
}
CODE = tuple(sorted(set(source.ALL_CODE) | {
    "run_bran_community_function_d5.py",
    "bran_obesity_function_source_d85.py",
    "test_bran_obesity_function_source_d85.py",
    "run_bran_obesity_function_source_d85.py",
    "test_run_bran_obesity_function_source_d85.py",
}))
FLAGS = {
    "patient_level_output_emitted": False,
    "small_cells_or_counts_emitted": False,
    "private_cache_written": False,
    "model_loaded_or_scored": False,
    "clinical_effect_computed": False,
}
PARAMETERS = {
    "years": [2010, 2011, 2012],
    "roles": "unchanged_D4_PSU_60_20_20",
    "population": "D4_reference_age_50_to_79_BMI_ge_25_pain_2_or_3_mobility_1_fasting_glucose_observed",
    "outcome": "LQ_3EQL_1_no_limitation_2_or_3_limitation",
    "overall_minimum": bridge.MIN_TOTAL,
    "discovery_minimum": bridge.MIN_DISCOVERY,
    "per_role_per_class_minimum": bridge.MIN_CLASS_PER_ROLE,
    "projections": 2,
    "all_required_columns_and_prepared_arrays_exact_replay": True,
}
PHASES = ("authentication", "protocol", "first_projection",
          "independent_projection", "post_authentication", "terminal")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size <= 8_000_000)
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


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _parent_hashes() -> dict[str, str]:
    result = {}
    for name, (relative, expected) in PARENTS.items():
        path = ROOT / relative
        require(path.is_file() and not path.is_symlink()
                and path.stat().st_nlink == 1 and path.stat().st_size <= 8_000_000)
        digest = sha(path)
        require(digest == expected)
        result[name] = digest
    return result


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = ROOT / name
        require(path.is_file() and not path.is_symlink()
                and path.stat().st_nlink == 1)
        result[name] = sha(path)
    return result


def _source_binding():
    tables, receipt = binding.source_binding()
    require(type(tables) is tuple and type(receipt) is dict
            and receipt.get("protocol_sha256") == PARENTS["d4_protocol"][1]
            and receipt.get("aggregate_sha256") == PARENTS["d4_aggregate"][1]
            and receipt.get("audit_sha256") == PARENTS["d4_audit"][1]
            and type(receipt.get("source_support")) is dict)
    parent = receipt["source_support"]
    require(set(parent) == {"schema", "status", "protocol_sha256", "survey_design",
                            "support", *source.FLAGS})
    return tables, receipt, {"survey_design": parent["survey_design"],
                             "support": parent["support"]}


def _preflight() -> tuple[tuple, dict, dict, dict]:
    require(CONTRACT.is_file() and not CONTRACT.is_symlink()
            and PLAN.is_file() and not PLAN.is_symlink()
            and sha(CONTRACT) == CONTRACT_SHA256 and sha(PLAN) == PLAN_SHA256)
    parents = _parent_hashes()
    code = _code_hashes()
    tables, receipt, support = _source_binding()
    return tables, receipt, support, {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_private_source_projection",
        "source_contract_sha256": CONTRACT_SHA256,
        "prior_plan_sha256": PLAN_SHA256,
        "parent_sha256": parents,
        "code_sha256": code,
        "parameters": PARAMETERS,
        **FLAGS,
    }


def _validate_protocol(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "source_contract_sha256", "prior_plan_sha256",
        "parent_sha256", "code_sha256", "parameters", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_private_source_projection"
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["prior_plan_sha256"] == PLAN_SHA256
            and value["parent_sha256"] == {name: digest for name, (_, digest) in PARENTS.items()}
            and value["parameters"] == PARAMETERS
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[name] is expected for name, expected in FLAGS.items()))


def _validate_aggregate(value: object, protocol_sha: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "combined_cohort_support", *FLAGS})
    require(value["schema"] == SCHEMA + "-aggregate"
            and value["status"] == "source_qualification_completed"
            and value["protocol_sha256"] == protocol_sha
            and type(value["combined_cohort_support"]) is bool
            and all(value[name] is expected for name, expected in FLAGS.items()))


def _failed(out: Path, phase: str, error: BaseException) -> None:
    if out.is_dir() and not (out / "completed.json").exists() and not (out / "failure.json").exists():
        kind = type(error).__name__
        _write(out / "failure.json", {"status": "closed_technical_failure",
                                      "phase": phase if phase in PHASES else "authentication",
                                      "error_class": kind if kind in ERROR_CLASSES else "other", **FLAGS})


def run_after_main_review() -> dict:
    """Run one two-pass source check under the caller's lock."""
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        tables, receipt, support, protocol = _preflight()
        _validate_protocol(protocol)
        phase = "protocol"
        _write(OUT / "protocol.json", protocol)
        protocol_sha = sha(OUT / "protocol.json")
        phase = "first_projection"
        first = bridge.project(tables, support)
        next_tables, next_receipt, next_support, next_protocol = _preflight()
        require(next_receipt == receipt and next_tables == tables
                and next_support == support and next_protocol == protocol
                and sha(OUT / "protocol.json") == protocol_sha)
        phase = "independent_projection"
        second = bridge.project(next_tables, next_support)
        require(bridge.private_equal(first, second))
        phase = "post_authentication"
        final_tables, final_receipt, final_support, final_protocol = _preflight()
        require(final_receipt == receipt and final_tables == tables
                and final_support == support and final_protocol == protocol
                and sha(OUT / "protocol.json") == protocol_sha)
        aggregate = {"schema": SCHEMA + "-aggregate",
                     "status": "source_qualification_completed",
                     "protocol_sha256": protocol_sha,
                     "combined_cohort_support": first.combined_support, **FLAGS}
        _validate_aggregate(aggregate, protocol_sha)
        _write(OUT / "aggregate.json", aggregate)
        manifest = {"schema": SCHEMA + "-manifest",
                    "protocol_sha256": protocol_sha,
                    "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
        _write(OUT / "manifest.json", manifest)
        phase = "terminal"
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "authenticated_completed",
            "manifest_sha256": sha(OUT / "manifest.json"), **manifest})
        return aggregate
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failed(OUT, phase, error)
        raise ValueError(ERROR) from None


def audit_receipts() -> dict:
    """Audit only the four saved D85 source record files, never source rows."""
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        require(OUT.is_dir() and not OUT.is_symlink()
                and {path.name for path in OUT.iterdir()}
                    == {"protocol.json", "aggregate.json", "manifest.json", "completed.json"})
        protocol = _read(OUT / "protocol.json")
        _validate_protocol(protocol)
        require(CONTRACT.is_file() and not CONTRACT.is_symlink()
                and PLAN.is_file() and not PLAN.is_symlink()
                and sha(CONTRACT) == CONTRACT_SHA256 and sha(PLAN) == PLAN_SHA256
                and protocol["code_sha256"] == _code_hashes()
                and protocol["parent_sha256"] == _parent_hashes())
        protocol_sha = sha(OUT / "protocol.json")
        aggregate = _read(OUT / "aggregate.json")
        _validate_aggregate(aggregate, protocol_sha)
        manifest = _read(OUT / "manifest.json")
        expected_manifest = {"schema": SCHEMA + "-manifest",
                             "protocol_sha256": protocol_sha,
                             "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
        require(manifest == expected_manifest)
        completed = _read(OUT / "completed.json")
        require(completed == {"schema": SCHEMA + "-completed",
                              "status": "authenticated_completed",
                              "manifest_sha256": sha(OUT / "manifest.json"), **manifest})
        result = {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": protocol_sha,
                  "aggregate_sha256": sha(OUT / "aggregate.json"),
                  "manifest_sha256": sha(OUT / "manifest.json"),
                  "completed_sha256": sha(OUT / "completed.json"),
                  "source_files_reopened": False, **FLAGS}
        _write(AUDIT / "audit.json", result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        if not (AUDIT / "audit.json").exists() and not (AUDIT / "failure.json").exists():
            _write(AUDIT / "failure.json", {"status": "closed_receipt_audit_failure",
                                            "source_files_reopened": False, **FLAGS})
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    with quiet():
        try:
            with LOCK.open("a") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with threadpool_limits(limits=2):
                    if args.audit_receipts:
                        audit_receipts()
                        status = "saved_byte_audit_passed"
                    else:
                        run_after_main_review()
                        status = "source_qualification_completed"
                    ok = True
        except Exception:
            status = "closed_receipt_audit_failure" if args.audit_receipts else "closed_technical_failure"
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
