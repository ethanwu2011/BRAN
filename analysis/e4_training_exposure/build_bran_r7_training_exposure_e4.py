"""Aggregate-only table of R7 fold-0 training exposure.

The only input is the output of the R7 v2 auditor. This module reads its JSON
run records, selects the saved fold-0 ``exposure`` object and writes a table
of aggregate counts. It never loads checkpoint weights or calls a source
reader. The auditor checks the checkpoint hashes. Folds are never summed and
counts are never derived from a directory listing.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import audit_bran_robust_clinical_r7_v2 as r7_audit
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "BRAN_R7_TRAINING_EXPOSURE_E4_2026-09-25"
DESIGN = ROOT / "BRAN_R7_TRAINING_EXPOSURE_E4_DESIGN.md"
COVERAGE_DOC = ROOT / "BRAN_EIGHT_HOUR_ADDENDUM_2026-09-22" / "source_coverage_c1_v2" / "SOURCE_COVERAGE_ADDENDUM.md"
COVERAGE_VALIDATOR = ROOT / "audit_bran_v5_pool_coverage_c1.py"
CODE_FILES = (
    "BRAN_R7_TRAINING_EXPOSURE_E4_DESIGN.md",
    "build_bran_r7_training_exposure_e4.py",
    "test_build_bran_r7_training_exposure_e4.py",
    "audit_bran_robust_clinical_r7_v2.py",
    "run_bran_robust_clinical_r7.py",
    "bran_multisource_fit_v2.py",
    "audit_bran_v5_pool_coverage_c1.py",
)
OUTPUT_NAMES = (
    "protocol.json", "aggregate_table.json", "RESULTS.md", "manifest.json", "completed.json",
)
FAILURE_NAME = "failure.json"
REJECTED_NAME = "rejected_completed.json"
STAGE = "R7_continuation_fold0"
ERROR = "build_bran_r7_training_exposure_e4_contract_failed"
FIT_RECEIPT_KEYS = {"protocol_sha256", "aggregate_sha256", "terminal_sha256"}
COUNT_KEYS = {
    "source_local_people_lower_bound_20",
    "unique_examples_lower_bound_20",
    "unique_observed_measurements_lower_bound_20",
    "unique_retinal_images_lower_bound_20",
    "paired_people_lower_bound_20",
    "unique_observed_clinical_measurements_lower_bound_20",
    "pooled_retinal_inputs_lower_bound_20",
    "pooled_vectors_not_counted_as_individual_images",
}
ROLE_FIELDS = {
    "clinical-only": {
        "source_local_people_lower_bound_20",
        "unique_examples_lower_bound_20",
        "unique_observed_measurements_lower_bound_20",
    },
    "retinal-only": {
        "source_local_people_lower_bound_20",
        "unique_examples_lower_bound_20",
        "unique_retinal_images_lower_bound_20",
    },
    "paired": {
        "paired_people_lower_bound_20",
        "unique_observed_clinical_measurements_lower_bound_20",
        "pooled_retinal_inputs_lower_bound_20",
        "pooled_vectors_not_counted_as_individual_images",
    },
}
PATIENT_FLAGS = {
    "patient_level_output_emitted": False,
    "no_inference_or_fitting": True,
    "source_inventory_used": False,
    "fold_exposures_must_not_be_summed": True,
    "cumulative_union_reported": False,
}


def _fail() -> None:
    raise ValueError(ERROR) from None


def _require(condition: bool) -> None:
    if not condition:
        _fail()


def _hash(path: Path) -> str:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_hash(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _object_hash(value: object) -> str:
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    except (TypeError, ValueError):
        _fail()
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict:
    _require(path.is_file() and not path.is_symlink())
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail()
    _require(type(value) is dict)
    return value


def _write_json(path: Path, value: dict) -> None:
    _require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _write_text(path: Path, value: str) -> None:
    _require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _lower_bound(value: object) -> None:
    _require(value is None or (
        type(value) is int and not isinstance(value, bool) and value >= 20 and value % 20 == 0))


def _source_role(source: str) -> str:
    if source == "aireadi":
        return "paired"
    if source == "brset":
        return "retinal-only"
    return "clinical-only"


def validate_exposure(exposure: object) -> dict:
    """Validate the exact shape of the exposure record."""

    _require(type(exposure) is dict and set(exposure) == {
        "per_source", "global_unique_people", "cross_source_identity_resolved",
        "fold_exposures_must_not_be_summed",
    })
    _require(exposure["global_unique_people"] is None)
    _require(exposure["cross_source_identity_resolved"] is False)
    _require(exposure["fold_exposures_must_not_be_summed"] is True)
    expected_sources = set(r7_audit.TRAINING)
    per_source = exposure["per_source"]
    _require(type(per_source) is dict and set(per_source) == expected_sources)
    for source, item in per_source.items():
        _require(type(source) is str and type(item) is dict)
        role = _source_role(source)
        _require(set(item) == ROLE_FIELDS[role])
        for key, value in item.items():
            if key == "pooled_vectors_not_counted_as_individual_images":
                _require(value is True and type(value) is bool)
            else:
                _lower_bound(value)
        people_key = ("paired_people_lower_bound_20" if role == "paired"
                      else "source_local_people_lower_bound_20")
        people = item[people_key]
        count_values = [value for key, value in item.items()
                        if key != "pooled_vectors_not_counted_as_individual_images"]
        if people is None:
            _require(all(value is None for value in count_values))
        if role in {"clinical-only", "retinal-only"}:
            examples = item["unique_examples_lower_bound_20"]
            _require((people is None and examples is None) or
                     (people is not None and examples is not None))
    return exposure


def _fit_result(result: object) -> tuple[dict, dict, dict, dict]:
    _require(type(result) is tuple and len(result) == 4)
    protocol, aggregate, items, receipt = result
    _require(type(protocol) is dict and type(aggregate) is dict
             and type(items) is dict and type(receipt) is dict)
    _require(protocol.get("schema") == "bran-robust-clinical-r7-protocol"
             and protocol.get("stage") == "fit"
             and type(protocol.get("source_binding")) is dict)
    _require(aggregate.get("schema") == "bran-robust-clinical-r7-training"
             and aggregate.get("status") == "completed"
             and aggregate.get("stage") == "fit")
    _require(set(receipt) == FIT_RECEIPT_KEYS and all(_is_hash(receipt[key]) for key in receipt))
    component_hashes = aggregate.get("component_sha256")
    expected_names = {f"fold{fold}_R.json" for fold in range(5)}
    _require(type(component_hashes) is dict and set(component_hashes) == expected_names
             and all(_is_hash(value) for value in component_hashes.values()))
    _require(set(items) == {("R", fold) for fold in range(5)})
    outer = protocol["source_binding"].get("outer_fold_sha256")
    inner = protocol["source_binding"].get("inner_fold_sha256")
    _require(_is_hash(outer) and type(inner) in (list, tuple) and len(inner) == 5
             and all(_is_hash(value) for value in inner))
    for fold in range(5):
        item = items[("R", fold)]
        _require(type(item) is dict and item.get("role") == "R" and item.get("fold") == fold)
        binding = item.get("binding")
        _require(type(binding) is dict and binding.get("role") == "R"
                 and binding.get("fold") == fold
                 and _is_hash(item.get("checkpoint_sha256"))
                 and _is_hash(binding.get("outer_fold_sha256"))
                 and _is_hash(binding.get("inner_fold_sha256"))
                 and binding["outer_fold_sha256"] == outer
                 and binding["inner_fold_sha256"] == inner[fold])
    _require(type(items[("R", 0)].get("exposure")) is dict)
    return protocol, aggregate, items, receipt


def _fold_pins(aggregate: dict, items: dict, protocol: dict) -> list[dict]:
    outer = protocol["source_binding"]["outer_fold_sha256"]
    inner = protocol["source_binding"]["inner_fold_sha256"]
    return [{
        "fold": fold,
        "component_sha256": aggregate["component_sha256"][f"fold{fold}_R.json"],
        "checkpoint_sha256": items[("R", fold)]["checkpoint_sha256"],
        "outer_fold_sha256": outer,
        "inner_fold_sha256": inner[fold],
    } for fold in range(5)]


def _rows(exposure: dict) -> list[dict]:
    per_source = exposure["per_source"]
    result = []
    for source in sorted(per_source):
        result.append({
            "source": source,
            "training_role": _source_role(source),
            "stage": STAGE,
            "counts": dict(per_source[source]),
        })
    return result


def _code_hashes() -> dict[str, str]:
    return {name: _hash(ROOT / name) for name in CODE_FILES}


def _protocol(result: tuple, attempt: int) -> dict:
    protocol, aggregate, items, receipt = _fit_result(result)
    exposure = validate_exposure(items[("R", 0)]["exposure"])
    _require(type(attempt) is int and not isinstance(attempt, bool) and 1 <= attempt <= 99)
    return {
        "schema": "bran-r7-training-exposure-e4-protocol",
        "status": "frozen_before_extraction",
        "attempt": attempt,
        "upstream_stage": "fit",
        "upstream_audit_schema": "robust_clinical_r7_v2_audit",
        "design_sha256": _hash(DESIGN),
        "source_coverage_document_sha256": _hash(COVERAGE_DOC),
        "source_coverage_validator_sha256": _hash(COVERAGE_VALIDATOR),
        "code_sha256": _code_hashes(),
        "fit_receipt": dict(receipt),
        "source_binding_sha256": _object_hash(protocol["source_binding"]),
        "source_roles": sorted(exposure["per_source"]),
        "fold_pins": _fold_pins(aggregate, items, protocol),
        **PATIENT_FLAGS,
    }


def validate_protocol(protocol: object, attempt: int) -> None:
    _require(type(protocol) is dict and set(protocol) == {
        "schema", "status", "attempt", "upstream_stage", "upstream_audit_schema",
        "design_sha256", "source_coverage_document_sha256", "source_coverage_validator_sha256",
        "code_sha256", "fit_receipt", "source_binding_sha256", "source_roles", "fold_pins",
        *PATIENT_FLAGS,
    })
    _require(protocol["schema"] == "bran-r7-training-exposure-e4-protocol"
             and protocol["status"] == "frozen_before_extraction"
             and protocol["attempt"] == attempt
             and protocol["upstream_stage"] == "fit"
             and protocol["upstream_audit_schema"] == "robust_clinical_r7_v2_audit")
    for key in ("design_sha256", "source_coverage_document_sha256",
                "source_coverage_validator_sha256", "source_binding_sha256"):
        _require(_is_hash(protocol[key]))
    _require(type(protocol["code_sha256"]) is dict
             and set(protocol["code_sha256"]) == set(CODE_FILES)
             and all(_is_hash(value) for value in protocol["code_sha256"].values()))
    _require(set(protocol["source_roles"]) == set(r7_audit.TRAINING))
    _require(set(protocol["fit_receipt"]) == FIT_RECEIPT_KEYS
             and all(_is_hash(value) for value in protocol["fit_receipt"].values()))
    _validate_fold_pins(protocol["fold_pins"])
    _require(all(protocol[key] is value for key, value in PATIENT_FLAGS.items()))


def _validate_fold_pins(value: object) -> None:
    _require(type(value) is list and len(value) == 5)
    for fold, item in enumerate(value):
        _require(type(item) is dict and set(item) == {
            "fold", "component_sha256", "checkpoint_sha256", "outer_fold_sha256", "inner_fold_sha256",
        } and item["fold"] == fold
                 and all(_is_hash(item[key]) for key in item if key != "fold"))
    _require(len({item["component_sha256"] for item in value}) == 5)


def build_aggregate(result: tuple, protocol: dict, attempt: int) -> dict:
    upstream_protocol, upstream_aggregate, items, receipt = _fit_result(result)
    validate_protocol(protocol, attempt)
    _require(protocol["fit_receipt"] == receipt)
    exposure = validate_exposure(items[("R", 0)]["exposure"])
    rows = _rows(exposure)
    aggregate = {
        "schema": "bran-r7-training-exposure-e4-aggregate",
        "status": "authenticated_completed",
        "attempt": attempt,
        "stage": STAGE,
        "protocol_sha256": _object_hash(protocol),
        "fold0_exposure": exposure,
        "rows": rows,
        "source_roles": {row["source"]: row["training_role"] for row in rows},
        "fit_receipt": dict(receipt),
        "fold_pins": protocol["fold_pins"],
        "global_unique_people": None,
        "cross_source_identity_resolved": False,
        "fold_exposures_must_not_be_summed": True,
        "source_inventory_used": False,
        "cumulative_union_reported": False,
        "no_inference_or_fitting": True,
        "patient_level_output_emitted": False,
    }
    validate_aggregate(aggregate, protocol)
    del upstream_protocol, upstream_aggregate, items, receipt
    return aggregate


def validate_aggregate(aggregate: object, protocol: dict | None = None) -> None:
    expected = {
        "schema", "status", "attempt", "stage", "protocol_sha256", "fold0_exposure", "rows",
        "source_roles", "fit_receipt", "fold_pins", "global_unique_people",
        "cross_source_identity_resolved", "fold_exposures_must_not_be_summed",
        "source_inventory_used", "cumulative_union_reported", "no_inference_or_fitting",
        "patient_level_output_emitted",
    }
    _require(type(aggregate) is dict and set(aggregate) == expected
             and aggregate["schema"] == "bran-r7-training-exposure-e4-aggregate"
             and aggregate["status"] == "authenticated_completed"
             and aggregate["stage"] == STAGE and _is_hash(aggregate["protocol_sha256"])
             and aggregate["global_unique_people"] is None
             and aggregate["cross_source_identity_resolved"] is False
             and aggregate["fold_exposures_must_not_be_summed"] is True
             and aggregate["source_inventory_used"] is False
             and aggregate["cumulative_union_reported"] is False
             and aggregate["no_inference_or_fitting"] is True
             and aggregate["patient_level_output_emitted"] is False)
    _require(type(aggregate["attempt"]) is int and not isinstance(aggregate["attempt"], bool))
    exposure = validate_exposure(aggregate["fold0_exposure"])
    rows = _rows(exposure)
    _require(aggregate["rows"] == rows)
    _require(aggregate["source_roles"] == {row["source"]: row["training_role"] for row in rows})
    _require(set(aggregate["fit_receipt"]) == FIT_RECEIPT_KEYS
             and all(_is_hash(value) for value in aggregate["fit_receipt"].values()))
    _validate_fold_pins(aggregate["fold_pins"])
    if protocol is not None:
        validate_protocol(protocol, aggregate["attempt"])
        _require(aggregate["protocol_sha256"] == _object_hash(protocol)
                 and aggregate["fit_receipt"] == protocol["fit_receipt"]
                 and aggregate["fold_pins"] == protocol["fold_pins"])


def _display(value: object) -> str:
    if value is None:
        return "withheld"
    if value in {"—", "not counted"}:
        return value
    return f"≥{value:,}"


def render_results(aggregate: dict) -> str:
    validate_aggregate(aggregate)
    rows = aggregate["rows"]
    lines = [
        "# R7 continuation training exposure — fold 0",
        "",
        "This is an authenticated, disclosure-safe receipt of people/examples sampled during the R7 continuation fit in fold 0.",
        "It is not a source inventory, a cumulative full-model union, or a count of the earlier retinal-backbone pretraining population.",
        "Fold exposures and source-local counts are not summed; cross-source identity is unresolved.",
        "",
        "| Bound source role | Source | Sampled people | Sampled examples | Observed clinical measurements | Retinal images | Pooled retinal input vectors |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        counts = row["counts"]
        role = row["training_role"]
        if role == "clinical-only":
            people = counts["source_local_people_lower_bound_20"]
            examples = counts["unique_examples_lower_bound_20"]
            measurements = counts["unique_observed_measurements_lower_bound_20"]
            images = vectors = "—"
        elif role == "retinal-only":
            people = counts["source_local_people_lower_bound_20"]
            examples = counts["unique_examples_lower_bound_20"]
            measurements = "—"
            images = counts["unique_retinal_images_lower_bound_20"]
            vectors = "—"
        else:
            people = counts["paired_people_lower_bound_20"]
            examples = "—"
            measurements = counts["unique_observed_clinical_measurements_lower_bound_20"]
            images = "not counted"
            vectors = counts["pooled_retinal_inputs_lower_bound_20"]
        lines.append("| {role} | {source} | {people} | {examples} | {measurements} | {images} | {vectors} |".format(
            role=role, source=row["source"], people=_display(people), examples=_display(examples),
            measurements=_display(measurements), images=_display(images) if images != "—" and images != "not counted" else images,
            vectors=_display(vectors) if vectors != "—" else vectors))
    lines.extend([
        "",
        "Counts are lower bounds rounded down to multiples of 20; withheld values are suppressed, not zero.",
        "The paired pooled-vector column is not a count of fundus images or eyes.",
        "These are R7 continuation exposure counts only. They do not establish efficacy, external validation, a new subtype, or treatment benefit.",
        "",
    ])
    return "\n".join(lines)


def _manifest(protocol: dict, aggregate: dict, results: str, out: Path) -> dict:
    return {
        "schema": "bran-r7-training-exposure-e4-manifest",
        "status": "authenticated_completed",
        "protocol_sha256": _hash(out / "protocol.json"),
        "aggregate_table_sha256": _hash(out / "aggregate_table.json"),
        "results_sha256": _hash(out / "RESULTS.md"),
        "design_sha256": protocol["design_sha256"],
        "source_coverage_document_sha256": protocol["source_coverage_document_sha256"],
        "source_coverage_validator_sha256": protocol["source_coverage_validator_sha256"],
        "code_sha256": protocol["code_sha256"],
        "source_binding_sha256": protocol["source_binding_sha256"],
        "fit_receipt": protocol["fit_receipt"],
        "fold_pins": protocol["fold_pins"],
        "output_files": ["protocol.json", "aggregate_table.json", "RESULTS.md", "manifest.json", "completed.json"],
        **PATIENT_FLAGS,
    }


def validate_manifest(manifest: object, protocol: dict, out: Path) -> None:
    expected = {
        "schema", "status", "protocol_sha256", "aggregate_table_sha256", "results_sha256",
        "design_sha256", "source_coverage_document_sha256", "source_coverage_validator_sha256",
        "code_sha256", "source_binding_sha256", "fit_receipt", "fold_pins", "output_files",
        *PATIENT_FLAGS,
    }
    _require(type(manifest) is dict and set(manifest) == expected
             and manifest["schema"] == "bran-r7-training-exposure-e4-manifest"
             and manifest["status"] == "authenticated_completed")
    _require(manifest["protocol_sha256"] == _hash(out / "protocol.json")
             and manifest["aggregate_table_sha256"] == _hash(out / "aggregate_table.json")
             and manifest["results_sha256"] == _hash(out / "RESULTS.md"))
    for key in ("design_sha256", "source_coverage_document_sha256",
                "source_coverage_validator_sha256", "source_binding_sha256"):
        _require(manifest[key] == protocol[key])
    _require(manifest["code_sha256"] == protocol["code_sha256"]
             and manifest["fit_receipt"] == protocol["fit_receipt"]
             and manifest["fold_pins"] == protocol["fold_pins"]
             and manifest["output_files"] == list(OUTPUT_NAMES))
    _require(all(manifest[key] is value for key, value in PATIENT_FLAGS.items()))


def _validate_success_terminal(value: object, out: Path) -> None:
    _require(type(value) is dict and set(value) == {
        "status", "protocol_sha256", "aggregate_table_sha256", "results_sha256",
        "manifest_sha256", "patient_level_output_emitted",
    } and value["status"] == "authenticated_completed"
             and value["patient_level_output_emitted"] is False
             and value["protocol_sha256"] == _hash(out / "protocol.json")
             and value["aggregate_table_sha256"] == _hash(out / "aggregate_table.json")
             and value["results_sha256"] == _hash(out / "RESULTS.md")
             and value["manifest_sha256"] == _hash(out / "manifest.json"))


def authenticate_fit(attempt: int = 1) -> tuple[dict, dict, dict, dict]:
    _require(type(attempt) is int and not isinstance(attempt, bool) and 1 <= attempt <= 99)
    return _fit_result(r7_audit.authenticate("fit", attempt))


def _expected_output_files(out: Path) -> None:
    _require(out.is_dir() and not out.is_symlink()
             and {item.name for item in out.iterdir()} == set(OUTPUT_NAMES))
    for item in out.iterdir():
        _require(item.is_file() and not item.is_symlink() and item.stat().st_nlink == 1)


def verify(attempt: int = 1) -> dict:
    """Check the current R7 run records again and compare every saved output."""

    _require(not (OUTPUT_DIR / FAILURE_NAME).exists()
             and not (OUTPUT_DIR / REJECTED_NAME).exists())
    _expected_output_files(OUTPUT_DIR)
    protocol_saved = _read_json(OUTPUT_DIR / "protocol.json")
    aggregate_saved = _read_json(OUTPUT_DIR / "aggregate_table.json")
    manifest_saved = _read_json(OUTPUT_DIR / "manifest.json")
    completed = _read_json(OUTPUT_DIR / "completed.json")
    validate_protocol(protocol_saved, attempt)
    result = authenticate_fit(attempt)
    protocol_expected = _protocol(result, attempt)
    _require(protocol_saved == protocol_expected)
    aggregate_expected = build_aggregate(result, protocol_expected, attempt)
    _require(aggregate_saved == aggregate_expected)
    validate_aggregate(aggregate_saved, protocol_saved)
    results_expected = render_results(aggregate_expected)
    _require((OUTPUT_DIR / "RESULTS.md").read_text() == results_expected)
    manifest_expected = _manifest(protocol_expected, aggregate_expected, results_expected, OUTPUT_DIR)
    _require(manifest_saved == manifest_expected)
    validate_manifest(manifest_saved, protocol_saved, OUTPUT_DIR)
    _validate_success_terminal(completed, OUTPUT_DIR)
    return {"status": "verified", "patient_level_output_emitted": False}


def _write_failure(phase: str) -> None:
    if not OUTPUT_DIR.is_dir() or OUTPUT_DIR.is_symlink():
        return
    completed = OUTPUT_DIR / "completed.json"
    rejected = OUTPUT_DIR / REJECTED_NAME
    if completed.exists() and not rejected.exists():
        os.replace(completed, rejected)
    failure = OUTPUT_DIR / FAILURE_NAME
    if not failure.exists() and not failure.is_symlink():
        _write_json(failure, {
            "schema": "bran-r7-training-exposure-e4-failure",
            "status": "technical_failure",
            "phase": phase,
            "patient_level_output_emitted": False,
        })


def run_once(attempt: int = 1) -> dict:
    """Create the E4 report. Refuses to run if any output already exists."""

    _require(not OUTPUT_DIR.exists() and not OUTPUT_DIR.is_symlink())
    result = authenticate_fit(attempt)
    protocol = _protocol(result, attempt)
    validate_protocol(protocol, attempt)
    aggregate = build_aggregate(result, protocol, attempt)
    results = render_results(aggregate)
    OUTPUT_DIR.mkdir(mode=0o700)
    phase = "output_write"
    try:
        _write_json(OUTPUT_DIR / "protocol.json", protocol)
        _write_json(OUTPUT_DIR / "aggregate_table.json", aggregate)
        _write_text(OUTPUT_DIR / "RESULTS.md", results)
        phase = "post_authentication"
        result_after = authenticate_fit(attempt)
        _require(_protocol(result_after, attempt) == protocol
                 and build_aggregate(result_after, protocol, attempt) == aggregate)
        manifest = _manifest(protocol, aggregate, results, OUTPUT_DIR)
        _write_json(OUTPUT_DIR / "manifest.json", manifest)
        _write_json(OUTPUT_DIR / "completed.json", {
            "status": "authenticated_completed",
            "protocol_sha256": _hash(OUTPUT_DIR / "protocol.json"),
            "aggregate_table_sha256": _hash(OUTPUT_DIR / "aggregate_table.json"),
            "results_sha256": _hash(OUTPUT_DIR / "RESULTS.md"),
            "manifest_sha256": _hash(OUTPUT_DIR / "manifest.json"),
            "patient_level_output_emitted": False,
        })
        phase = "verification"
        return verify(attempt)
    except BaseException:
        _write_failure(phase)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        with quiet():
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = verify(args.attempt) if args.verify else run_once(args.attempt)
        print(json.dumps(result, sort_keys=True))
        return 0
    except BaseException:
        print(json.dumps({"status": "closed_failure", "patient_level_output_emitted": False}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
