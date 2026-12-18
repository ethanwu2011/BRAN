"""Protocol and file-snapshot hashes for the D17 CGM source check.

The protocol holds hashes and rules only, with no counts or participant identifiers.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

import bran_cgm_orthogonal_diagnostic_d13 as diagnostic
import bran_independent_phenotype_preflight_v1 as raw


SCHEMA = "bran-cgm-current-snapshot-d17-v1"
ERROR = "bran_cgm_snapshot_d17_contract_failed"
SOURCE_RELATIVE = Path("wearable_blood_glucose/continuous_glucose_monitoring/dexcom_g6")
MAX_FILES = raw.io.PARAMETERS["cgm_max_file_bytes"]
FLAGS = {
    "patient_files_or_ids_emitted": False,
    "values_times_or_per_person_reasons_emitted": False,
    "clinical_effect_computed": False,
    "target_values_computed": False,
    "models_fitted": 0,
    "historical_d13_failure_modified": False,
}


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file_digest(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    return _sha(path)


def _component_snapshot(protocol: dict, ids: tuple[str, ...]) -> tuple[list[Path | None], dict[str, str]]:
    """Hash file presence, contents and stat metadata separately, in participant order."""
    root = Path(protocol["data_roots"]["dataset_root"])
    directory = root / SOURCE_RELATIVE
    presence = hashlib.sha256(b"bran-d17-presence-v1\0")
    content = hashlib.sha256(b"bran-d17-content-v1\0")
    metadata = hashlib.sha256(b"bran-d17-metadata-v1\0")
    paths: list[Path | None] = []
    for person_id in ids:
        require(type(person_id) is str and person_id.isascii() and person_id.isdecimal()
                and (person_id == "0" or not person_id.startswith("0")))
        path = directory / person_id / (person_id + "_DEX.json")
        require(path.resolve().is_relative_to(directory.resolve()))
        token = person_id.encode("ascii") + b"\0"
        presence.update(token)
        if not path.exists():
            require(not path.is_symlink())
            presence.update(b"absent\0")
            content.update(token + b"absent\0")
            metadata.update(token + b"absent\0")
            paths.append(None)
            continue
        require(path.is_file() and not path.is_symlink())
        before = path.stat()
        stat_signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        file_sha = _sha(path)
        after = path.stat()
        require(stat_signature == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns))
        presence.update(b"present\0")
        content.update(token + file_sha.encode("ascii") + b"\0")
        metadata.update(token + json.dumps(stat_signature, separators=(",", ":")).encode("ascii") + b"\0")
        paths.append(path if before.st_size <= MAX_FILES else None)
    components = {
        "presence_sha256": presence.hexdigest(),
        "content_sha256": content.hexdigest(),
        "metadata_sha256": metadata.hexdigest(),
    }
    joint = hashlib.sha256(b"bran-d17-current-joint-v1\0" + json.dumps(
        components, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
    return paths, {**components, "current_joint_sha256": joint}


def _manifest_measurement(protocol: dict) -> tuple[str, str | None]:
    data_root = Path(protocol["data_roots"]["dataset_root"])
    manifest = _regular_file_digest(data_root / "wearable_blood_glucose/manifest.tsv")
    measurement = raw._measurement_binding(protocol)
    return manifest, measurement


def _validate_components(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "presence_sha256", "content_sha256", "metadata_sha256", "current_joint_sha256"})
    require(all(raw.valid_sha(item) for item in value.values()))


def make_protocol(history: dict, ids: tuple[str, ...], components: dict,
                  code_hashes: dict[str, str]) -> dict:
    """Build the D17 protocol from the D13 history and the file and code hashes."""
    _validate_components(components)
    require(diagnostic.SOURCE_LAYOUT == raw.io.PARAMETERS["cgm_layout"])
    manifest, measurement = _manifest_measurement(history["upstream"])
    require(manifest == history["old_d13"]["cgm_manifest_sha256"])
    require(measurement == history["old_d13"]["measurement_sha256"])
    return {
        "schema": SCHEMA,
        "status": "frozen_before_projection",
        "historical_d13_protocol_sha256": history["d13_protocol_sha256"],
        "historical_d13_failure_sha256": history["d13_failure_sha256"],
        "upstream_protocol_sha256": history["upstream_protocol_sha256"],
        "upstream_success_sha256": history["upstream_success_sha256"],
        "historical_d13_joint_sha256": history["old_d13"]["raw_cgm_joint_snapshot_sha256"],
        "source_hashes": history["old_d13"]["source_hashes"],
        "support_receipt_sha256": history["old_d13"]["support_receipt_sha256"],
        "fold_hashes": {"outer": history["old_d13"]["outer_fold_sha256"],
                        "inner": history["old_d13"]["inner_fold_sha256"]},
        "canonical_population": history["old_d13"]["canonical_population"],
        "label_use": history["old_d13"]["label_use"],
        "cgm_manifest_sha256": manifest,
        "measurement_sha256": measurement,
        "canonical_population_binding": "authenticated_original_participants_and_folds",
        "reader": "unchanged_d13_diagnose_and_scan_file",
        "support_report": "unchanged_d13_support_report",
        "coverage_rule": "existing_first_ten_days_2016_occupied_five_minute_slots",
        "component_bindings": components,
        "code_sha256": code_hashes,
        "privacy": FLAGS,
    }
