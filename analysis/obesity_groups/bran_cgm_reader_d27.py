"""D27 reader that passes the D17 snapshot to the D22 CGM summaries.

This reader keeps the D13 point-time and glucose semantics. It accepts no new
schema aliases and changes no source check.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import io
import json
from pathlib import Path
from typing import Callable

import bran_cgm_clinical_ready_d22 as metrics
import bran_cgm_orthogonal_diagnostic_d13 as d13_source
import bran_cgm_snapshot_d17 as d17
import run_bran_cgm_orthogonal_diagnostic_d13 as d13_runner
import run_bran_cgm_snapshot_d17 as d17_runner


SCHEMA = "bran-cgm-reader-d27-v1"
ERROR = "bran_cgm_reader_d27_contract_failed"
SOURCE_READOUT = {
    "timestamp_path": "body.cgm[].effective_time_frame.time_interval.start_date_time",
    "point_interval_rule": "start_date_time_equals_end_date_time",
    "value_path": "body.cgm[].blood_glucose.value",
    "unit_path": "body.cgm[].blood_glucose.unit",
    "event_type": "EGV",
    "unit": "mg/dL",
    "value_rule": "positive_finite_numeric",
    "timezone_rule": "explicit_offset_normalized_to_utc_by_original_d13_parser",
    "duplicate_rule": "same_timestamp_values_must_agree",
    "window_and_coverage": "delegated_to_d22_with_original_d13_gate_required",
    "creation_time_used": False,
}


class CGMReaderD27Error(ValueError):
    """D27 reader failure with no data in its message."""


@dataclass(frozen=True, slots=True, repr=False)
class LocalCGMProjection:
    """Private in-memory projection. Do not serialize or log this object."""

    schema: str
    d17_joint_sha256: str
    metrics_by_person: dict[str, metrics.LocalCGMMetrics]

    def __repr__(self) -> str:
        return "<LocalCGMProjection withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _fail() -> None:
    raise CGMReaderD27Error(ERROR) from None


def extract_validated_points(text: str, expected_id: str) -> tuple[tuple[datetime, float], ...]:
    """Return internal UTC point pairs only when the unchanged D13 check passes."""
    if type(text) is not str or type(expected_id) is not str:
        _fail()
    try:
        flags = d13_source.diagnose(io.StringIO(text), expected_id)
        if not flags or not all(flags):
            _fail()
        obj = json.loads(text, object_pairs_hook=d13_source.old._unique_object,
                         parse_constant=lambda _value: None)
        records = obj["body"]["cgm"]
        points: list[tuple[datetime, float]] = []
        for record in records:
            if type(record) is not dict or type(record.get("event_type")) is not str:
                _fail()
            if record["event_type"] != "EGV":
                continue
            interval = record["effective_time_frame"]["time_interval"]
            start = d13_source.old._time(interval["start_date_time"])
            end = d13_source.old._time(interval["end_date_time"])
            glucose = record["blood_glucose"]
            value = d13_source.old._number(glucose["value"])
            if start != end or glucose["unit"] != "mg/dL" or value is None or value <= 0:
                _fail()
            points.append((start, value))
        if not points or len(points) > d13_source.old.PARAMETERS["cgm_max_records"]:
            _fail()
        return tuple(points)
    except Exception:
        _fail()


def project_bound_files(
    paths: list[Path | None],
    canonical_ids: tuple[str, ...],
    *,
    source_directory: Path,
    d17_status: str,
    expected_components: dict[str, str],
    snapshot_probe: Callable[[], dict[str, str]],
    scan_file: Callable[[Path, str, bool], tuple[bool, ...]] = d13_runner._scan_file,
) -> LocalCGMProjection:
    """Project already-bound paths, rejecting any D17 status or digest drift."""
    if d17_status != "authenticated_completed":
        _fail()
    if (type(paths) is not list or not isinstance(source_directory, Path)
            or type(canonical_ids) is not tuple or len(paths) != len(canonical_ids)
            or len(set(canonical_ids)) != len(canonical_ids)
            or any(type(person_id) is not str or not person_id.isascii()
                   or not person_id.isdecimal()
                   or (person_id != "0" and person_id.startswith("0"))
                   for person_id in canonical_ids)):
        _fail()
    try:
        d17._validate_components(expected_components)
        if snapshot_probe() != expected_components:
            _fail()
        projected: dict[str, metrics.LocalCGMMetrics] = {}
        for person_id, path in zip(canonical_ids, paths, strict=True):
            if path is None:
                continue
            if not isinstance(path, Path) or path.is_symlink() or not path.is_file():
                _fail()
            expected_path = source_directory / person_id / (person_id + "_DEX.json")
            if (path != expected_path
                    or not path.resolve().is_relative_to(source_directory.resolve())):
                _fail()
            if not path.stat().st_size <= d13_source.SOURCE_MAX_FILE_BYTES:
                continue
            flags = scan_file(path, person_id, False)
            if not flags or not all(flags):
                continue
            text = path.read_text(encoding="utf-8")
            points = extract_validated_points(text, person_id)
            projected[person_id] = metrics.derive_metrics(points, original_gate_passed=True)
        if snapshot_probe() != expected_components:
            _fail()
        joint = expected_components["current_joint_sha256"]
        return LocalCGMProjection(SCHEMA, joint, projected)
    except Exception:
        _fail()


def project_qualified_snapshot(root: Path = d17_runner.ROOT) -> LocalCGMProjection:
    """Use only the successfully audited D17 current snapshot and protocol."""
    try:
        root = Path(root)
        if root != d17_runner.ROOT:
            _fail()
        if d17_runner.audit_receipts(root).get("status") != "authenticated_completed":
            _fail()
        protocol, history = d17_runner._frozen(root)
        ids, _outer, _memberships = d17_runner._context(root, history["upstream"])
        paths, before = d17._component_snapshot(history["upstream"], ids)
        if before != protocol["component_bindings"]:
            _fail()
        reader_sha = d13_runner._sha(Path(__file__))

        def probe() -> dict[str, str]:
            _unused, current = d17._component_snapshot(history["upstream"], ids)
            return current

        projection = project_bound_files(
            paths, ids,
            source_directory=Path(history["upstream"]["data_roots"]["dataset_root"]) / d17.SOURCE_RELATIVE,
            d17_status="authenticated_completed",
            expected_components=protocol["component_bindings"], snapshot_probe=probe,
        )
        again, again_history = d17_runner._frozen(root)
        if (again != protocol or again_history != history
                or d13_runner._sha(Path(__file__)) != reader_sha
                or d17_runner.audit_receipts(root).get("status") != "authenticated_completed"):
            _fail()
        return projection
    except Exception:
        _fail()
