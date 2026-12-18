"""D102 reader, version 2, with corrected physical record framing.

The V1 projection, selected columns, units, eligibility and support rules are
reused unchanged. Only the physical record bounds and the source record schema
change here. This module does no downloading, model loading or effect work.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import bran_repeat_ogtt_source_d102 as _v1


ERROR = "bran_repeat_ogtt_source_d102_v2_invalid"
SCHEMA = "bran-repeat-ogtt-source-d102-v2"
FRAMING_ADDENDUM_SHA256 = (
    "09a15a31a0baf52b5349dc67fafc9e6e9108767eaa69f2592e22addb5ab9c5b0"
)
SOURCE_CONTRACT_SHA256 = (
    "ff3df360ae070e3836ca753526fabdb84e9700c4b0064c4d9f561533c3ea65cc"
)
EFFECT_CONTRACT_SHA256 = (
    "fc44982651c7f3119640f7864f6e827927d174b865e5a6eef67137e2c46bca7b"
)
TABLES = _v1.TABLES
ALL_KEYS = _v1.ALL_KEYS
COLUMNS = _v1.COLUMNS
TABLE_COLUMNS = _v1.TABLE_COLUMNS
SOURCE_TABLES = _v1.SOURCE_TABLES
SOURCE_COLUMNS = _v1.SOURCE_COLUMNS
LAB_COLUMNS = _v1.LAB_COLUMNS
EXAM_COLUMNS = _v1.EXAM_COLUMNS
ADULT_COLUMNS = _v1.ADULT_COLUMNS
LABSE_COLUMNS = _v1.LABSE_COLUMNS
FIELD_SPECS = _v1.FIELD_SPECS
FIELDS = _v1.FIELDS
ADMITTED_FIELDS = _v1.ADMITTED_FIELDS
EXCLUDED_FIELDS = _v1.EXCLUDED_FIELDS
UNIT_BINDING_SHA256 = _v1.UNIT_BINDING_SHA256
MAX_FILE_BYTES = _v1.MAX_FILE_BYTES

RECORD_MIN_WIDTH = MappingProxyType({
    kind: max(spec.end for spec in FIELD_SPECS[kind].values())
    for kind in TABLES
})
RECORD_MAX_WIDTH = _v1.CONTENT_WIDTH
PHYSICAL_BOUNDS = MappingProxyType({
    kind: (RECORD_MIN_WIDTH[kind], RECORD_MAX_WIDTH[kind])
    for kind in TABLES
})
# These aliases give the acquisition runner the physical record framing
# while keeping the V1 CONTENT_WIDTH name.
CONTENT_WIDTH = RECORD_MAX_WIDTH
LAYOUT_SHA256 = _v1.LAYOUT_SHA256

_metadata = dict(_v1.SOURCE_SCHEMA_METADATA)
_metadata.update({
    "schema": SCHEMA,
    "parent_schema": _v1.SCHEMA,
    "parent_source_schema_sha256": _v1.SOURCE_SCHEMA_SHA256,
    "source_contract_sha256": SOURCE_CONTRACT_SHA256,
    "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
    "framing_addendum_sha256": FRAMING_ADDENDUM_SHA256,
    "physical_record_bounds": {
        kind: [int(bounds[0]), int(bounds[1])]
        for kind, bounds in PHYSICAL_BOUNDS.items()
    },
})
SOURCE_SCHEMA_METADATA = MappingProxyType(_metadata)
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(dict(SOURCE_SCHEMA_METADATA), sort_keys=True,
               separators=(",", ":"), allow_nan=False).encode("ascii")
).hexdigest()

PrivateRepeatOgttSourceD102 = _v1.PrivateRepeatOgttSourceD102


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _strip_record(raw: bytes, kind: str) -> bytes:
    _require(type(raw) is bytes and kind in TABLES)
    if raw.endswith(b"\r\n"):
        content = raw[:-2]
    elif raw.endswith(b"\n"):
        content = raw[:-1]
    else:
        content = raw
    minimum, maximum = PHYSICAL_BOUNDS[kind]
    _require(minimum <= len(content) <= maximum)
    _require(content.isascii()
             and all(32 <= byte <= 126 for byte in content))
    return content


def read_fixed_width(path: str | Path, kind: str) -> tuple[dict, ...]:
    """Read selected fields from a physically bounded synthetic or local file."""
    try:
        _require(kind in TABLES)
        source_path = Path(path)
        _require(source_path.is_file())
        _require(source_path.stat().st_size <= MAX_FILE_BYTES)
        specs = FIELD_SPECS[kind]
        rows = []
        with source_path.open("rb") as handle:
            for raw in handle:
                content = _strip_record(raw, kind)
                rows.append({
                    name: _v1._numeric_token(content[spec.start - 1:spec.end], spec)
                    for name, spec in specs.items()
                })
        return tuple(rows)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _report(supported: bool) -> dict:
    return {
        "schema": SCHEMA,
        "status": "supported_source_only" if supported else "unsupported_source",
        "combined_support": bool(supported),
        "source_schema_sha256": SOURCE_SCHEMA_SHA256,
        "unit_binding_sha256": UNIT_BINDING_SHA256,
        "parent_source_schema_sha256": _v1.SOURCE_SCHEMA_SHA256,
        "source_contract_sha256": SOURCE_CONTRACT_SHA256,
        "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
        "framing_addendum_sha256": FRAMING_ADDENDUM_SHA256,
        "physical_record_bounds": {
            kind: [int(bounds[0]), int(bounds[1])]
            for kind, bounds in PHYSICAL_BOUNDS.items()
        },
        "clinical_analysis_performed": False,
        "patient_content_emitted": False,
        "counts_disclosed": False,
        "effects_computed": False,
        "encoder_loaded": False,
        "population_inference_permitted": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def validate_report(report: object) -> None:
    try:
        _require(type(report) is dict and set(report) == set(_REPORT_KEYS))
        _require(report["schema"] == SCHEMA)
        _require(report["source_schema_sha256"] == SOURCE_SCHEMA_SHA256)
        _require(report["unit_binding_sha256"] == UNIT_BINDING_SHA256)
        _require(report["parent_source_schema_sha256"] == _v1.SOURCE_SCHEMA_SHA256)
        _require(report["source_contract_sha256"] == SOURCE_CONTRACT_SHA256)
        _require(report["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256)
        _require(report["framing_addendum_sha256"] == FRAMING_ADDENDUM_SHA256)
        expected_bounds = {
            kind: [int(bounds[0]), int(bounds[1])]
            for kind, bounds in PHYSICAL_BOUNDS.items()
        }
        _require(report["physical_record_bounds"] == expected_bounds)
        _require(type(report["combined_support"]) is bool)
        _require(report["status"] == (
            "supported_source_only" if report["combined_support"]
            else "unsupported_source"))
        for key in ("clinical_analysis_performed", "patient_content_emitted",
                    "counts_disclosed", "effects_computed", "encoder_loaded",
                    "population_inference_permitted"):
            _require(type(report[key]) is bool and report[key] is False)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_aggregate = validate_report


def _rebind_private(value: PrivateRepeatOgttSourceD102):
    _require(type(value) is PrivateRepeatOgttSourceD102)
    return replace(value, schema=SCHEMA, source_schema_sha256=SOURCE_SCHEMA_SHA256)


def project_sources(tables: Mapping):
    try:
        _report_v1, private_v1 = _v1.project_sources(tables)
        private = _rebind_private(private_v1)
        return _report(private.combined_support), private
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_sources
build = project_sources
qualify_sources = project_sources


def private_equal(left: object, right: object) -> bool:
    return _v1.private_equal(left, right)


def aggregate_support(value: PrivateRepeatOgttSourceD102 | Mapping) -> dict:
    try:
        if type(value) is PrivateRepeatOgttSourceD102:
            result = _report(value.combined_support)
        else:
            result = dict(value)
        validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateRepeatOgttSourceD102) -> Mapping[str, object]:
    return _v1.effect_arrays(value)


__all__ = [
    "SCHEMA", "TABLES", "ALL_KEYS", "COLUMNS", "SOURCE_TABLES",
    "SOURCE_COLUMNS", "TABLE_COLUMNS", "LAB_COLUMNS", "EXAM_COLUMNS", "ADULT_COLUMNS",
    "LABSE_COLUMNS", "CONTENT_WIDTH", "RECORD_MIN_WIDTH", "RECORD_MAX_WIDTH",
    "PHYSICAL_BOUNDS", "LAYOUT_SHA256", "FIELD_SPECS", "FIELDS",
    "ADMITTED_FIELDS", "EXCLUDED_FIELDS", "UNIT_BINDING_SHA256",
    "FRAMING_ADDENDUM_SHA256", "SOURCE_CONTRACT_SHA256", "EFFECT_CONTRACT_SHA256",
    "SOURCE_SCHEMA_SHA256", "SOURCE_SCHEMA_METADATA",
    "read_fixed_width", "project_sources", "project", "build", "qualify_sources",
    "PrivateRepeatOgttSourceD102", "private_equal", "aggregate_support",
    "validate_report", "validate_aggregate", "effect_arrays", "ERROR",
]
