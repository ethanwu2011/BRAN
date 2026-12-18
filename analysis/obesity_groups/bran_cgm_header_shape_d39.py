"""Structural diagnostic of the unchanged CGM header source check (D39).

Only fixed Boolean predicates about public field paths leave this module. It
does not detect aliases, normalize headers, infer cadence or accept new formats.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from typing import Iterable

import numpy as np

import bran_cgm_header_diagnostic_d34 as d34
from bran_cgm_added_value_kernel_v1 import _support_flags


SCHEMA = "bran-cgm-header-shape-diagnostic-d39-v1"
ERROR = "bran_cgm_header_shape_d39_contract_failed"
BASE_STAGES = (
    "header_object_shape",
    "canonical_identity",
    "schema_namespace_omh",
    "schema_name_blood_glucose",
    "schema_numeric_version_three",
)
STRUCTURE_STAGES = (
    "body_is_object",
    "body_is_list",
    "header_whitespace_acquisition_rate_key",
)
LOCATIONS = ("header", "root", "body_object")
RATE_STAGES = ("rate_absent", "rate_null", "rate_object", "rate_other")
FIELDS = ("number_of_times", "time_window", "window_value", "window_unit")
FIELD_STAGES = (
    "present", "null", "number", "string", "boolean", "object", "array"
)
STAGES = (
    BASE_STAGES + STRUCTURE_STAGES
    + tuple(f"{location}_{stage}" for location in LOCATIONS for stage in RATE_STAGES)
    + tuple(f"{location}_{field}_{stage}"
            for location in LOCATIONS for field in FIELDS for stage in FIELD_STAGES)
)
POSITION = {name: index for index, name in enumerate(STAGES)}
COHORTS = d34.COHORTS
ROLE_FLAGS = d34.ROLE_FLAGS
CONTRACT = {
    "scope": "header_shape_diagnostic_only",
    "source_gate": "unchanged_D13_D17_D30_D34",
    "schema_and_identity_before_shape": True,
    "locations": LOCATIONS,
    "fixed_fields": ("acquisition_rate", "number_of_times", "time_window", "value", "unit"),
    "body_list_elements_inspected": False,
    "unknown_keys_or_values_exported": False,
    "source_rows_identifiers_or_counts_exported": False,
    "cadence_inferred_from_EGV": False,
    "aliases_or_corrections": False,
    "clinical_admission_or_effect": False,
    "models_fitted": 0,
}


class CGMHeaderD39Error(ValueError):
    """Diagnostic validation failure with no data in its message."""


@dataclass(frozen=True, slots=True, repr=False)
class LocalShapeFlags:
    flags: tuple[bool, ...]

    def __repr__(self) -> str:
        return "<LocalShapeFlags withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _fail() -> None:
    raise CGMHeaderD39Error(ERROR) from None


def _kind(value: object) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) in (int, float):
        return "number"
    if type(value) is str:
        return "string"
    if type(value) is dict:
        return "object"
    return "array"


def _field(flags: list[bool], location: str, field: str,
           container: dict, key: str) -> None:
    if key not in container:
        return
    flags[POSITION[f"{location}_{field}_present"]] = True
    flags[POSITION[f"{location}_{field}_{_kind(container[key])}"]] = True


def _rate(flags: list[bool], location: str, container: dict) -> None:
    if "acquisition_rate" not in container:
        flags[POSITION[f"{location}_rate_absent"]] = True
        return
    rate = container["acquisition_rate"]
    if rate is None:
        flags[POSITION[f"{location}_rate_null"]] = True
        return
    if type(rate) is not dict:
        flags[POSITION[f"{location}_rate_other"]] = True
        return
    flags[POSITION[f"{location}_rate_object"]] = True
    _field(flags, location, "number_of_times", rate, "number_of_times")
    _field(flags, location, "time_window", rate, "time_window")
    window = rate.get("time_window")
    if type(window) is dict:
        _field(flags, location, "window_value", window, "value")
        _field(flags, location, "window_unit", window, "unit")


def classify_header_shape(text: str, expected_person_id: str) -> LocalShapeFlags:
    """Return private fixed Booleans after the original identity and schema checks."""
    if type(text) is not str or type(expected_person_id) is not str:
        _fail()
    if (not expected_person_id.isascii() or not expected_person_id.isdecimal()
            or (expected_person_id != "0" and expected_person_id.startswith("0"))):
        _fail()
    flags = [False] * len(STAGES)
    original = d34.classify_header(text, expected_person_id).flags
    for target, source in zip(BASE_STAGES, d34.ORIGINAL_STAGES[:5]):
        flags[POSITION[target]] = original[d34.POSITION[source]]
    if not all(flags[POSITION[name]] for name in BASE_STAGES):
        return LocalShapeFlags(tuple(flags))
    try:
        root = json.load(io.StringIO(text), object_pairs_hook=d34.d13.old._unique_object,
                         parse_constant=lambda _value: None)
        header = root["header"]
        body = root.get("body")
        flags[POSITION["body_is_object"]] = type(body) is dict
        flags[POSITION["body_is_list"]] = type(body) is list
        flags[POSITION["header_whitespace_acquisition_rate_key"]] = any(
            key != "acquisition_rate" and key.strip() == "acquisition_rate"
            for key in header)
        _rate(flags, "header", header)
        _rate(flags, "root", root)
        if type(body) is dict:
            _rate(flags, "body_object", body)
        return LocalShapeFlags(tuple(flags))
    except Exception:
        return LocalShapeFlags(tuple(False for _ in STAGES))


def _valid_private(item: LocalShapeFlags) -> bool:
    if (type(item) is not LocalShapeFlags or type(item.flags) is not tuple
            or len(item.flags) != len(STAGES)
            or any(type(flag) is not bool for flag in item.flags)):
        return False
    flags = item.flags
    if (flags[POSITION["canonical_identity"]]
            and not flags[POSITION["header_object_shape"]]):
        return False
    if (any(flags[POSITION[name]] for name in BASE_STAGES[2:])
            and not flags[POSITION["canonical_identity"]]):
        return False
    shape = all(flags[POSITION[name]] for name in BASE_STAGES)
    if not shape:
        return not any(flags[POSITION[name]] for name in STAGES[len(BASE_STAGES):])
    if flags[POSITION["body_is_object"]] and flags[POSITION["body_is_list"]]:
        return False
    for location in LOCATIONS:
        states = [flags[POSITION[f"{location}_{name}"]] for name in RATE_STAGES]
        if sum(states) != (1 if location != "body_object" or flags[POSITION["body_is_object"]] else 0):
            return False
        is_object = flags[POSITION[f"{location}_rate_object"]]
        for field in FIELDS:
            present = flags[POSITION[f"{location}_{field}_present"]]
            types = [flags[POSITION[f"{location}_{field}_{name}"]]
                     for name in FIELD_STAGES[1:]]
            if sum(types) != int(present) or (present and not is_object):
                return False
            if field.startswith("window_") and present:
                if not flags[POSITION[f"{location}_time_window_object"]]:
                    return False
    return True


def private_equal(left: LocalShapeFlags, right: LocalShapeFlags) -> bool:
    """Compare complete private projections without stringifying them."""
    if not _valid_private(left) or not _valid_private(right):
        _fail()
    return left.flags == right.flags


def aggregate_support(private_flags: Iterable[LocalShapeFlags],
                      memberships: dict[str, np.ndarray], outer: np.ndarray) -> dict:
    """Return only original-role support Booleans for fixed shape predicates."""
    try:
        rows = tuple(private_flags)
        n = len(rows)
        if (n == 0 or type(outer) is not np.ndarray or outer.shape != (n,)
                or outer.dtype.kind not in "iu" or set(outer.tolist()) != set(range(5))
                or type(memberships) is not dict or set(memberships) != set(COHORTS)
                or any(not _valid_private(item) for item in rows)
                or any(type(mask) is not np.ndarray or mask.shape != (n,)
                       or mask.dtype != np.dtype(bool) for mask in memberships.values())):
            _fail()
        matrix = np.asarray([item.flags for item in rows], dtype=bool)
        report = {
            "schema": SCHEMA,
            "status": "closed_header_shape_diagnostic_only",
            "support": {
                cohort: {
                    stage: _support_flags(memberships[cohort] & matrix[:, column], outer)
                    for column, stage in enumerate(STAGES)
                }
                for cohort in COHORTS
            },
            "source_strings_rows_identifiers_or_counts_emitted": False,
            "original_gate_changed": False,
            "clinical_admission": False,
            "models_fitted": 0,
        }
        validate_report(report)
        return report
    except Exception:
        _fail()


def validate_report(value: dict) -> None:
    if (type(value) is not dict or set(value) != {
            "schema", "status", "support", "source_strings_rows_identifiers_or_counts_emitted",
            "original_gate_changed", "clinical_admission", "models_fitted"}
            or value["schema"] != SCHEMA
            or value["status"] != "closed_header_shape_diagnostic_only"
            or any(value[key] is not False for key in (
                "source_strings_rows_identifiers_or_counts_emitted",
                "original_gate_changed", "clinical_admission"))
            or type(value["models_fitted"]) is not int or value["models_fitted"] != 0
            or type(value["support"]) is not dict or set(value["support"]) != set(COHORTS)):
        _fail()
    for cohort in COHORTS:
        stages = value["support"][cohort]
        if type(stages) is not dict or set(stages) != set(STAGES):
            _fail()
        for stage in STAGES:
            role = stages[stage]
            if (type(role) is not dict or set(role) != set(ROLE_FLAGS)
                    or any(type(role[name]) is not bool for name in ROLE_FLAGS)):
                _fail()
