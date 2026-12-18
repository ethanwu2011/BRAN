"""Count-free diagnostic of the unchanged D13 CGM header requirements (D34).

This module finds which exact requirement is supported. It does not accept a
different serialization or change the original source check.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import io
import json
import re
from typing import Iterable

import numpy as np

import bran_cgm_orthogonal_diagnostic_d13 as d13
from bran_cgm_added_value_kernel_v1 import _support_flags


SCHEMA = "bran-cgm-header-diagnostic-d34-v1"
ERROR = "bran_cgm_header_diagnostic_d34_contract_failed"
COMPONENTS = (
    "namespace_omh",
    "name_blood_glucose",
    "numeric_version_three",
    "acquisition_number_one",
    "window_value_five",
    "window_unit_min",
)
ORIGINAL_STAGES = ("header_object_shape", "canonical_identity", *COMPONENTS,
                   "all_original_header_components")
CANDIDATE_STAGES = (
    "version_string_three_or_three_point_zero",
    "acquisition_number_numeric_string",
    "window_value_numeric_string",
    "window_unit_in_fixed_standard_set",
    "declared_rate_one_per_300_seconds",
)
STAGES = ORIGINAL_STAGES + CANDIDATE_STAGES
POSITION = {name: index for index, name in enumerate(STAGES)}
COHORTS = d13.old.COHORTS
ROLE_FLAGS = d13.FLAGS
UNIT_SECONDS = {
    "min": 60, "minute": 60, "minutes": 60,
    "s": 1, "sec": 1, "second": 1, "seconds": 1,
    "h": 3600, "hr": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
}
NUMERIC_STRING = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
CONTRACT = {
    "scope": "header_component_diagnostic_only",
    "source_gate": "unchanged_D13_and_D17_not_replaced",
    "header_path": "header.schema_id_and_header.acquisition_rate",
    "identity_required_before_component_support": True,
    "component_order": list(COMPONENTS),
    "original_numeric_type_rule": "exact_int_or_float_excluding_bool",
    "original_value_rules": ("omh", "blood-glucose", 3, 1, 5, "min"),
    "candidate_version_strings": ("3", "3.0"),
    "candidate_unit_tokens": list(UNIT_SECONDS),
    "candidate_rate_rule": "declared_finite_positive_count_per_interval_equals_one_per_300_seconds",
    "candidate_flags_change_admission": False,
    "observed_EGV_frequency_used": False,
    "unknown_source_strings_exported": False,
    "source_rows_or_identifiers_exported": False,
    "clinical_admission_or_effect": False,
    "models_fitted": 0,
}


class CGMHeaderD34Error(ValueError):
    """Header diagnostic failure with no data in its message."""


@dataclass(frozen=True, slots=True, repr=False)
class LocalHeaderFlags:
    flags: tuple[bool, ...]

    def __repr__(self) -> str:
        return "<LocalHeaderFlags withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _fail() -> None:
    raise CGMHeaderD34Error(ERROR) from None


def _numeric(value: object, expected: int) -> bool:
    return type(value) in (int, float) and value == expected


def _declared_number(value: object) -> Decimal | None:
    if type(value) in (int, float):
        token = str(value)
    elif type(value) is str and len(value) <= 64 and NUMERIC_STRING.fullmatch(value):
        token = value
    else:
        return None
    try:
        number = Decimal(token)
        return number if number.is_finite() and number > 0 else None
    except (InvalidOperation, ValueError):
        return None


def classify_header(text: str, expected_person_id: str) -> LocalHeaderFlags:
    """Return private component Booleans without exposing unknown source tokens."""
    if type(text) is not str or type(expected_person_id) is not str:
        _fail()
    if (not expected_person_id.isascii() or not expected_person_id.isdecimal()
            or (expected_person_id != "0" and expected_person_id.startswith("0"))):
        _fail()
    flags = [False] * len(STAGES)
    try:
        obj = json.load(io.StringIO(text), object_pairs_hook=d13.old._unique_object,
                        parse_constant=lambda _value: None)
        if type(obj) is not dict or type(obj.get("header")) is not dict:
            return LocalHeaderFlags(tuple(flags))
        header = obj["header"]
        schema = header.get("schema_id")
        rate = header.get("acquisition_rate")
        window = rate.get("time_window") if type(rate) is dict else None
        flags[POSITION["header_object_shape"]] = True
        if header.get("patient_id") != "AIREADI-" + expected_person_id:
            return LocalHeaderFlags(tuple(flags))
        flags[POSITION["canonical_identity"]] = True
        schema = schema if type(schema) is dict else {}
        rate = rate if type(rate) is dict else {}
        window = window if type(window) is dict else {}
        flags[POSITION["namespace_omh"]] = schema.get("namespace") == "omh"
        flags[POSITION["name_blood_glucose"]] = schema.get("name") == "blood-glucose"
        flags[POSITION["numeric_version_three"]] = _numeric(schema.get("version"), 3)
        flags[POSITION["acquisition_number_one"]] = _numeric(rate.get("number_of_times"), 1)
        flags[POSITION["window_value_five"]] = _numeric(window.get("value"), 5)
        flags[POSITION["window_unit_min"]] = window.get("unit") == "min"
        flags[POSITION["all_original_header_components"]] = all(
            flags[POSITION[name]] for name in COMPONENTS)
        flags[POSITION["version_string_three_or_three_point_zero"]] = (
            type(schema.get("version")) is str and schema.get("version") in {"3", "3.0"})
        flags[POSITION["acquisition_number_numeric_string"]] = (
            type(rate.get("number_of_times")) is str
            and _declared_number(rate.get("number_of_times")) is not None)
        flags[POSITION["window_value_numeric_string"]] = (
            type(window.get("value")) is str
            and _declared_number(window.get("value")) is not None)
        unit = window.get("unit")
        flags[POSITION["window_unit_in_fixed_standard_set"]] = (
            type(unit) is str and unit in UNIT_SECONDS)
        number = _declared_number(rate.get("number_of_times"))
        interval = _declared_number(window.get("value"))
        flags[POSITION["declared_rate_one_per_300_seconds"]] = (
            number is not None and interval is not None and type(unit) is str
            and unit in UNIT_SECONDS
            and number * 300 == interval * UNIT_SECONDS[unit])
        return LocalHeaderFlags(tuple(flags))
    except Exception:
        return LocalHeaderFlags(tuple(False for _ in STAGES))


def aggregate_support(
    private_flags: Iterable[LocalHeaderFlags],
    memberships: dict[str, np.ndarray],
    outer: np.ndarray,
) -> dict:
    """Return only original-role threshold Booleans for each header condition."""
    try:
        rows = tuple(private_flags)
        n = len(rows)
        if (n == 0 or type(outer) is not np.ndarray or outer.shape != (n,)
                or outer.dtype.kind not in "iu" or set(outer.tolist()) != set(range(5))
                or type(memberships) is not dict or set(memberships) != set(COHORTS)
                or any(type(item) is not LocalHeaderFlags or type(item.flags) is not tuple
                       or len(item.flags) != len(STAGES)
                       or any(type(flag) is not bool for flag in item.flags)
                       or item.flags[POSITION["all_original_header_components"]] is not all(
                           item.flags[POSITION[name]] for name in COMPONENTS)
                       or any(item.flags[POSITION[name]] and not item.flags[POSITION["canonical_identity"]]
                              for name in STAGES[2:])
                       or (item.flags[POSITION["canonical_identity"]]
                           and not item.flags[POSITION["header_object_shape"]])
                       for item in rows)
                or any(type(mask) is not np.ndarray or mask.shape != (n,)
                       or mask.dtype != np.dtype(bool) for mask in memberships.values())):
            _fail()
        matrix = np.asarray([item.flags for item in rows], dtype=bool)
        report = {
            "schema": SCHEMA,
            "status": "closed_header_diagnostic_only",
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
            or value["status"] != "closed_header_diagnostic_only"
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
        for name in ROLE_FLAGS:
            if stages["all_original_header_components"][name]:
                if not all(stages[stage][name] for stage in ORIGINAL_STAGES[:-1]):
                    _fail()
