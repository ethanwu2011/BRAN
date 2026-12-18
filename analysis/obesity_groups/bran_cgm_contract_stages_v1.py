"""Staged source-compatibility diagnostic for the fixed CGM input format.

It returns only cumulative Boolean stages. It does not change the phenotype
parser and returns no records, identifiers, values, timestamps or error text.
"""
from __future__ import annotations

import json

from bran_independent_phenotype_preflight_io_v1 import (
    PhenotypePreflightError,
    _number,
    _time,
    _unique_object,
)


STAGES = (
    "json_shape",
    "identity",
    "schema_cadence",
    "egv_validity",
    "duplicate_consistency",
    "first_ten_day_coverage",
)


def _stopped(stages: list[bool]) -> tuple[bool, ...]:
    """Return a fixed local Boolean tuple, preserving only earlier passes."""
    return tuple(stages)


def cgm_stages(handle: object, expected_id: object) -> tuple[bool, ...]:
    """Return cumulative compatibility stages for the fixed CGM format.

    The final Boolean equals the original ``cgm_presence`` acceptance decision
    for the same input.
    """
    stages = [False] * len(STAGES)
    try:
        obj = json.load(handle, object_pairs_hook=_unique_object, parse_constant=lambda _: None)
        if not (type(obj) is dict and type(obj["header"]) is dict and type(obj["body"]) is dict):
            return _stopped(stages)
        header = obj["header"]
        records = obj["body"]["cgm"]
        if not (type(records) is list and 0 < len(records) <= 50000):
            return _stopped(stages)
        stages[0] = True

        if header["patient_id"] != "AIREADI-" + expected_id:
            return _stopped(stages)
        stages[1] = True

        schema = header["schema_id"]
        acquisition = header["acquisition_rate"]
        if not (
            schema["namespace"] == "omh"
            and schema["name"] == "blood-glucose"
            and type(schema["version"]) in (int, float)
            and schema["version"] == 3
            and type(acquisition["number_of_times"]) in (int, float)
            and acquisition["number_of_times"] == 1
            and type(acquisition["time_window"]["value"]) in (int, float)
            and acquisition["time_window"]["value"] == 5
            and acquisition["time_window"]["unit"] == "min"
        ):
            return _stopped(stages)
        stages[2] = True

        readings = {}
        duplicate_conflict = False
        for record in records:
            if not (type(record) is dict and type(record["event_type"]) is str):
                return _stopped(stages)
            if record["event_type"] != "EGV":
                continue
            interval = record["effective_time_frame"]["time_interval"]
            timestamp = _time(interval["start_date_time"])
            if timestamp != _time(interval["end_date_time"]):
                return _stopped(stages)
            glucose = record["blood_glucose"]
            value = _number(glucose["value"])
            if not (glucose["unit"] == "mg/dL" and value is not None and value > 0):
                return _stopped(stages)
            if timestamp in readings and readings[timestamp] != value:
                duplicate_conflict = True
            else:
                readings[timestamp] = value
        if not readings:
            return _stopped(stages)
        stages[3] = True

        if duplicate_conflict:
            return _stopped(stages)
        stages[4] = True

        start = min(readings)
        slots = {
            int((timestamp - start).total_seconds() // 300)
            for timestamp in readings
            if 0 <= (timestamp - start).total_seconds() < 864000
        }
        if len(slots) < 2016:
            return _stopped(stages)
        stages[5] = True
        return _stopped(stages)
    except (PhenotypePreflightError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        # This diagnostic returns no parsed exception details.
        return _stopped(stages)
