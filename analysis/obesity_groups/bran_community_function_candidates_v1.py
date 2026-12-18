"""Provisional readers for candidate community function measures.

Public documentation gives the candidate identities. This module opens no files
and does no inference, plotting or aggregate export. The caller must verify the
local source version, index visit, complete-examination rules and analysis
protocol before any real-data run.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
import math

import numpy as np


ERROR = "community_function_candidate_contract_failed"
DOCUMENTATION = {
    "vision": "https://docs.aireadi.org/docs/2/dataset/clinical-data/vision-assessment",
    "sensation": "https://docs.aireadi.org/docs/2/dataset/clinical-data/monofilament-testing",
}
# Only explicit concept and label pairs from official version-2 documentation.
# No plcs/mlcs aliases and no acuity concepts are accepted as contrast targets.
FIELDS = {
    "mesopic_contrast_right": ("2005200552", "OD: Log Contrast Sensitivity - Mesopic, right eye", "contrast"),
    "mesopic_contrast_left": ("2005200553", "OS: Log Contrast Sensitivity - Mesopic, left eye", "contrast"),
    "felt_right": ("2005200159", "Right Foot - Felt", "count"),
    "felt_left": ("2005200161", "Left Foot - Felt", "count"),
}
COLUMNS = ("person_id", "measurement_concept_id", "measurement_source_value",
           "value_as_number", "measurement_date", "measurement_datetime",
           "visit_occurrence_id", "unit_concept_id", "unit_source_value")
MAX_ROWS = 10_000_000
CONTRACT = {
    "status": "public_mapping_prototype_not_local_source_admission",
    "exact_concept_and_label_required": True,
    "unverified_aliases_accepted": False,
    "missing_value_is_zero_score": False,
    "identical_duplicates_collapse": True,
    "conflicting_duplicates_become_unobserved": True,
    "complete_examination_validity_established": False,
    "bilateral_endpoint_definition_established": False,
    "values_or_private_identifiers_exported": False,
}


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, repr=False)
class PrivateCandidates:
    values: np.ndarray
    observed: np.ndarray

    def __repr__(self):
        return "<PrivateCommunityFunctionCandidates>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _parse(handle, index_visits):
    """Return private arrays in field order, with no participant identifiers.

    index_visits contains unique person/date/visit tuples from the qualified
    caller. Observation masks indicate source-format validity only. They are
    not a clinical examination-validity or study-eligibility decision.
    """
    require(type(index_visits) is tuple and len(index_visits) > 0)
    lookup = {}
    for i, item in enumerate(index_visits):
        require(type(item) is tuple and len(item) == 3)
        pid, day, visit = item
        require(all(type(v) is str and bool(v) for v in item))
        require(pid not in lookup and date.fromisoformat(day).isoformat() == day)
        lookup[pid] = (i, day, visit)
    reader = csv.DictReader(handle)
    header = reader.fieldnames
    require(header is not None and len(header) <= 128 and len(header) == len(set(header)))
    require(set(COLUMNS).issubset(header))
    by_concept = {spec[0]: (j, spec) for j, spec in enumerate(FIELDS.values())}
    seen = {}
    invalid = set()
    for count, row in enumerate(reader, 1):
        require(count <= MAX_ROWS and None not in row)
        require(all(type(row[k]) is str for k in COLUMNS))
        person = lookup.get(row["person_id"])
        target = by_concept.get(row["measurement_concept_id"])
        if person is None or target is None:
            continue
        i, day, visit = person
        if row["measurement_date"] != day or row["visit_occurrence_id"] != visit:
            continue
        j, (_, label, kind) = target
        key = (i, j)
        try:
            value = float(row["value_as_number"])
            stamp = row["measurement_datetime"]
            valid_stamp = not stamp or datetime.fromisoformat(stamp).date().isoformat() == day
            valid = (math.isfinite(value) and valid_stamp and
                     row["measurement_source_value"] == label and
                     row["unit_concept_id"].strip() in {"", "0"} and
                     row["unit_source_value"].strip() == "")
            # No guessed clinical cut point or range for log contrast values.
            # Public felt-count documentation describes ten applications.
            if kind == "count":
                valid = valid and value.is_integer() and 0 <= value <= 10
            if not valid:
                invalid.add(key)
                continue
            signature = (value, stamp)
            if key in seen and seen[key] != signature:
                invalid.add(key)
            seen[key] = signature
        except (TypeError, ValueError, OverflowError):
            invalid.add(key)
    values = np.zeros((len(index_visits), len(FIELDS)), dtype=np.float64)
    observed = np.zeros_like(values, dtype=bool)
    for key in seen.keys() - invalid:
        values[key] = seen[key][0]
        observed[key] = True
    values.setflags(write=False)
    observed.setflags(write=False)
    return PrivateCandidates(values, observed)


def parse(handle, index_visits):
    try:
        return _parse(handle, index_visits)
    except Exception:
        # Never include a row, path, unknown source value or exception detail.
        raise ValueError(ERROR) from None
