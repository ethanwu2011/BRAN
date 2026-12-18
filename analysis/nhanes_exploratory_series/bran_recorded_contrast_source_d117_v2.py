"""D117 source adapter with the corrected target-label audit.

The original projection is reused from its hash-pinned module. This adapter
gives that unchanged projection code a private globals mapping in which the
label collector keeps every exact target-concept label for the clinical mapper
audit. Endpoint parsers and their field-level eligibility rules are the original
implementations.
"""
from __future__ import annotations

from types import FunctionType
from typing import Any

import bran_recorded_contrast_source_d117 as _base


BASE_PARSER_SHA256 = "3aac9798d0d922cf280e996706253bd9450cd63ca1c3420719270230f0dca997"
ERROR = _base.ERROR
CLINICAL_WIDTH = _base.CLINICAL_WIDTH
CONTINUOUS_WIDTH = _base.CONTINUOUS_WIDTH
ELIGIBLE_CLINICAL_WIDTH = _base.ELIGIBLE_CLINICAL_WIDTH
RETINAL_WIDTH = _base.RETINAL_WIDTH
HISTORY_WIDTH = _base.HISTORY_WIDTH
DISCOVERY_FOLDS = _base.DISCOVERY_FOLDS
EVALUATION_FOLD = _base.EVALUATION_FOLD
CONTEXT_NAMES = _base.CONTEXT_NAMES
HISTORY_NAMES = _base.HISTORY_NAMES
SOURCE_FLOORS = _base.SOURCE_FLOORS
PrivateSourceProjection = _base.PrivateSourceProjection
validate_projection = _base.validate_projection
common_route_support = _base.common_route_support
exact_equal = _base.exact_equal


def _actual_target_labels(labels_handle: Any) -> tuple[str, ...]:
    """Collect every actual label for exact target concepts without row data."""
    reader = _base.visit_kernel._reader(
        labels_handle, ("measurement_concept_id", "measurement_source_value"))
    target_concepts = _base._target_concept_ids()
    labels = set()
    for count, row in enumerate(reader, 1):
        _base.require(count <= 10_000_000 and None not in row)
        if row["measurement_concept_id"] not in target_concepts:
            continue
        label = row["measurement_source_value"]
        _base.require(type(label) is str)
        labels.add(label)
    return tuple(sorted(labels))


_private_globals = vars(_base).copy()
_private_globals["_actual_target_labels"] = _actual_target_labels
verify_target_erasure = FunctionType(
    _base.verify_target_erasure.__code__, _private_globals,
    name="verify_target_erasure", argdefs=_base.verify_target_erasure.__defaults__,
    closure=_base.verify_target_erasure.__closure__)
_private_globals["verify_target_erasure"] = verify_target_erasure
project_source = FunctionType(
    _base.project_source.__code__, _private_globals,
    name="project_source", argdefs=_base.project_source.__defaults__,
    closure=_base.project_source.__closure__)


__all__ = (
    "BASE_PARSER_SHA256",
    "CONTEXT_NAMES",
    "HISTORY_NAMES",
    "PrivateSourceProjection",
    "common_route_support",
    "exact_equal",
    "project_source",
    "validate_projection",
    "verify_target_erasure",
)
