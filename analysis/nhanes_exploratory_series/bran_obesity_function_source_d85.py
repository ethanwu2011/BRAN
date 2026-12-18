"""D85 source intersection on the unchanged KNHANES D4 frame.

No source is opened at import, and the module has no model or effect code. The
caller verifies the three D4 ALL tables and keeps the projection inside a locked
local process with output suppressed. Only one combined support Boolean leaves
that process.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np

import bran_community_function_d4 as d4
import run_bran_community_function_d4 as source


ERROR = "bran_obesity_function_source_d85_failed"
GLUCOSE_SOURCE = "HE_glu"
MOBILITY = d4.ENDPOINTS.index("mobility")
ACTIVITY = d4.ENDPOINTS.index("usual_activities")
PAIN = d4.ENDPOINTS.index("pain_discomfort")
MIN_TOTAL = 400
MIN_DISCOVERY = 200
MIN_CLASS_PER_ROLE = 20


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _same_array(a: object, b: object) -> bool:
    return (type(a) is np.ndarray and type(b) is np.ndarray
            and a.shape == b.shape and a.dtype == b.dtype
            and a.tobytes(order="C") == b.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD85Projection:
    columns: Mapping[str, np.ndarray]
    prepared: d4.CommunityFunctionPrepared
    survey_design: dict[str, object]
    original_support: dict[str, object]
    combined_support: bool

    def __repr__(self) -> str:
        return "<PrivateD85Projection withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def private_equal(left: object, right: object) -> bool:
    if type(left) is not PrivateD85Projection or type(right) is not PrivateD85Projection:
        return False
    if (set(left.columns) != set(d4.REQUIRED_COLUMNS)
            or set(right.columns) != set(d4.REQUIRED_COLUMNS)
            or left.survey_design != right.survey_design
            or left.original_support != right.original_support
            or left.combined_support is not right.combined_support):
        return False
    if not all(_same_array(left.columns[name], right.columns[name])
               for name in d4.REQUIRED_COLUMNS):
        return False
    return all(_same_array(getattr(left.prepared, item.name),
                           getattr(right.prepared, item.name))
               for item in fields(d4.CommunityFunctionPrepared))


def _combined_support(prepared: d4.CommunityFunctionPrepared,
                      design: Mapping[str, object]) -> bool:
    d4.validate(prepared)
    require(d4.LAB_SOURCES.count(GLUCOSE_SOURCE) == 1
            and d4.ENDPOINTS == ("mobility", "usual_activities", "pain_discomfort"))
    glucose = d4.LAB_SOURCES.index(GLUCOSE_SOURCE)
    selected = (prepared.physiology_eligible
                & (prepared.bmi >= 25.0)
                & prepared.lab_observed[:, glucose]
                & (prepared.target[:, MOBILITY] == 0.0)
                & (prepared.target[:, PAIN] == 1.0)
                & np.isfinite(prepared.target[:, ACTIVITY]))
    if design != {"adequate": True, "reason": "adequate"}:
        return False
    if int(np.count_nonzero(selected)) < MIN_TOTAL:
        return False
    if int(np.count_nonzero(selected & (prepared.role == 0))) < MIN_DISCOVERY:
        return False
    for role in (0, 1, 2):
        in_role = selected & (prepared.role == role)
        for label in (0.0, 1.0):
            if int(np.count_nonzero(in_role & (prepared.target[:, ACTIVITY] == label))) < MIN_CLASS_PER_ROLE:
                return False
    return True


def project(tables: tuple[Mapping[str, object], ...],
            expected_original_support: Mapping[str, object], *,
            read_table: Callable[[Mapping[str, object]], Mapping[str, np.ndarray]] = source._read_table,
            ) -> PrivateD85Projection:
    """Read the three verified D4 tables independently, then run the D85 support check."""
    try:
        require(type(tables) is tuple and len(tables) == len(d4.YEARS)
                and tuple(table.get("year") for table in tables) == d4.YEARS
                and callable(read_table))
        columns = source.concatenate(tuple(read_table(table) for table in tables))
        require(set(columns) == set(d4.REQUIRED_COLUMNS))
        prepared = d4.prepare(columns)
        d4.validate(prepared)
        design = d4.survey_design_adequacy(prepared)
        original_support = d4.support_summary(prepared, design)
        require(type(expected_original_support) is dict
                and set(expected_original_support) == {"survey_design", "support"}
                and expected_original_support == {
                    "survey_design": design, "support": original_support})
        private_columns = {}
        for name in d4.REQUIRED_COLUMNS:
            original = np.ascontiguousarray(np.asarray(columns[name]))
            value = np.frombuffer(original.tobytes(order="C"),
                                  dtype=original.dtype).reshape(original.shape)
            private_columns[name] = value
        return PrivateD85Projection(
            MappingProxyType(private_columns), prepared, design,
            original_support, _combined_support(prepared, design))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


__all__ = ("PrivateD85Projection", "project", "private_equal", "ERROR",
           "MIN_TOTAL", "MIN_DISCOVERY", "MIN_CLASS_PER_ROLE")
