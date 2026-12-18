"""eICU chemistry projection of observed values only, for the T5 trajectory analysis.

This adapter takes one projected eICU laboratory row and the source-local
selected-episode linkage. It does no I/O, diagnosis, model work, imputation or
serialization. Unknown observations are missing. An incorrect row schema raises
a validation error with no data in its message.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from types import MappingProxyType

from bran_cbc_event_adapter_v1 import parse_numeric_measurement
from bran_clinical_chemistry_semantics_v1 import canonicalize_chemistry
from bran_clinical_source_reader_v1 import EpisodeLinks, validate_event_link
from bran_clinical_trajectory_t1 import TrajectoryEvent
import bran_eicu_discovery_bridge_v1 as bridge


ERROR = "eicu_trajectory_t5_contract_failed"
LANDMARK = bridge.LANDMARK
EARLY_END = 4320.0
FOLLOWUP_END = 10080.0

# T5 accepts only the three fields of the fixed trajectory specification. Labels
# are exact eICU chemistry names. No aliases or inferred synonyms are allowed.
CHEMISTRY_NAMES = MappingProxyType({
    "creatinine": "creatinine",
    "sodium": "sodium",
    "potassium": "potassium",
})


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR)


def _interface_is_noncontradictory(
    field: str,
    system_unit: object,
    interface_unit: object,
) -> bool:
    """Reuse the E2 interface-unit rules, in which the source system units are authoritative."""

    system = canonicalize_chemistry(field, 1.0, system_unit)
    if not system.observed or not math.isfinite(system.value):
        return False
    interface = canonicalize_chemistry(field, 1.0, interface_unit)
    if not interface.observed:
        return True
    return math.isfinite(interface.value) and interface.value == system.value


def _finite_time(value: object) -> float | None:
    parsed = parse_numeric_measurement(value)
    if parsed is None or not math.isfinite(parsed):
        return None
    return float(parsed)


def observed_followup(
    row: object,
    links: EpisodeLinks,
    end_minutes: object,
) -> TrajectoryEvent | None:
    """Project one eligible later chemistry row into an immutable T1 event.

    The specimen must be in ``(1440, 10080]`` and the revised-result time must
    be no earlier than the specimen and no later than both the selected ICU
    end and 10080 minutes.  Early-window specimens (through 4320 minutes)
    also require availability by 4320, preventing a late revision from
    leaking into the early window.
    """

    try:
        # A row with extra or missing columns is a schema error, not an unknown
        # observation.  Keep the exact public row shape from the bridge.
        _require(isinstance(row, Mapping) and set(row) == set(bridge.LAB_COLUMNS))
        _require(isinstance(links, EpisodeLinks))

        end = _finite_time(end_minutes)
        if end is None or end <= LANDMARK:
            return None

        if row["labtypeid"] != "1":
            return None
        field = CHEMISTRY_NAMES.get(row["labname"])
        if field is None:
            return None

        specimen = _finite_time(row["labresultoffset"])
        revised = _finite_time(row["labresultrevisedoffset"])
        if specimen is None or revised is None:
            return None

        upper = min(end, FOLLOWUP_END)
        if not LANDMARK < specimen <= revised <= upper:
            return None
        if specimen <= EARLY_END and revised > EARLY_END:
            return None

        # Validate the selected-episode source-local linkage before accepting the row.
        if validate_event_link("eicu", row, links) is None:
            return None

        if not _interface_is_noncontradictory(
            field,
            row["labmeasurenamesystem"],
            row["labmeasurenameinterface"],
        ):
            return None

        raw_value = parse_numeric_measurement(row["labresult"])
        if raw_value is None:
            return None
        observation = canonicalize_chemistry(
            field,
            raw_value,
            row["labmeasurenamesystem"],
        )
        if (
            not observation.observed
            or not math.isfinite(observation.value)
            or observation.value <= 0.0
        ):
            return None

        # TrajectoryEvent is the immutable T1 public object with a safe repr. It
        # carries no person or episode identifiers.
        return TrajectoryEvent(field, observation.value, specimen, revised)
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc) == ERROR:
            raise
        raise ValueError(ERROR) from None


__all__ = [
    "ERROR",
    "LANDMARK",
    "EARLY_END",
    "FOLLOWUP_END",
    "CHEMISTRY_NAMES",
    "observed_followup",
]
