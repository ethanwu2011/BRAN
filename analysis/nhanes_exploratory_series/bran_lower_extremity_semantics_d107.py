"""Interpretation of six released NHANES lower-extremity summaries (D107).

This module only parses the summaries. It does not select people, inspect site
attempts or set source support. A normal-category ABI is not read as proof of
adequate tissue perfusion.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping


ERROR = "invalid D107 semantic input"
PN_FIELDS = frozenset(("LEALPN", "LEARPN", "LEALAMP", "LEARAMP"))
ABI_FIELDS = frozenset(("LEXLABPI", "LEXRABPI"))


def _fail() -> None:
    raise ValueError(ERROR) from None


def _numeric(value: object, *, nonfinite_missing: bool) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        _fail()
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        _fail()
    if math.isnan(number):
        return None
    if not math.isfinite(number):
        if nonfinite_missing:
            return None
        _fail()
    return number


def _foot(value: object) -> tuple[str, int | None]:
    number = _numeric(value, nonfinite_missing=False)
    if number is None or number == -1:
        return "unavailable", None
    if number not in (0, 1, 2, 3):
        _fail()
    return "valid", int(number)


def _amputation(value: object) -> tuple[str, int | None]:
    number = _numeric(value, nonfinite_missing=False)
    if number is None:
        return "unknown", None
    if number not in (1, 2, 3, 4, 5, 6, 8):
        _fail()
    code = int(number)
    if code == 1:
        return "none", code
    if code == 8:
        return "unobtainable", code
    return "amputated", code


def _abi(value: object) -> tuple[str, float | None]:
    number = _numeric(value, nonfinite_missing=False)
    if number is None or number <= 0:
        return "unavailable", None
    if 1.00 <= number <= 1.40:
        return "normal_band", number
    return "outside_band", number


@dataclass(frozen=True, slots=True, repr=False)
class PrivateLowerExtremityRecord:
    left_foot_status: str
    left_foot_count: int | None
    right_foot_status: str
    right_foot_count: int | None
    left_amputation_status: str
    left_amputation_code: int | None
    right_amputation_status: str
    right_amputation_code: int | None
    left_abi_status: str
    left_abi: float | None
    right_abi_status: str
    right_abi: float | None
    endpoint_eligible: bool
    bilateral_insensate_total: int | None

    def __post_init__(self) -> None:
        validate_record(self)

    def __repr__(self) -> str:
        return "<PrivateLowerExtremityRecord redacted>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol: object):
        raise TypeError(ERROR) from None


def validate_record(value: object) -> None:
    """Check a private record independently of how it was constructed."""
    if type(value) is not PrivateLowerExtremityRecord:
        _fail()
    for status, count in ((value.left_foot_status, value.left_foot_count),
                          (value.right_foot_status, value.right_foot_count)):
        if status == "valid":
            if type(count) is not int or count not in (0, 1, 2, 3):
                _fail()
        elif status == "unavailable":
            if count is not None:
                _fail()
        else:
            _fail()
    for status, code in ((value.left_amputation_status, value.left_amputation_code),
                         (value.right_amputation_status, value.right_amputation_code)):
        if status == "none":
            if type(code) is not int or code != 1:
                _fail()
        elif status == "amputated":
            if type(code) is not int or code not in (2, 3, 4, 5, 6):
                _fail()
        elif status == "unobtainable":
            if type(code) is not int or code != 8:
                _fail()
        elif status == "unknown":
            if code is not None:
                _fail()
        else:
            _fail()
    for status, ratio in ((value.left_abi_status, value.left_abi),
                          (value.right_abi_status, value.right_abi)):
        if status == "unavailable":
            if ratio is not None:
                _fail()
        elif status in ("normal_band", "outside_band"):
            if type(ratio) is not float or not math.isfinite(ratio) or ratio <= 0:
                _fail()
            in_band = 1.00 <= ratio <= 1.40
            if (status == "normal_band") is not in_band:
                _fail()
        else:
            _fail()
    if type(value.endpoint_eligible) is not bool:
        _fail()
    expected = (value.left_foot_status == value.right_foot_status == "valid"
                and value.left_amputation_status == value.right_amputation_status == "none"
                and value.left_abi_status == value.right_abi_status == "normal_band")
    if value.endpoint_eligible is not expected:
        _fail()
    if expected:
        if (type(value.bilateral_insensate_total) is not int
                or value.bilateral_insensate_total !=
                value.left_foot_count + value.right_foot_count):
            _fail()
    elif value.bilateral_insensate_total is not None:
        _fail()


def parse_record(pn_mapping: Mapping[str, object],
                 abi_mapping: Mapping[str, object]) -> PrivateLowerExtremityRecord:
    """Parse only released bilateral summaries with explicit unavailable states."""
    try:
        if (not isinstance(pn_mapping, Mapping)
                or not isinstance(abi_mapping, Mapping)
                or set(pn_mapping) != PN_FIELDS
                or set(abi_mapping) != ABI_FIELDS):
            _fail()
        left_foot_status, left_foot_count = _foot(pn_mapping["LEALPN"])
        right_foot_status, right_foot_count = _foot(pn_mapping["LEARPN"])
        left_amputation_status, left_amputation_code = _amputation(pn_mapping["LEALAMP"])
        right_amputation_status, right_amputation_code = _amputation(pn_mapping["LEARAMP"])
        left_abi_status, left_abi = _abi(abi_mapping["LEXLABPI"])
        right_abi_status, right_abi = _abi(abi_mapping["LEXRABPI"])
        eligible = (left_foot_status == right_foot_status == "valid"
                    and left_amputation_status == right_amputation_status == "none"
                    and left_abi_status == right_abi_status == "normal_band")
        total = left_foot_count + right_foot_count if eligible else None
        return PrivateLowerExtremityRecord(
            left_foot_status, left_foot_count, right_foot_status, right_foot_count,
            left_amputation_status, left_amputation_code,
            right_amputation_status, right_amputation_code,
            left_abi_status, left_abi, right_abi_status, right_abi,
            eligible, total)
    except Exception:
        _fail()


__all__ = ("PrivateLowerExtremityRecord", "parse_record", "validate_record")
