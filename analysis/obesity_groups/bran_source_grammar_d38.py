"""Metadata-only date grammar diagnostic (D38).

This module does not normalize dates or alter D19 eligibility. Returned
objects contain only fixed Boolean predicates, never source values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
import re

import numpy as np

import bran_mental_health_visit_d19 as d19


ERROR = "bran_source_grammar_d38_invalid"
SCHEMA = "bran-source-grammar-d38-v1"
GRAMMARS = (
    "blank", "strict_iso_date", "strict_iso_datetime",
    "iso_year_zero_date", "iso_year_zero_datetime",
    "iso_zero_month_or_day", "year_first_hyphen_date",
    "year_first_slash_date", "year_first_hyphen_24h",
    "year_first_slash_24h", "year_first_hyphen_12h",
    "year_first_slash_12h", "slash_dmy_only", "slash_mdy_only",
    "slash_ambiguous", "us_12h_datetime", "compact_yyyymmdd",
    "numeric_looking_unsupported", "fixed_missing_sentinel",
    "literal_field_placeholder", "other_unsupported",
)
SENTINELS = frozenset((
    "NaT", "nan", "None", "NULL", "null", "NA", "N/A", "<NA>",
    "UNKNOWN", "Unknown", "unknown", "REDACTED", "[REDACTED]",
))
PLACEHOLDERS = frozenset((
    "observation_date", "observation_datetime", "YYYY-MM-DD",
    "yyyy-mm-dd", "YYYY-MM-DD HH:MM:SS", "yyyy-mm-dd hh:mm:ss",
))
FLAGS = {
    "patient_level_output_emitted": False,
    "identifiers_dates_or_raw_strings_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "questionnaire_answers_read": False,
    "d19_date_gate_changed": False,
    "grammar_diagnostic_only": True,
    "models_fitted": 0,
}
_ISO_DAY = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_ISO_STAMP = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}"
    r"(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?$"
)
_YEAR_FIRST_DAY = {
    "-": re.compile(r"^[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}$"),
    "/": re.compile(r"^[0-9]{4}/[0-9]{1,2}/[0-9]{1,2}$"),
}
_YEAR_FIRST_CLOCK = {
    "-": re.compile(r"^[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}[ T][0-9]{1,2}:[0-9]{1,2}(?::[0-9]{1,2})?(?: [AP]M)?$"),
    "/": re.compile(r"^[0-9]{4}/[0-9]{1,2}/[0-9]{1,2}[ T][0-9]{1,2}:[0-9]{1,2}(?::[0-9]{1,2})?(?: [AP]M)?$"),
}
_SLASH_DAY = re.compile(r"^[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}$")
_US_12H = re.compile(
    r"^[0-9]{1,2}/[0-9]{1,2}/[0-9]{4} [0-9]{1,2}:[0-9]{1,2}"
    r"(?::[0-9]{1,2})? [AP]M$"
)
_COMPACT_DAY = re.compile(r"^[0-9]{8}$")
_NUMERIC = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_METRICS = ("recorded_visit_row", "original_d19_valid_all_rows",
            "within_form_day_key_consistent", "within_form_datetime_key_consistent",
            "within_form_pair_key_consistent") + tuple(
                f"{field}_{grammar}_any" for field in ("day", "datetime")
                for grammar in GRAMMARS)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _parse(raw: str, fmt: str):
    try:
        return datetime.strptime(raw, fmt)
    except (ValueError, OverflowError):
        return None


def _valid_iso_date(raw: str) -> bool:
    if _ISO_DAY.fullmatch(raw) is None:
        return False
    try:
        return date.fromisoformat(raw).isoformat() == raw
    except (ValueError, OverflowError):
        return False


def _valid_iso_datetime(raw: str) -> bool:
    if _ISO_STAMP.fullmatch(raw) is None:
        return False
    try:
        datetime.fromisoformat(raw)
        return True
    except (ValueError, OverflowError):
        return False


def _year_zero(raw: str, stamp: bool) -> bool:
    shape = _ISO_STAMP if stamp else _ISO_DAY
    if shape.fullmatch(raw) is None or not raw.startswith("0000-"):
        return False
    try:
        if stamp:
            datetime.fromisoformat("2000" + raw[4:])
        else:
            date.fromisoformat("2000" + raw[4:])
        return True
    except (ValueError, OverflowError):
        return False


def _zero_month_or_day(raw: str) -> bool:
    if _ISO_DAY.fullmatch(raw) is None and _ISO_STAMP.fullmatch(raw) is None:
        return False
    return raw[5:7] == "00" or raw[8:10] == "00"


def _year_first_date(raw: str, separator: str) -> bool:
    if _YEAR_FIRST_DAY[separator].fullmatch(raw) is None:
        return False
    return _parse(raw, f"%Y{separator}%m{separator}%d") is not None


def _year_first_clock(raw: str, separator: str, twelve_hour: bool) -> bool:
    if _YEAR_FIRST_CLOCK[separator].fullmatch(raw) is None:
        return False
    if raw.endswith((" AM", " PM")) != twelve_hour:
        return False
    clock = "%I:%M" if twelve_hour else "%H:%M"
    suffix = " %p" if twelve_hour else ""
    for date_time_separator in (" ", "T"):
        for seconds in ("", ":%S"):
            fmt = f"%Y{separator}%m{separator}%d{date_time_separator}{clock}{seconds}{suffix}"
            if _parse(raw, fmt) is not None:
                return True
    return False


def _slash_day(raw: str) -> tuple[bool, bool, bool]:
    if _SLASH_DAY.fullmatch(raw) is None:
        return False, False, False
    dmy = _parse(raw, "%d/%m/%Y") is not None
    mdy = _parse(raw, "%m/%d/%Y") is not None
    return dmy and not mdy, mdy and not dmy, dmy and mdy


def _us_12h(raw: str) -> bool:
    # Parsable as month-first only, with no claim that day-first is impossible.
    if _US_12H.fullmatch(raw) is None:
        return False
    return any(_parse(raw, fmt) is not None for fmt in
               ("%m/%d/%Y %I:%M %p", "%m/%d/%Y %I:%M:%S %p"))


def _compact_day(raw: str) -> bool:
    if _COMPACT_DAY.fullmatch(raw) is None:
        return False
    parsed = _parse(raw, "%Y%m%d")
    return parsed is not None and parsed.strftime("%Y%m%d") == raw


@dataclass(frozen=True, slots=True, repr=False)
class GrammarFlags:
    day: tuple[bool, ...]
    datetime: tuple[bool, ...]
    original_d19_accepted: bool

    def __repr__(self):
        return "<PrivateD38GrammarFlags>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateGrammar:
    row_flags: tuple[tuple[str, GrammarFlags], ...]
    person_masks: tuple[tuple[str, tuple[np.ndarray, ...]], ...]

    def __repr__(self):
        return "<PrivateD38Grammar>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _field_flags(raw: str) -> tuple[bool, ...]:
    dmy_only, mdy_only, ambiguous = _slash_day(raw)
    values = {
        "blank": raw == "",
        "strict_iso_date": _valid_iso_date(raw),
        "strict_iso_datetime": _valid_iso_datetime(raw),
        "iso_year_zero_date": _year_zero(raw, False),
        "iso_year_zero_datetime": _year_zero(raw, True),
        "iso_zero_month_or_day": _zero_month_or_day(raw),
        "year_first_hyphen_date": _year_first_date(raw, "-"),
        "year_first_slash_date": _year_first_date(raw, "/"),
        "year_first_hyphen_24h": _year_first_clock(raw, "-", False),
        "year_first_slash_24h": _year_first_clock(raw, "/", False),
        "year_first_hyphen_12h": _year_first_clock(raw, "-", True),
        "year_first_slash_12h": _year_first_clock(raw, "/", True),
        "slash_dmy_only": dmy_only,
        "slash_mdy_only": mdy_only,
        "slash_ambiguous": ambiguous,
        "us_12h_datetime": _us_12h(raw),
        "compact_yyyymmdd": _compact_day(raw),
        "numeric_looking_unsupported": _NUMERIC.fullmatch(raw) is not None
            and not _compact_day(raw),
        "fixed_missing_sentinel": raw in SENTINELS,
        "literal_field_placeholder": raw in PLACEHOLDERS,
    }
    values["other_unsupported"] = not any(values.values())
    return tuple(values[name] for name in GRAMMARS)


def classify_row(raw: Mapping[str, object]) -> GrammarFlags:
    try:
        row = d19._row(raw)
        return GrammarFlags(_field_flags(row["observation_date"]),
                            _field_flags(row["observation_datetime"]),
                            d19._date_valid(row))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def classify(rows: Iterable[Mapping[str, object]], canonical_visits,
             population_ids, folds) -> tuple[dict, PrivateGrammar]:
    """Support booleans for exact fixed grammar predicates on recorded rows."""
    try:
        by_person, _ = d19._index(canonical_visits, population_ids, folds)
        require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
        position = {person: i for i, person in enumerate(population_ids)}
        states = {instrument: {person: {name: name in (
            "original_d19_valid_all_rows", "within_form_day_key_consistent",
            "within_form_datetime_key_consistent", "within_form_pair_key_consistent")
            for name in _METRICS} for person in by_person} for instrument in d19.INSTRUMENTS}
        prior_keys = {instrument: {} for instrument in d19.INSTRUMENTS}
        row_flags = []
        for raw in rows:
            row = d19._row(raw)
            person, visit = row["person_id"], row["visit_occurrence_id"]
            if person not in by_person or visit != by_person[person][1]:
                continue
            for instrument in d19.INSTRUMENTS:
                if not d19._relevant(instrument, row):
                    continue
                flags = classify_row(row)
                row_flags.append((instrument, flags))
                state = states[instrument][person]
                state["recorded_visit_row"] = True
                state["original_d19_valid_all_rows"] &= flags.original_d19_accepted
                for field, values in (("day", flags.day), ("datetime", flags.datetime)):
                    for name, value in zip(GRAMMARS, values):
                        state[f"{field}_{name}_any"] |= value
                keys = (row["observation_date"], row["observation_datetime"])
                prior = prior_keys[instrument].setdefault(person, keys)
                state["within_form_day_key_consistent"] &= keys[0] == prior[0]
                state["within_form_datetime_key_consistent"] &= keys[1] == prior[1]
                state["within_form_pair_key_consistent"] &= keys == prior
        reports = {}
        private_masks = []
        for instrument in d19.INSTRUMENTS:
            masks = {name: np.zeros(len(population_ids), dtype=bool) for name in _METRICS}
            for person, state in states[instrument].items():
                if state["recorded_visit_row"]:
                    for name in _METRICS:
                        masks[name][position[person]] = state[name]
            reports[instrument] = {name: d19._support(masks[name], folds) for name in _METRICS}
            for mask in masks.values():
                mask.setflags(write=False)
            private_masks.append((instrument, tuple(masks[name] for name in _METRICS)))
        report = {"schema": SCHEMA, "instruments": reports, **FLAGS}
        validate_report(report)
        return report, PrivateGrammar(tuple(row_flags), tuple(private_masks))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left: PrivateGrammar, right: PrivateGrammar) -> bool:
    require(type(left) is PrivateGrammar and type(right) is PrivateGrammar)
    if left.row_flags != right.row_flags:
        return False
    if tuple(name for name, _ in left.person_masks) != tuple(name for name, _ in right.person_masks):
        return False
    return all(np.array_equal(a, b) for (_, x), (_, y) in
               zip(left.person_masks, right.person_masks) for a, b in zip(x, y))


def validate_report(report: object) -> None:
    require(type(report) is dict and set(report) == {"schema", "instruments", *FLAGS}
            and report["schema"] == SCHEMA
            and all(type(report.get(key)) is type(value) and report[key] == value
                    for key, value in FLAGS.items()))
    instruments = report["instruments"]
    require(type(instruments) is dict and set(instruments) == set(d19.INSTRUMENTS))
    for part in instruments.values():
        require(type(part) is dict and set(part) == set(_METRICS))
        for support in part.values():
            require(type(support) is dict and set(support) == {
                "overall_at_least_100", "every_original_fold_at_least_20"}
                and all(type(value) is bool for value in support.values()))


__all__ = ["ERROR", "SCHEMA", "GRAMMARS", "GrammarFlags", "PrivateGrammar",
           "classify_row", "classify", "private_equal", "validate_report"]
