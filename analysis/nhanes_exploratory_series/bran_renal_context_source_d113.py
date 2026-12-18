"""D113 source extension of the fixed D95 A/B frame in the same people.

The caller supplies projected NHANES rows. This module performs no file I/O,
model inference, axis reconstruction, or effect calculation. The D95 projection
remains unchanged and BMXHT is stripped before it is called.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

import bran_cystatin_source_d95 as d95


ERROR = "bran_renal_context_source_d113_invalid"
SCHEMA = "bran-renal-context-source-d113-v1"
CYCLES = d95.CYCLES
CYCLE_INDEX = d95.CYCLE_INDEX
MIN_CYCLE_PEOPLE = 200
MAX_ROWS_PER_TABLE = d95.MAX_ROWS_PER_TABLE
MAX_CYCLE_FRAME = d95.MAX_CYCLE_FRAME

BMX_COLUMNS = ("SEQN", "BMXBMI", "BMXHT")
URINE_COLUMNS = ("SEQN", "URXUMA", "URXUCR")
DXA_COLUMNS = (
    "SEQN", "_MULT_", "DXAEXSTS", "DXILA", "DXIRA", "DXILL", "DXIRL",
    "DXALATV", "DXARATV", "DXALLTV", "DXARLTV", "DXDLALE", "DXDRALE",
    "DXDLLLE", "DXDRLLE",
)
DXA_MULT_VALUES = (1, 2, 3, 4, 5)
DXA_REGIONS = (
    ("DXILA", "DXALATV", "DXDLALE"),
    ("DXIRA", "DXARATV", "DXDRALE"),
    ("DXILL", "DXALLTV", "DXDLLLE"),
    ("DXIRL", "DXARLTV", "DXDRLLE"),
)

SOURCE_TABLES = tuple(d95.ALL_KEYS) + (
    "dxx_a", "dxx_b", "urine_a", "urine_b",
)
_SOURCE_COLUMNS = {
    **dict(d95.COLUMNS),
    "bmx_a": BMX_COLUMNS,
    "bmx_b": BMX_COLUMNS,
    "dxx_a": DXA_COLUMNS,
    "dxx_b": DXA_COLUMNS,
    "urine_a": URINE_COLUMNS,
    "urine_b": URINE_COLUMNS,
}
SOURCE_COLUMNS = MappingProxyType(_SOURCE_COLUMNS)

SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA,
    "cycles": list(CYCLES),
    "columns": {name: list(SOURCE_COLUMNS[name]) for name in SOURCE_TABLES},
    "dxa_replicates": list(DXA_MULT_VALUES),
    "lean_units": "kg_from_four_observed_grams",
    "height_units": "cm",
    "urine_albumin_units": "ug/mL",
    "urine_creatinine_units": "mg/dL",
    "weight": "WTSCY4YR",
    "base_schema_sha256": d95.SOURCE_SCHEMA_SHA256,
    "encoder_fields_added": False,
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

_BMX_KEYS = {f"bmx_{cycle.lower()}" for cycle in CYCLES}
_DXA_KEYS = {f"dxx_{cycle.lower()}" for cycle in CYCLES}
_URINE_KEYS = {f"urine_{cycle.lower()}" for cycle in CYCLES}
_OUTPUT_FIELDS = (
    "height_cm", "lean_kg", "urine_albumin_ug_ml", "urine_creatinine_mg_dl",
    "eligible",
)


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    require(array.dtype.kind != "O")
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _readonly_scalar(value: object, dtype=bool) -> np.ndarray:
    scalar = np.asarray(value, dtype=dtype)
    require(scalar.ndim == 0)
    result = np.frombuffer(scalar.tobytes(), dtype=scalar.dtype).reshape(())
    result.setflags(write=False)
    return result


def _number(value: object, *, missing: bool = True) -> float:
    if value is None:
        if missing:
            return math.nan
        raise ValueError(ERROR) from None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(ERROR) from None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    if math.isnan(number) and missing:
        return math.nan
    require(math.isfinite(number))
    return number


def _integer(value: object, *, missing: bool = False) -> int | None:
    number = _number(value, missing=missing)
    if math.isnan(number):
        return None
    require(number.is_integer())
    return int(number)


def _seqn(value: object) -> int:
    result = _integer(value)
    require(result is not None and result > 0)
    return result


def _canonical_tables(tables: Mapping) -> dict[str, tuple[dict, ...]]:
    require(isinstance(tables, Mapping) and set(tables) == set(SOURCE_TABLES))
    canonical: dict[str, tuple[dict, ...]] = {}
    for name in SOURCE_TABLES:
        rows = tables[name]
        require(not isinstance(rows, (str, bytes)))
        columns = SOURCE_COLUMNS[name]
        canonical_rows = []
        seen = set()
        consumed = 0
        try:
            for raw in rows:
                consumed += 1
                require(consumed <= MAX_ROWS_PER_TABLE)
                require(isinstance(raw, Mapping) and set(raw) == set(columns))
                seqn = _seqn(raw["SEQN"])
                row = {"SEQN": seqn}
                for column in columns[1:]:
                    if name in _DXA_KEYS and column == "_MULT_":
                        value = _integer(raw[column])
                        require(value in DXA_MULT_VALUES)
                        row[column] = value
                    else:
                        row[column] = _number(raw[column])
                key = (seqn, row["_MULT_"]) if name in _DXA_KEYS else seqn
                require(key not in seen)
                seen.add(key)
                canonical_rows.append(row)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            raise ValueError(ERROR) from None
        if name in _DXA_KEYS:
            canonical_rows.sort(key=lambda item: (item["SEQN"], item["_MULT_"]))
        else:
            canonical_rows.sort(key=lambda item: item["SEQN"])
        canonical[name] = tuple(canonical_rows)
    return canonical


def _dxa_person_lean(rows: tuple[dict, ...]) -> dict[int, float]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["SEQN"], []).append(row)

    result = {}
    for seqn, records in grouped.items():
        require(len(records) == len(DXA_MULT_VALUES))
        require(tuple(row["_MULT_"] for row in records) == DXA_MULT_VALUES)
        qualifying = []
        values_by_record = []
        flags_by_record = []
        for row in records:
            scan_observed = row["DXAEXSTS"] == 1
            flags = tuple(
                (row[imputed_column], row[valid_column])
                for imputed_column, valid_column, _value_column in DXA_REGIONS
            )
            values = tuple(row[value_column] for _, _, value_column in DXA_REGIONS)
            flags_observed = all(imputed == 0 and valid == 0 for imputed, valid in flags)
            values_observed = all(math.isfinite(value) and value > 0 for value in values)
            qualifying.append(bool(scan_observed and flags_observed and values_observed))
            flags_by_record.append(flags)
            values_by_record.append(values)

        # A consistently unavailable person remains outside the domain. Only a
        # partially qualifying set of repeated records signals source conflict.
        if any(qualifying) and not all(qualifying):
            raise ValueError(ERROR)
        if not all(qualifying):
            continue

        require(all(flags == flags_by_record[0] for flags in flags_by_record[1:]))
        reference_values = values_by_record[0]
        require(all(values == reference_values for values in values_by_record[1:]))
        result[seqn] = float(sum(reference_values) / 1000.0)
    return result


def _positive_value_map(rows: tuple[dict, ...], column: str) -> dict[int, float]:
    result = {}
    for row in rows:
        value = _number(row[column])
        result[row["SEQN"]] = value if math.isfinite(value) and value > 0 else math.nan
    return result


def _freeze_scalar(value: object) -> tuple:
    if value is None:
        return ("missing",)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, Real):
        number = float(value)
        return ("nan",) if math.isnan(number) else ("number", number)
    raise ValueError(ERROR) from None


def _freeze_rows(tables: Mapping[str, tuple[dict, ...]]) -> tuple:
    frozen = []
    for name in SOURCE_TABLES:
        frozen.append((name, tuple(
            tuple(_freeze_scalar(row[column]) for column in SOURCE_COLUMNS[name])
            for row in tables[name]
        )))
    return tuple(frozen)


def _report(supported: bool) -> dict:
    return {
        "schema": SCHEMA,
        "status": "supported_source_only" if supported else "unsupported_source",
        "combined_support": bool(supported),
        "clinical_analysis_performed": False,
        "patient_content_emitted": False,
        "roster_counts_disclosed": False,
        "component_support_disclosed": False,
        "encoder_fields_added": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def _validate_report(report: object) -> None:
    require(type(report) is dict and set(report) == set(_REPORT_KEYS))
    require(report["schema"] == SCHEMA)
    require(type(report["combined_support"]) is bool)
    require(report["status"] == (
        "supported_source_only" if report["combined_support"] else "unsupported_source"
    ))
    for key in (
        "clinical_analysis_performed", "patient_content_emitted",
        "roster_counts_disclosed", "component_support_disclosed",
        "encoder_fields_added",
    ):
        require(report[key] is False)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateRenalContextSourceD113:
    """Private D113 arrays on the unchanged D95 cystatin sample roster."""

    original: d95.PrivateCystatinSourceD95
    height_cm: np.ndarray
    lean_kg: np.ndarray
    urine_albumin_ug_ml: np.ndarray
    urine_creatinine_mg_dl: np.ndarray
    eligible: np.ndarray
    source_rows: tuple
    design_valid: bool
    source_complete: bool
    unresolved: bool
    combined_support: bool

    def __post_init__(self) -> None:
        require(type(self.original) is d95.PrivateCystatinSourceD95)
        n = len(self.original.seqn)
        for name in _OUTPUT_FIELDS[:-1]:
            value = _readonly(getattr(self, name), np.float64)
            require(value.shape == (n,))
            require(not np.isinf(value).any())
            finite = np.isfinite(value)
            require(bool((value[finite] > 0).all()))
            object.__setattr__(self, name, value)
        eligible = _readonly(self.eligible, bool)
        require(eligible.shape == (n,))
        measurements = np.column_stack((self.height_cm, self.lean_kg,
                                        self.urine_albumin_ug_ml,
                                        self.urine_creatinine_mg_dl))
        measured = np.isfinite(measurements).all(axis=1) & (measurements > 0).all(axis=1)
        require(np.array_equal(eligible, self.original.eligible & measured))
        object.__setattr__(self, "eligible", eligible)
        require(type(self.source_rows) is tuple)
        require(type(self.design_valid) is bool and self.design_valid == self.original.design_valid)
        require(type(self.source_complete) is bool and self.source_complete is True)
        require(type(self.unresolved) is bool and self.unresolved is False)
        require(type(self.combined_support) is bool)
        cycle = self.original.cycle
        joint_counts_pass = all(
            int(np.count_nonzero(eligible & (cycle == CYCLE_INDEX[item]))) >= MIN_CYCLE_PEOPLE
            for item in CYCLES
        )
        require(self.combined_support == bool(
            self.original.combined_support and self.design_valid and joint_counts_pass
        ))

    @property
    def seqn(self):
        return self.original.seqn

    @property
    def cycle(self):
        return self.original.cycle

    @property
    def weight(self):
        return self.original.weight

    @property
    def weights(self):
        return self.original.weights

    @property
    def design_index(self):
        return self.original.design_index

    @property
    def roster_keys(self):
        return self.original.roster_keys

    @property
    def roster_seqn(self):
        return self.original.roster_seqn

    @property
    def roster_cycle(self):
        return self.original.roster_cycle

    @property
    def roster_weights(self):
        return self.original.roster_weights

    @property
    def roster_stratum(self):
        return self.original.roster_stratum

    @property
    def roster_psu(self):
        return self.original.roster_psu

    @property
    def source_supported(self):
        return self.combined_support

    def __repr__(self) -> str:
        return "<PrivateD113RenalContextSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _joint_projection(tables: Mapping) -> tuple[dict, PrivateRenalContextSourceD113]:
    canonical = _canonical_tables(tables)

    base_tables = {}
    for name in d95.ALL_KEYS:
        if name in _BMX_KEYS:
            base_tables[name] = tuple(
                {column: row[column] for column in d95.BMI_COLUMNS}
                for row in canonical[name]
            )
        else:
            base_tables[name] = canonical[name]
    original_report, original = d95.project_tables(base_tables)
    d95.validate_aggregate(original_report)

    index = {
        (int(cycle), int(seqn)): i
        for i, (cycle, seqn) in enumerate(zip(original.cycle, original.seqn))
    }
    n = len(original.seqn)
    height = np.full(n, np.nan, dtype=np.float64)
    lean = np.full(n, np.nan, dtype=np.float64)
    urine_albumin = np.full(n, np.nan, dtype=np.float64)
    urine_creatinine = np.full(n, np.nan, dtype=np.float64)

    for cycle in CYCLES:
        code = CYCLE_INDEX[cycle]
        bmx = {row["SEQN"]: row for row in canonical[f"bmx_{cycle.lower()}"]}
        urine_rows = canonical[f"urine_{cycle.lower()}"]
        urine_albumin_by_seqn = _positive_value_map(urine_rows, "URXUMA")
        urine_creatinine_by_seqn = _positive_value_map(urine_rows, "URXUCR")
        lean_by_seqn = _dxa_person_lean(canonical[f"dxx_{cycle.lower()}"])

        roster_indices = np.flatnonzero(original.cycle == code)
        for i in roster_indices:
            seqn = int(original.seqn[i])
            bmx_row = bmx.get(seqn)
            if bmx_row is not None:
                value = _number(bmx_row["BMXHT"])
                if math.isfinite(value) and value > 0:
                    height[i] = value
            if seqn in lean_by_seqn:
                lean[i] = lean_by_seqn[seqn]
            value = urine_albumin_by_seqn.get(seqn, math.nan)
            if math.isfinite(value) and value > 0:
                urine_albumin[i] = value
            value = urine_creatinine_by_seqn.get(seqn, math.nan)
            if math.isfinite(value) and value > 0:
                urine_creatinine[i] = value

    measurements = np.column_stack((height, lean, urine_albumin, urine_creatinine))
    measured = np.isfinite(measurements).all(axis=1) & (measurements > 0).all(axis=1)
    eligible = np.asarray(original.eligible, dtype=bool) & measured
    joint_counts_pass = all(
        int(np.count_nonzero(eligible & (original.cycle == CYCLE_INDEX[item]))) >= MIN_CYCLE_PEOPLE
        for item in CYCLES
    )
    support = bool(original.combined_support and original.design_valid and joint_counts_pass)
    private = PrivateRenalContextSourceD113(
        original=original,
        height_cm=_readonly(height, np.float64),
        lean_kg=_readonly(lean, np.float64),
        urine_albumin_ug_ml=_readonly(urine_albumin, np.float64),
        urine_creatinine_mg_dl=_readonly(urine_creatinine, np.float64),
        eligible=_readonly(eligible, bool),
        source_rows=_freeze_rows(canonical),
        design_valid=bool(original.design_valid),
        source_complete=True,
        unresolved=False,
        combined_support=support,
    )
    return _report(support), private


def project(tables: Mapping) -> tuple[dict, PrivateRenalContextSourceD113]:
    """Project synthetic or caller-supplied A/B tables without file access."""
    try:
        report, private = _joint_projection(tables)
        _validate_report(report)
        return report, private
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def project_tables(tables: Mapping) -> tuple[dict, PrivateRenalContextSourceD113]:
    """D95-style alias for :func:`project`."""
    return project(tables)


def aggregate_support(value: PrivateRenalContextSourceD113 | Mapping) -> dict:
    try:
        if isinstance(value, PrivateRenalContextSourceD113):
            result = _report(value.combined_support)
        else:
            result = dict(value)
        _validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_aggregate(report: object) -> None:
    try:
        _validate_report(report)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateRenalContextSourceD113) -> Mapping[str, object]:
    """Return the D95 arrays plus D113 covariates and the joint domain mask."""
    require(type(value) is PrivateRenalContextSourceD113)
    result = dict(d95.effect_arrays(value.original))
    result.update({
        "height_cm": value.height_cm,
        "lean_kg": value.lean_kg,
        "urine_albumin_ug_ml": value.urine_albumin_ug_ml,
        "urine_creatinine_mg_dl": value.urine_creatinine_mg_dl,
        "eligible": value.eligible,
        "source_supported": _readonly_scalar(value.combined_support, bool),
        "combined_support": value.combined_support,
        "source_complete": value.source_complete,
        "unresolved": value.unresolved,
    })
    return MappingProxyType(result)


def _array_equal(left: object, right: object) -> bool:
    if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
        return False
    return (left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes(order="C") == right.tobytes(order="C"))


def private_equal(left: PrivateRenalContextSourceD113,
                  right: PrivateRenalContextSourceD113) -> bool:
    require(type(left) is PrivateRenalContextSourceD113
            and type(right) is PrivateRenalContextSourceD113)
    if (not d95.private_equal(left.original, right.original)
            or left.source_rows != right.source_rows
            or (left.design_valid, left.source_complete, left.unresolved,
                left.combined_support)
            != (right.design_valid, right.source_complete, right.unresolved,
                right.combined_support)):
        return False
    return all(_array_equal(getattr(left, name), getattr(right, name))
               for name in _OUTPUT_FIELDS)


__all__ = [
    "SCHEMA", "SOURCE_TABLES", "SOURCE_COLUMNS", "SOURCE_SCHEMA_SHA256",
    "PrivateRenalContextSourceD113", "project", "project_tables",
    "aggregate_support", "validate_aggregate", "effect_arrays", "private_equal",
]
