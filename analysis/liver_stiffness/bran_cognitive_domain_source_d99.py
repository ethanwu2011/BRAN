"""D99 joint DSST and delayed-recall source projection.

The caller supplies the hash-checked D89 in-memory frame and projected G and H
rows. This module does no file I/O, source hash checks, checkpoint loading or
effect estimation. It reuses the sealed D89 projection for the original
fields and adds only the listed CERAD delayed-recall fields. Projection
objects refuse serialization and their reprs do not show row values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

import bran_cognitive_source_d89 as d89
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran-cognitive-domain-source-d99-invalid"
SCHEMA = "bran-cognitive-domain-source-d99-v1"
CYCLES = d89.CYCLES
CYCLE_INDEX = d89.CYCLE_INDEX
EXPECTED_CYCLE_LABELS = d89.EXPECTED_CYCLE_LABELS
DPQ_ITEMS = d89.DPQ_ITEMS
TARGET = d89.TARGET
COMPANION = d89.COMPANION
MIN_CYCLE_PEOPLE = d89.MIN_CYCLE_PEOPLE
MIN_PER_FATIGUE_LEVEL = d89.MIN_PER_FATIGUE_LEVEL
MAX_CYCLE_FRAME = 25_000

DEMO_COLUMNS = d89.COLUMNS["demo"]
DPQ_COLUMNS = d89.COLUMNS["dpq"]
CFQ_COLUMNS = (
    "SEQN", "CFDDS", "CFDDPP", "CFDDRNC", "CFASTAT", "CFALANG",
    "CFDCSR", "CFDCCS", "CFDCRNC",
)
OLD_CFQ_COLUMNS = d89.COLUMNS["cfq"]
BMX_COLUMNS = d89.COLUMNS["bmx"]
COLUMNS = MappingProxyType({
    "demo": DEMO_COLUMNS,
    "dpq": DPQ_COLUMNS,
    "cfq": CFQ_COLUMNS,
    "bmx": BMX_COLUMNS,
})
ALL_KEYS = tuple(f"{kind}_{cycle.lower()}" for cycle in CYCLES for kind in COLUMNS)
TYPE_REGISTRY = MappingProxyType({
    name: MappingProxyType({column: "numeric" for column in columns})
    for name, columns in COLUMNS.items()
})
SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA,
    "cycles": list(CYCLES),
    "cycle_index": dict(CYCLE_INDEX),
    "columns": {name: list(columns) for name, columns in COLUMNS.items()},
    "old_cfq_columns": list(OLD_CFQ_COLUMNS),
    "memory_fields": ["CFDCSR", "CFDCCS", "CFDCRNC"],
    "encoder_fields": list(d89.FIELDS),
    "memory_excluded_from_encoder": True,
    "max_cycle_frame": MAX_CYCLE_FRAME,
    "min_cycle_people": MIN_CYCLE_PEOPLE,
    "min_per_fatigue_level": MIN_PER_FATIGUE_LEVEL,
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

REPORT_FLAGS = tuple(name for name in d89.REPORT_FLAGS
                     if name != "other_cognitive_scores_read") + (
                         "undeclared_cognitive_scores_read",
                     )
DEFERRED_FIELDS = ("alt_got", "ast_got")
ADMITTED_FIELDS = tuple(name for name in d89.FIELDS if name not in DEFERRED_FIELDS)


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _readonly(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _readonly_scalar(value, dtype=bool) -> np.ndarray:
    scalar = np.asarray(value, dtype=dtype)
    require(scalar.ndim == 0)
    result = np.frombuffer(scalar.tobytes(), dtype=scalar.dtype).reshape(())
    result.setflags(write=False)
    return result


def _number(value) -> float:
    if value is None:
        return math.nan
    require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real))
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    require(not math.isinf(number))
    return number


def _integer(value, accepted: set[int] | None = None) -> int:
    number = _number(value)
    if math.isnan(number):
        return -1
    require(number.is_integer())
    result = int(number)
    if accepted is not None:
        require(result in accepted)
    return result


def _score(value) -> float:
    number = _number(value)
    if math.isnan(number):
        return math.nan
    require(number.is_integer() and 0 <= number <= 10)
    return number


def _freeze(value):
    if value is None:
        return ("missing",)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(ERROR)
    number = float(value)
    require(not math.isinf(number))
    return ("nan",) if math.isnan(number) else ("number", number)


def _rows_by_cycle(rows_by_cycle, kind: str, demos=None):
    require(isinstance(rows_by_cycle, Mapping) and set(rows_by_cycle) == set(CYCLES))
    columns = COLUMNS[kind]
    result = {}
    raw_tokens = []
    for cycle in CYCLES:
        rows = rows_by_cycle[cycle]
        require(not isinstance(rows, (str, bytes)))
        table = {}
        count = 0
        for row in rows:
            count += 1
            require(count <= MAX_CYCLE_FRAME)
            require(isinstance(row, Mapping) and set(row) == set(columns))
            for column in columns:
                _number(row[column])
            key = nhanes_numeric_key(row["SEQN"])
            require(key not in table)
            if demos is not None:
                require(key in demos[cycle])
            table[key] = row
        result[cycle] = table
        for key in sorted(table, key=int):
            row = table[key]
            raw_tokens.append((CYCLE_INDEX[cycle], int(key),
                               tuple(_freeze(row[column]) for column in columns)))
    require(sum(len(result[cycle]) for cycle in CYCLES) <= MAX_CYCLE_FRAME)
    return result, tuple(raw_tokens)


def _memory_status(row):
    score = _score(row["CFDCSR"])
    completion = _integer(row["CFDCCS"], {1, 2, 3})
    reason = _integer(row["CFDCRNC"], set(range(1, 8)))
    if math.isfinite(score):
        require(completion in (1, 2))
    if completion == 1:
        require(reason == -1)
    return score, completion, reason


def _validate_memory_assessment(row):
    score, completion, reason = _memory_status(row)
    component = _integer(row["CFASTAT"], set(range(1, 7)))
    language = _integer(row["CFALANG"], set(range(1, 4)))
    if math.isfinite(score):
        require(component in (1, 2, 3) and language in (1, 2, 3))
    return score, completion, reason


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCognitiveDomainD99:
    base: d89.PrivateCognitiveD89
    delayed_recall: np.ndarray
    cerad_completion: np.ndarray
    cerad_reason: np.ndarray
    memory_row_present: np.ndarray
    joint_eligible: np.ndarray
    source_memory_seqn: np.ndarray
    source_memory_cycle: np.ndarray
    source_delayed_recall: np.ndarray
    source_cerad_completion: np.ndarray
    source_cerad_reason: np.ndarray
    source_cfq_rows: tuple
    combined_support: bool

    def __repr__(self):
        return "<PrivateCognitiveDomainD99 withheld>"

    __str__ = __repr__

    def __getattr__(self, name):
        base = object.__getattribute__(self, "base")
        return getattr(base, name)

    @property
    def source_rows(self):
        """Canonical projected D99 table tokens for replay."""
        return self.source_cfq_rows

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _array_equal(left, right) -> bool:
    return (type(left) is np.ndarray and type(right) is np.ndarray
            and left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes(order="C") == right.tobytes(order="C"))


def private_equal(left, right) -> bool:
    require(type(left) is PrivateCognitiveDomainD99
            and type(right) is PrivateCognitiveDomainD99)
    if not d89.private_equal(left.base, right.base):
        return False
    for name in (
        "delayed_recall", "cerad_completion", "cerad_reason", "memory_row_present",
        "joint_eligible", "source_memory_seqn", "source_memory_cycle",
        "source_delayed_recall", "source_cerad_completion", "source_cerad_reason",
    ):
        if not _array_equal(getattr(left, name), getattr(right, name)):
            return False
    return left.source_cfq_rows == right.source_cfq_rows \
        and left.combined_support == right.combined_support


def _report(supported: bool) -> dict:
    result = {
        "schema": SCHEMA,
        "status": "supported_source_only" if supported else "unsupported_source",
        "combined_support": bool(supported),
    }
    result.update({name: False for name in REPORT_FLAGS})
    return result


def validate_report(report) -> None:
    require(isinstance(report, dict)
            and set(report) == {"schema", "status", "combined_support", *REPORT_FLAGS})
    require(report["schema"] == SCHEMA
            and type(report["combined_support"]) is bool
            and report["status"] == (
                "supported_source_only" if report["combined_support"] else "unsupported_source")
            and all(report[name] is False for name in REPORT_FLAGS))


def _joint_support(base, joint: np.ndarray) -> bool:
    cycle = np.asarray(base.cycle_index)
    target = np.asarray(base.target)
    roster_cycle = np.asarray(base.roster_cycle)
    strata = np.asarray(base.roster_stratum)
    psu = np.asarray(base.roster_psu)
    support = True
    for code in (1, 2):
        selected = joint & (cycle == code)
        support &= int(selected.sum()) >= MIN_CYCLE_PEOPLE
        support &= all(int(np.count_nonzero(selected & (target == level))) >= MIN_PER_FATIGUE_LEVEL
                       for level in range(4))
        in_roster = roster_cycle == code
        support &= bool(in_roster.any())
        for stratum in np.unique(strata[in_roster]):
            support &= len(np.unique(psu[in_roster & (strata == stratum)])) >= 2
    return bool(support)


def _effect_arrays(value: PrivateCognitiveDomainD99) -> Mapping[str, object]:
    require(type(value) is PrivateCognitiveDomainD99)
    base = value.base
    require(len(ADMITTED_FIELDS) == 19
            and tuple(name for name in d89.FIELDS if name not in DEFERRED_FIELDS)
            == ADMITTED_FIELDS)
    retained = np.asarray([name in ADMITTED_FIELDS for name in d89.FIELDS], dtype=bool)
    fraction = _readonly(np.mean(base.observed21[:, retained], axis=1), np.float64)
    return MappingProxyType({
        "seqn": base.seqn,
        "cycle": base.cycle_index,
        "cycle_index": base.cycle_index,
        "eligible": value.joint_eligible,
        "joint_eligible": value.joint_eligible,
        "dsst_correct": base.dsst,
        "dsst": base.dsst,
        "delayed_recall": value.delayed_recall,
        "delayed_recall_score": value.delayed_recall,
        "cerad_completion": value.cerad_completion,
        "cerad_reason": value.cerad_reason,
        "memory_observed": _readonly(value.delayed_recall == value.delayed_recall, bool),
        "dpq040": base.target,
        "target": base.target,
        "companion": base.companion,
        "values21": base.values21,
        "observed21": base.observed21,
        "observed_fraction19": fraction,
        "age_value": base.age_value,
        "age_lower": base.age_lower,
        "age_upper": base.age_upper,
        "age_kind": base.age_kind,
        "age_eligible": base.age_eligible,
        "age_years": base.age_years,
        "age_topcoded": base.age_topcoded,
        "female": base.female,
        "race": base.race,
        "education": base.education,
        "pir": base.pir,
        "smoking": base.smoking,
        "language": base.language_code,
        "practice_code": base.practice_code,
        "reason_code": base.reason_code,
        "component_code": base.component_code,
        "cognitive_row_present": base.cognitive_row_present,
        "weight": base.source_weight,
        "weights": base.source_weight,
        "source_weight": base.source_weight,
        "design_index": base.design_index,
        "roster_seqn": base.roster_seqn,
        "roster_weight": base.roster_weight,
        "roster_weights": base.roster_weight,
        "roster_cycle": base.roster_cycle,
        "roster_stratum": base.roster_stratum,
        "roster_psu": base.roster_psu,
        "source_supported": _readonly_scalar(value.combined_support, bool),
        "combined_support": value.combined_support,
        "source_complete": True,
        "unresolved": False,
    })


def build(frame, roster_cycle, dpq_rows_by_cycle, cfq_rows_by_cycle,
          bmx_rows_by_cycle, demo_rows_by_cycle, *, roster_seqn, roster_weight):
    """Build the in-memory D99 joint cognitive projection from projected rows."""
    try:
        require(len(np.asarray(frame.seqn)) <= MAX_CYCLE_FRAME)
        require(len(np.asarray(roster_seqn)) <= MAX_CYCLE_FRAME)
        demos, demo_tokens = _rows_by_cycle(demo_rows_by_cycle, "demo")
        dpq, dpq_tokens = _rows_by_cycle(dpq_rows_by_cycle, "dpq", demos)
        cfq, cfq_tokens = _rows_by_cycle(cfq_rows_by_cycle, "cfq", demos)
        bmx, bmx_tokens = _rows_by_cycle(bmx_rows_by_cycle, "bmx", demos)
        for cycle in CYCLES:
            for row in cfq[cycle].values():
                score, _completion, _reason = _validate_memory_assessment(row)
                dsst = _number(row["CFDDS"])
                component = _integer(row["CFASTAT"], set(range(1, 7)))
                if math.isfinite(score) and math.isfinite(dsst) and component == 3:
                    raise ValueError(ERROR)

        old_cfq = {
            cycle: [{name: row[name] for name in OLD_CFQ_COLUMNS}
                    for row in cfq[cycle].values()]
            for cycle in CYCLES
        }
        base_report, base = d89.build(
            frame, roster_cycle,
            {cycle: list(dpq[cycle].values()) for cycle in CYCLES},
            old_cfq,
            {cycle: list(bmx[cycle].values()) for cycle in CYCLES},
            {cycle: list(demos[cycle].values()) for cycle in CYCLES},
            roster_seqn=roster_seqn, roster_weight=roster_weight,
        )
        d89.validate_report(base_report)
        n = len(base.seqn)
        delayed = np.full(n, np.nan, dtype=np.float64)
        completion = np.full(n, -1, dtype=np.int8)
        reason = np.full(n, -1, dtype=np.int8)
        present = np.zeros(n, dtype=bool)
        for i, seqn in enumerate(base.seqn):
            cycle = CYCLES[int(base.cycle_index[i]) - 1]
            key = str(int(seqn))
            if key not in cfq[cycle]:
                continue
            present[i] = True
            score, code, why = _memory_status(cfq[cycle][key])
            delayed[i], completion[i], reason[i] = score, code, why

        valid_delayed = np.isfinite(delayed) & (completion == 1) & (reason == -1)
        joint = (
            base.eligible
            & valid_delayed
            & np.isin(base.component_code, (1, 2))
        )
        support = _joint_support(base, joint)
        source_memory = []
        for cycle, key, _tokens in cfq_tokens:
            row = cfq[CYCLES[cycle - 1]][str(key)]
            score, code, why = _memory_status(row)
            source_memory.append((cycle, key, score, code, why))
        source_memory_seqn = _readonly([row[1] for row in source_memory], np.int64)
        source_memory_cycle = _readonly([row[0] for row in source_memory], np.int8)
        source_delayed = _readonly([row[2] for row in source_memory], np.float64)
        source_completion = _readonly([row[3] for row in source_memory], np.int8)
        source_reason = _readonly([row[4] for row in source_memory], np.int8)
        raw_rows = (
            ("demo", demo_tokens), ("dpq", dpq_tokens), ("cfq", cfq_tokens),
            ("bmx", bmx_tokens),
        )
        private = PrivateCognitiveDomainD99(
            base=base,
            delayed_recall=_readonly(delayed, np.float64),
            cerad_completion=_readonly(completion, np.int8),
            cerad_reason=_readonly(reason, np.int8),
            memory_row_present=_readonly(present, bool),
            joint_eligible=_readonly(joint, bool),
            source_memory_seqn=source_memory_seqn,
            source_memory_cycle=source_memory_cycle,
            source_delayed_recall=source_delayed,
            source_cerad_completion=source_completion,
            source_cerad_reason=source_reason,
            source_cfq_rows=raw_rows,
            combined_support=support,
        )
        report = _report(support)
        validate_report(report)
        return report, private
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError as exc:
        if str(exc) == ERROR:
            raise
        raise ValueError(ERROR) from None
    except Exception:
        raise ValueError(ERROR) from None


def aggregate_support(value: PrivateCognitiveDomainD99 | Mapping) -> dict:
    try:
        if isinstance(value, PrivateCognitiveDomainD99):
            result = _report(value.combined_support)
        else:
            result = dict(value)
        validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_report = validate_report
validate_aggregate = validate_report
effect_arrays = _effect_arrays
project_tables = build
project = build
qualify_sources = build
SOURCE_TABLES = ALL_KEYS
SOURCE_COLUMNS = COLUMNS
