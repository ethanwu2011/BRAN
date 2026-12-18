"""NHANES G and H symbol-coding source projection for D89. No I/O or fitting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from numbers import Real

import numpy as np

import bran_fatigue_grip_source_d79 as d79
from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_cognitive_source_d89_invalid"
SCHEMA = "bran-cognitive-source-d89-v1"
CYCLES = ("G", "H")
CYCLE_INDEX = {"G": 1, "H": 2}
EXPECTED_CYCLE_LABELS = d79.EXPECTED_CYCLE_LABELS
DPQ_ITEMS = d79.DPQ_ITEMS
TARGET = "DPQ040"
COMPANION = d79.COMPANION
COLUMNS = {
    "demo": ("SEQN",),
    "dpq": ("SEQN", *DPQ_ITEMS),
    "cfq": ("SEQN", "CFDDS", "CFDDPP", "CFDDRNC", "CFASTAT", "CFALANG"),
    "bmx": ("SEQN", "BMXBMI"),
}
HEMOGLOBIN_INDEX = FIELDS.index("hemoglobin")
CBC_INDICES = tuple(FIELDS.index(name) for name in CBC_FIELDS)
MIN_CYCLE_PEOPLE = 200
MIN_PER_FATIGUE_LEVEL = 20
REPORT_FLAGS = (
    "clinical_analysis_performed", "patient_content_emitted",
    "interview_exam_same_day_claimed", "other_cognitive_scores_read",
)


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _readonly(value, dtype=None):
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _numeric(value):
    if value is None:
        return math.nan
    require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real))
    result = float(value)
    require(not math.isinf(result))
    return result


def _status(value, allowed):
    number = _numeric(value)
    if math.isnan(number):
        return -1
    require(number.is_integer() and int(number) in allowed)
    return int(number)


def _cognitive(row):
    score = _numeric(row["CFDDS"])
    practice = _status(row["CFDDPP"], {1, 2, 3})
    reason = _status(row["CFDDRNC"], {2, 3, 5, 6, 7})
    component = _status(row["CFASTAT"], {1, 2, 3, 4, 5, 6})
    language = _status(row["CFALANG"], {1, 2, 3})
    if math.isfinite(score):
        require(score.is_integer() and 0 <= score <= 133)
        require(practice == 1 and component in (1, 2, 3)
                and language in (1, 2, 3) and reason == -1)
    return score, practice, reason, component, language


def _tables(rows_by_cycle, kind, demos=None):
    require(isinstance(rows_by_cycle, Mapping) and set(rows_by_cycle) == set(CYCLES))
    result = {}
    for letter in CYCLES:
        table = {}
        for row in rows_by_cycle[letter]:
            require(isinstance(row, Mapping) and set(row) == set(COLUMNS[kind]))
            key = nhanes_numeric_key(row["SEQN"])
            require(key not in table and (demos is None or key in demos[letter]))
            table[key] = row
        result[letter] = table
    return result


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCognitiveD89:
    seqn: np.ndarray
    cycle_index: np.ndarray
    values21: np.ndarray
    observed21: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    age_eligible: np.ndarray
    age_years: np.ndarray
    age_topcoded: np.ndarray
    female: np.ndarray
    race: np.ndarray
    education: np.ndarray
    pir: np.ndarray
    smoking: np.ndarray
    dpq_items: np.ndarray
    target: np.ndarray
    companion: np.ndarray
    bmi_kg_m2: np.ndarray
    dsst: np.ndarray
    practice_code: np.ndarray
    reason_code: np.ndarray
    component_code: np.ndarray
    language_code: np.ndarray
    cognitive_row_present: np.ndarray
    eligible: np.ndarray
    source_weight: np.ndarray
    design_index: np.ndarray
    roster_seqn: np.ndarray
    roster_weight: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    roster_cycle: np.ndarray
    source_cognitive_seqn: np.ndarray
    source_cognitive_cycle: np.ndarray
    source_dsst: np.ndarray
    source_practice_code: np.ndarray
    source_reason_code: np.ndarray
    source_component_code: np.ndarray
    source_language_code: np.ndarray

    def __repr__(self):
        return "<PrivateCognitiveD89 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right):
    require(type(left) is PrivateCognitiveD89 and type(right) is PrivateCognitiveD89)
    for item in fields(PrivateCognitiveD89):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if (a.shape != b.shape or a.dtype != b.dtype
                or a.tobytes(order="C") != b.tobytes(order="C")):
            return False
    return True


def _vector(frame, name, n, kind):
    array = np.asarray(getattr(frame, name))
    require(array.shape == (n,) and array.dtype.kind in kind)
    return array


def _frame_and_roster(frame, roster_cycle, roster_seqn, roster_weight, demos):
    require(getattr(frame, "name", None) == "nhanes_2011_2014_d79"
            and tuple(getattr(frame, "cycle_labels", ())) == EXPECTED_CYCLE_LABELS)
    seqn = np.asarray(frame.seqn)
    require(seqn.ndim == 1 and seqn.dtype.kind in "iu" and np.all(seqn > 0))
    n = len(seqn)
    cycle = _vector(frame, "cycle_index", n, "iu")
    require(np.isin(cycle, (1, 2)).all()
            and len(set(zip(cycle.tolist(), seqn.tolist()))) == n)
    vectors = {}
    for name in ("age_value", "age_lower", "age_upper", "age_years", "weight"):
        vectors[name] = _vector(frame, name, n, "f")
    for name in ("age_kind", "female", "race", "education", "pir", "smoking", "design_index"):
        vectors[name] = _vector(frame, name, n, "iu")
    for name in ("age_eligible", "age_topcoded"):
        vectors[name] = _vector(frame, name, n, "b")
    require(np.isin(vectors["female"], (0, 1)).all()
            and np.isin(vectors["race"], (1, 2, 3, 4, 5)).all())
    for name in ("education", "pir", "smoking"):
        require(np.isin(vectors[name], (0, 1, 2, 3)).all())
    values, observed = np.asarray(frame.values21), np.asarray(frame.observed21)
    require(values.shape == observed.shape == (n, len(FIELDS))
            and values.dtype.kind == "f" and observed.dtype.kind == "b"
            and np.isfinite(values[observed]).all()
            and np.isnan(values[~observed]).all()
            and (observed[:, CBC_INDICES].sum(axis=1) >= 2).all())
    index = vectors["design_index"]
    strata, psu = np.asarray(frame.design_stratum), np.asarray(frame.design_psu)
    rc, rs, rw = np.asarray(roster_cycle), np.asarray(roster_seqn), np.asarray(roster_weight)
    require(strata.ndim == 1 and strata.dtype.kind in "iu"
            and psu.shape == strata.shape and psu.dtype.kind in "iu"
            and rc.shape == rs.shape == rw.shape == strata.shape
            and rc.dtype.kind in "iu" and rs.dtype.kind in "iu" and rw.dtype.kind == "f"
            and np.all(strata > 0) and np.all(psu > 0) and np.all(rs > 0)
            and np.isin(rc, (1, 2)).all()
            and np.isfinite(rw).all() and np.all(rw > 0)
            and len(set(zip(rc.tolist(), rs.tolist()))) == len(rc)
            and np.all((index >= -1) & (index < len(rc))))
    assigned = index >= 0
    roster_lookup = {key: i for i, key in enumerate(zip(rc.tolist(), rs.tolist()))}
    expected_index = np.asarray([
        roster_lookup.get(key, -1) for key in zip(cycle.tolist(), seqn.tolist())
    ], dtype=np.int64)
    require(np.array_equal(index, expected_index)
            and np.isfinite(vectors["weight"]).all()
            and np.all(vectors["weight"] >= 0)
            and np.array_equal(assigned, vectors["weight"] > 0))
    require(len(set(index[assigned].tolist())) == int(assigned.sum())
            and np.array_equal(rc[index[assigned]], cycle[assigned])
            and np.array_equal(rs[index[assigned]], seqn[assigned])
            and np.array_equal(rw[index[assigned]], vectors["weight"][assigned]))
    for letter, code in CYCLE_INDEX.items():
        require({str(int(key)) for key in seqn[cycle == code]}.issubset(demos[letter])
                and {str(int(key)) for key in rs[rc == code]}.issubset(demos[letter]))
    return vectors


def validate_report(report):
    try:
        require(type(report) is dict
                and set(report) == {"schema", "status", "combined_support", *REPORT_FLAGS}
                and report["schema"] == SCHEMA
                and type(report["combined_support"]) is bool
                and report["status"] == ("supported_source_only" if report["combined_support"]
                                          else "unsupported_source")
                and all(report[name] is False for name in REPORT_FLAGS))
    except Exception:
        raise ValueError(ERROR) from None


def build(frame, roster_cycle, dpq_rows_by_cycle, cfq_rows_by_cycle,
          bmx_rows_by_cycle, demo_rows_by_cycle, *, roster_seqn, roster_weight):
    """Return one aggregate support report and an in-memory projection that cannot be serialized."""
    try:
        demos = _tables(demo_rows_by_cycle, "demo")
        dpq = _tables(dpq_rows_by_cycle, "dpq", demos)
        cfq = _tables(cfq_rows_by_cycle, "cfq", demos)
        bmx = _tables(bmx_rows_by_cycle, "bmx", demos)
        vectors = _frame_and_roster(frame, roster_cycle, roster_seqn, roster_weight, demos)
        # Validate every projected cognitive record, including people outside
        # the physiological frame, before assigning the analytic domain.
        cognition = {letter: {key: _cognitive(row) for key, row in cfq[letter].items()}
                     for letter in CYCLES}
        for rows in dpq.values():
            for row in rows.values():
                for item in DPQ_ITEMS:
                    d79._dpq(row[item])
        n = len(frame.seqn)
        items = np.full((n, len(DPQ_ITEMS)), np.nan)
        target = np.full(n, np.nan)
        companion = np.full(n, np.nan)
        bmi = np.full(n, np.nan)
        dsst = np.full(n, np.nan)
        practice, reason, component, language = [np.full(n, -1, np.int8) for _ in range(4)]
        present = np.zeros(n, bool)
        eligible = np.zeros(n, bool)
        for i in range(n):
            letter = CYCLES[int(frame.cycle_index[i]) - 1]
            key = str(int(frame.seqn[i]))
            if key in dpq[letter]:
                items[i] = [d79._dpq(dpq[letter][key][name]) for name in DPQ_ITEMS]
                if np.isfinite(items[i]).all():
                    target[i] = items[i, DPQ_ITEMS.index(TARGET)]
                    companion[i] = sum(items[i, DPQ_ITEMS.index(name)] for name in COMPANION)
            if key in bmx[letter]:
                bmi[i] = d79._positive(bmx[letter][key]["BMXBMI"])
            if key in cognition[letter]:
                present[i] = True
                dsst[i], practice[i], reason[i], component[i], language[i] = cognition[letter][key]
            age = float(frame.age_value[i])
            hb = float(frame.values21[i, HEMOGLOBIN_INDEX])
            eligible[i] = bool(
                frame.age_kind[i] == 0 and math.isfinite(age) and age.is_integer()
                and 60 <= age <= 79 and not frame.age_topcoded[i]
                and frame.observed21[i, HEMOGLOBIN_INDEX] and hb > 0
                and math.isfinite(bmi[i]) and bmi[i] > 0 and math.isfinite(target[i])
                and math.isfinite(companion[i]) and math.isfinite(dsst[i])
                and frame.design_index[i] >= 0 and math.isfinite(frame.weight[i])
                and frame.weight[i] > 0)
        support = True
        for code in (1, 2):
            selected = eligible & (frame.cycle_index == code)
            support &= int(selected.sum()) >= MIN_CYCLE_PEOPLE
            support &= all(int(np.count_nonzero(selected & (target == level))) >= MIN_PER_FATIGUE_LEVEL
                           for level in range(4))
            these = np.asarray(roster_cycle) == code
            support &= bool(these.any())
            for stratum in np.unique(frame.design_stratum[these]):
                support &= len(np.unique(frame.design_psu[these & (frame.design_stratum == stratum)])) >= 2
        data = {name: _readonly(getattr(frame, name)) for name in (
            "seqn", "cycle_index", "values21", "observed21", "age_value", "age_lower",
            "age_upper", "age_kind", "age_eligible", "age_years", "age_topcoded",
            "female", "race", "education", "pir", "smoking")}
        data.update({name: _readonly(value) for name, value in {
            "dpq_items": items, "target": target, "companion": companion,
            "bmi_kg_m2": bmi, "dsst": dsst, "practice_code": practice,
            "reason_code": reason, "component_code": component, "language_code": language,
            "cognitive_row_present": present, "eligible": eligible,
            "source_weight": vectors["weight"], "design_index": vectors["design_index"],
            "roster_seqn": roster_seqn, "roster_weight": roster_weight,
            "roster_stratum": frame.design_stratum, "roster_psu": frame.design_psu,
            "roster_cycle": roster_cycle,
        }.items()})
        # Keep the complete projected component for replay, including
        # valid people who have no row in the physiological frame.
        source_rows = [(CYCLE_INDEX[letter], int(key), cognition[letter][key])
                       for letter in CYCLES for key in sorted(cognition[letter], key=int)]
        data["source_cognitive_seqn"] = _readonly([row[1] for row in source_rows], np.int64)
        data["source_cognitive_cycle"] = _readonly([row[0] for row in source_rows], np.int8)
        for position, name in enumerate(("dsst", "practice_code", "reason_code",
                                         "component_code", "language_code")):
            data["source_" + name] = _readonly(
                [row[2][position] for row in source_rows], np.float64 if position == 0 else np.int8)
        private = PrivateCognitiveD89(**data)
        report = {"schema": SCHEMA, "status": "supported_source_only" if support else "unsupported_source",
                  "combined_support": bool(support), **{name: False for name in REPORT_FLAGS}}
        validate_report(report)
        return report, private
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
