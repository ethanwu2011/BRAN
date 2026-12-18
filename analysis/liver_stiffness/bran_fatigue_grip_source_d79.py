"""Source qualification for fatigue and handgrip in NHANES G and H (D79).

The caller supplies an in-memory D2R CohortFrame and projected row iterables.
This module opens no files, fits no model and computes no effects. The
interview and examination are linked by cycle and SEQN only. Their exact
collection times are not known to this adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from numbers import Real

import numpy as np

from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_fatigue_grip_source_d79_invalid"
SCHEMA = "bran-fatigue-grip-source-d79-v1"
CYCLES = ("G", "H")
CYCLE_INDEX = {"G": 1, "H": 2}
EXPECTED_CYCLE_LABELS = (
    "2009-2010", "2011-2012", "2013-2014", "2015-2016", "2017-2018"
)
DPQ_ITEMS = tuple(f"DPQ{i:03d}" for i in range(10, 100, 10))
TARGET = "DPQ040"
COMPANION = tuple(item for item in DPQ_ITEMS if item != TARGET)
TRIALS = tuple(f"MGXH{hand}T{trial}" for trial in (1, 2, 3) for hand in (1, 2))
EFFORTS = tuple(name + "E" for name in TRIALS)
COLUMNS = {
    "demo": ("SEQN", "RIDEXPRG"),
    "dpq": ("SEQN", *DPQ_ITEMS),
    "mgx": ("SEQN", "MGDEXSTS", "MGDCGSZ", *TRIALS, *EFFORTS),
    "bmx": ("SEQN", "BMXHT", "BMXBMI"),
}
HEMOGLOBIN_INDEX = FIELDS.index("hemoglobin")
MIN_CYCLE_PEOPLE = 200
MIN_PER_FATIGUE_LEVEL = 20


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _number(value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _integer(value) -> int | None:
    number = _number(value)
    return int(number) if math.isfinite(number) and number.is_integer() else None


def _positive(value) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0 else math.nan


def _dpq(value) -> float:
    number = _number(value)
    if math.isnan(number) or number in (7, 9):
        return math.nan
    require(number in (0, 1, 2, 3))
    return number


def _code(value, accepted: set[int]) -> int:
    number = _integer(value)
    require(number is None or number in accepted)
    return -1 if number is None else number


def _keyed(rows, columns: tuple[str, ...], demo_keys: set[str] | None) -> dict[str, Mapping]:
    result = {}
    for row in rows:
        require(isinstance(row, Mapping) and set(row) == set(columns))
        key = nhanes_numeric_key(row["SEQN"])
        require(key not in result and (demo_keys is None or key in demo_keys))
        result[key] = row
    return result


def _tables(rows_by_cycle, kind: str, demos: dict[str, dict[str, Mapping]] | None = None):
    require(isinstance(rows_by_cycle, Mapping) and set(rows_by_cycle) == set(CYCLES))
    return {
        cycle: _keyed(rows_by_cycle[cycle], COLUMNS[kind],
                      None if demos is None else set(demos[cycle]))
        for cycle in CYCLES
    }


def _readonly(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFatigueGripD79:
    seqn: np.ndarray
    cycle_index: np.ndarray
    dpq_items: np.ndarray
    target: np.ndarray
    companion: np.ndarray
    grip_kg: np.ndarray
    grip_status: np.ndarray
    trials_kg: np.ndarray
    effort_codes: np.ndarray
    height_cm: np.ndarray
    bmi_kg_m2: np.ndarray
    pregnancy_code: np.ndarray
    eligible: np.ndarray
    source_weight: np.ndarray
    design_index: np.ndarray
    roster_seqn: np.ndarray
    roster_weight: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    roster_cycle: np.ndarray

    def __repr__(self):
        return "<PrivateFatigueGripD79 withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right) -> bool:
    require(type(left) is PrivateFatigueGripD79 and type(right) is PrivateFatigueGripD79)
    for item in fields(PrivateFatigueGripD79):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if a.shape != b.shape or a.dtype != b.dtype or \
                a.tobytes(order="C") != b.tobytes(order="C"):
            return False
    return True


def _frame_arrays(frame):
    require(getattr(frame, "name", None) == "nhanes_2011_2014_d79"
            and tuple(getattr(frame, "cycle_labels", ())) == EXPECTED_CYCLE_LABELS)
    seqn = np.asarray(frame.seqn)
    n = len(seqn)
    require(seqn.shape == (n,) and seqn.dtype.kind in "iu" and
            len(set(seqn.tolist())) == n and np.all(seqn > 0))
    vectors = ("cycle_index", "age_kind", "age_value", "weight", "design_index")
    require(all(np.asarray(getattr(frame, key)).shape == (n,) for key in vectors))
    require(np.asarray(frame.values21).shape == np.asarray(frame.observed21).shape ==
            (n, len(FIELDS)) and np.asarray(frame.observed21).dtype == np.dtype(bool))
    cycle = np.asarray(frame.cycle_index)
    index = np.asarray(frame.design_index)
    weight = np.asarray(frame.weight)
    strata = np.asarray(frame.design_stratum)
    psu = np.asarray(frame.design_psu)
    require(cycle.dtype.kind in "iu" and index.dtype.kind in "iu" and
            np.all(np.isin(cycle, tuple(CYCLE_INDEX.values()))) and
            strata.ndim == psu.ndim == 1 and strata.shape == psu.shape and
            strata.dtype.kind in "iu" and psu.dtype.kind in "iu" and
            np.all(strata > 0) and np.all(psu > 0) and
            np.all((index >= -1) & (index < len(strata))))
    assigned = index >= 0
    require(len(set(index[assigned].tolist())) == int(assigned.sum()) and
            np.all(np.isfinite(weight[assigned])) and np.all(weight[assigned] > 0))
    return seqn, cycle, index, weight, strata, psu


def _roster_cycle(cycle, index, weight, seqn, strata, supplied,
                  roster_seqn, roster_weight) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mapped = np.asarray(supplied)
    require(mapped.shape == strata.shape and mapped.dtype.kind in "iu" and
            np.all(np.isin(mapped, tuple(CYCLE_INDEX.values()))))
    identities = np.asarray(roster_seqn)
    weights = np.asarray(roster_weight)
    require(identities.shape == weights.shape == strata.shape and
            identities.dtype.kind in "iu" and weights.dtype.kind == "f" and
            np.all(identities > 0) and np.all(np.isfinite(weights)) and
            np.all(weights > 0))
    require(len(set(zip(mapped.tolist(), identities.tolist()))) == len(mapped))
    assigned = index >= 0
    require(np.array_equal(mapped[index[assigned]], cycle[assigned]) and
            np.array_equal(identities[index[assigned]], seqn[assigned]) and
            np.array_equal(weights[index[assigned]], weight[assigned]))
    return mapped, identities, weights


def _validate_report(report):
    require(type(report) is dict and set(report) == {
        "schema", "status", "combined_support", "clinical_analysis_performed",
        "patient_content_emitted", "interview_exam_same_day_claimed",
        "unknown_pregnancy_called_nonpregnant", "quality_flags_used_for_exclusion"
    })
    require(report["schema"] == SCHEMA and type(report["combined_support"]) is bool and
            report["status"] == ("supported_source_only" if report["combined_support"]
                                 else "unsupported_source"))
    require(all(report[key] is False for key in (
        "clinical_analysis_performed", "patient_content_emitted",
        "interview_exam_same_day_claimed", "unknown_pregnancy_called_nonpregnant",
        "quality_flags_used_for_exclusion")))


def validate_report(report):
    try:
        _validate_report(report)
    except Exception:
        raise ValueError(ERROR) from None


def build(frame, roster_cycle, dpq_rows_by_cycle, mgx_rows_by_cycle, bmx_rows_by_cycle,
          demo_extra_rows_by_cycle, *, roster_seqn, roster_weight):
    """Qualify a full-frame G/H joint phenotype without reading source files."""
    try:
        seqn, cycle, source_index, weight, stratum, psu = _frame_arrays(frame)
        demos = _tables(demo_extra_rows_by_cycle, "demo")
        dpq = _tables(dpq_rows_by_cycle, "dpq", demos)
        mgx = _tables(mgx_rows_by_cycle, "mgx", demos)
        bmx = _tables(bmx_rows_by_cycle, "bmx", demos)
        for letter in CYCLES:
            frame_keys = {str(int(seqn[i])) for i in np.flatnonzero(cycle == CYCLE_INDEX[letter])}
            require(frame_keys.issubset(demos[letter]))
        n = len(seqn)
        items = np.full((n, len(DPQ_ITEMS)), np.nan)
        target = np.full(n, np.nan)
        companion = np.full(n, np.nan)
        grip = np.full(n, np.nan)
        status = np.full(n, -1, np.int8)
        trials = np.full((n, len(TRIALS)), np.nan)
        effort = np.full((n, len(EFFORTS)), -1, np.int8)
        height = np.full(n, np.nan)
        bmi = np.full(n, np.nan)
        pregnancy = np.full(n, -1, np.int8)
        eligible = np.zeros(n, bool)
        roster_cycle, roster_seqn, roster_weight = _roster_cycle(
            cycle, source_index, weight, seqn, stratum, roster_cycle,
            roster_seqn, roster_weight)
        roster_keep = np.isin(roster_cycle, tuple(CYCLE_INDEX.values()))
        remap = np.full(len(stratum), -1, np.int64)
        remap[roster_keep] = np.arange(int(roster_keep.sum()))
        design_index = np.where(source_index >= 0,
                                remap[np.maximum(source_index, 0)], -1)
        for i in np.flatnonzero(np.isin(cycle, tuple(CYCLE_INDEX.values()))):
            letter = CYCLES[int(cycle[i]) - 1]
            key = str(int(seqn[i]))
            pregnancy[i] = _code(demos[letter][key]["RIDEXPRG"], {1, 2, 3})
            d = dpq[letter].get(key)
            if d is not None:
                answers = [_dpq(d[item]) for item in DPQ_ITEMS]
                items[i] = answers
                if all(math.isfinite(value) for value in answers):
                    target[i] = answers[DPQ_ITEMS.index(TARGET)]
                    companion[i] = sum(answers[DPQ_ITEMS.index(item)] for item in COMPANION)
            g = mgx[letter].get(key)
            if g is not None:
                status[i] = _code(g["MGDEXSTS"], {1, 2, 3})
                grip[i] = _positive(g["MGDCGSZ"]) if status[i] == 1 else math.nan
                trials[i] = [_number(g[item]) for item in TRIALS]
                effort[i] = [_code(g[item], {1, 2}) for item in EFFORTS]
            b = bmx[letter].get(key)
            if b is not None:
                height[i], bmi[i] = _positive(b["BMXHT"]), _positive(b["BMXBMI"])
            hb = float(frame.values21[i, HEMOGLOBIN_INDEX])
            hb_ok = bool(frame.observed21[i, HEMOGLOBIN_INDEX] and
                         math.isfinite(hb) and hb > 0)
            eligible[i] = bool(
                frame.age_kind[i] == 0 and math.isfinite(float(frame.age_value[i])) and
                40 <= frame.age_value[i] <= 79 and pregnancy[i] != 1 and
                design_index[i] >= 0 and math.isfinite(float(weight[i])) and weight[i] > 0 and
                hb_ok and math.isfinite(target[i]) and math.isfinite(companion[i]) and
                math.isfinite(grip[i]) and math.isfinite(height[i]) and math.isfinite(bmi[i]))
        support = True
        for letter in CYCLES:
            code = CYCLE_INDEX[letter]
            selected = eligible & (cycle == code)
            support &= int(selected.sum()) >= MIN_CYCLE_PEOPLE
            support &= all(int(np.count_nonzero(selected & (target == level))) >= MIN_PER_FATIGUE_LEVEL
                           for level in range(4))
            these = roster_keep & (roster_cycle == code)
            support &= bool(these.any())
            for s in np.unique(stratum[these]):
                support &= len(np.unique(psu[these & (stratum == s)])) >= 2
        private = PrivateFatigueGripD79(
            _readonly(seqn, np.int64), _readonly(cycle, np.int8),
            _readonly(items), _readonly(target), _readonly(companion), _readonly(grip),
            _readonly(status), _readonly(trials), _readonly(effort),
            _readonly(height), _readonly(bmi), _readonly(pregnancy),
            _readonly(eligible), _readonly(weight), _readonly(design_index),
            _readonly(roster_seqn), _readonly(roster_weight),
            _readonly(stratum[roster_keep]), _readonly(psu[roster_keep]),
            _readonly(roster_cycle[roster_keep]))
        report = {
            "schema": SCHEMA,
            "status": "supported_source_only" if support else "unsupported_source",
            "combined_support": bool(support),
            "clinical_analysis_performed": False,
            "patient_content_emitted": False,
            "interview_exam_same_day_claimed": False,
            "unknown_pregnancy_called_nonpregnant": False,
            "quality_flags_used_for_exclusion": False,
        }
        _validate_report(report)
        return report, private
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
