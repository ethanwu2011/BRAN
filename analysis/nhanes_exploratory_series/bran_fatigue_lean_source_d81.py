"""Source checks for DXA appendicular lean mass in NHANES G and H (D81).

The caller supplies a verified D79 private projection, its clinical
frame, and private DXX row iterables. This module opens no files, fits no
model, and estimates no effect. It does not use the D79 grip eligibility flag.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from numbers import Real

import numpy as np

from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_fatigue_grip_source_d79 import EXPECTED_CYCLE_LABELS
from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_fatigue_lean_source_d81_invalid"
SCHEMA = "bran-fatigue-lean-source-d81-v1"
CYCLES = ("G", "H")
CYCLE_INDEX = {"G": 1, "H": 2}
DPQ_ITEMS = tuple(f"DPQ{i:03d}" for i in range(10, 100, 10))
TARGET_INDEX = DPQ_ITEMS.index("DPQ040")
QUALITY_FIELDS = ("DXALATV", "DXARATV", "DXALLTV", "DXARLTV")
LEAN_FIELDS = ("DXDLALE", "DXDRALE", "DXDLLLE", "DXDRLLE")
COLUMNS = ("SEQN", "DXAEXSTS", *QUALITY_FIELDS, *LEAN_FIELDS)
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
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _code(value, accepted: set[int]) -> int:
    number = _number(value)
    if math.isnan(number):
        return -1
    require(number.is_integer() and int(number) in accepted)
    return int(number)


def _positive(value) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0 else math.nan


def _readonly(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFatigueLeanD81:
    seqn: np.ndarray
    cycle_index: np.ndarray
    age_years: np.ndarray
    female: np.ndarray
    hemoglobin: np.ndarray
    dpq_items: np.ndarray
    target: np.ndarray
    companion: np.ndarray
    height_cm: np.ndarray
    bmi_kg_m2: np.ndarray
    pregnancy_code: np.ndarray
    scan_status: np.ndarray
    tissue_validity: np.ndarray
    limb_lean_g: np.ndarray
    alm_kg: np.ndarray
    eligible: np.ndarray
    source_weight: np.ndarray
    design_index: np.ndarray
    roster_seqn: np.ndarray
    roster_weight: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    roster_cycle: np.ndarray

    def __repr__(self):
        return "<PrivateFatigueLeanD81 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right) -> bool:
    require(type(left) is PrivateFatigueLeanD81 and type(right) is PrivateFatigueLeanD81)
    for item in fields(PrivateFatigueLeanD81):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if (a.shape != b.shape or a.dtype != b.dtype or
                a.tobytes(order="C") != b.tobytes(order="C")):
            return False
    return True


def _source_arrays(private, frame):
    require(getattr(frame, "name", None) == "nhanes_2011_2014_d79" and
            tuple(getattr(frame, "cycle_labels", ())) == EXPECTED_CYCLE_LABELS)
    seqn = np.asarray(frame.seqn)
    n = len(seqn)
    cycle = np.asarray(frame.cycle_index)
    age = np.asarray(frame.age_value)
    age_kind = np.asarray(frame.age_kind)
    female = np.asarray(frame.female)
    weight = np.asarray(frame.weight)
    design_index = np.asarray(frame.design_index)
    values = np.asarray(frame.values21)
    observed = np.asarray(frame.observed21)
    require(seqn.shape == cycle.shape == age.shape == age_kind.shape ==
            female.shape == weight.shape == design_index.shape == (n,) and
            seqn.dtype.kind in "iu" and cycle.dtype.kind in "iu" and
            age_kind.dtype.kind in "iu" and female.dtype.kind in "iu" and
            design_index.dtype.kind in "iu" and weight.dtype.kind == "f" and
            values.shape == observed.shape == (n, len(FIELDS)) and
            observed.dtype == np.dtype(bool) and
            np.all(seqn > 0) and np.all(np.isin(cycle, (1, 2))) and
            len(set(zip(cycle.tolist(), seqn.tolist()))) == n and
            np.all(np.isin(female, (0, 1))) and
            np.all(np.count_nonzero(observed[:, :len(CBC_FIELDS)], axis=1) >= 2))

    vectors = {
        "seqn": seqn, "cycle_index": cycle, "source_weight": weight,
        "design_index": design_index,
        "dpq_items": np.asarray(private.dpq_items),
        "target": np.asarray(private.target),
        "companion": np.asarray(private.companion),
        "height_cm": np.asarray(private.height_cm),
        "bmi_kg_m2": np.asarray(private.bmi_kg_m2),
        "pregnancy_code": np.asarray(private.pregnancy_code),
    }
    require(vectors["dpq_items"].shape == (n, len(DPQ_ITEMS)) and
            all(vectors[key].shape == (n,) for key in vectors if key != "dpq_items") and
            np.asarray(private.seqn).shape == (n,) and
            np.asarray(private.cycle_index).shape == (n,) and
            np.asarray(private.source_weight).shape == (n,) and
            np.asarray(private.design_index).shape == (n,) and
            np.array_equal(private.seqn, seqn) and
            np.array_equal(private.cycle_index, cycle) and
            np.array_equal(private.source_weight, weight, equal_nan=True) and
            np.array_equal(private.design_index, design_index) and
            np.asarray(private.pregnancy_code).dtype.kind in "iu" and
            np.all(np.isin(private.pregnancy_code, (-1, 1, 2, 3))))

    roster = {
        "roster_seqn": np.asarray(private.roster_seqn),
        "roster_weight": np.asarray(private.roster_weight),
        "roster_stratum": np.asarray(private.roster_stratum),
        "roster_psu": np.asarray(private.roster_psu),
        "roster_cycle": np.asarray(private.roster_cycle),
    }
    r = len(roster["roster_seqn"])
    require(all(array.shape == (r,) for array in roster.values()) and
            roster["roster_seqn"].dtype.kind in "iu" and
            roster["roster_weight"].dtype.kind == "f" and
            all(roster[key].dtype.kind in "iu" for key in
                ("roster_stratum", "roster_psu", "roster_cycle")) and
            np.all(roster["roster_seqn"] > 0) and
            np.all(np.isfinite(roster["roster_weight"])) and
            np.all(roster["roster_weight"] > 0) and
            np.all(roster["roster_stratum"] > 0) and
            np.all(roster["roster_psu"] > 0) and
            np.all(np.isin(roster["roster_cycle"], (1, 2))) and
            len(set(zip(roster["roster_cycle"].tolist(),
                        roster["roster_seqn"].tolist()))) == r and
            np.all((design_index >= -1) & (design_index < r)))
    assigned = design_index >= 0
    require(len(set(design_index[assigned].tolist())) == int(assigned.sum()) and
            np.array_equal(roster["roster_seqn"][design_index[assigned]], seqn[assigned]) and
            np.array_equal(roster["roster_cycle"][design_index[assigned]], cycle[assigned]) and
            np.array_equal(roster["roster_weight"][design_index[assigned]], weight[assigned]) and
            np.array_equal(private.roster_stratum, frame.design_stratum) and
            np.array_equal(private.roster_psu, frame.design_psu))

    items = vectors["dpq_items"]
    complete = np.all(np.isin(items, (0, 1, 2, 3)), axis=1)
    require(np.all(np.isfinite(vectors["target"][complete])) and
            np.array_equal(vectors["target"][complete], items[complete, TARGET_INDEX]) and
            np.array_equal(vectors["companion"][complete],
                           np.sum(np.delete(items[complete], TARGET_INDEX, axis=1), axis=1)))
    hemoglobin = np.where(observed[:, HEMOGLOBIN_INDEX],
                          values[:, HEMOGLOBIN_INDEX], np.nan)
    return vectors, roster, age, age_kind, female, hemoglobin, complete


def _dxx_tables(rows_by_cycle, demo_keys_by_cycle, roster, vectors):
    require(isinstance(rows_by_cycle, Mapping) and set(rows_by_cycle) == set(CYCLES))
    require(isinstance(demo_keys_by_cycle, Mapping) and
            set(demo_keys_by_cycle) == set(CYCLES))
    demos = {}
    for letter in CYCLES:
        supplied = demo_keys_by_cycle[letter]
        require(type(supplied) in (set, frozenset) and
                all(type(key) is str and key and key[0] != "0" and
                    key.isascii() and key.isdecimal() for key in supplied))
        demos[letter] = supplied
    roster_keys = {(int(cycle), str(int(seqn))) for cycle, seqn in
                   zip(roster["roster_cycle"], roster["roster_seqn"], strict=True)}
    frame_keys = {(int(cycle), str(int(seqn))) for cycle, seqn in
                  zip(vectors["cycle_index"], vectors["seqn"], strict=True)}
    require(all(key in demos[CYCLES[code - 1]] for code, key in
                roster_keys | frame_keys))
    tables = {}
    for letter in CYCLES:
        code = CYCLE_INDEX[letter]
        rows = {}
        for row in rows_by_cycle[letter]:
            require(isinstance(row, Mapping) and set(row) == set(COLUMNS))
            key = nhanes_numeric_key(row["SEQN"])
            require(key not in rows and key in demos[letter])
            rows[key] = row
        tables[letter] = rows
    return tables


def _validate_report(report):
    require(type(report) is dict and set(report) == {
        "schema", "status", "combined_support", "patient_content_emitted",
        "model_or_effect_performed", "unknown_pregnancy_called_nonpregnant"})
    require(report["schema"] == SCHEMA and type(report["combined_support"]) is bool and
            report["status"] == ("supported_source_only" if report["combined_support"]
                                 else "unsupported_source") and
            report["patient_content_emitted"] is False and
            report["model_or_effect_performed"] is False and
            report["unknown_pregnancy_called_nonpregnant"] is False)


def validate_report(report):
    try:
        _validate_report(report)
    except Exception:
        raise ValueError(ERROR) from None


def build(private_d79, frame_d79, dxx_rows_by_cycle, *, demo_keys_by_cycle):
    """Build one private DXA phenotype and one combined source support flag."""
    try:
        vectors, roster, age, age_kind, female, hemoglobin, complete = _source_arrays(
            private_d79, frame_d79)
        tables = _dxx_tables(dxx_rows_by_cycle, demo_keys_by_cycle, roster, vectors)
        seqn = vectors["seqn"]
        cycle = vectors["cycle_index"]
        n = len(seqn)
        status = np.full(n, -1, np.int8)
        quality = np.full((n, len(QUALITY_FIELDS)), -1, np.int8)
        limbs = np.full((n, len(LEAN_FIELDS)), np.nan)
        alm = np.full(n, np.nan)
        eligible = np.zeros(n, bool)
        for i in range(n):
            letter = CYCLES[int(cycle[i]) - 1]
            row = tables[letter].get(str(int(seqn[i])))
            if row is not None:
                status[i] = _code(row["DXAEXSTS"], {1, 2, 3, 4, 5, 6})
                quality[i] = [_code(row[key], {0, 1, 4, 5, 6, 7})
                              for key in QUALITY_FIELDS]
                limbs[i] = [_positive(row[key]) for key in LEAN_FIELDS]
                if status[i] == 1 and np.all(quality[i] == 0) and np.isfinite(limbs[i]).all():
                    alm[i] = float(limbs[i].sum() / 1000.0)
            eligible[i] = bool(
                age_kind[i] == 0 and math.isfinite(float(age[i])) and 40 <= age[i] <= 59 and
                vectors["pregnancy_code"][i] != 1 and complete[i] and
                math.isfinite(float(hemoglobin[i])) and hemoglobin[i] > 0 and
                math.isfinite(float(vectors["bmi_kg_m2"][i])) and
                vectors["bmi_kg_m2"][i] > 0 and
                math.isfinite(float(vectors["height_cm"][i])) and
                vectors["height_cm"][i] > 0 and
                vectors["design_index"][i] >= 0 and
                math.isfinite(float(vectors["source_weight"][i])) and
                vectors["source_weight"][i] > 0 and math.isfinite(alm[i]))

        support = True
        for letter in CYCLES:
            code = CYCLE_INDEX[letter]
            selected = eligible & (cycle == code)
            support &= int(selected.sum()) >= MIN_CYCLE_PEOPLE
            support &= all(int(np.count_nonzero(selected &
                                                (vectors["target"] == level))) >=
                           MIN_PER_FATIGUE_LEVEL for level in range(4))
            these = roster["roster_cycle"] == code
            support &= bool(these.any())
            for stratum in np.unique(roster["roster_stratum"][these]):
                support &= len(np.unique(roster["roster_psu"][these &
                    (roster["roster_stratum"] == stratum)])) >= 2

        result = PrivateFatigueLeanD81(
            _readonly(seqn, np.int64), _readonly(cycle, np.int8),
            _readonly(age), _readonly(female, np.int8), _readonly(hemoglobin),
            _readonly(vectors["dpq_items"]), _readonly(vectors["target"]),
            _readonly(vectors["companion"]), _readonly(vectors["height_cm"]),
            _readonly(vectors["bmi_kg_m2"]), _readonly(vectors["pregnancy_code"], np.int8),
            _readonly(status), _readonly(quality), _readonly(limbs), _readonly(alm),
            _readonly(eligible), _readonly(vectors["source_weight"]),
            _readonly(vectors["design_index"]),
            _readonly(roster["roster_seqn"]), _readonly(roster["roster_weight"]),
            _readonly(roster["roster_stratum"]), _readonly(roster["roster_psu"]),
            _readonly(roster["roster_cycle"]))
        report = {"schema": SCHEMA,
                  "status": "supported_source_only" if support else "unsupported_source",
                  "combined_support": bool(support), "patient_content_emitted": False,
                  "model_or_effect_performed": False,
                  "unknown_pregnancy_called_nonpregnant": False}
        _validate_report(report)
        return report, result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
