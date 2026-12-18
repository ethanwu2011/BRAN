"""D92 source checks joining D89 cognitive scores with the original MGX grip data in the same people."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from numbers import Real

import numpy as np

import bran_cognitive_source_d89 as d89
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_grip_cognition_source_d92_invalid"
SCHEMA = "bran-grip-cognition-source-d92-v1"
CYCLES = ("G", "H")
CYCLE_INDEX = {"G": 1, "H": 2}
COLUMNS = ("SEQN", "MGDEXSTS", "MGDCGSZ")
MIN_CYCLE_PEOPLE = 200
MIN_PER_FATIGUE_LEVEL = 20
REPORT_FLAGS = ("clinical_analysis_performed", "patient_content_emitted",
                "checkpoint_loaded", "d79_eligibility_used")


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


def _status(value):
    number = _numeric(value)
    if math.isnan(number):
        return -1
    require(number.is_integer() and int(number) in (1, 2, 3))
    return int(number)


def _mgx_tables(rows_by_cycle):
    require(isinstance(rows_by_cycle, Mapping) and set(rows_by_cycle) == set(CYCLES))
    result = {}
    for letter in CYCLES:
        table = {}
        for row in rows_by_cycle[letter]:
            require(isinstance(row, Mapping) and set(row) == set(COLUMNS))
            key = nhanes_numeric_key(row["SEQN"])
            require(key not in table)
            table[key] = (_status(row["MGDEXSTS"]), _numeric(row["MGDCGSZ"]))
        result[letter] = table
    return result


def _parent_identity(parent):
    require(type(parent) is d89.PrivateCognitiveD89)
    seqn, cycle, eligible = parent.seqn, parent.cycle_index, parent.eligible
    require(type(seqn) is np.ndarray and seqn.ndim == 1 and seqn.dtype.kind in "iu"
            and np.all(seqn > 0))
    n = len(seqn)
    require(type(cycle) is np.ndarray and cycle.shape == (n,) and cycle.dtype.kind in "iu"
            and np.isin(cycle, (1, 2)).all()
            and len(set(zip(cycle.tolist(), seqn.tolist()))) == n)
    require(type(eligible) is np.ndarray and eligible.shape == (n,)
            and eligible.dtype.kind == "b")
    require(parent.target.shape == parent.source_weight.shape ==
            parent.design_index.shape == (n,))
    rc, rs, rw = parent.roster_cycle, parent.roster_seqn, parent.roster_weight
    st, ps = parent.roster_stratum, parent.roster_psu
    require(all(type(array) is np.ndarray for array in (rc, rs, rw, st, ps))
            and rc.ndim == 1 and rc.shape == rs.shape == rw.shape == st.shape == ps.shape
            and rc.dtype.kind in "iu" and rs.dtype.kind in "iu"
            and rw.dtype.kind == "f" and st.dtype.kind in "iu" and ps.dtype.kind in "iu"
            and np.isin(rc, (1, 2)).all() and np.all(rs > 0)
            and np.isfinite(rw).all() and np.all(rw > 0)
            and np.all(st > 0) and np.all(ps > 0)
            and len(set(zip(rc.tolist(), rs.tolist()))) == len(rc))
    index, weight = parent.design_index, parent.source_weight
    require(index.dtype.kind in "iu" and weight.dtype.kind == "f"
            and np.all((index >= -1) & (index < len(rc)))
            and np.isfinite(weight).all() and np.all(weight >= 0))
    lookup = {key: i for i, key in enumerate(zip(rc.tolist(), rs.tolist()))}
    expected = np.asarray([lookup.get(key, -1)
                           for key in zip(cycle.tolist(), seqn.tolist())], np.int64)
    assigned = index >= 0
    require(np.array_equal(index, expected) and np.array_equal(assigned, weight > 0)
            and len(set(index[assigned].tolist())) == int(assigned.sum())
            and np.array_equal(rc[index[assigned]], cycle[assigned])
            and np.array_equal(rs[index[assigned]], seqn[assigned])
            and np.array_equal(rw[index[assigned]], weight[assigned])
            and not np.any(eligible & ~assigned))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateGripCognitionD92:
    cognitive: d89.PrivateCognitiveD89
    grip_kg: np.ndarray
    grip_status: np.ndarray
    joint_eligible: np.ndarray
    source_mgx_seqn: np.ndarray
    source_mgx_cycle: np.ndarray
    source_mgx_status: np.ndarray
    source_mgx_value: np.ndarray

    def __repr__(self):
        return "<PrivateGripCognitionD92 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right):
    require(type(left) is PrivateGripCognitionD92 and type(right) is PrivateGripCognitionD92)
    if not d89.private_equal(left.cognitive, right.cognitive):
        return False
    for field in fields(PrivateGripCognitionD92):
        if field.name == "cognitive":
            continue
        a, b = getattr(left, field.name), getattr(right, field.name)
        if (a.shape != b.shape or a.dtype != b.dtype
                or a.tobytes(order="C") != b.tobytes(order="C")):
            return False
    return True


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


def build(cognitive, mgx_rows_by_cycle):
    """Return the support report and the complete private joint projection."""
    try:
        _parent_identity(cognitive)
        mgx = _mgx_tables(mgx_rows_by_cycle)
        n = len(cognitive.seqn)
        grip = np.full(n, np.nan, np.float64)
        status = np.full(n, -1, np.int8)
        for i in range(n):
            letter = CYCLES[int(cognitive.cycle_index[i]) - 1]
            row = mgx[letter].get(str(int(cognitive.seqn[i])))
            if row is not None:
                status[i] = row[0]
                if row[0] == 1 and math.isfinite(row[1]) and row[1] > 0:
                    grip[i] = row[1]
        eligible = np.asarray(cognitive.eligible) & np.isfinite(grip)
        support = True
        for code in (1, 2):
            selected = eligible & (cognitive.cycle_index == code)
            support &= int(selected.sum()) >= MIN_CYCLE_PEOPLE
            support &= all(int(np.count_nonzero(selected & (cognitive.target == level)))
                           >= MIN_PER_FATIGUE_LEVEL for level in range(4))
            roster = cognitive.roster_cycle == code
            support &= bool(roster.any())
            for stratum in np.unique(cognitive.roster_stratum[roster]):
                support &= len(np.unique(cognitive.roster_psu[
                    roster & (cognitive.roster_stratum == stratum)])) >= 2
        source_rows = [(CYCLE_INDEX[letter], int(key), *mgx[letter][key])
                       for letter in CYCLES for key in sorted(mgx[letter], key=int)]
        private = PrivateGripCognitionD92(
            cognitive, _readonly(grip), _readonly(status), _readonly(eligible),
            _readonly([row[1] for row in source_rows], np.int64),
            _readonly([row[0] for row in source_rows], np.int8),
            _readonly([row[2] for row in source_rows], np.int8),
            _readonly([row[3] for row in source_rows], np.float64))
        report = {"schema": SCHEMA,
                  "status": "supported_source_only" if support else "unsupported_source",
                  "combined_support": bool(support),
                  **{name: False for name in REPORT_FLAGS}}
        validate_report(report)
        return report, private
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
