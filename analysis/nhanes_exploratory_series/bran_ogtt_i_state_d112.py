"""NHANES I D2R state and score projection with glucose erased, for D112.

The caller supplies an I-only source mapping and an already fixed F/G pair.
This module performs no file I/O, model fitting or effect estimation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

import bran_bronchodilator_state_d93 as original_pair
from bran_broad_clinical_state_v1 import infer as infer_clinical
from bran_nhanes_joint_labs_v1 import FIELDS


ERROR = "bran_ogtt_i_state_d112_contract_failed"
SCHEMA = "bran-ogtt-i-state-d112-v1"
INPUT_KEYS = frozenset({"values21", "observed21", "age_value", "age_lower",
                        "age_upper", "age_kind", "age_eligible", "age_years",
                        "weight", "eligible", "cycle"})
CYCLE_LABEL = "I"
CYCLE_CODE = 3
DEVELOPMENT_CYCLE_CODES = (0, 1)
GLUCOSE_FIELD = "glucose"
GLUCOSE_INDEX = 17
MAX_CYCLE_FRAME = 25_000
FIELDS19 = tuple(name for name in FIELDS if name not in original_pair.d2r.DEFERRED_FIELDS)
_RAW_INDEX = np.asarray([FIELDS.index(name) for name in FIELDS19], dtype=np.int64)


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    if array.ndim:
        array = np.ascontiguousarray(array)
    require(array.dtype.kind != "O")
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _copy_value(value: object) -> object:
    if isinstance(value, np.ndarray):
        return _readonly(value)
    if isinstance(value, tuple):
        return tuple(_copy_value(item) for item in value)
    if isinstance(value, (str, bytes, bool, int, float, type(None))):
        return value
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    raise ValueError(ERROR) from None


def _copy_mapping(arrays: Mapping) -> MappingProxyType:
    require(isinstance(arrays, Mapping))
    return MappingProxyType({key: _copy_value(value) for key, value in arrays.items()})


def _same(left: object, right: object) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
            return False
        return (left.dtype == right.dtype and left.shape == right.shape
                and left.tobytes(order="C") == right.tobytes(order="C"))
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        return (tuple(left.keys()) == tuple(right.keys())
                and all(_same(left[key], right[key]) for key in left))
    if isinstance(left, tuple) or isinstance(right, tuple):
        return (isinstance(left, tuple) and isinstance(right, tuple)
                and len(left) == len(right)
                and all(_same(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def _validate_input(arrays: Mapping) -> None:
    require(isinstance(arrays, Mapping) and INPUT_KEYS <= set(arrays))
    require(len(FIELDS) == 21 and FIELDS[GLUCOSE_INDEX] == GLUCOSE_FIELD)
    values = arrays["values21"]
    observed = arrays["observed21"]
    require(isinstance(values, np.ndarray) and isinstance(observed, np.ndarray))
    require(values.dtype.kind == "f" and observed.dtype == np.dtype(bool))
    require(values.ndim == observed.ndim == 2
            and values.shape == observed.shape == (len(values), len(FIELDS)))
    n = len(values)
    for name in INPUT_KEYS - {"values21", "observed21"}:
        value = arrays[name]
        require(isinstance(value, np.ndarray) and value.shape == (n,))
    require(np.isfinite(values[observed]).all())
    require(np.isnan(values[~observed]).all())
    cycle = np.asarray(arrays["cycle"])
    require(np.all(cycle == CYCLE_CODE)
            and int(np.count_nonzero(cycle == CYCLE_CODE)) <= MAX_CYCLE_FRAME)
    require(np.asarray(arrays["weight"]).dtype.kind == "f")
    require(np.asarray(arrays["eligible"]).dtype == np.dtype(bool)
            and np.asarray(arrays["age_eligible"]).dtype == np.dtype(bool))
    deferred = [FIELDS.index(name) for name in original_pair.d2r.DEFERRED_FIELDS]
    require(not observed[:, deferred].any())
    eligible = np.asarray(arrays["eligible"], dtype=bool)
    age_eligible = np.asarray(arrays["age_eligible"], dtype=bool)
    age_kind = np.asarray(arrays["age_kind"])
    ages = np.asarray(arrays["age_years"], dtype=np.float64)
    weight = np.asarray(arrays["weight"], dtype=np.float64)
    require(np.all(eligible <= age_eligible)
            and np.all(weight[eligible] > 0)
            and np.all(age_kind[eligible] == 0)
            and np.isfinite(ages[eligible]).all()
            and np.all((ages[eligible] >= 20) & (ages[eligible] <= 79)))


def erase_glucose(arrays: Mapping) -> MappingProxyType:
    """Return an immutable I input copy with only ordinary glucose erased."""
    _validate_input(arrays)
    copied = dict(_copy_mapping(arrays))
    values = np.array(copied["values21"], copy=True)
    observed = np.array(copied["observed21"], copy=True)
    values[:, GLUCOSE_INDEX] = np.nan
    observed[:, GLUCOSE_INDEX] = False
    copied["values21"] = _readonly(values)
    copied["observed21"] = _readonly(observed)
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateOgttIStateScores:
    schema: str
    original_arrays: Mapping
    erased_arrays: Mapping
    state192: np.ndarray
    state_available: np.ndarray
    candidate: np.ndarray
    bran_score: np.ndarray
    raw_score: np.ndarray
    raw_log_labs19: np.ndarray
    raw_lab_mask19: np.ndarray
    age_spline4: np.ndarray
    bran_reference_sd: float
    raw_reference_sd: float

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA)
        require(type(self.original_arrays) is MappingProxyType
                and type(self.erased_arrays) is MappingProxyType)
        require(tuple(self.original_arrays.keys()) == tuple(self.erased_arrays.keys()))
        _validate_input(self.original_arrays)
        _validate_input(self.erased_arrays)
        require(np.all(self.erased_arrays["cycle"] == CYCLE_CODE))
        require(_same(self.original_arrays["cycle"], self.erased_arrays["cycle"]))
        require(_same(self.original_arrays["observed21"][:, :GLUCOSE_INDEX],
                      self.erased_arrays["observed21"][:, :GLUCOSE_INDEX]))
        require(_same(self.original_arrays["observed21"][:, GLUCOSE_INDEX + 1:],
                      self.erased_arrays["observed21"][:, GLUCOSE_INDEX + 1:]))
        require(np.all(~self.erased_arrays["observed21"][:, GLUCOSE_INDEX]))
        require(np.isnan(self.erased_arrays["values21"][:, GLUCOSE_INDEX]).all())
        keep = [i for i in range(len(FIELDS)) if i != GLUCOSE_INDEX]
        require(_same(self.original_arrays["values21"][:, keep],
                      self.erased_arrays["values21"][:, keep]))
        for name in self.original_arrays:
            if name not in ("values21", "observed21"):
                require(_same(self.original_arrays[name], self.erased_arrays[name]))
        state = _readonly(self.state192, np.float64)
        n = len(state)
        require(state.shape == (n, original_pair.d2r.STATE_WIDTH)
                and np.isfinite(state).all())
        object.__setattr__(self, "state192", state)
        for name in ("state_available", "candidate"):
            value = _readonly(getattr(self, name), bool)
            require(value.shape == (n,))
            object.__setattr__(self, name, value)
        require(n == len(self.erased_arrays["values21"])
                and np.all(self.candidate <= self.state_available)
                and np.all(self.candidate <= self.erased_arrays["eligible"]))
        for name in ("bran_score", "raw_score"):
            value = _readonly(getattr(self, name), np.float64)
            require(value.shape == (n,)
                    and np.isfinite(value[self.candidate]).all()
                    and np.isnan(value[~self.candidate]).all())
            object.__setattr__(self, name, value)
        log_labs = _readonly(self.raw_log_labs19, np.float64)
        lab_mask = _readonly(self.raw_lab_mask19, bool)
        require(log_labs.shape == lab_mask.shape == (n, len(FIELDS19))
                and np.isfinite(log_labs[lab_mask]).all()
                and np.isnan(log_labs[~lab_mask]).all()
                and _same(lab_mask, self.erased_arrays["observed21"][:, _RAW_INDEX]))
        object.__setattr__(self, "raw_log_labs19", log_labs)
        object.__setattr__(self, "raw_lab_mask19", lab_mask)
        spline = _readonly(self.age_spline4, np.float64)
        require(spline.shape == (n, 4) and np.isfinite(spline).all())
        object.__setattr__(self, "age_spline4", spline)
        require(type(self.bran_reference_sd) is float and self.bran_reference_sd > 0
                and np.isfinite(self.bran_reference_sd))
        require(type(self.raw_reference_sd) is float and self.raw_reference_sd > 0
                and np.isfinite(self.raw_reference_sd))

    @property
    def input_arrays(self) -> Mapping:
        """Return the glucose-erased mapping used by both scoring routes."""
        return self.erased_arrays

    @property
    def source_arrays(self) -> Mapping:
        return self.original_arrays

    def __repr__(self) -> str:
        return "<PrivateD112OgttIStateScores withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _score_fixed(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                 state192: np.ndarray, available: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _validate_input(arrays)
    require(type(fixed) is original_pair.PrivateFixedPair)
    values = np.asarray(arrays["values21"], dtype=np.float64)
    observed = np.asarray(arrays["observed21"], dtype=bool)
    n = len(values)
    state = np.asarray(state192, dtype=np.float64)
    active = np.asarray(available, dtype=bool)
    eligible = np.asarray(arrays["eligible"], dtype=bool)
    age_eligible = np.asarray(arrays["age_eligible"], dtype=bool)
    weight = np.asarray(arrays["weight"], dtype=np.float64)
    age_kind = np.asarray(arrays["age_kind"])
    ages = np.asarray(arrays["age_years"], dtype=np.float64)
    require(state.shape == (n, original_pair.d2r.STATE_WIDTH)
            and active.shape == eligible.shape == age_eligible.shape == weight.shape
            == age_kind.shape == ages.shape == (n,)
            and np.isfinite(state).all())
    candidate = eligible & active
    require(np.all(eligible <= age_eligible)
            and np.all(weight[eligible] > 0)
            and np.all(age_kind[eligible] == 0)
            and np.isfinite(ages[candidate]).all()
            and np.all((ages[candidate] >= 20) & (ages[candidate] <= 79)))
    bran = np.full(n, np.nan, np.float64)
    raw = np.full(n, np.nan, np.float64)
    spline = np.zeros((n, 4), np.float64)
    log_values, log_mask = original_pair.d2r.log_labs(values, observed, FIELDS)
    log_values = np.asarray(log_values, dtype=np.float64)
    log_mask = np.asarray(log_mask, dtype=bool)
    require(log_values.shape == log_mask.shape == (n, len(FIELDS19))
            and np.isfinite(log_values[log_mask]).all()
            and np.isnan(log_values[~log_mask]).all()
            and np.array_equal(log_mask, observed[:, _RAW_INDEX]))
    if candidate.any():
        age = ages[candidate]
        block = state[candidate][:, original_pair.d2r.BLOOD_INDEX]
        bran[candidate] = (original_pair.d2r.apply_frozen(
            fixed.axes.frozen[0], block, age) / fixed.bran_reference_sd)
        raw_z = original_pair.d2r.apply_raw_scaler(
            fixed.axes.scaler, log_values[candidate], log_mask[candidate])
        raw[candidate] = (original_pair.d2r.apply_frozen(
            fixed.axes.raw_frozen[0], raw_z, age) / fixed.raw_reference_sd)
        spline[candidate] = original_pair.d2r.natural_spline_basis(age)
    return bran, raw, log_values, log_mask, spline


def infer_and_score(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                    model, transform, expected_transform_sha256: str
                    ) -> PrivateOgttIStateScores:
    """Erase I ordinary glucose, infer once and apply the fixed pair."""
    _validate_input(arrays)
    require(type(fixed) is original_pair.PrivateFixedPair
            and type(expected_transform_sha256) is str
            and len(expected_transform_sha256) == 64)
    original_arrays = _copy_mapping(arrays)
    erased_arrays = erase_glucose(original_arrays)
    n = len(erased_arrays["values21"])
    rows = (np.asarray(erased_arrays["age_eligible"], dtype=bool)
            & (np.asarray(erased_arrays["weight"], dtype=np.float64) > 0))
    require(rows.shape == (n,))
    try:
        inferred = infer_clinical(
            erased_arrays["values21"][rows], erased_arrays["observed21"][rows],
            erased_arrays["age_value"][rows], erased_arrays["age_lower"][rows],
            erased_arrays["age_upper"][rows],
            np.asarray(erased_arrays["age_kind"][rows], dtype=np.int64),
            model=model, transform=transform,
            expected_transform_sha256=expected_transform_sha256, batch_size=256)
        state = np.zeros((n, original_pair.d2r.STATE_WIDTH), np.float64)
        available = np.zeros(n, bool)
        state[rows] = np.asarray(inferred.state, dtype=np.float64)
        available[rows] = np.asarray(inferred.available, dtype=bool)
        bran, raw, log_values, log_mask, spline = _score_fixed(
            erased_arrays, fixed, state, available)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
    return PrivateOgttIStateScores(
        SCHEMA, original_arrays, erased_arrays, state, available,
        np.asarray(erased_arrays["eligible"], dtype=bool) & available,
        bran, raw, log_values, log_mask, spline,
        fixed.bran_reference_sd, fixed.raw_reference_sd)


def effect_arrays(value: PrivateOgttIStateScores) -> MappingProxyType:
    """Expose private I features and fixed scores for the prespecified readout."""
    require(type(value) is PrivateOgttIStateScores)
    result = dict(value.erased_arrays)
    result.update({
        "bran_score": value.bran_score,
        "raw_score": value.raw_score,
        "raw_log_labs19": value.raw_log_labs19,
        "raw_lab_mask19": value.raw_lab_mask19,
        "state_available": value.state_available,
        "candidate": value.candidate,
        "age_spline4": value.age_spline4,
        "cycle_label": CYCLE_LABEL,
        "cohort_role": "test",
        "development_cycle_codes": DEVELOPMENT_CYCLE_CODES,
    })
    return MappingProxyType(result)


def private_equal(left: object, right: object) -> bool:
    require(type(left) is PrivateOgttIStateScores
            and type(right) is PrivateOgttIStateScores)
    if (left.schema, left.bran_reference_sd, left.raw_reference_sd) != (
        right.schema, right.bran_reference_sd, right.raw_reference_sd
    ):
        return False
    if not (_same(left.original_arrays, right.original_arrays)
            and _same(left.erased_arrays, right.erased_arrays)):
        return False
    for name in ("state192", "state_available", "candidate", "bran_score",
                 "raw_score", "raw_log_labs19", "raw_lab_mask19", "age_spline4"):
        if not _same(getattr(left, name), getattr(right, name)):
            return False
    return True
