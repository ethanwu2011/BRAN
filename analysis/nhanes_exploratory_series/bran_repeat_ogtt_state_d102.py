"""Fixed baseline profile projection for the selected NHANES III returnees (D102)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

import bran_bronchodilator_state_d93 as original_pair
from bran_broad_clinical_state_v1 import infer as infer_clinical
from bran_nhanes_joint_labs_v1 import FIELDS


ERROR = "bran_repeat_ogtt_state_d102_contract_failed"
SCHEMA = "bran-repeat-ogtt-state-d102-v1"
INPUT_KEYS = frozenset({"values21", "observed21", "age_value", "age_lower",
                        "age_upper", "age_kind", "age_years", "eligible"})
EXCLUDED_NAMES = ("plt", "rbc", "wbc", "alt_got", "ast_got", "glucose")
EXCLUDED_SLOTS = (5, 6, 8, 10, 11, 17)
ADMITTED_SLOTS = tuple(i for i in range(21) if i not in EXCLUDED_SLOTS)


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


def _copy_mapping(value: Mapping) -> MappingProxyType:
    require(isinstance(value, Mapping)
            and all(type(key) is str for key in value))
    return MappingProxyType({key: _copy_value(item) for key, item in value.items()})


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
    require(len(FIELDS) == 21
            and tuple(FIELDS[i] for i in EXCLUDED_SLOTS) == EXCLUDED_NAMES
            and len(ADMITTED_SLOTS) == 15)
    values, observed = arrays["values21"], arrays["observed21"]
    require(type(values) is np.ndarray and type(observed) is np.ndarray
            and values.dtype.kind == "f" and observed.dtype == np.dtype(bool)
            and values.ndim == observed.ndim == 2
            and values.shape == observed.shape == (len(values), 21))
    n = len(values)
    for name in INPUT_KEYS - {"values21", "observed21"}:
        require(type(arrays[name]) is np.ndarray and arrays[name].shape == (n,))
    require(arrays["eligible"].dtype == np.dtype(bool)
            and arrays["age_kind"].dtype.kind in "iu"
            and np.all(np.isin(arrays["age_kind"], (0, 2, 3))))
    for name in ("age_value", "age_lower", "age_upper", "age_years"):
        require(arrays[name].dtype.kind == "f")
    require(np.isfinite(values[observed]).all()
            and np.isnan(values[~observed]).all()
            and not observed[:, EXCLUDED_SLOTS].any()
            and np.isnan(values[:, EXCLUDED_SLOTS]).all())
    reported = arrays["age_kind"] == 0
    censored = arrays["age_kind"] == 2
    unknown = arrays["age_kind"] == 3
    require(np.isfinite(arrays["age_value"][reported]).all()
            and np.array_equal(arrays["age_value"][reported],
                               arrays["age_years"][reported])
            and np.isnan(arrays["age_lower"][reported]).all()
            and np.isnan(arrays["age_upper"][reported]).all()
            and np.isnan(arrays["age_value"][censored]).all()
            and np.array_equal(arrays["age_lower"][censored],
                               np.full(int(censored.sum()), 90.0))
            and np.isnan(arrays["age_upper"][censored]).all()
            and np.isnan(arrays["age_value"][unknown]).all()
            and np.isnan(arrays["age_lower"][unknown]).all()
            and np.isnan(arrays["age_upper"][unknown]).all()
            and np.isnan(arrays["age_years"][unknown]).all())
    eligible = arrays["eligible"]
    require(np.all(arrays["age_kind"][eligible] == 0)
            and np.isfinite(arrays["age_value"][eligible]).all()
            and np.isfinite(arrays["age_years"][eligible]).all()
            and np.all((arrays["age_years"][eligible] >= 40)
                       & (arrays["age_years"][eligible] < 75))
            and np.array_equal(arrays["age_value"][eligible],
                               arrays["age_years"][eligible])
            and np.isnan(arrays["age_lower"][eligible]).all()
            and np.isnan(arrays["age_upper"][eligible]).all()
            and np.any(observed[eligible][:, ADMITTED_SLOTS], axis=1).all())


@dataclass(frozen=True, slots=True, repr=False)
class PrivateRepeatOgttState:
    schema: str
    source_arrays: Mapping
    state192: np.ndarray
    state_available: np.ndarray
    candidate: np.ndarray
    bran_score: np.ndarray
    raw_score: np.ndarray
    age_spline4: np.ndarray
    bran_reference_sd: float
    raw_reference_sd: float

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA and type(self.source_arrays) is MappingProxyType)
        _validate_input(self.source_arrays)
        n = len(self.source_arrays["values21"])
        state = _readonly(self.state192, np.float64)
        require(state.shape == (n, original_pair.d2r.STATE_WIDTH)
                and np.isfinite(state).all())
        object.__setattr__(self, "state192", state)
        available = _readonly(self.state_available, bool)
        candidate = _readonly(self.candidate, bool)
        require(available.shape == candidate.shape == (n,)
                and np.array_equal(candidate,
                                   self.source_arrays["eligible"] & available))
        object.__setattr__(self, "state_available", available)
        object.__setattr__(self, "candidate", candidate)
        for name in ("bran_score", "raw_score"):
            values = _readonly(getattr(self, name), np.float64)
            require(values.shape == (n,) and np.isfinite(values[candidate]).all()
                    and np.isnan(values[~candidate]).all())
            object.__setattr__(self, name, values)
        spline = _readonly(self.age_spline4, np.float64)
        require(spline.shape == (n, 4) and np.isfinite(spline).all())
        object.__setattr__(self, "age_spline4", spline)
        require(type(self.bran_reference_sd) is float
                and np.isfinite(self.bran_reference_sd) and self.bran_reference_sd > 0
                and type(self.raw_reference_sd) is float
                and np.isfinite(self.raw_reference_sd) and self.raw_reference_sd > 0)

    def __repr__(self) -> str:
        return "<PrivateD102RepeatOgttState withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def infer_and_score(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                    model, transform, expected_transform_sha256: str
                    ) -> PrivateRepeatOgttState:
    """Run only eligible baseline physiology through the unchanged frozen-model routes."""
    _validate_input(arrays)
    require(type(fixed) is original_pair.PrivateFixedPair
            and type(expected_transform_sha256) is str
            and len(expected_transform_sha256) == 64)
    source = _copy_mapping(arrays)
    eligible = np.asarray(source["eligible"], bool)
    n = len(eligible)
    inferred = infer_clinical(
        source["values21"][eligible], source["observed21"][eligible],
        source["age_value"][eligible], source["age_lower"][eligible],
        source["age_upper"][eligible],
        np.asarray(source["age_kind"][eligible], np.int64),
        model=model, transform=transform,
        expected_transform_sha256=expected_transform_sha256, batch_size=256)
    state = np.zeros((n, original_pair.d2r.STATE_WIDTH), np.float64)
    available = np.zeros(n, bool)
    state[eligible] = np.asarray(inferred.state, np.float64)
    available[eligible] = np.asarray(inferred.available, bool)
    require(np.isfinite(state).all())
    candidate = eligible & available
    bran = np.full(n, np.nan, np.float64)
    raw = np.full(n, np.nan, np.float64)
    spline = np.zeros((n, 4), np.float64)
    if candidate.any():
        age = np.asarray(source["age_years"][candidate], np.float64)
        blood = state[candidate][:, original_pair.d2r.BLOOD_INDEX]
        bran[candidate] = (original_pair.d2r.apply_frozen(
            fixed.axes.frozen[0], blood, age) / fixed.bran_reference_sd)
        logged, mask = original_pair.d2r.log_labs(
            source["values21"][candidate], source["observed21"][candidate], FIELDS)
        scaled = original_pair.d2r.apply_raw_scaler(fixed.axes.scaler, logged, mask)
        raw[candidate] = (original_pair.d2r.apply_frozen(
            fixed.axes.raw_frozen[0], scaled, age) / fixed.raw_reference_sd)
        spline[candidate] = original_pair.d2r.natural_spline_basis(age)
    return PrivateRepeatOgttState(
        SCHEMA, source, state, available, candidate, bran, raw, spline,
        fixed.bran_reference_sd, fixed.raw_reference_sd)


def effect_arrays(value: PrivateRepeatOgttState) -> MappingProxyType:
    """Keep the source domain and add only the route outputs."""
    require(type(value) is PrivateRepeatOgttState)
    result = dict(value.source_arrays)
    result.update(state_available=value.state_available, candidate=value.candidate,
                  bran_score=value.bran_score, raw_score=value.raw_score,
                  age_spline4=value.age_spline4)
    return MappingProxyType(result)


def private_equal(left: object, right: object) -> bool:
    require(type(left) is PrivateRepeatOgttState
            and type(right) is PrivateRepeatOgttState)
    if (left.schema, left.bran_reference_sd, left.raw_reference_sd) != (
            right.schema, right.bran_reference_sd, right.raw_reference_sd):
        return False
    return (_same(left.source_arrays, right.source_arrays)
            and all(_same(getattr(left, name), getattr(right, name)) for name in (
                "state192", "state_available", "candidate", "bran_score",
                "raw_score", "age_spline4")))
