"""D100 glucose-erasure state projection.

This module runs the unchanged D96 state and score route twice.  The second
route receives an independent copy of the input container with only the
original BIOPRO glucose field erased.  It performs no source I/O, model
loading, fitting, rescaling or outcome handling.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

import bran_bronchodilator_state_d93 as original_pair
import bran_ogtt_state_d96 as d96
from bran_nhanes_joint_labs_v1 import FIELDS


ERROR = "bran_glucose_erasure_state_d100_contract_failed"
SCHEMA = "bran-glucose-erasure-state-d100-v1"
GLUCOSE_FIELD = "glucose"
GLUCOSE_INDEX = 17
INPUT_KEYS = d96.INPUT_KEYS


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
    require(GLUCOSE_INDEX < len(FIELDS) and FIELDS[GLUCOSE_INDEX] == GLUCOSE_FIELD)
    values = arrays["values21"]
    observed = arrays["observed21"]
    require(isinstance(values, np.ndarray) and isinstance(observed, np.ndarray))
    require(values.dtype.kind == "f" and observed.dtype == np.dtype(bool))
    require(values.ndim == observed.ndim == 2
            and values.shape == observed.shape
            and values.shape[1] == len(FIELDS))
    n = values.shape[0]
    for name in INPUT_KEYS - {"values21", "observed21"}:
        value = arrays[name]
        require(isinstance(value, np.ndarray) and value.shape == (n,))
    require(np.isfinite(values[observed]).all())
    require(np.isnan(values[~observed]).all())
    cycle = arrays["cycle"]
    require(np.isin(cycle, (0, 1)).all())
    deferred = [FIELDS.index(name) for name in original_pair.d2r.DEFERRED_FIELDS]
    require(not observed[:, deferred].any())


def erase_glucose(arrays: Mapping) -> MappingProxyType:
    """Return an immutable input copy with only glucose erased."""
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
class PrivateGlucoseErasureD100:
    schema: str
    original_arrays: Mapping
    erased_arrays: Mapping
    baseline: d96.PrivateOgttStateScores
    erased: d96.PrivateOgttStateScores

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA)
        require(type(self.original_arrays) is MappingProxyType
                and type(self.erased_arrays) is MappingProxyType)
        require(type(self.baseline) is d96.PrivateOgttStateScores
                and type(self.erased) is d96.PrivateOgttStateScores)
        _validate_input(self.original_arrays)
        _validate_input(self.erased_arrays)
        require(_same(self.erased_arrays["observed21"][:, :GLUCOSE_INDEX],
                      self.original_arrays["observed21"][:, :GLUCOSE_INDEX]))
        require(_same(self.erased_arrays["observed21"][:, GLUCOSE_INDEX + 1:],
                      self.original_arrays["observed21"][:, GLUCOSE_INDEX + 1:]))
        require(np.all(~self.erased_arrays["observed21"][:, GLUCOSE_INDEX]))
        require(np.isnan(self.erased_arrays["values21"][:, GLUCOSE_INDEX]).all())
        keep = [i for i in range(len(FIELDS)) if i != GLUCOSE_INDEX]
        require(_same(self.original_arrays["values21"][:, keep],
                      self.erased_arrays["values21"][:, keep]))
        for name in self.original_arrays:
            if name not in ("values21", "observed21"):
                require(_same(self.original_arrays[name], self.erased_arrays[name]))
        require(len(self.baseline.bran_score) == len(self.erased.bran_score))

    @property
    def original(self) -> d96.PrivateOgttStateScores:
        return self.baseline

    @property
    def baseline_input(self) -> Mapping:
        return self.original_arrays

    @property
    def erased_input(self) -> Mapping:
        return self.erased_arrays

    def __repr__(self) -> str:
        return "<PrivateD100GlucoseErasure withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def infer_and_score(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                    model, transform, expected_transform_sha256: str
                    ) -> PrivateGlucoseErasureD100:
    """Run the unchanged D96 route on baseline and glucose-erased copies."""
    _validate_input(arrays)
    require(type(fixed) is original_pair.PrivateFixedPair)
    require(type(expected_transform_sha256) is str
            and len(expected_transform_sha256) == 64)
    original_arrays = _copy_mapping(arrays)
    erased_arrays = erase_glucose(original_arrays)
    baseline = d96.infer_and_score(original_arrays, fixed, model, transform,
                                   expected_transform_sha256)
    erased = d96.infer_and_score(erased_arrays, fixed, model, transform,
                                 expected_transform_sha256)
    return PrivateGlucoseErasureD100(SCHEMA, original_arrays, erased_arrays,
                                     baseline, erased)


def effect_arrays(value: PrivateGlucoseErasureD100) -> MappingProxyType:
    """Expose D100 score streams and unchanged D96 input context."""
    require(type(value) is PrivateGlucoseErasureD100)
    result = dict(value.original_arrays)
    result.update({
        "bran_score": value.baseline.bran_score,
        "raw_score": value.baseline.raw_score,
        "bran_erased_score": value.erased.bran_score,
        "raw_erased_score": value.erased.raw_score,
        "state_available": value.baseline.state_available,
        "erased_state_available": value.erased.state_available,
        "candidate": value.baseline.candidate,
        "erased_candidate": value.erased.candidate,
        "age_spline4": value.baseline.age_spline4,
    })
    return MappingProxyType(result)


def private_equal(left: object, right: object) -> bool:
    require(type(left) is PrivateGlucoseErasureD100
            and type(right) is PrivateGlucoseErasureD100)
    return (_same(left.original_arrays, right.original_arrays)
            and _same(left.erased_arrays, right.erased_arrays)
            and d96.private_equal(left.baseline, right.baseline)
            and d96.private_equal(left.erased, right.erased))
