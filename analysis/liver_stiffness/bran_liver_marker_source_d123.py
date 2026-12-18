"""Common-domain qualification for the D123 liver-marker question."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

import bran_liver_stiffness_source_d121 as d121
from bran_nhanes_joint_labs_v1 import FIELDS as CANONICAL21


SCHEMA = "bran-liver-marker-source-d123-v1"
ERROR = "bran_liver_marker_source_d123_invalid"
MIN_COMMON_L = 200
_PROXY_TYPE = type(MappingProxyType({}))
_MARKER_INDEX = tuple(CANONICAL21.index(name) for name in
                      ("plt", "albumin", "bilirubin_total"))


def _fail() -> None:
    raise ValueError(ERROR) from None


def _frozen_bool(value: np.ndarray) -> np.ndarray:
    copied = np.ascontiguousarray(value, dtype=np.bool_)
    return np.frombuffer(copied.tobytes(), dtype=np.bool_).reshape(copied.shape)


def common_mask(arrays: object) -> np.ndarray:
    """Return the fixed common L mask without modifying the original domain."""
    try:
        if not isinstance(arrays, Mapping):
            _fail()
        cycle = arrays["cycle"]
        eligible = arrays["eligible"]
        observed = arrays["observed21"]
        values = arrays["values21"]
        if (type(cycle) is not np.ndarray or cycle.ndim != 1
                or cycle.dtype.kind not in "iu" or cycle.size == 0
                or type(eligible) is not np.ndarray or eligible.shape != cycle.shape
                or eligible.dtype != np.dtype(np.bool_)
                or type(observed) is not np.ndarray
                or observed.shape != (cycle.size, len(CANONICAL21))
                or observed.dtype != np.dtype(np.bool_)
                or type(values) is not np.ndarray
                or values.shape != observed.shape
                or values.dtype != np.dtype(np.float64)):
            _fail()
        marker_observed = observed[:, _MARKER_INDEX]
        marker_values = values[:, _MARKER_INDEX]
        selected = (cycle == 2) & eligible & marker_observed.all(axis=1)
        selected &= np.isfinite(marker_values).all(axis=1)
        selected &= (marker_values > 0.0).all(axis=1)
        return _frozen_bool(selected)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


@dataclass(frozen=True, slots=True, repr=False)
class PrivateQualification:
    """D123 eligibility metadata, with the D121 source preserved unchanged."""

    source: d121.PrivateSource = field(repr=False)
    common_l: np.ndarray = field(repr=False)
    support: Mapping[str, bool] = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD123Qualification withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol: int):
        raise TypeError(ERROR)


def _support(source: d121.PrivateSource, mask: np.ndarray) -> Mapping[str, bool]:
    supported = (source.support["primary"] is True
                 and int(np.count_nonzero(mask)) >= MIN_COMMON_L)
    return MappingProxyType({"primary": bool(supported)})


def qualify(private: object) -> PrivateQualification:
    """Wrap a hash-checked D121 source without changing its eligible arrays."""
    try:
        if not d121.validate_private(private):
            _fail()
        mask = common_mask(private.arrays)
        result = PrivateQualification(private, mask, _support(private, mask))
        if not validate_private(result):
            _fail()
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def validate_private(value: object) -> bool:
    try:
        if type(value) is not PrivateQualification:
            return False
        source = value.source
        if not d121.validate_private(source):
            return False
        mask = value.common_l
        if (type(mask) is not np.ndarray or mask.dtype != np.dtype(np.bool_)
                or mask.shape != source.arrays["cycle"].shape or mask.flags.writeable
                or not mask.flags.c_contiguous):
            return False
        backing = mask
        while isinstance(backing, np.ndarray):
            if backing.base is None:
                return False
            backing = backing.base
        if type(backing) is not bytes:
            return False
        if not np.array_equal(mask, common_mask(source.arrays)):
            return False
        support = value.support
        if (type(support) is not _PROXY_TYPE or set(support) != {"primary"}
                or type(support["primary"]) is not bool
                or dict(support) != dict(_support(source, mask))):
            return False
        return True
    except Exception:
        return False


def private_equal(left: object, right: object) -> bool:
    if not validate_private(left) or not validate_private(right):
        return False
    return (d121.private_equal(left.source, right.source)
            and np.array_equal(left.common_l, right.common_l)
            and dict(left.support) == dict(right.support))


__all__ = [
    "SCHEMA", "ERROR", "MIN_COMMON_L", "PrivateQualification", "common_mask",
    "qualify", "validate_private", "private_equal",
]
