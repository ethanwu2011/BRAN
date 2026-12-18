"""Clinical-route R7 fold-four states for original measured NHANES labs.

The caller checks the sources, the R7 attempt 1 fold-four checkpoint and the
expected transform hash. This module does no source or checkpoint I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Mapping

import numpy as np
import torch

from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_joint_lab_cache_v1 import FIELDS
from bran_joint_lab_task_contract_v1 import project_joint_labs_to_registry
from bran_knhanes_input_kernel_v1 import CANONICAL_NAMES, ADMITTED_CANONICAL_INDICES
from bran_multisource_age_v2 import AgeBatch, validate_age
from bran_multisource_batches_v2 import tensor, transform_hash
from bran_r7_fixed_state_p1 import _role_unchanged, _validate_r7
from bran_v5_state_routes import state_routes


ERROR = "bran_nhanes_fatigue_state_d50_invalid"
SCHEMA = "bran-nhanes-fatigue-state-d50-v1"
FOLD = 4
STATE_DIM = 192
RAW_WIDTH = 59
JOINT_WIDTH = 21
ENCODER_KEYS = frozenset({
    "field_names", "values", "observed", "age_value", "age_lower",
    "age_upper", "age_kind",
})


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _private_copy(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateNHANESR7ClinicalState:
    state: np.ndarray
    available: np.ndarray
    raw_clinical: np.ndarray
    clinical_mask: np.ndarray

    @property
    def state192(self) -> np.ndarray:
        return self.state

    @property
    def clinical(self) -> np.ndarray:
        """Compatibility alias for the untransformed original-unit values."""
        return self.raw_clinical

    def __repr__(self):
        return "<PrivateNHANESR7ClinicalState withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _infer(arrays: Mapping[str, object], model, transform,
           expected_transform_sha256: str, interfaces) -> PrivateNHANESR7ClinicalState:
    """Interfaces are passed in, so synthetic tests can run end to end without a checkpoint."""
    try:
        require(type(arrays) is dict and set(arrays) == ENCODER_KEYS
                and type(arrays["field_names"]) is tuple
                and arrays["field_names"] == FIELDS
                and type(expected_transform_sha256) is str
                and len(expected_transform_sha256) == 64
                and all(char in "0123456789abcdef" for char in expected_transform_sha256))
        values, observed = arrays["values"], arrays["observed"]
        require(type(values) is np.ndarray and values.ndim == 2
                and values.shape[1] == JOINT_WIDTH and values.dtype.kind == "f"
                and type(observed) is np.ndarray and observed.shape == values.shape
                and observed.dtype == np.dtype(bool))
        n = len(values)
        require(n > 0 and len(CANONICAL_NAMES) == RAW_WIDTH
                and len(ADMITTED_CANONICAL_INDICES) == 43)
        for name in ("age_value", "age_lower", "age_upper"):
            age = arrays[name]
            require(type(age) is np.ndarray and age.shape == (n,)
                    and age.dtype.kind == "f")
        kind = arrays["age_kind"]
        require(type(kind) is np.ndarray and kind.shape == (n,)
                and kind.dtype.kind in "iu" and np.isin(kind, (0, 1, 2, 3)).all())
        eligible = np.zeros(RAW_WIDTH, dtype=bool)
        eligible[list(ADMITTED_CANONICAL_INDICES)] = True
        require(type(transform.eligible) is np.ndarray
                and transform.eligible.shape == (RAW_WIDTH,)
                and transform.eligible.dtype == np.dtype(bool)
                and np.array_equal(transform.eligible, eligible)
                and getattr(transform, "heldout_fold", None) == FOLD
                and interfaces.transform_hash(transform) == expected_transform_sha256)
        slots = tuple(CANONICAL_NAMES.index(field) for field in CBC_FIELDS)
        before, pin, gradients = interfaces.validate(
            model, transform, FOLD, slots, transform)
        require(pin == expected_transform_sha256)
        clinical, mask = project_joint_labs_to_registry(
            values, observed, observed.astype(np.uint8), CANONICAL_NAMES,
            np.zeros(RAW_WIDTH, dtype=np.float64),
            np.ones(RAW_WIDTH, dtype=np.float64))
        clinical = clinical.copy()
        mask = mask.copy()
        mask[:, ~eligible] = False
        clinical[~mask] = 0
        transformed, transformed_mask = transform.clinical(clinical, mask)
        transformed = _array(transformed)
        transformed_mask = _array(transformed_mask)
        require(transformed.shape == (n, RAW_WIDTH)
                and transformed_mask.shape == (n, RAW_WIDTH)
                and transformed_mask.dtype == np.dtype(bool)
                and np.array_equal(transformed_mask, mask)
                and np.isfinite(transformed[transformed_mask]).all())
        age_batch = interfaces.validate_age(interfaces.AgeBatch(
            interfaces.tensor(arrays["age_value"]),
            interfaces.tensor(arrays["age_lower"]),
            interfaces.tensor(arrays["age_upper"]),
            interfaces.tensor(kind, torch.long),
        ))
        require(age_batch.value.shape == (n,))
        routes = interfaces.routes(
            model, interfaces.tensor(transformed),
            interfaces.tensor(transformed_mask, torch.bool),
            interfaces.tensor(np.zeros((n, 384), dtype=np.float32)),
            interfaces.tensor(np.zeros(n, dtype=bool), torch.bool),
            age_batch, transform.age_mean, transform.age_scale)
        require(interfaces.unchanged(before, pin, gradients, model, transform))
        state = _array(routes.states["clinical"])
        available = _array(routes.available["clinical"])
        require(state.shape == (n, STATE_DIM)
                and available.shape == (n,)
                and available.dtype == np.dtype(bool)
                and np.isfinite(state[available]).all()
                and not np.any(available & ~mask.any(axis=1)))
        private_state = np.asarray(state, dtype=np.float64).copy()
        private_state[~available] = np.nan
        return PrivateNHANESR7ClinicalState(
            _private_copy(private_state, np.float64),
            _private_copy(available, bool),
            _private_copy(clinical, np.float64),
            _private_copy(mask, bool),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def infer(arrays: Mapping[str, object], model, transform,
          expected_transform_sha256: str) -> PrivateNHANESR7ClinicalState:
    """Use one supplied, hash-checked R7 fold-four model without loading it."""
    interfaces = SimpleNamespace(
        transform_hash=transform_hash,
        validate=_validate_r7,
        unchanged=_role_unchanged,
        tensor=tensor,
        AgeBatch=AgeBatch,
        validate_age=validate_age,
        routes=state_routes,
    )
    return _infer(arrays, model, transform, expected_transform_sha256, interfaces)


def private_equal(left: object, right: object) -> bool:
    if (type(left) is not PrivateNHANESR7ClinicalState
            or type(right) is not PrivateNHANESR7ClinicalState):
        return False
    for a, b in zip((left.state, left.available, left.raw_clinical,
                     left.clinical_mask),
                    (right.state, right.available, right.raw_clinical,
                     right.clinical_mask)):
        if type(a) is not np.ndarray or type(b) is not np.ndarray:
            return False
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        try:
            same = np.array_equal(a, b, equal_nan=True)
        except TypeError:
            same = np.array_equal(a, b)
        if not same:
            return False
    return True


__all__ = [
    "ERROR", "SCHEMA", "FOLD", "STATE_DIM", "RAW_WIDTH", "JOINT_WIDTH",
    "ENCODER_KEYS", "PrivateNHANESR7ClinicalState", "infer", "private_equal",
]
