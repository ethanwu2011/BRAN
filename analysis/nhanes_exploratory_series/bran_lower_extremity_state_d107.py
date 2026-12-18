"""D107-native clinical inference and fixed D2R score application.

This adapter accepts the D107 source object directly. It reuses the unchanged
clinical inference function and D2R arithmetic but never calls the D93 source
adapter or its source-type validator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np

import bran_lower_extremity_source_d107 as source
import bran_bronchodilator_state_d93 as d93_pair
from bran_nhanes_joint_labs_v1 import FIELDS

_ROOT = Path(__file__).resolve().parent
for _folder in (_ROOT / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis",
                _ROOT / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))
import d2r_kernel as d2r
from bran_broad_clinical_state_v1 import infer as infer_clinical


ERROR = "bran_lower_extremity_state_d107_contract_failed"
SCHEMA = "bran-lower-extremity-state-d107-v1"


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    require(array.dtype.kind != "O")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateStateScores:
    schema: str
    state192: np.ndarray
    state_available: np.ndarray
    bran_frozen_output: np.ndarray
    raw_frozen_output: np.ndarray
    candidate: np.ndarray
    bran_reference_sd: float
    raw_reference_sd: float

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA)
        state = _readonly(self.state192, np.float64)
        n = len(state)
        require(state.shape == (n, d2r.STATE_WIDTH) and np.isfinite(state).all())
        for name in ("state_available", "candidate"):
            value = _readonly(getattr(self, name), bool)
            require(value.shape == (n,))
            object.__setattr__(self, name, value)
        for name in ("bran_frozen_output", "raw_frozen_output"):
            value = _readonly(getattr(self, name), np.float64)
            require(value.shape == (n,)
                    and np.isfinite(value[self.candidate]).all()
                    and np.isnan(value[~self.candidate]).all())
            object.__setattr__(self, name, value)
        require((self.candidate <= self.state_available).all())
        for name in ("bran_reference_sd", "raw_reference_sd"):
            value = getattr(self, name)
            require(type(value) is float and math.isfinite(value) and value > 0)
        object.__setattr__(self, "state192", state)

    def __repr__(self) -> str:
        return "<PrivateD107StateScores>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _fixed_pair(value: object) -> None:
    require(type(value) is d93_pair.PrivateFixedPair)
    require(type(value.bran_reference_sd) is float
            and math.isfinite(value.bran_reference_sd)
            and value.bran_reference_sd > 0)
    require(type(value.raw_reference_sd) is float
            and math.isfinite(value.raw_reference_sd)
            and value.raw_reference_sd > 0)


def score_fixed(private_source: source.PrivateD107Source,
                fixed: d93_pair.PrivateFixedPair, state192: np.ndarray,
                state_available: np.ndarray) -> PrivateStateScores:
    """Apply the verified pair to a D107 frame without refitting."""
    source.validate_source(private_source)
    _fixed_pair(fixed)
    arrays = source.to_private_arrays(private_source)
    values = np.asarray(arrays["values21"], np.float64)
    observed = np.asarray(arrays["observed21"], bool)
    n = len(values)
    require(values.shape == observed.shape == (n, len(FIELDS)))
    deferred = [FIELDS.index(name) for name in d2r.DEFERRED_FIELDS]
    require(not observed[:, deferred].any())
    state = np.asarray(state192, np.float64)
    available = np.asarray(state_available, bool)
    eligible = np.asarray(arrays["eligible"], bool)
    # D107's private cache preserves the typed age payload rather than adding
    # a derived age vector. Use the CohortFrame derivation here
    # so the source cache registry stays unchanged.
    age = np.asarray(private_source.frame.age_years, np.float64)
    require(state.shape == (n, d2r.STATE_WIDTH)
            and available.shape == (n,)
            and np.isfinite(state).all()
            and eligible.shape == age.shape == (n,))
    candidate = eligible & available
    require(np.isfinite(age[candidate]).all())
    bran_output = np.full(n, np.nan, np.float64)
    raw_output = np.full(n, np.nan, np.float64)
    if candidate.any():
        block = state[candidate][:, d2r.BLOOD_INDEX]
        bran_output[candidate] = d2r.apply_frozen(
            fixed.axes.frozen[0], block, age[candidate])
        logv, obs = d2r.log_labs(values[candidate], observed[candidate], FIELDS)
        raw_z = d2r.apply_raw_scaler(fixed.axes.scaler, logv, obs)
        raw_output[candidate] = d2r.apply_frozen(
            fixed.axes.raw_frozen[0], raw_z, age[candidate])
    return PrivateStateScores(
        SCHEMA, state, available, bran_output, raw_output, candidate,
        float(fixed.bran_reference_sd), float(fixed.raw_reference_sd))


def infer_and_score(private_source: source.PrivateD107Source,
                    fixed: d93_pair.PrivateFixedPair, model, transform,
                    expected_transform_sha256: str) -> PrivateStateScores:
    """Infer the unchanged clinical state and apply both fixed directions."""
    source.validate_source(private_source)
    _fixed_pair(fixed)
    require(type(expected_transform_sha256) is str
            and len(expected_transform_sha256) == 64)
    arrays = source.to_private_arrays(private_source)
    n = len(arrays["values21"])
    values = np.asarray(arrays["values21"], np.float64)
    observed = np.asarray(arrays["observed21"], bool)
    require(values.shape == observed.shape == (n, len(FIELDS)))
    deferred = [FIELDS.index(name) for name in d2r.DEFERRED_FIELDS]
    require(not observed[:, deferred].any())
    rows = (np.asarray(arrays["age_eligible"], bool)
            & (np.asarray(arrays["weight"], np.float64) > 0))
    require(rows.shape == (n,))
    value = infer_clinical(
        values[rows], observed[rows],
        np.asarray(arrays["age_value"], np.float64)[rows],
        np.asarray(arrays["age_lower"], np.float64)[rows],
        np.asarray(arrays["age_upper"], np.float64)[rows],
        np.asarray(arrays["age_kind"], np.int64)[rows],
        model=model, transform=transform,
        expected_transform_sha256=expected_transform_sha256,
        batch_size=256)
    state = np.zeros((n, d2r.STATE_WIDTH), np.float64)
    available = np.zeros(n, bool)
    state[rows] = np.asarray(value.state, np.float64)
    available[rows] = np.asarray(value.available, bool)
    return score_fixed(private_source, fixed, state, available)


def private_equal(first: PrivateStateScores, second: PrivateStateScores) -> bool:
    require(type(first) is PrivateStateScores and type(second) is PrivateStateScores)
    if (first.schema, first.bran_reference_sd, first.raw_reference_sd) != (
            second.schema, second.bran_reference_sd, second.raw_reference_sd):
        return False
    for name in ("state192", "state_available", "candidate",
                 "bran_frozen_output", "raw_frozen_output"):
        left, right = getattr(first, name), getattr(second, name)
        if (left.dtype != right.dtype or left.shape != right.shape
                or left.tobytes() != right.tobytes()):
            return False
    return True


__all__ = ("ERROR", "SCHEMA", "PrivateStateScores", "score_fixed",
           "infer_and_score", "private_equal")
