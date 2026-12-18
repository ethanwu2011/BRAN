"""Fixed D2R pair-one projection of the D95 A/B frame.

The caller verifies the original axis, the source and the fold-zero checkpoint.
No cystatin value, body measure or outcome enters clinical inference.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

import bran_bronchodilator_state_d93 as original_pair
from bran_nhanes_joint_labs_v1 import FIELDS
from bran_broad_clinical_state_v1 import infer as infer_clinical


ERROR = "bran_cystatin_state_d95_contract_failed"
SCHEMA = "bran-cystatin-state-d95-v1"
INPUT_KEYS = frozenset({"values21", "observed21", "age_value", "age_lower",
                        "age_upper", "age_kind", "age_eligible", "age_years",
                        "weight", "eligible", "cycle"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _private(value: object, dtype) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    require(array.dtype.kind != "O")
    return np.frombuffer(np.ascontiguousarray(array).tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCystatinStateScores:
    schema: str
    state192: np.ndarray
    state_available: np.ndarray
    candidate: np.ndarray
    bran_score: np.ndarray
    raw_score: np.ndarray
    age_spline4: np.ndarray
    bran_reference_sd: float
    raw_reference_sd: float

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA)
        state = _private(self.state192, np.float64)
        n = len(state)
        require(state.shape == (n, original_pair.d2r.STATE_WIDTH)
                and np.isfinite(state).all())
        object.__setattr__(self, "state192", state)
        for name in ("state_available", "candidate"):
            value = _private(getattr(self, name), bool)
            require(value.shape == (n,))
            object.__setattr__(self, name, value)
        require(np.all(self.candidate <= self.state_available))
        for name in ("bran_score", "raw_score"):
            value = _private(getattr(self, name), np.float64)
            require(value.shape == (n,) and np.isfinite(value[self.candidate]).all()
                    and np.isnan(value[~self.candidate]).all())
            object.__setattr__(self, name, value)
        spline = _private(self.age_spline4, np.float64)
        require(spline.shape == (n, 4) and np.isfinite(spline).all())
        object.__setattr__(self, "age_spline4", spline)
        for name in ("bran_reference_sd", "raw_reference_sd"):
            value = getattr(self, name)
            require(type(value) is float and math.isfinite(value) and value > 0)

    def __repr__(self) -> str:
        return "<PrivateD95CystatinStateScores>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def reconstruct_pair(*args, **kwargs) -> original_pair.PrivateFixedPair:
    """Delegate to the unchanged D2R pair-one reconstruction and its digest checks."""
    return original_pair.reconstruct_pair(*args, **kwargs)


def score_fixed(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                state192: np.ndarray, available: np.ndarray) -> PrivateCystatinStateScores:
    require(isinstance(arrays, Mapping) and INPUT_KEYS <= set(arrays)
            and type(fixed) is original_pair.PrivateFixedPair)
    a = arrays
    values = np.asarray(a["values21"], np.float64)
    observed = np.asarray(a["observed21"], bool)
    n = len(values)
    require(values.shape == observed.shape == (n, len(FIELDS)))
    deferred = [FIELDS.index(name) for name in original_pair.d2r.DEFERRED_FIELDS]
    require(not observed[:, deferred].any())
    state = np.asarray(state192, np.float64)
    active = np.asarray(available, bool)
    eligible = np.asarray(a["eligible"], bool)
    age_eligible = np.asarray(a["age_eligible"], bool)
    weight = np.asarray(a["weight"], np.float64)
    age_kind = np.asarray(a["age_kind"])
    ages = np.asarray(a["age_years"], np.float64)
    require(state.shape == (n, original_pair.d2r.STATE_WIDTH)
            and active.shape == eligible.shape == age_eligible.shape == weight.shape
            == age_kind.shape == ages.shape == (n,)
            and np.isfinite(state).all())
    candidate = eligible & active
    require(np.all(eligible <= age_eligible) and np.all(weight[eligible] > 0)
            and np.all(age_kind[eligible] == 0)
            and np.isfinite(ages[candidate]).all()
            and np.all((ages[candidate] >= 60) & (ages[candidate] <= 79)))
    bran = np.full(n, np.nan)
    raw = np.full(n, np.nan)
    spline = np.zeros((n, 4), np.float64)
    if candidate.any():
        age = ages[candidate]
        block = state[candidate][:, original_pair.d2r.BLOOD_INDEX]
        bran[candidate] = (original_pair.d2r.apply_frozen(fixed.axes.frozen[0], block, age)
                           / fixed.bran_reference_sd)
        logv, obs = original_pair.d2r.log_labs(values[candidate], observed[candidate], FIELDS)
        raw_z = original_pair.d2r.apply_raw_scaler(fixed.axes.scaler, logv, obs)
        raw[candidate] = (original_pair.d2r.apply_frozen(fixed.axes.raw_frozen[0], raw_z, age)
                          / fixed.raw_reference_sd)
        spline[candidate] = original_pair.d2r.natural_spline_basis(age)
    return PrivateCystatinStateScores(SCHEMA, state, active, candidate, bran, raw,
                                      spline, fixed.bran_reference_sd, fixed.raw_reference_sd)


def infer_and_score(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                    model, transform, expected_transform_sha256: str) -> PrivateCystatinStateScores:
    require(isinstance(arrays, Mapping) and INPUT_KEYS <= set(arrays)
            and type(fixed) is original_pair.PrivateFixedPair
            and type(expected_transform_sha256) is str
            and len(expected_transform_sha256) == 64)
    a = arrays
    n = len(a["values21"])
    cycle = np.asarray(a["cycle"])
    require(cycle.shape == (n,) and np.isin(cycle, (0, 1)).all()
            and all(int(np.count_nonzero(cycle == item)) <= 25000 for item in (0, 1))
            and a["values21"].shape == a["observed21"].shape == (n, len(FIELDS)))
    deferred = [FIELDS.index(name) for name in original_pair.d2r.DEFERRED_FIELDS]
    require(not np.asarray(a["observed21"], bool)[:, deferred].any())
    rows = np.asarray(a["age_eligible"], bool) & (np.asarray(a["weight"], np.float64) > 0)
    require(rows.shape == (n,))
    value = infer_clinical(a["values21"][rows], a["observed21"][rows],
                           a["age_value"][rows], a["age_lower"][rows],
                           a["age_upper"][rows],
                           np.asarray(a["age_kind"][rows], dtype=np.int64),
                           model=model, transform=transform,
                           expected_transform_sha256=expected_transform_sha256,
                           batch_size=256)
    state = np.zeros((n, original_pair.d2r.STATE_WIDTH), np.float64)
    available = np.zeros(n, bool)
    state[rows] = np.asarray(value.state, np.float64)
    available[rows] = np.asarray(value.available, bool)
    return score_fixed(arrays, fixed, state, available)


def private_equal(left, right) -> bool:
    require(type(left) is PrivateCystatinStateScores and type(right) is PrivateCystatinStateScores)
    if ((left.schema, left.bran_reference_sd, left.raw_reference_sd)
            != (right.schema, right.bran_reference_sd, right.raw_reference_sd)):
        return False
    for name in ("state192", "state_available", "candidate", "bran_score",
                 "raw_score", "age_spline4"):
        a, b = getattr(left, name), getattr(right, name)
        if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            return False
    return True


__all__ = ["SCHEMA", "INPUT_KEYS", "PrivateCystatinStateScores", "reconstruct_pair",
           "score_fixed", "infer_and_score", "private_equal"]
