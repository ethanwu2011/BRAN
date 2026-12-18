"""Fixed D2R pair-one recovery and F/G clinical-only projection for D93.

The caller verifies the parent run records, model bytes and source rows. This
module does not read files, fit a pulmonary direction or access SPX outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import sys

import numpy as np

import bran_bronchodilator_source_d93 as source
from bran_nhanes_joint_labs_v1 import FIELDS

_ROOT = Path(__file__).resolve().parent
for _folder in (_ROOT / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis",
                _ROOT / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))
import d2r_kernel as d2r
import d2r_pipeline as pipeline
import f6x_stage_a as stage_a
from bran_broad_clinical_state_v1 import infer as infer_clinical


ERROR = "bran_bronchodilator_state_d93_contract_failed"
SCHEMA = "bran-bronchodilator-state-d93-v1"
FIELDS19 = tuple(name for name in FIELDS if name not in d2r.DEFERRED_FIELDS)


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    require(array.dtype.kind != "O")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFixedPair:
    axes: stage_a.PairAxes
    frozen_sha256: str
    raw_sha256: str
    bran_reference_sd: float
    raw_reference_sd: float

    def __repr__(self) -> str:
        return "<PrivateD93FixedPair>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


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
        require(type(self.bran_reference_sd) is float and math.isfinite(self.bran_reference_sd)
                and self.bran_reference_sd > 0)
        require(type(self.raw_reference_sd) is float and math.isfinite(self.raw_reference_sd)
                and self.raw_reference_sd > 0)
        object.__setattr__(self, "state192", state)

    def __repr__(self) -> str:
        return "<PrivateD93StateScores>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def reconstruct_pair(stage_a_data: pipeline.StageAData, parameters: dict,
                     expected_frozen_sha256: str, expected_raw_sha256: str) -> PrivateFixedPair:
    """Recreate the original outcome-free D2R pair one and check its digests."""
    require(type(stage_a_data) is pipeline.StageAData and type(parameters) is dict)
    require(type(expected_frozen_sha256) is str and len(expected_frozen_sha256) == 64)
    require(type(expected_raw_sha256) is str and len(expected_raw_sha256) == 64)
    axes = stage_a.freeze_pair1(stage_a_data, parameters)
    require(type(axes) is stage_a.PairAxes and len(axes.frozen) == len(axes.raw_frozen) == 1)
    frozen, raw = axes.frozen[0], axes.raw_frozen[0]
    require(type(frozen) is d2r.FrozenAxis and type(raw) is d2r.FrozenAxis
            and frozen.sha256 == expected_frozen_sha256
            and raw.sha256 == expected_raw_sha256)
    for value in (frozen.reference_sd, raw.reference_sd):
        require(math.isfinite(value) and value > 0)
    return PrivateFixedPair(axes, frozen.sha256, raw.sha256,
                            float(frozen.reference_sd), float(raw.reference_sd))


def score_fixed(source_private: source.PrivateBronchodilatorD93,
                fixed: PrivateFixedPair, state192: np.ndarray,
                state_available: np.ndarray) -> PrivateStateScores:
    """Apply both unchanged D2R directions without selected-sample scaling."""
    require(type(source_private) is source.PrivateBronchodilatorD93
            and type(fixed) is PrivateFixedPair)
    a = source_private.arrays
    for name in ("values21", "observed21", "age_years", "eligible", "cycle"):
        require(name in a)
    values = np.asarray(a["values21"], np.float64)
    observed = np.asarray(a["observed21"], bool)
    n = len(values)
    require(values.shape == observed.shape == (n, len(FIELDS)))
    require(tuple(FIELDS19) == tuple(d2r.BLOOD_FIELDS)
            and not observed[:, [FIELDS.index(name) for name in d2r.DEFERRED_FIELDS]].any())
    state = np.asarray(state192, np.float64)
    available = np.asarray(state_available, bool)
    require(state.shape == (n, d2r.STATE_WIDTH) and available.shape == (n,)
            and np.isfinite(state).all())
    eligible = np.asarray(a["eligible"], bool)
    ages = np.asarray(a["age_years"], np.float64)
    require(eligible.shape == ages.shape == (n,))
    candidate = eligible & available
    require(np.isfinite(ages[candidate]).all())
    bran_output = np.full(n, np.nan, np.float64)
    raw_output = np.full(n, np.nan, np.float64)
    if candidate.any():
        block = state[candidate][:, d2r.BLOOD_INDEX]
        bran_output[candidate] = d2r.apply_frozen(fixed.axes.frozen[0], block, ages[candidate])
        logv, obs = d2r.log_labs(values[candidate], observed[candidate], FIELDS)
        raw_z = d2r.apply_raw_scaler(fixed.axes.scaler, logv, obs)
        raw_output[candidate] = d2r.apply_frozen(fixed.axes.raw_frozen[0], raw_z,
                                                 ages[candidate])
    return PrivateStateScores(SCHEMA, state, available, bran_output, raw_output,
                              candidate, fixed.bran_reference_sd, fixed.raw_reference_sd)


def infer_and_score(source_private: source.PrivateBronchodilatorD93,
                    fixed: PrivateFixedPair, model, transform,
                    expected_transform_sha256: str) -> PrivateStateScores:
    """Use only the fixed 19-field clinical route for the F/G frame."""
    require(type(source_private) is source.PrivateBronchodilatorD93
            and type(fixed) is PrivateFixedPair
            and type(expected_transform_sha256) is str
            and len(expected_transform_sha256) == 64)
    a = source_private.arrays
    n = len(a["values21"])
    require(a["values21"].shape == a["observed21"].shape == (n, len(FIELDS)))
    for cycle in (1, 2):
        require(int((a["cycle"] == cycle).sum()) <= 25000)
    require(not a["observed21"][:, [FIELDS.index(name) for name in d2r.DEFERRED_FIELDS]].any())
    rows = np.asarray(a["age_eligible"], bool) & (np.asarray(a["weights"], np.float64) > 0)
    require(rows.shape == (n,))
    value = infer_clinical(a["values21"][rows], a["observed21"][rows],
                           a["age_value"][rows], a["age_lower"][rows],
                           a["age_upper"][rows], a["age_kind"][rows],
                           model=model, transform=transform,
                           expected_transform_sha256=expected_transform_sha256,
                           batch_size=256)
    state = np.zeros((n, d2r.STATE_WIDTH), np.float64)
    available = np.zeros(n, bool)
    state[rows] = np.asarray(value.state, np.float64)
    available[rows] = np.asarray(value.available, bool)
    return score_fixed(source_private, fixed, state, available)


def private_equal(first: PrivateStateScores, second: PrivateStateScores) -> bool:
    require(type(first) is PrivateStateScores and type(second) is PrivateStateScores)
    if (first.schema, first.bran_reference_sd, first.raw_reference_sd) != (
        second.schema, second.bran_reference_sd, second.raw_reference_sd
    ):
        return False
    for name in ("state192", "state_available", "candidate",
                 "bran_frozen_output", "raw_frozen_output"):
        left, right = getattr(first, name), getattr(second, name)
        if not np.array_equal(left, right, equal_nan=left.dtype.kind == "f"):
            return False
    return True


__all__ = ["ERROR", "SCHEMA", "FIELDS19", "PrivateFixedPair", "PrivateStateScores",
           "reconstruct_pair", "score_fixed", "infer_and_score", "private_equal"]
