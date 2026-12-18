"""Original fixed-profile scoring for a single G-cycle hearing frame."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

import bran_ogtt_state_d96 as original_route


ERROR = "bran_recorded_hearing_state_d119_invalid"
SCHEMA = "bran-recorded-hearing-state-d119-v1"
INPUT_KEYS = original_route.INPUT_KEYS
FIELDS = original_route.FIELDS
original_pair = original_route.original_pair


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def _frame(arrays):
    require(isinstance(arrays, Mapping) and INPUT_KEYS <= set(arrays))
    age = np.asarray(arrays["age_years"], dtype=np.float64)
    cycle = np.asarray(arrays["cycle"])
    age_eligible = np.asarray(arrays["age_eligible"])
    eligible = np.asarray(arrays["eligible"])
    kind = np.asarray(arrays["age_kind"])
    require(age.ndim == 1 and 0 < len(age) <= 25000
            and cycle.shape == age_eligible.shape == eligible.shape == kind.shape == age.shape
            and cycle.dtype.kind in "iu" and np.all(cycle == 1)
            and age_eligible.dtype.kind == eligible.dtype.kind == "b")
    expected_age = np.isfinite(age) & (age >= 40) & (age <= 69) & (kind == 0)
    require(np.all(eligible <= expected_age) and np.all(eligible <= age_eligible))
    # Preserve the full source roster and its original typed-age flag. Only
    # this private inference view restricts work to the fixed adult age range.
    working = dict(arrays)
    working["age_eligible"] = expected_age & age_eligible
    return working


@dataclass(frozen=True, slots=True, repr=False)
class PrivateHearingScores:
    inner: original_route.PrivateOgttStateScores

    def __post_init__(self):
        require(type(self.inner) is original_route.PrivateOgttStateScores)

    @property
    def state192(self):
        return self.inner.state192

    @property
    def state_available(self):
        return self.inner.state_available

    @property
    def candidate(self):
        return self.inner.candidate

    @property
    def bran_score(self):
        return self.inner.bran_score

    @property
    def raw_score(self):
        return self.inner.raw_score

    @property
    def age_spline4(self):
        return self.inner.age_spline4

    @property
    def bran_reference_sd(self):
        return self.inner.bran_reference_sd

    @property
    def raw_reference_sd(self):
        return self.inner.raw_reference_sd

    def __repr__(self):
        return "<PrivateD119HearingScores withheld>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def reconstruct_pair(*args, **kwargs):
    return original_route.reconstruct_pair(*args, **kwargs)


def score_fixed(arrays, fixed, state192, available):
    working = _frame(arrays)
    return PrivateHearingScores(
        original_route.score_fixed(working, fixed, state192, available))


def infer_and_score(arrays, fixed, model, transform, expected_transform_sha256):
    working = _frame(arrays)
    return PrivateHearingScores(original_route.infer_and_score(
        working, fixed, model, transform, expected_transform_sha256))


def private_equal(left, right):
    require(type(left) is PrivateHearingScores and type(right) is PrivateHearingScores)
    return original_route.private_equal(left.inner, right.inner)
