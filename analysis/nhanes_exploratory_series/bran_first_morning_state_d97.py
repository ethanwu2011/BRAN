"""Original D2R pair-one clinical projection for the D97 source frame."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

import bran_ogtt_state_d96 as original_route


ERROR = "bran_first_morning_state_d97_contract_failed"
SCHEMA = "bran-first-morning-state-d97-v1"
INPUT_KEYS = original_route.INPUT_KEYS
FIELDS = original_route.FIELDS
original_pair = original_route.original_pair


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFirstMorningStateScores:
    schema: str
    inner: original_route.PrivateOgttStateScores

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA
                and type(self.inner) is original_route.PrivateOgttStateScores)

    @property
    def state192(self) -> np.ndarray:
        return self.inner.state192

    @property
    def state_available(self) -> np.ndarray:
        return self.inner.state_available

    @property
    def candidate(self) -> np.ndarray:
        return self.inner.candidate

    @property
    def bran_score(self) -> np.ndarray:
        return self.inner.bran_score

    @property
    def raw_score(self) -> np.ndarray:
        return self.inner.raw_score

    @property
    def age_spline4(self) -> np.ndarray:
        return self.inner.age_spline4

    @property
    def bran_reference_sd(self) -> float:
        return self.inner.bran_reference_sd

    @property
    def raw_reference_sd(self) -> float:
        return self.inner.raw_reference_sd

    def __repr__(self) -> str:
        return "<PrivateD97FirstMorningStateScores withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def reconstruct_pair(*args, **kwargs) -> original_pair.PrivateFixedPair:
    return original_route.reconstruct_pair(*args, **kwargs)


def score_fixed(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                state192: np.ndarray, available: np.ndarray) -> PrivateFirstMorningStateScores:
    return PrivateFirstMorningStateScores(
        SCHEMA, original_route.score_fixed(arrays, fixed, state192, available))


def infer_and_score(arrays: Mapping, fixed: original_pair.PrivateFixedPair,
                    model, transform, expected_transform_sha256: str) -> PrivateFirstMorningStateScores:
    return PrivateFirstMorningStateScores(
        SCHEMA, original_route.infer_and_score(
            arrays, fixed, model, transform, expected_transform_sha256))


def private_equal(left, right) -> bool:
    require(type(left) is PrivateFirstMorningStateScores
            and type(right) is PrivateFirstMorningStateScores)
    return left.schema == right.schema and original_route.private_equal(left.inner, right.inner)
