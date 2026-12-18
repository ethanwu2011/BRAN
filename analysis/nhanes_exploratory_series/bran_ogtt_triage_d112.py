"""Fixed-capacity triage evaluator for D112, for synthetic or real inputs.

The evaluator accepts one full-roster row per unique unit. Higher scores are
selected first. All returned quantities are aggregate summaries. Row-level
selection probabilities and bootstrap weights stay inside the call. Percentile
intervals use the fixed three-contrast Bonferroni family. Bootstrap tail
fractions are descriptive only and are not calibrated null-hypothesis tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Final, Hashable, Mapping, Sequence, TypeVar

import numpy as np
from numpy.typing import NDArray


STRATEGY_KEYS: Final[tuple[str, ...]] = (
    "bran",
    "context",
    "raw_profile",
    "raw_full",
)

COMPARISON_SPECS: Final[tuple[tuple[str, str, str], ...]] = (
    ("bran-context", "bran", "context"),
    ("bran-raw_profile", "bran", "raw_profile"),
    ("bran-raw_full", "bran", "raw_full"),
)


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    capacity_fraction: float = 0.20
    bootstrap_replicates: int = 2000
    bootstrap_seed: int = 1121901
    minimum_valid_replicates: int = 1800
    confidence_level_per_comparison: float = 0.9833333333333333
    minimum_domain_n: int = 200
    minimum_cases: int = 50
    minimum_noncases: int = 50
    minimum_cell_support: int = 20


CONFIG: Final[EvaluationConfig] = EvaluationConfig()
_SummaryT = TypeVar("_SummaryT")


@dataclass(frozen=True, slots=True, repr=False)
class StrategySummary:
    abnormal_found_per_100_eligible: float
    positive_per_100_tests: float
    miss_fraction: float

    def __repr__(self) -> str:
        return "StrategySummary(aggregate metrics)"


@dataclass(frozen=True, slots=True, repr=False)
class ComparisonSummary:
    abnormal_found_difference_per_100_eligible: float
    ci_low: float
    ci_high: float
    bootstrap_tail_fraction_le_zero: float
    bootstrap_tail_fraction_ge_zero: float

    def __repr__(self) -> str:
        return "ComparisonSummary(aggregate contrast and uncertainty)"


@dataclass(frozen=True, slots=True, repr=False)
class EvaluationResult:
    status: str
    reason_code: str | None
    strategies: Mapping[str, StrategySummary]
    comparisons: Mapping[str, ComparisonSummary]
    valid_bootstrap_replicates: int | None
    capacity_fraction: float = CONFIG.capacity_fraction
    confidence_level_per_comparison: float = CONFIG.confidence_level_per_comparison
    conditional_on_fixed_scores: bool = True

    def __repr__(self) -> str:
        return f"EvaluationResult(status={self.status!r})"


def _readonly_map(values: Mapping[str, _SummaryT]) -> Mapping[str, _SummaryT]:
    return MappingProxyType(dict(values))


def _unsupported(reason_code: str, valid_replicates: int | None = None) -> EvaluationResult:
    return EvaluationResult(
        status="unsupported",
        reason_code=reason_code,
        strategies=_readonly_map({}),
        comparisons=_readonly_map({}),
        valid_bootstrap_replicates=valid_replicates,
    )


def _vector(name: str, values: Sequence[object], dtype: object | None = None) -> NDArray:
    try:
        array = np.asarray(values, dtype=dtype)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a one-dimensional array") from None
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return array


def _identifier(value: object, name: str) -> Hashable:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        raise ValueError(f"{name} cannot contain missing identifiers")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{name} cannot contain missing identifiers")
    try:
        hash(value)
    except TypeError as error:
        raise ValueError(f"{name} identifiers must be hashable") from error
    return value  # type: ignore[return-value]


def _selection_probabilities(
    scores: NDArray[np.float64], weights: NDArray[np.float64], capacity_fraction: float
) -> NDArray[np.float64]:
    """Return private fractional inclusion probabilities at a weighted cutoff."""
    if scores.ndim != 1 or weights.ndim != 1 or scores.size != weights.size:
        raise ValueError("scores and weights must be matching one-dimensional arrays")
    total_weight = float(np.sum(weights, dtype=np.float64))
    if not isfinite(total_weight) or total_weight <= 0:
        raise ValueError("eligible weighted capacity must be positive and finite")

    target_weight = capacity_fraction * total_weight
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_weights = weights[order]
    probabilities_ordered = np.zeros(scores.size, dtype=np.float64)
    if scores.size == 0:
        return probabilities_ordered

    boundaries = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1, scores.size]
    remaining = target_weight
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if remaining <= 0.0:
            break
        group_weight = float(np.sum(ordered_weights[start:stop], dtype=np.float64))
        if group_weight <= remaining:
            probabilities_ordered[start:stop] = 1.0
            remaining -= group_weight
            continue
        if group_weight > 0:
            probabilities_ordered[start:stop] = min(1.0, max(0.0, remaining / group_weight))
        remaining = 0.0
        break

    probabilities = np.empty_like(probabilities_ordered)
    probabilities[order] = probabilities_ordered
    return probabilities


def _strategy_summary(
    scores: NDArray[np.float64],
    outcome: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> StrategySummary | None:
    eligible_weight = float(np.sum(weights, dtype=np.float64))
    case_weight = float(np.dot(weights, outcome))
    if (
        not isfinite(eligible_weight)
        or not isfinite(case_weight)
        or eligible_weight <= 0
        or case_weight <= 0
    ):
        return None

    selection = _selection_probabilities(scores, weights, CONFIG.capacity_fraction)
    selected_weight = float(np.dot(weights, selection))
    found_weight = float(np.dot(weights * selection, outcome))
    if (
        not isfinite(selected_weight)
        or not isfinite(found_weight)
        or selected_weight <= 0
    ):
        return None

    found_per_100_eligible = 100.0 * found_weight / eligible_weight
    positive_per_100_tests = 100.0 * found_weight / selected_weight
    miss_fraction = min(1.0, max(0.0, 1.0 - found_weight / case_weight))
    values = (found_per_100_eligible, positive_per_100_tests, miss_fraction)
    if not all(isfinite(value) for value in values):
        return None
    return StrategySummary(*values)


def _has_cell_support(
    outcome: NDArray[np.float64], selection: NDArray[np.float64]
) -> bool:
    for value in (1.0, 0.0):
        cases_or_noncases = outcome == value
        selected_mass = float(np.sum(selection[cases_or_noncases], dtype=np.float64))
        unselected_mass = float(
            np.sum(1.0 - selection[cases_or_noncases], dtype=np.float64)
        )
        if selected_mass < CONFIG.minimum_cell_support:
            return False
        if unselected_mass < CONFIG.minimum_cell_support:
            return False
    return True


def _rao_wu_psu_multipliers(
    psu_count: int, draw_indices: Sequence[int]
) -> NDArray[np.float64]:
    """Apply the fixed Rao-Wu rescaling to one stratum's bootstrap draw."""
    if psu_count < 2:
        raise ValueError("each resampled stratum must contain at least two PSUs")
    draws = np.asarray(draw_indices, dtype=np.int64)
    if draws.ndim != 1 or draws.size != psu_count - 1:
        raise ValueError("each stratum draw must contain m_h minus one PSUs")
    if np.any(draws < 0) or np.any(draws >= psu_count):
        raise ValueError("draw indices are outside the stratum PSU range")
    multiplicity = np.bincount(draws, minlength=psu_count).astype(np.float64)
    return (psu_count / (psu_count - 1.0)) * multiplicity


def _full_roster_psu_groups(
    strata: NDArray, psus: NDArray
) -> tuple[tuple[NDArray[np.int64], ...], ...]:
    """Group every full-roster row by PSU within stratum."""
    grouped: dict[Hashable, dict[Hashable, list[int]]] = {}
    for row_index, (stratum_value, psu_value) in enumerate(zip(strata, psus)):
        stratum_key = _identifier(stratum_value, "strata")
        psu_key = _identifier(psu_value, "PSU")
        stratum_groups = grouped.setdefault(stratum_key, {})
        stratum_groups.setdefault(psu_key, []).append(row_index)
    return tuple(
        tuple(np.asarray(row_indices, dtype=np.int64) for row_indices in psu_groups.values())
        for psu_groups in grouped.values()
    )


def _draw_full_roster_multipliers(
    psu_groups: tuple[tuple[NDArray[np.int64], ...], ...],
    row_count: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Build private row multipliers from full-roster stratum PSU draws."""
    row_multipliers = np.zeros(row_count, dtype=np.float64)
    for stratum_groups in psu_groups:
        psu_count = len(stratum_groups)
        draw = rng.integers(0, psu_count, size=psu_count - 1)
        multipliers = _rao_wu_psu_multipliers(psu_count, draw)
        for psu_index, rows in enumerate(stratum_groups):
            row_multipliers[rows] = multipliers[psu_index]
    return row_multipliers


def evaluate_triage(
    scores_by_strategy: Mapping[str, Sequence[float]],
    outcome: Sequence[int | float],
    survey_weights: Sequence[float],
    strata: Sequence[Hashable],
    psu: Sequence[Hashable],
    domain_mask: Sequence[bool],
) -> EvaluationResult:
    """Evaluate fixed scores at one fifth weighted testing capacity.

    The supplied evaluation domain is expected to apply the fixed source rules
    and fasting glucose below 126 mg/dL and HbA1c below 6.5 percent. Outcome one
    means an observed challenge glucose at or above 140 mg/dL. The input roster
    includes units outside the target domain. Their scores and outcomes do not
    enter point estimates or cutoff ranks. All roster strata and PSUs define the
    Rao-Wu bootstrap frame. The bootstrap keeps fitted scores fixed and
    recalculates each strategy's weighted cutoff.

    Returned contrasts are BRAN minus comparator. Tail fractions describe
    bootstrap differences at or below zero and at or above zero. They are not
    calibrated null-hypothesis P values.
    """
    if set(scores_by_strategy) != set(STRATEGY_KEYS):
        raise ValueError("scores_by_strategy must contain the four fixed strategy keys")

    raw_domain = _vector("domain_mask", domain_mask)
    if raw_domain.dtype.kind != "b":
        raise ValueError("domain_mask must contain Boolean values")
    domain = raw_domain.astype(bool, copy=False)
    row_count = int(domain.size)

    try:
        raw_outcome = _vector("outcome", outcome, dtype=np.float64)
        weights = _vector("survey_weights", survey_weights, dtype=np.float64)
        strata_array = _vector("strata", strata, dtype=object)
        psu_array = _vector("psu", psu, dtype=object)
        scores = {
            key: _vector(f"scores_by_strategy[{key}]", scores_by_strategy[key], dtype=np.float64)
            for key in STRATEGY_KEYS
        }
    except ValueError:
        raise

    vectors = [raw_outcome, weights, strata_array, psu_array, *scores.values()]
    if any(array.size != row_count for array in vectors):
        raise ValueError("all inputs must have the same number of rows")
    if row_count == 0:
        return _unsupported("domain_n_gate")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("survey weights must be positive and finite across the roster")
    if not np.all(np.isfinite(raw_outcome[domain])):
        raise ValueError("domain outcomes must be finite")
    if not np.all(np.isin(raw_outcome[domain], (0.0, 1.0))):
        raise ValueError("domain outcomes must be coded as zero or one")
    for key in STRATEGY_KEYS:
        if not np.all(np.isfinite(scores[key][domain])):
            raise ValueError(f"domain scores for {key} must be finite")

    domain_count = int(np.count_nonzero(domain))
    if domain_count < CONFIG.minimum_domain_n:
        return _unsupported("domain_n_gate")

    domain_outcome = raw_outcome[domain]
    domain_weights = weights[domain]
    case_count = int(np.count_nonzero(domain_outcome == 1.0))
    noncase_count = int(np.count_nonzero(domain_outcome == 0.0))
    if case_count < CONFIG.minimum_cases or noncase_count < CONFIG.minimum_noncases:
        return _unsupported("domain_outcome_support_gate")

    point_summaries: dict[str, StrategySummary] = {}
    domain_selections: dict[str, NDArray[np.float64]] = {}
    for key in STRATEGY_KEYS:
        domain_scores = scores[key][domain]
        selection = _selection_probabilities(domain_scores, domain_weights, CONFIG.capacity_fraction)
        if not _has_cell_support(domain_outcome, selection):
            return _unsupported("strategy_cell_support_gate")
        summary = _strategy_summary(domain_scores, domain_outcome, domain_weights)
        if summary is None:
            return _unsupported("domain_weight_support_gate")
        point_summaries[key] = summary
        domain_selections[key] = selection

    normalized_strata = np.asarray(
        [_identifier(value, "strata") for value in strata_array], dtype=object
    )
    normalized_psu = np.asarray([_identifier(value, "PSU") for value in psu_array], dtype=object)
    psu_groups = _full_roster_psu_groups(normalized_strata, normalized_psu)
    if any(len(stratum_groups) < 2 for stratum_groups in psu_groups):
        return _unsupported("full_roster_bootstrap_design_gate")

    bootstrap_differences = {
        name: np.empty(CONFIG.bootstrap_replicates, dtype=np.float64)
        for name, _, _ in COMPARISON_SPECS
    }
    rng = np.random.default_rng(CONFIG.bootstrap_seed)
    valid_replicates = 0
    for _ in range(CONFIG.bootstrap_replicates):
        row_multipliers = _draw_full_roster_multipliers(psu_groups, row_count, rng)
        replicate_weights = weights[domain] * row_multipliers[domain]
        if not np.all(np.isfinite(replicate_weights)):
            continue
        replicate_summaries: dict[str, StrategySummary] = {}
        valid_replicate = True
        for key in STRATEGY_KEYS:
            summary = _strategy_summary(scores[key][domain], domain_outcome, replicate_weights)
            if summary is None:
                valid_replicate = False
                break
            replicate_summaries[key] = summary
        if not valid_replicate:
            continue

        for name, left_key, right_key in COMPARISON_SPECS:
            left = replicate_summaries[left_key].abnormal_found_per_100_eligible
            right = replicate_summaries[right_key].abnormal_found_per_100_eligible
            bootstrap_differences[name][valid_replicates] = left - right
        valid_replicates += 1

    if valid_replicates < CONFIG.minimum_valid_replicates:
        return _unsupported("bootstrap_validity_gate", valid_replicates)

    observed_differences: dict[str, float] = {}
    tail_fractions: dict[str, tuple[float, float]] = {}
    confidence_bounds: dict[str, tuple[float, float]] = {}
    alpha = 1.0 - CONFIG.confidence_level_per_comparison
    tail_probability = alpha / 2.0
    for name, left_key, right_key in COMPARISON_SPECS:
        left = point_summaries[left_key].abnormal_found_per_100_eligible
        right = point_summaries[right_key].abnormal_found_per_100_eligible
        observed_differences[name] = left - right
        replicate_values = bootstrap_differences[name][:valid_replicates]
        low, high = np.quantile(
            replicate_values,
            (tail_probability, 1.0 - tail_probability),
        )
        confidence_bounds[name] = (float(low), float(high))
        tail_fractions[name] = (
            float(np.count_nonzero(replicate_values <= 0.0) / valid_replicates),
            float(np.count_nonzero(replicate_values >= 0.0) / valid_replicates),
        )

    comparisons = {
        name: ComparisonSummary(
            abnormal_found_difference_per_100_eligible=observed_differences[name],
            ci_low=confidence_bounds[name][0],
            ci_high=confidence_bounds[name][1],
            bootstrap_tail_fraction_le_zero=tail_fractions[name][0],
            bootstrap_tail_fraction_ge_zero=tail_fractions[name][1],
        )
        for name, _, _ in COMPARISON_SPECS
    }
    return EvaluationResult(
        status="supported",
        reason_code=None,
        strategies=_readonly_map(point_summaries),
        comparisons=_readonly_map(comparisons),
        valid_bootstrap_replicates=valid_replicates,
    )
