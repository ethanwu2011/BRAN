"""Aggregate H7 HiRID interval-score evaluation.

This is an array kernel. The H7 runner checks the source, model, calibration
and transport inputs. This module takes the runner's status, truth and
interval arrays and an optional full-denominator bootstrap-count matrix. It
never opens files, returns rows or keeps arrays in its result.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np


ERROR = "hirid_h7_interval_contract_failed"
SCHEMA = "bran-hirid-r7-q4-h7-interval-evaluation-v1"
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 92331
MIN_VALID_DRAWS = 900
COUNT_STEP = 20
OVERALL_SCORE_FLOOR = 100
LOW_SCORE_FLOOR = 20
ALPHA = 0.10
_STATUSES = ("ready", "abstain_no_target", "abstain_no_physiology", "target_conflict")
_ARM_NAMES = ("native", "q4")
_METRICS = ("mae", "bias", "rmse", "width", "coverage", "interval_score")
_TOP_KEYS = frozenset((
    "schema", "direct_transport", "adaptation", "source_fitting", "fixed_fit_intervals",
    "repeat_person_independence_established", "calibrated_measurement_intervals",
    "patient_level_output_emitted", "denominator_counts", "prediction_coverage",
    "overall", "low_hb", "calibration_source", "external_nominal_coverage_guaranteed",
))


class _Invalid(Exception):
    pass


def _require(condition: bool) -> None:
    if not condition:
        raise _Invalid


def _number(value: object, *, positive: bool = False) -> float:
    _require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)))
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise _Invalid from None
    _require(math.isfinite(result) and (not positive or result > 0.0))
    return result


def _vector(value: object, n_rows: int) -> np.ndarray:
    try:
        result = np.asarray(value)
    except (TypeError, ValueError):
        raise _Invalid from None
    _require(result.ndim == 1 and result.shape == (n_rows,) and result.dtype.kind == "f")
    return result.astype(np.float64, copy=False)


def _statuses(value: object) -> np.ndarray:
    _require(not isinstance(value, (str, bytes)))
    try:
        values = tuple(value) if isinstance(value, Sequence) or isinstance(value, np.ndarray) else tuple(value)
    except (TypeError, ValueError):
        raise _Invalid from None
    _require(all(isinstance(item, str) and str(item) in _STATUSES for item in values))
    return np.asarray(values, dtype="<U24")


def _validated_inputs(statuses: object, truth_hb: object, arms: tuple[object, ...]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    status_array = _statuses(statuses)
    n_rows = status_array.size
    truth = _vector(truth_hb, n_rows)
    # Target is known for physiology abstentions (the H2 convention), but is
    # set to NaN for no-target and conflict statuses.
    for status in _STATUSES:
        rows = status_array == status
        if status in ("ready", "abstain_no_physiology"):
            _require(bool(np.isfinite(truth[rows]).all()) and bool((truth[rows] > 0.0).all()))
        else:
            _require(bool(np.isnan(truth[rows]).all()))
    names = ("native_center", "native_lo", "native_hi", "q4_median", "q4_lo", "q4_hi")
    arrays = {name: _vector(value, n_rows) for name, value in zip(names, arms)}
    ready = status_array == "ready"
    for name, array in arrays.items():
        _require(bool(np.isfinite(array[ready]).all()) and bool(np.isnan(array[~ready]).all()))
    for prefix in ("native", "q4"):
        lo = arrays[f"{prefix}_lo"][ready]
        hi = arrays[f"{prefix}_hi"][ready]
        center=arrays["native_center" if prefix=="native" else "q4_median"][ready]
        _require(bool((lo <= center).all()) and bool((center <= hi).all()))
    return status_array, truth, arrays


def _bootstrap_counts(n_rows: int, supplied: object | None) -> np.ndarray:
    if supplied is None:
        result = np.zeros((BOOTSTRAP_DRAWS, n_rows), dtype=np.int64)
        if n_rows:
            generator = np.random.default_rng(BOOTSTRAP_SEED)
            for draw in range(BOOTSTRAP_DRAWS):
                selected = generator.integers(0, n_rows, size=n_rows, dtype=np.intp)
                result[draw] = np.bincount(selected, minlength=n_rows)
        return result
    try:
        counts = np.asarray(supplied)
    except (TypeError, ValueError):
        raise _Invalid from None
    _require(counts.ndim == 2 and counts.shape == (BOOTSTRAP_DRAWS, n_rows)
             and counts.dtype.kind in "iu" and counts.dtype.kind != "b"
             and bool((counts >= 0).all()))
    _require(bool((counts.sum(axis=1, dtype=np.int64) == n_rows).all()))
    return counts.astype(np.float64, copy=False)


def _interval_score(truth: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    width = hi - lo
    below = np.maximum(lo - truth, 0.0)
    above = np.maximum(truth - hi, 0.0)
    return width + (2.0 / ALPHA) * (below + above)


def _point_metric_values(truth: np.ndarray, center: np.ndarray, lo: np.ndarray,
                         hi: np.ndarray) -> dict[str, np.ndarray]:
    error = center - truth
    return {
        "mae": np.abs(error),
        "bias": error,
        "rmse": error ** 2,
        "width": hi - lo,
        "coverage": ((truth >= lo) & (truth <= hi)).astype(np.float64),
        "interval_score": _interval_score(truth, lo, hi),
    }


def _mean(values: np.ndarray, weights: np.ndarray) -> float | None:
    denominator = float(np.sum(weights, dtype=np.float64))
    if denominator <= 0.0:
        return None
    result = float(np.sum(values * weights, dtype=np.float64) / denominator)
    return result if math.isfinite(result) else None


def _metric(estimate: float, draws: np.ndarray) -> dict[str, Any] | None:
    finite = draws[np.isfinite(draws)]
    if finite.size < MIN_VALID_DRAWS:
        return None
    low, high = np.percentile(finite, (2.5, 97.5))
    if not (math.isfinite(float(low)) and math.isfinite(float(high))):
        return None
    return {"estimate": float(estimate), "ci95": [float(low), float(high)]}


def _coverage_metric(estimate: float, draws: np.ndarray, hits: int, misses: int) -> dict[str, Any]:
    # Zero hits or misses is a reportable boundary case. Counts of 1 to 19 are suppressed.
    if 1 <= hits < COUNT_STEP or 1 <= misses < COUNT_STEP:
        return {"status": "suppressed"}
    result = _metric(estimate, draws)
    return {"status": "suppressed"} if result is None else result


def _group(domain: np.ndarray, truth: np.ndarray, arrays: dict[str, np.ndarray],
           counts: np.ndarray) -> dict[str, Any]:
    if int(np.count_nonzero(domain)) < LOW_SCORE_FLOOR:
        return {"status": "suppressed", "metrics": None}
    values = {
        "native": _point_metric_values(truth[domain], arrays["native_center"][domain],
                                        arrays["native_lo"][domain], arrays["native_hi"][domain]),
        "q4": _point_metric_values(truth[domain], arrays["q4_median"][domain],
                                    arrays["q4_lo"][domain], arrays["q4_hi"][domain]),
    }
    delta = values["q4"]["interval_score"] - values["native"]["interval_score"]
    point = {
        arm: {name: float(np.mean(array)) for name, array in metrics.items()}
        for arm, metrics in values.items()
    }
    bootstrap = {
        arm: {name: np.full(BOOTSTRAP_DRAWS, np.nan, dtype=np.float64) for name in _METRICS}
        for arm in _ARM_NAMES
    }
    delta_bootstrap = np.full(BOOTSTRAP_DRAWS, np.nan, dtype=np.float64)
    selected = np.flatnonzero(domain)
    for draw, row in enumerate(counts):
        weights = row[selected]
        for arm in _ARM_NAMES:
            for name, array in values[arm].items():
                value = _mean(array, weights)
                bootstrap[arm][name][draw] = value if value is not None else np.nan
        native_score = bootstrap["native"]["interval_score"][draw]
        q4_score = bootstrap["q4"]["interval_score"][draw]
        if np.isfinite(native_score) and np.isfinite(q4_score):
            delta_bootstrap[draw] = q4_score - native_score
    for arm in _ARM_NAMES:
        point[arm]['rmse']=math.sqrt(point[arm]['rmse'])
        bootstrap[arm]['rmse']=np.sqrt(bootstrap[arm]['rmse'])
    # All six metrics share the same denominator support. If the bootstrap
    # support check fails, the whole group is suppressed, so a favorable
    # subset of metrics is never reported alone.
    if any(_metric(point[arm][name], bootstrap[arm][name]) is None
           for arm in _ARM_NAMES for name in _METRICS if name != "coverage"):
        return {"status": "suppressed", "metrics": None}
    delta_metric = _metric(float(np.mean(delta)), delta_bootstrap)
    if delta_metric is None:
        return {"status": "suppressed", "metrics": None}
    output: dict[str, Any] = {"status": "released", "metrics": {}}
    for arm in _ARM_NAMES:
        arm_output: dict[str, Any] = {}
        for name in _METRICS:
            if name == "coverage":
                hit = int(np.count_nonzero(values[arm][name] == 1.0))
                miss = int(values[arm][name].size - hit)
                arm_output[name] = _coverage_metric(point[arm][name], bootstrap[arm][name], hit, miss)
            else:
                item = _metric(point[arm][name], bootstrap[arm][name])
                _require(item is not None)
                arm_output[name] = item
        output["metrics"][arm] = arm_output
    output["metrics"]["paired_interval_score_delta"] = delta_metric
    return output


def _denominators(statuses: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    counts = {status: int(np.count_nonzero(statuses == status)) for status in _STATUSES}
    total = int(statuses.size)
    safe = total >= COUNT_STEP and all(value == 0 or value >= COUNT_STEP for value in counts.values())
    if not safe:
        return {"status": "suppressed"}, {"status": "suppressed"}
    rounded = {status: (value // COUNT_STEP) * COUNT_STEP for status, value in counts.items()}
    breakdown = {"status": "released", "full_cohort_count_lower_bound": (total // COUNT_STEP) * COUNT_STEP,
                 "categories": rounded}
    ready = counts["ready"]
    eligible_total = ready + counts["abstain_no_physiology"]
    coverage = {"status": "released", "overall": ready / total,
                "target_eligible": (None if eligible_total == 0 else ready / eligible_total)}
    return breakdown, coverage


def summarize(statuses: object, truthHb: object, nativeCenter: object, nativeLo: object,
              nativeHi: object, Q4median: object, Q4Lo: object, Q4Hi: object,
              bootstrap_counts: object | None = None) -> dict[str, Any]:
    """Return aggregate native-versus-Q4 interval metrics without row output."""
    try:
        status_array, truth, arrays = _validated_inputs(
            statuses, truthHb, (nativeCenter, nativeLo, nativeHi, Q4median, Q4Lo, Q4Hi)
        )
        counts = _bootstrap_counts(status_array.size, bootstrap_counts)
        scoring = status_array == "ready"
        low = scoring & (truth < 12.0)
        complement = scoring & ~low
        denominator_counts, prediction_coverage = _denominators(status_array)
        overall = _group(scoring, truth, arrays, counts) if int(np.count_nonzero(scoring)) >= OVERALL_SCORE_FLOOR \
            else {"status": "suppressed", "metrics": None}
        low_hb = _group(low, truth, arrays, counts) if (
            int(np.count_nonzero(low)) >= LOW_SCORE_FLOOR
            and int(np.count_nonzero(complement)) >= LOW_SCORE_FLOOR
        ) else {"status": "suppressed", "metrics": None}
        result = {
            "schema": SCHEMA,
            "direct_transport": True,
            "adaptation": False,
            "source_fitting": False,
            "fixed_fit_intervals": True,
            "repeat_person_independence_established": False,
            "calibrated_measurement_intervals": True,
            "patient_level_output_emitted": False,
            "calibration_source": "AI_READI_only",
            "external_nominal_coverage_guaranteed": False,
            "denominator_counts": denominator_counts,
            "prediction_coverage": prediction_coverage,
            "overall": overall,
            "low_hb": low_hb,
        }
        validate_result(result)
        return result
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


evaluate = summarize


def _finite(value: object) -> float:
    return _number(value)


def _validate_metric(value: object, *, allow_suppressed: bool = False,
                     lower: float | None = None, upper: float | None = None) -> None:
    if allow_suppressed and value == {"status": "suppressed"}:
        return
    _require(isinstance(value, Mapping) and set(value) == {"estimate", "ci95"})
    estimate = _finite(value["estimate"])
    _require(isinstance(value["ci95"], list) and len(value["ci95"]) == 2)
    low, high = (_finite(item) for item in value["ci95"])
    _require(low <= high)
    if lower is not None:
        _require(estimate >= lower and low >= lower)
    if upper is not None:
        _require(estimate <= upper and high <= upper)


def _validate_group(value: object) -> None:
    _require(isinstance(value, Mapping) and set(value) == {"status", "metrics"})
    if value["status"] == "suppressed":
        _require(value["metrics"] is None)
        return
    _require(value["status"] == "released" and isinstance(value["metrics"], Mapping))
    metrics = value["metrics"]
    _require(set(metrics) == {"native", "q4", "paired_interval_score_delta"})
    for arm in _ARM_NAMES:
        _require(isinstance(metrics[arm], Mapping) and set(metrics[arm]) == set(_METRICS))
        for name in _METRICS:
            if name == "coverage":
                _validate_metric(metrics[arm][name], allow_suppressed=True, lower=0.0, upper=1.0)
            elif name in {"mae", "rmse", "width", "interval_score"}:
                _validate_metric(metrics[arm][name], lower=0.0)
            else:
                _validate_metric(metrics[arm][name])
    _validate_metric(metrics["paired_interval_score_delta"])
    _require(abs(metrics['paired_interval_score_delta']['estimate']-
        (metrics['q4']['interval_score']['estimate']-metrics['native']['interval_score']['estimate']))<=1e-10)


def validate_result(result: object) -> None:
    """Validate the H7 aggregate schema, finite values and suppression rules."""
    try:
        _require(isinstance(result, Mapping) and set(result) == _TOP_KEYS and result["schema"] == SCHEMA)
        _require(result['calibration_source']=='AI_READI_only'
                 and result['external_nominal_coverage_guaranteed'] is False)
        for key, expected in (
            ("direct_transport", True), ("adaptation", False), ("source_fitting", False),
            ("fixed_fit_intervals", True), ("repeat_person_independence_established", False),
            ("calibrated_measurement_intervals", True), ("patient_level_output_emitted", False),
        ):
            _require(result[key] is expected)
        counts = result["denominator_counts"]
        _require(isinstance(counts, Mapping) and "status" in counts)
        if counts["status"] == "suppressed":
            _require(set(counts) == {"status"} and result["prediction_coverage"] == {"status": "suppressed"})
        else:
            _require(counts["status"] == "released"
                     and set(counts) == {"status", "full_cohort_count_lower_bound", "categories"})
            total = counts["full_cohort_count_lower_bound"]
            _require(type(total) is int and total >= COUNT_STEP and total % COUNT_STEP == 0)
            categories = counts["categories"]
            _require(isinstance(categories, Mapping) and set(categories) == set(_STATUSES))
            for value in categories.values():
                _require(type(value) is int and value >= 0 and value % COUNT_STEP == 0)
            positive = sum(value > 0 for value in categories.values())
            lower = sum(categories.values())
            _require(lower <= total <= ((lower + positive * (COUNT_STEP - 1)) // COUNT_STEP) * COUNT_STEP)
            coverage = result["prediction_coverage"]
            _require(isinstance(coverage, Mapping) and set(coverage) == {"status", "overall", "target_eligible"}
                     and coverage["status"] == "released")
            overall = _finite(coverage["overall"])
            _require(0.0 <= overall <= 1.0)
            target = coverage["target_eligible"]
            ready = categories["ready"]
            other = sum(categories[name] for name in _STATUSES if name != "ready")
            _require(not (ready == 0 and overall != 0.0)
                     and not (ready > 0 and overall <= 0.0)
                     and not (other == 0 and overall != 1.0)
                     and not (other > 0 and overall >= 1.0))
            eligible = ready + categories["abstain_no_physiology"]
            if eligible == 0:
                _require(target is None)
            else:
                target_value = _finite(target)
                _require(0.0 <= target_value <= 1.0)
                no_physiology = categories["abstain_no_physiology"]
                _require(not (ready == 0 and target_value != 0.0)
                         and not (ready > 0 and target_value <= 0.0)
                         and not (no_physiology == 0 and target_value != 1.0)
                         and not (no_physiology > 0 and target_value >= 1.0))
        _validate_group(result["overall"])
        _validate_group(result["low_hb"])
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, _Invalid):
        raise ValueError(ERROR) from None


__all__ = ["ALPHA", "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED", "ERROR", "SCHEMA",
           "evaluate", "summarize", "validate_result"]
