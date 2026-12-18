"""Residual contrasts for the six-group clinical profile (DCP1).

The caller holds the fitted baseline and supplies only private residuals. This
module returns group means and disjoint-group contrasts. It does not refit or
select groups, and it returns no rows or bootstrap draws.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np
from scipy.stats import t as student_t


ERROR = "bran_clinical_profile_contrasts_dcp1_contract_failed"
SCHEMA = "bran-clinical-profile-contrasts-dcp1-v1"
GROUPS = tuple(range(6))
PAIR_KEYS = tuple(
    f"{left}_vs_{right}"
    for left in GROUPS
    for right in GROUPS
    if left < right
)
BOOTSTRAP_DRAWS = 10_000
MIN_GROUP_SUPPORT = 20
BOOTSTRAP_CHUNK = 256

_SUPPORTED_KEYS = frozenset(
    {
        "schema",
        "status",
        "groups",
        "support",
        "bootstrap",
        "group_means",
        "pairs",
        "refit_performed",
        "predictions_serialized",
        "patient_level_output_emitted",
    }
)
_UNSUPPORTED_KEYS = frozenset(
    {
        "schema",
        "status",
        "groups",
        "support",
        "bootstrap",
        "pairs",
        "refit_performed",
        "predictions_serialized",
        "patient_level_output_emitted",
    }
)


class _Invalid(Exception):
    pass


def _require(condition: bool) -> None:
    if not condition:
        raise _Invalid


def _finite_float(value: object) -> float:
    _require(type(value) is float and math.isfinite(value))
    return value


def _inputs(
    residuals: object, groups: object, admitted: object, seed: object
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    try:
        residual_array = np.asarray(residuals)
        group_array = np.asarray(groups)
    except (TypeError, ValueError):
        raise _Invalid from None
    _require(residual_array.ndim == 1 and residual_array.dtype.kind == "f")
    _require(
        group_array.ndim == 1
        and group_array.shape == residual_array.shape
        and group_array.dtype.kind in "iu"
        and group_array.dtype.kind != "b"
    )
    _require(type(admitted) is bool)
    if admitted:
        _require(residual_array.size > 0)
    _require(
        isinstance(seed, Integral)
        and not isinstance(seed, (bool, np.bool_))
        and int(seed) >= 0
    )
    residual_array = np.array(residual_array, dtype=np.float64, copy=True)
    group_array = np.array(group_array, dtype=np.int64, copy=True)
    _require(bool(((group_array >= 0) & (group_array < len(GROUPS))).all()))
    return residual_array, group_array, admitted, int(seed)


def _bootstrap_means(values: np.ndarray, generator: np.random.Generator) -> np.ndarray:
    draws = np.empty(BOOTSTRAP_DRAWS, dtype=np.float64)
    size = values.size
    for start in range(0, BOOTSTRAP_DRAWS, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, BOOTSTRAP_DRAWS)
        indices = generator.integers(0, size, size=(stop - start, size))
        draws[start:stop] = values[indices].mean(axis=1)
    _require(bool(np.isfinite(draws).all()))
    return draws


def _welch_p(left: np.ndarray, right: np.ndarray) -> float:
    left_mean = float(np.mean(left))
    right_mean = float(np.mean(right))
    left_variance = float(np.var(left, ddof=1))
    right_variance = float(np.var(right, ddof=1))
    if left_variance == 0.0 and right_variance == 0.0:
        return 1.0 if left_mean == right_mean else 0.0
    left_term = left_variance / left.size
    right_term = right_variance / right.size
    standard_error = math.sqrt(left_term + right_term)
    if standard_error == 0.0:
        return 1.0 if left_mean == right_mean else 0.0
    numerator = (left_term + right_term) ** 2
    denominator = (left_term * left_term) / (left.size - 1)
    denominator += (right_term * right_term) / (right.size - 1)
    degrees_of_freedom = numerator / denominator
    statistic = (left_mean - right_mean) / standard_error
    p_value = float(2.0 * student_t.sf(abs(statistic), degrees_of_freedom))
    _require(math.isfinite(p_value))
    return float(min(1.0, max(0.0, p_value)))


def _unsupported(reason: str, seed: int) -> dict[str, Any]:
    pairs = {
        key: {"status": "unsupported", "p_value": 1.0, "holm_p_value": 1.0}
        for key in PAIR_KEYS
    }
    result = {
        "schema": SCHEMA,
        "status": "unsupported",
        "groups": list(GROUPS),
        "support": {
            "status": "unsupported",
            "reason": reason,
            "minimum_group_support": MIN_GROUP_SUPPORT,
        },
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": seed,
            "confidence_level": 0.95,
            "resampling": "independent_group_means",
            "draws_serialized": False,
        },
        "pairs": pairs,
        "refit_performed": False,
        "predictions_serialized": False,
        "patient_level_output_emitted": False,
    }
    validate_result(result)
    return result


def summarize(
    residuals: object, groups: object, admitted: object, seed: object
) -> dict[str, Any]:
    """Return row-free group residual means and all fixed pairwise contrasts."""
    try:
        residual_array, group_array, admitted, seed = _inputs(
            residuals, groups, admitted, seed
        )
        finite = np.isfinite(residual_array)
        support = [int(np.count_nonzero(finite & (group_array == group))) for group in GROUPS]
        if not admitted:
            return _unsupported("endpoint_not_admitted", seed)
        if any(count < MIN_GROUP_SUPPORT for count in support):
            return _unsupported("minimum_group_support_failed", seed)

        values = {
            group: residual_array[finite & (group_array == group)] for group in GROUPS
        }
        generator = np.random.default_rng(seed)
        means = {group: float(np.mean(values[group])) for group in GROUPS}
        draws = {group: _bootstrap_means(values[group], generator) for group in GROUPS}
        pairs: dict[str, Any] = {}
        for left, right in ((left, right) for left in GROUPS for right in GROUPS if left < right):
            key = f"{left}_vs_{right}"
            difference = float(means[left] - means[right])
            interval = np.quantile(draws[left] - draws[right], (0.025, 0.975))
            pairs[key] = {
                "status": "supported",
                "difference": difference,
                "ci95": [float(interval[0]), float(interval[1])],
                "p_value": _welch_p(values[left], values[right]),
                "holm_p_value": 1.0,
            }

        result = {
            "schema": SCHEMA,
            "status": "supported",
            "groups": list(GROUPS),
            "support": {
                "status": "supported",
                "minimum_group_support": MIN_GROUP_SUPPORT,
            },
            "bootstrap": {
                "draws": BOOTSTRAP_DRAWS,
                "seed": seed,
                "confidence_level": 0.95,
                "resampling": "independent_group_means",
                "draws_serialized": False,
            },
            "group_means": [
                {"group": group, "mean_residual": means[group]} for group in GROUPS
            ],
            "pairs": pairs,
            "refit_performed": False,
            "predictions_serialized": False,
            "patient_level_output_emitted": False,
        }
        validate_result(result)
        return result
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _validate_pair(value: object, status: str) -> None:
    if status == "unsupported":
        _require(
            isinstance(value, Mapping)
            and set(value) == {"status", "p_value", "holm_p_value"}
            and value["status"] == "unsupported"
            and value["p_value"] == 1.0
            and value["holm_p_value"] == 1.0
        )
        return
    _require(
        isinstance(value, Mapping)
        and set(value)
        == {"status", "difference", "ci95", "p_value", "holm_p_value"}
        and value["status"] == "supported"
    )
    _finite_float(value["difference"])
    _require(isinstance(value["ci95"], list) and len(value["ci95"]) == 2)
    lower = _finite_float(value["ci95"][0])
    upper = _finite_float(value["ci95"][1])
    _require(lower <= upper)
    p_value = _finite_float(value["p_value"])
    holm_p_value = _finite_float(value["holm_p_value"])
    _require(0.0 <= p_value <= 1.0 and p_value <= holm_p_value <= 1.0)


def validate_result(result: object) -> None:
    """Validate a finite fixed-schema aggregate and its disclosure flags."""
    try:
        _require(isinstance(result, Mapping) and result.get("schema") == SCHEMA)
        _require(result["groups"] == list(GROUPS))
        _require(result["refit_performed"] is False)
        _require(result["predictions_serialized"] is False)
        _require(result["patient_level_output_emitted"] is False)
        bootstrap = result["bootstrap"]
        _require(
            isinstance(bootstrap, Mapping)
            and set(bootstrap)
            == {
                "draws",
                "seed",
                "confidence_level",
                "resampling",
                "draws_serialized",
            }
            and bootstrap["draws"] == BOOTSTRAP_DRAWS
            and type(bootstrap["seed"]) is int
            and bootstrap["seed"] >= 0
            and bootstrap["confidence_level"] == 0.95
            and bootstrap["resampling"] == "independent_group_means"
            and bootstrap["draws_serialized"] is False
        )
        support = result["support"]
        _require(isinstance(support, Mapping))
        _require(support["minimum_group_support"] == MIN_GROUP_SUPPORT)
        pairs = result["pairs"]
        _require(isinstance(pairs, Mapping) and set(pairs) == set(PAIR_KEYS))
        status = result["status"]
        if status == "unsupported":
            _require(set(result) == _UNSUPPORTED_KEYS)
            _require(
                set(support) == {"status", "reason", "minimum_group_support"}
                and support["status"] == "unsupported"
                and support["reason"] in {
                    "endpoint_not_admitted",
                    "minimum_group_support_failed",
                }
            )
            for pair in PAIR_KEYS:
                _validate_pair(pairs[pair], "unsupported")
            return
        _require(status == "supported" and set(result) == _SUPPORTED_KEYS)
        _require(
            set(support) == {"status", "minimum_group_support"}
            and support["status"] == "supported"
        )
        means = result["group_means"]
        _require(isinstance(means, list) and len(means) == len(GROUPS))
        _require([item.get("group") for item in means] == list(GROUPS))
        for item in means:
            _require(
                isinstance(item, Mapping)
                and set(item) == {"group", "mean_residual"}
                and type(item["group"]) is int
                and item["group"] in GROUPS
            )
            _finite_float(item["mean_residual"])
        for pair in PAIR_KEYS:
            _validate_pair(pairs[pair], "supported")
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, _Invalid):
        raise ValueError(ERROR) from None


def apply_holm(reports: object) -> object:
    """Apply one Holm family across every supplied endpoint in place."""
    try:
        if isinstance(reports, Mapping):
            if isinstance(reports, dict):
                output: object = reports
            else:
                output = copy.deepcopy(dict(reports))
            output_items = list(output.items())
        elif isinstance(reports, list):
            output = reports
            output_items = list(enumerate(output))
        else:
            raise _Invalid
        entries: list[tuple[float, int, object, str]] = []
        entry_index = 0
        for endpoint, report in output_items:
            validate_result(report)
            for pair in PAIR_KEYS:
                p_value = float(report["pairs"][pair]["p_value"])
                entries.append((p_value, entry_index, endpoint, pair))
                entry_index += 1
        ordered = sorted(entries, key=lambda item: (item[0], item[1]))
        running = 0.0
        family_size = len(ordered)
        for rank, (p_value, _, endpoint, pair) in enumerate(ordered):
            adjusted = min(1.0, p_value * (family_size - rank))
            running = max(running, adjusted)
            if isinstance(output, dict):
                output[endpoint]["pairs"][pair]["holm_p_value"] = float(running)
            else:
                output[endpoint]["pairs"][pair]["holm_p_value"] = float(running)
        for _, report in (output.items() if isinstance(output, dict) else enumerate(output)):
            validate_result(report)
        return output
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


evaluate = summarize
validate = validate_result


__all__ = [
    "BOOTSTRAP_DRAWS",
    "ERROR",
    "GROUPS",
    "MIN_GROUP_SUPPORT",
    "PAIR_KEYS",
    "SCHEMA",
    "apply_holm",
    "evaluate",
    "summarize",
    "validate",
    "validate_result",
]
