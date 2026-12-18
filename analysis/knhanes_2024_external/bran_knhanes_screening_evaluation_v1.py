"""KNHANES screening prediction and aggregate release kernels.

This module has no file, logging, serialization or data-loading code. Inputs are
arrays prepared by the protocol layer. Row-level scores stay in a non-serializable
object with no repr until ``release`` reduces them to survey-weighted aggregates.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning


PATTERNS = ("natural", "drop50", "no_labs")
ARMS = ("state_logistic", "raw_logistic", "state_extratrees", "raw_extratrees")
_ERROR = "knhanes_screening_evaluation_contract_failed"
_RELEASE_ERROR = "knhanes_screening_release_contract_failed"


def _require(ok: bool, error: str = _ERROR) -> None:
    if not ok:
        raise ValueError(error)


def _readonly(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value).copy()
    value.setflags(write=False)
    return value


def _bool_vector(value: Any, rows: int | None = None, error: str = _ERROR) -> np.ndarray:
    _require(type(value) is np.ndarray and value.dtype == np.dtype(bool) and value.ndim == 1, error)
    if rows is not None:
        _require(value.shape == (rows,), error)
    return value


def _float_vector(value: Any, rows: int | None = None, error: str = _ERROR) -> np.ndarray:
    _require(type(value) is np.ndarray and value.dtype.kind in "fiu" and value.ndim == 1, error)
    if rows is not None:
        _require(value.shape == (rows,), error)
    return value.astype(np.float64, copy=False)


def _int_vector(value: Any, rows: int | None = None, error: str = _ERROR) -> np.ndarray:
    _require(type(value) is np.ndarray and value.dtype.kind in "iu" and value.ndim == 1, error)
    if rows is not None:
        _require(value.shape == (rows,), error)
    return value.astype(np.int64, copy=False)


def _matrix(value: Any, rows: int, columns: int) -> np.ndarray:
    _require(type(value) is np.ndarray and value.dtype.kind in "fiu" and value.shape == (rows, columns))
    return value.astype(np.float64, copy=False)


@dataclass(frozen=True, repr=False)
class PrivateScreeningEvaluation:
    """Row-level scores, hidden from repr and pickle."""

    status: str
    predictions: Mapping[str, Mapping[str, np.ndarray]]
    support_by_pattern: Mapping[str, np.ndarray]

    def __repr__(self) -> str:
        return "<PrivateScreeningEvaluation>"

    def __reduce__(self):
        raise TypeError(_ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(_ERROR)


def _raw_medians(values: np.ndarray, mask: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Fit raw imputation only from the natural training partition."""
    visible = mask.copy()
    clean = np.where(visible, values, np.nan)
    medians = np.zeros(59, dtype=np.float64)
    for column in range(59):
        observed = clean[train, column]
        observed = observed[np.isfinite(observed)]
        if observed.size:
            medians[column] = float(np.median(observed))
    return medians


def _raw_design(values: np.ndarray, mask: np.ndarray, age: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Apply fixed training medians. Masked values are never used."""
    visible = mask.copy()
    clean = np.where(visible, values, np.nan)
    imputed = np.where(np.isfinite(clean), clean, medians[None, :])
    safe_age = np.where(np.isfinite(age), age, 0.0)
    _require(bool(np.isfinite(imputed).all()) and bool(np.isfinite(safe_age).all()))
    return np.c_[imputed, visible.astype(np.float64), safe_age]


def _empty_result(support: Mapping[str, np.ndarray], rows: int) -> PrivateScreeningEvaluation:
    scores = {pattern: MappingProxyType({arm: _readonly(np.full(rows, np.nan)) for arm in ARMS})
              for pattern in PATTERNS}
    return PrivateScreeningEvaluation("insufficient_support", MappingProxyType(scores),
                                      MappingProxyType({key: _readonly(value) for key, value in support.items()}))


def evaluate_endpoint(states_by_pattern: dict, values_by_pattern: dict, masks_by_pattern: dict,
                      ages: np.ndarray, labels: np.ndarray, adult_eligible: np.ndarray,
                      available_by_pattern: dict, folds: np.ndarray) -> PrivateScreeningEvaluation:
    """Cross-fit four fixed screening heads, training only on natural inputs.

    The caller is responsible for erasing outcome-defining source measurements.
    ``mask`` is authoritative: values where it is false are ignored completely.
    """
    try:
        _require(all(isinstance(item, Mapping) and set(item) == set(PATTERNS)
                     for item in (states_by_pattern, values_by_pattern, masks_by_pattern, available_by_pattern)))
        age = _float_vector(ages); rows = age.size; _require(rows > 0)
        y = _float_vector(labels, rows); adult = _bool_vector(adult_eligible, rows)
        folds_i = _int_vector(folds, rows); _require(set(int(v) for v in np.unique(folds_i)) <= set(range(5)))
        known = np.isfinite(y); _require(bool(np.all((~known) | ((y == 0.0) | (y == 1.0)))) )
        support: dict[str, np.ndarray] = {}
        state: dict[str, np.ndarray] = {}; values: dict[str, np.ndarray] = {}; masks: dict[str, np.ndarray] = {}
        for pattern in PATTERNS:
            available = _bool_vector(available_by_pattern[pattern], rows)
            support[pattern] = adult & known & available
            state[pattern] = _matrix(states_by_pattern[pattern], rows, 192)
            values[pattern] = _matrix(values_by_pattern[pattern], rows, 59)
            _require(type(masks_by_pattern[pattern]) is np.ndarray
                     and masks_by_pattern[pattern].dtype == np.dtype(bool)
                     and masks_by_pattern[pattern].shape == (rows, 59))
            masks[pattern] = masks_by_pattern[pattern]
            usable_values = masks[pattern] & available[:, None]
            _require(bool(np.isfinite(values[pattern][usable_values]).all()))
            _require(bool(np.isfinite(state[pattern][support[pattern]]).all()))
            _require(bool(np.isfinite(age[support[pattern]]).all()) and bool(np.all(age[support[pattern]] >= 0.0)))
        natural = support["natural"]
        # This check runs before model construction and covers every held-out fold.
        sufficient = int(np.count_nonzero(natural)) >= 100
        for heldout in range(5):
            test = natural & (folds_i == heldout)
            sufficient = sufficient and int(np.count_nonzero(y[test] == 1.0)) >= 10 and int(np.count_nonzero(y[test] == 0.0)) >= 10
        if not sufficient:
            return _empty_result(support, rows)
        prediction = {pattern: {arm: np.full(rows, np.nan, dtype=np.float64) for arm in ARMS} for pattern in PATTERNS}
        for heldout in range(5):
            train = natural & (folds_i != heldout)
            _require(bool(np.any(train & (y == 0.0))) and bool(np.any(train & (y == 1.0))))
            medians = _raw_medians(values["natural"], masks["natural"], train)
            raw_natural = _raw_design(values["natural"], masks["natural"], age, medians)
            state_scaler = StandardScaler().fit(state["natural"][train])
            raw_scaler = StandardScaler().fit(raw_natural[train])
            state_logistic = LogisticRegression(C=1, solver="lbfgs", max_iter=2000)
            raw_logistic = LogisticRegression(C=1, solver="lbfgs", max_iter=2000)
            tree_args = dict(n_estimators=128, min_samples_leaf=5, max_features=1.0,
                             bootstrap=False, n_jobs=1, random_state=98201 + heldout)
            state_trees = ExtraTreesClassifier(**tree_args); raw_trees = ExtraTreesClassifier(**tree_args)
            state_train = state_scaler.transform(state["natural"][train])
            raw_train = raw_scaler.transform(raw_natural[train])
            for model, x in ((state_logistic, state_train), (raw_logistic, raw_train),
                             (state_trees, state_train), (raw_trees, raw_train)):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(x, y[train])
                if isinstance(model, LogisticRegression) and hasattr(model, "n_iter_"):
                    _require(not any(issubclass(item.category, ConvergenceWarning) for item in caught)
                            and bool(np.all(np.asarray(model.n_iter_) < 2000)))
            for pattern in PATTERNS:
                test = support[pattern] & (folds_i == heldout)
                if not np.any(test):
                    continue
                raw_pattern = _raw_design(values[pattern], masks[pattern], age, medians)
                xs = state_scaler.transform(state[pattern][test]); xr = raw_scaler.transform(raw_pattern[test])
                fitted = (("state_logistic", state_logistic, xs), ("raw_logistic", raw_logistic, xr),
                          ("state_extratrees", state_trees, xs), ("raw_extratrees", raw_trees, xr))
                for arm, model, design in fitted:
                    value = np.asarray(model.predict_proba(design)[:, 1], dtype=np.float64)
                    _require(value.shape == (int(np.count_nonzero(test)),) and bool(np.isfinite(value).all()))
                    prediction[pattern][arm][test] = value
        for pattern in PATTERNS:
            for arm in ARMS:
                _require(bool(np.isfinite(prediction[pattern][arm][support[pattern]]).all()))
                _require(bool(np.isnan(prediction[pattern][arm][~support[pattern]]).all()))
        frozen = {pattern: MappingProxyType({arm: _readonly(prediction[pattern][arm]) for arm in ARMS}) for pattern in PATTERNS}
        return PrivateScreeningEvaluation("supported", MappingProxyType(frozen),
                                          MappingProxyType({key: _readonly(value) for key, value in support.items()}))
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
        raise ValueError(_ERROR) from None


class _AUC:
    """A fixed score ordering. Bootstrap calls only aggregate tie groups."""
    def __init__(self, score: np.ndarray, label: np.ndarray, domain: np.ndarray):
        idx = np.flatnonzero(domain)
        order = idx[np.argsort(score[idx], kind="mergesort")]
        ordered = score[order]
        starts = np.r_[True, ordered[1:] != ordered[:-1]]
        self.order = order
        self.groups = np.cumsum(starts) - 1
        self.label = label[order]
        self.n_groups = int(self.groups[-1]) + 1

    def value(self, weight: np.ndarray) -> float:
        ordered_weight = weight[self.order]
        pos = np.bincount(self.groups, weights=ordered_weight * self.label, minlength=self.n_groups)
        neg = np.bincount(self.groups, weights=ordered_weight * (1.0 - self.label), minlength=self.n_groups)
        total_pos, total_neg = float(pos.sum()), float(neg.sum())
        if not (np.isfinite(total_pos) and np.isfinite(total_neg) and total_pos > 0.0 and total_neg > 0.0):
            return float("nan")
        return float(np.sum(pos * (np.r_[0.0, np.cumsum(neg)[:-1]] + 0.5 * neg)) / (total_pos * total_neg))


def _bootstrap_weights(weight: np.ndarray, strata: np.ndarray, psus: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    multiplier = np.zeros(weight.size, dtype=np.float64)
    for stratum in np.unique(strata):
        where = strata == stratum
        codes, inverse = np.unique(psus[where], return_inverse=True)
        m = codes.size
        _require(m >= 2, _RELEASE_ERROR)
        counts = np.bincount(rng.integers(m, size=m - 1), minlength=m)
        multiplier[where] = counts[inverse] * (float(m) / float(m - 1))
    result = multiplier * weight
    _require(bool(np.isfinite(result).all()), _RELEASE_ERROR)
    return result


def _ci(draws: np.ndarray) -> tuple[float, float] | None:
    usable = draws[np.isfinite(draws)]
    if usable.size < 900:
        return None
    result = tuple(float(v) for v in np.quantile(usable, (0.025, 0.975)))
    return result if np.isfinite(result).all() else None


def _metric(point: float, draws: np.ndarray, exploratory: bool = False) -> dict:
    ci = _ci(draws)
    if not np.isfinite(point) or ci is None:
        return {"status": "suppressed"}
    answer = {"status": "released", "point": float(point), "ci95": [ci[0], ci[1]]}
    if exploratory:
        answer["interpretation"] = "exploratory"
    return answer


def _valid_endpoint_name(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 80 and value.replace("_", "").isalnum()


def _validate_release_schema(value: Any) -> None:
    """Schema check for the aggregate result."""
    _require(isinstance(value, Mapping) and set(value) == {"schema", "endpoints", "primary", "secondary"}, _RELEASE_ERROR)
    _require(value["schema"] == "bran-knhanes-screening-release-v1" and isinstance(value["endpoints"], Mapping), _RELEASE_ERROR)
    def finite_tree(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                _require(isinstance(key, str), _RELEASE_ERROR); finite_tree(child)
        elif isinstance(item, (list, tuple)):
            for child in item: finite_tree(child)
        elif isinstance(item, (float, int, str)) and not isinstance(item, bool):
            if isinstance(item, (float, int)): _require(np.isfinite(item), _RELEASE_ERROR)
        else: _require(False, _RELEASE_ERROR)
    def metric(item: Any, low: float, high: float) -> None:
        _require(isinstance(item, Mapping) and set(item) in ({"status"}, {"status", "point", "ci95"}, {"status", "point", "ci95", "interpretation"}), _RELEASE_ERROR)
        _require(item["status"] in {"released", "suppressed"}, _RELEASE_ERROR)
        if item["status"] == "suppressed":
            _require(set(item) == {"status"}, _RELEASE_ERROR)
            return
        _require(set(item) in ({"status", "point", "ci95"}, {"status", "point", "ci95", "interpretation"}) and isinstance(item["ci95"], list) and len(item["ci95"]) == 2, _RELEASE_ERROR)
        for number in (item["point"], item["ci95"][0], item["ci95"][1]):
            _require(isinstance(number, (int, float, np.integer, np.floating)) and not isinstance(number, bool) and np.isfinite(number) and low <= float(number) <= high, _RELEASE_ERROR)
        _require(float(item["ci95"][0]) <= float(item["ci95"][1]), _RELEASE_ERROR)
        if "interpretation" in item: _require(item["interpretation"] == "exploratory", _RELEASE_ERROR)
    for endpoint, entry in value["endpoints"].items():
        _require(_valid_endpoint_name(endpoint) and isinstance(entry, Mapping), _RELEASE_ERROR)
        if entry.get("status") == "suppressed": _require(set(entry) == {"status"}, _RELEASE_ERROR); continue
        _require(set(entry) == {"status", "patterns"} and entry["status"] == "released" and set(entry["patterns"]) == set(PATTERNS), _RELEASE_ERROR)
        for pattern in PATTERNS:
            item = entry["patterns"][pattern]
            _require(set(item) in ({"status", "coverage", "arms", "contrasts"}, {"status", "coverage", "arms", "contrasts", "native_transfer"}) and item["status"] == "released" and set(item["arms"]) == set(ARMS), _RELEASE_ERROR)
            coverage = item["coverage"]
            _require(isinstance(coverage, Mapping) and set(coverage) in ({"status"}, {"status", "common_support_retention"}) and coverage["status"] in {"released", "suppressed"}, _RELEASE_ERROR)
            if coverage["status"] == "suppressed": _require(set(coverage) == {"status"}, _RELEASE_ERROR)
            else: _require(set(coverage) == {"status", "common_support_retention"} and isinstance(coverage["common_support_retention"], (int, float, np.integer, np.floating)) and not isinstance(coverage["common_support_retention"], bool) and np.isfinite(coverage["common_support_retention"]) and 0.0 <= float(coverage["common_support_retention"]) <= 1.0, _RELEASE_ERROR)
            for arm in ARMS: _require(set(item["arms"][arm]) == {"auroc"}, _RELEASE_ERROR); metric(item["arms"][arm]["auroc"], 0.0, 1.0)
            _require(set(item["contrasts"]) == {"state_logistic_minus_raw_logistic", "state_extratrees_minus_raw_extratrees"}, _RELEASE_ERROR)
            for contrast in item["contrasts"].values(): _require(set(contrast) == {"auroc_difference"}, _RELEASE_ERROR); metric(contrast["auroc_difference"], -1.0, 1.0)
            if "native_transfer" in item:
                native = item["native_transfer"]
                _require(endpoint == "hypertension" and set(native) == {"status", "label", "auroc"} and native["status"] == "released" and native["label"] == "secondary_high_blood_pressure_native_head_to_physician_hypertension_changed_ascertainment", _RELEASE_ERROR)
                metric(native["auroc"], 0.0, 1.0)
    item = value["primary"]; _require(isinstance(item, Mapping) and isinstance(item.get("result"), Mapping) and set(item) == {"status", "analysis", "pattern", "contrast", "result"} and item["analysis"] == "macro_auroc" and item["pattern"] == "natural" and item["contrast"] == "state_logistic_minus_raw_logistic" and item["status"] == item["result"].get("status"), _RELEASE_ERROR); metric(item["result"], -1.0, 1.0)
    item = value["secondary"]; _require(isinstance(item, Mapping) and isinstance(item.get("result"), Mapping) and set(item) == {"status", "analysis", "pattern", "contrast", "result", "macro_aurocs"} and item["analysis"] == "macro_auroc" and item["pattern"] == "natural" and item["contrast"] == "state_extratrees_minus_raw_extratrees" and item["status"] == item["result"].get("status"), _RELEASE_ERROR); metric(item["result"], -1.0, 1.0)
    _require(set(item["macro_aurocs"]) == set(PATTERNS), _RELEASE_ERROR)
    for pattern in PATTERNS:
        _require(set(item["macro_aurocs"][pattern]) == set(ARMS), _RELEASE_ERROR)
        for arm in ARMS: metric(item["macro_aurocs"][pattern][arm], 0.0, 1.0)
    finite_tree(value)


def release(results_by_endpoint: dict, labels_by_endpoint: dict, weights: np.ndarray,
            strata: np.ndarray, psus: np.ndarray, folds: np.ndarray, *,
            native_predictions_by_endpoint: dict | None = None) -> Mapping:
    """Release fixed-prediction survey AUROCs and paired PSU-bootstrap intervals.

    The bootstrap reflects sampling and design uncertainty conditional on fixed
    scores. It does not include fitting, representation or endpoint-selection uncertainty.
    """
    try:
        _require(isinstance(results_by_endpoint, Mapping) and isinstance(labels_by_endpoint, Mapping), _RELEASE_ERROR)
        _require(set(results_by_endpoint) == set(labels_by_endpoint) and all(_valid_endpoint_name(k) for k in results_by_endpoint), _RELEASE_ERROR)
        native = {} if native_predictions_by_endpoint is None else native_predictions_by_endpoint
        _require(isinstance(native, Mapping) and set(native) <= {"hypertension"} and set(native) <= set(results_by_endpoint), _RELEASE_ERROR)
        weight = _float_vector(weights, error=_RELEASE_ERROR); rows = weight.size; _require(rows > 0 and bool(np.isfinite(weight).all()) and bool(np.all(weight > 0)), _RELEASE_ERROR)
        stratum = _int_vector(strata, rows, _RELEASE_ERROR); psu = _int_vector(psus, rows, _RELEASE_ERROR); fold = _int_vector(folds, rows, _RELEASE_ERROR)
        _require(set(int(v) for v in np.unique(fold)) <= set(range(5)), _RELEASE_ERROR)
        # Validate the complete design before restricting to any endpoint domain.
        for item in np.unique(stratum): _require(np.unique(psu[stratum == item]).size >= 2, _RELEASE_ERROR)
        for item in np.unique(psu):
            where = psu == item
            _require(np.unique(stratum[where]).size == 1 and np.unique(fold[where]).size == 1, _RELEASE_ERROR)
        endpoint_work: dict[str, Any] = {}
        endpoint_output: dict[str, dict] = {}
        for endpoint, result in results_by_endpoint.items():
            _require(isinstance(result, PrivateScreeningEvaluation) and result.status in {"supported", "insufficient_support"}, _RELEASE_ERROR)
            label = _float_vector(labels_by_endpoint[endpoint], rows, _RELEASE_ERROR)
            known = np.isfinite(label); _require(bool(np.all((~known) | ((label == 0.0) | (label == 1.0)))), _RELEASE_ERROR)
            _require(set(result.predictions) == set(PATTERNS) and set(result.support_by_pattern) == set(PATTERNS), _RELEASE_ERROR)
            common = known.copy()
            valid_result = result.status == "supported"
            checked_scores: dict[str, dict[str, np.ndarray]] = {}
            for pattern in PATTERNS:
                support = _bool_vector(result.support_by_pattern[pattern], rows, _RELEASE_ERROR)
                common &= support
                _require(isinstance(result.predictions[pattern], Mapping) and set(result.predictions[pattern]) == set(ARMS), _RELEASE_ERROR)
                checked_scores[pattern] = {}
                for arm in ARMS:
                    score = _float_vector(result.predictions[pattern][arm], rows, _RELEASE_ERROR)
                    checked_scores[pattern][arm] = score
            gate = valid_result and int(np.count_nonzero(common)) >= 100
            for heldout in range(5):
                part = common & (fold == heldout)
                gate = gate and int(np.count_nonzero(label[part] == 1.0)) >= 10 and int(np.count_nonzero(label[part] == 0.0)) >= 10
            if not gate:
                endpoint_output[endpoint] = {"status": "suppressed"}
                continue
            # Scores are read only for endpoints that pass the support check.
            for pattern in PATTERNS:
                support = result.support_by_pattern[pattern]
                for arm in ARMS:
                    score = checked_scores[pattern][arm]
                    _require(bool(np.isfinite(score[support]).all()) and bool(np.isnan(score[~support]).all()), _RELEASE_ERROR)
            complement = (result.support_by_pattern["natural"] & known) & ~common
            denominator = int(np.count_nonzero(result.support_by_pattern["natural"] & known))
            if int(np.count_nonzero(complement)) == 0 or int(np.count_nonzero(complement)) >= 20:
                coverage = ("released", float(np.sum(weight[common]) / np.sum(weight[result.support_by_pattern["natural"] & known])))
            else:
                coverage = ("suppressed", None)
            aucs = {pattern: {arm: _AUC(result.predictions[pattern][arm], label, common) for arm in ARMS} for pattern in PATTERNS}
            points = {pattern: {arm: aucs[pattern][arm].value(weight) for arm in ARMS} for pattern in PATTERNS}
            native_auc = native_point = None
            if endpoint in native:
                _require(isinstance(native[endpoint], Mapping) and set(native[endpoint]) == set(PATTERNS), _RELEASE_ERROR)
                native_auc = {}
                native_point = {}
                for pattern in PATTERNS:
                    score = _float_vector(native[endpoint][pattern], rows, _RELEASE_ERROR)
                    _require(bool(np.isfinite(score[common]).all()), _RELEASE_ERROR)
                    native_auc[pattern] = _AUC(score, label, common); native_point[pattern] = native_auc[pattern].value(weight)
            endpoint_work[endpoint] = (aucs, points, native_auc, native_point)
            endpoint_output[endpoint] = {"_coverage": coverage}
        rng = np.random.default_rng(98291)
        draws: dict[str, dict[str, dict[str, np.ndarray]]] = {endpoint: {pattern: {arm: np.full(1000, np.nan) for arm in ARMS} for pattern in PATTERNS} for endpoint in endpoint_work}
        native_draws: dict[str, dict[str, np.ndarray]] = {endpoint: {pattern: np.full(1000, np.nan) for pattern in PATTERNS} for endpoint, work in endpoint_work.items() if work[2] is not None}
        for draw in range(1000):
            boot = _bootstrap_weights(weight, stratum, psu, rng)
            for endpoint, (aucs, _, native_auc, _) in endpoint_work.items():
                for pattern in PATTERNS:
                    for arm in ARMS: draws[endpoint][pattern][arm][draw] = aucs[pattern][arm].value(boot)
                    if native_auc is not None: native_draws[endpoint][pattern][draw] = native_auc[pattern].value(boot)
        for endpoint, (aucs, points, native_auc, native_point) in endpoint_work.items():
            coverage_status, coverage_value = endpoint_output[endpoint].pop("_coverage")
            patterns: dict[str, dict] = {}
            for pattern in PATTERNS:
                coverage_out = {"status": coverage_status}
                if coverage_value is not None: coverage_out["common_support_retention"] = coverage_value
                arm_out = {arm: {"auroc": _metric(points[pattern][arm], draws[endpoint][pattern][arm], pattern != "natural")} for arm in ARMS}
                contrasts = {}
                for name, left, right in (("state_logistic_minus_raw_logistic", "state_logistic", "raw_logistic"),
                                          ("state_extratrees_minus_raw_extratrees", "state_extratrees", "raw_extratrees")):
                    contrasts[name] = {"auroc_difference": _metric(points[pattern][left] - points[pattern][right], draws[endpoint][pattern][left] - draws[endpoint][pattern][right], True)}
                item = {"status": "released", "coverage": coverage_out, "arms": arm_out, "contrasts": contrasts}
                if native_auc is not None:
                    item["native_transfer"] = {"status": "released", "label": "secondary_high_blood_pressure_native_head_to_physician_hypertension_changed_ascertainment", "auroc": _metric(native_point[pattern], native_draws[endpoint][pattern], True)}
                patterns[pattern] = item
            endpoint_output[endpoint] = {"status": "released", "patterns": patterns}
        panel = tuple(endpoint_work)
        def macro(left: str, right: str) -> dict:
            if not panel: return {"status": "suppressed"}
            point = float(np.mean([endpoint_work[e][1]["natural"][left] - endpoint_work[e][1]["natural"][right] for e in panel]))
            boot = np.mean(np.stack([draws[e]["natural"][left] - draws[e]["natural"][right] for e in panel]), axis=0)
            return _metric(point, boot)
        def macro_auc(pattern: str, arm: str) -> dict:
            if not panel: return {"status": "suppressed"}
            point = float(np.mean([endpoint_work[e][1][pattern][arm] for e in panel]))
            boot = np.mean(np.stack([draws[e][pattern][arm] for e in panel]), axis=0)
            return _metric(point, boot, pattern != "natural")
        primary_result = macro("state_logistic", "raw_logistic")
        secondary_result = macro("state_extratrees", "raw_extratrees")
        output = {"schema": "bran-knhanes-screening-release-v1", "endpoints": endpoint_output,
                  "primary": {"status": primary_result["status"], "analysis": "macro_auroc", "pattern": "natural", "contrast": "state_logistic_minus_raw_logistic", "result": primary_result},
                  "secondary": {"status": secondary_result["status"], "analysis": "macro_auroc", "pattern": "natural", "contrast": "state_extratrees_minus_raw_extratrees", "result": secondary_result,
                                "macro_aurocs": {pattern: {arm: macro_auc(pattern, arm) for arm in ARMS} for pattern in PATTERNS}}}
        _validate_release_schema(output)
        return MappingProxyType(output)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
        raise ValueError(_RELEASE_ERROR) from None
