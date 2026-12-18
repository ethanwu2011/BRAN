"""Array-only comparison of fixed reducers for 192-dimensional BRAN states.

The module is a small local kernel. It receives state arrays that the caller
has already created and never reads a cohort, an outcome file or a model
checkpoint. Every reducer is fitted on discovery rows only, and validation rows
are used only for held-out density and K selection. Reducer density values are
therefore comparable across K within one method, but this module never ranks
density values across methods.

The clinical helper at the end only runs descriptive association tests. It fits
no predictor and returns no labels, assignments, state points or patient counts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

try:  # The isolated UMAP dependency is optional for PCA/full-only callers.
    from umap import UMAP
except ImportError:  # pragma: no cover - exercised when the optional env is absent
    UMAP = None


STATE_WIDTH = 192
MIN_DISCOVERY_ROWS = 80
MIN_VALIDATION_ROWS = 40
MIN_REPLICATION_ROWS = 40
MIN_GROUP_ROWS = 20
K_VALUES = (1, 2, 3, 4)
METHOD_NAMES = ("pca8_diag_gmm", "full192_diag_gmm", "umap8_diag_gmm")

RANDOM_STATE = 93501
BOOTSTRAPS = 20
MIN_SUCCESSFUL_BOOTSTRAPS = 18
BOOTSTRAP_SEED = 97601
CLINICAL_BOOTSTRAPS = 1000
CLINICAL_BOOTSTRAP_SEED = 97601
QUANTILES = (0.025, 0.5, 0.975)

PCA_COMPONENTS = 8
UMAP_COMPONENTS = 8
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.1
UMAP_METRIC = "euclidean"
UMAP_EPOCHS = 200

REG_COVAR = 1e-4
N_INIT = 5
MAX_ITER = 500

STATUS_SUPPORTED = "supported"
STATUS_UNSUPPORTED_INSUFFICIENT_ROWS = "unsupported_insufficient_rows"
STATUS_UNSUPPORTED_NOT_CONVERGED = "unsupported_not_converged"
STATUS_UNSUPPORTED_GROUP_SUPPORT = "unsupported_group_support"
STATUS_UNSUPPORTED_NUMERICAL = "unsupported_numerical_failure"
STATUS_UNSUPPORTED_DEPENDENCY = "unsupported_dependency"
STATUS_NO_DISCRETE_GROUPS = "no_discrete_groups"
STATUS_UNSUPPORTED_REPLICATION_SUPPORT = "unsupported_replication_support"
STATUS_UNSUPPORTED_VALIDATION_SUPPORT = "unsupported_validation_support"


class MethodsInputError(ValueError):
    """Raised when an array or method fails the kernel input checks."""


class ClinicalInputError(ValueError):
    """Raised when a clinical-summary array fails the input checks."""


@dataclass(repr=False)
class _Candidate:
    k: int
    status: str
    discovery_support: bool
    validation_support: bool
    mean_log_density: float | None = None


@dataclass(repr=False)
class MethodResult:
    """A local fitted reducer and GMM. Fitted objects are never included in reports."""

    status: str
    method: str
    _scaler: StandardScaler | None
    _reducer: Any
    _mixture: GaussianMixture | None
    _candidates: tuple[_Candidate, ...]
    _selected_k: int | None
    # Retained only in the local object so predict(discovery) can use the exact
    # fitted representation (especially UMAP.embedding_) rather than applying
    # a potentially batch-dependent transform to its own training rows.
    _fit_states: np.ndarray | None = None
    _fit_reduced: np.ndarray | None = None

    @property
    def selected_k(self) -> int | None:
        """Public read-only K for callers that do not inspect private fields."""
        return self._selected_k

    def predict(self, new_states: Any) -> np.ndarray:
        """Predict local group labels for finite N x 192 state vectors."""
        if (
            self.status != STATUS_SUPPORTED
            or self._scaler is None
            or self._mixture is None
            or self._selected_k not in K_VALUES
        ):
            raise RuntimeError("reducer comparison model is unsupported")
        states = _states(new_states, "new_states")
        if (
            self._fit_states is not None
            and self._fit_reduced is not None
            and states.shape == self._fit_states.shape
            and np.array_equal(states, self._fit_states)
        ):
            # UMAP's transform(training_rows) is not guaranteed to reproduce
            # embedding_, so the exact fitted rows use the fit embedding.
            reduced = self._fit_reduced
        else:
            reduced = _transform(self._scaler, self._reducer, states)
        labels = np.asarray(self._mixture.predict(reduced))
        if labels.shape != (len(states),) or labels.dtype.kind not in "iu":
            raise RuntimeError("reducer comparison prediction failed")
        return labels.astype(np.int64, copy=False)


@dataclass(repr=False)
class StabilityResult:
    """Local stability state plus its aggregate report."""

    status: str
    _locked: MethodResult | None
    _aggregate: dict[str, Any] | None


def fit_method(discovery_states: Any, validation_states: Any, method: str) -> MethodResult:
    """Fit one reducer/GMM family on discovery and select K on validation density.

    ``method`` is one of :data:`METHOD_NAMES`.  Discovery must have at least 80
    rows and validation at least 40 rows.  K is selected independently inside
    this method as the smallest supported K within one standard error of that
    method's best validation density.  No density value from another method is
    consulted.
    """
    method = _method_name(method)
    discovery = _states(discovery_states, "discovery_states")
    validation = _states(validation_states, "validation_states")
    if len(discovery) < MIN_DISCOVERY_ROWS or len(validation) < MIN_VALIDATION_ROWS:
        return MethodResult(
            STATUS_UNSUPPORTED_INSUFFICIENT_ROWS, method, None, None, None, (), None
        )

    try:
        scaler, reducer, discovery_reduced = _fit_representation(discovery, method)
        validation_reduced = _transform(scaler, reducer, validation)
    except ImportError:
        return MethodResult(
            STATUS_UNSUPPORTED_DEPENDENCY, method, None, None, None, (), None
        )
    except (FloatingPointError, ValueError, RuntimeError, OverflowError):
        return MethodResult(
            STATUS_UNSUPPORTED_NUMERICAL, method, None, None, None, (), None
        )

    candidates: list[_Candidate] = []
    mixtures: dict[int, GaussianMixture] = {}
    for k in K_VALUES:
        try:
            mixture = _fit_gmm(discovery_reduced, k)
        except (FloatingPointError, ValueError, RuntimeError, OverflowError):
            candidates.append(_Candidate(k, STATUS_UNSUPPORTED_NUMERICAL, False, False))
            continue
        if not bool(getattr(mixture, "converged_", False)):
            candidates.append(_Candidate(k, STATUS_UNSUPPORTED_NOT_CONVERGED, False, False))
            continue
        try:
            discovery_labels = np.asarray(mixture.predict(discovery_reduced))
            validation_labels = np.asarray(mixture.predict(validation_reduced))
            discovery_support = _group_support(discovery_labels, k)
            validation_support = _group_support(validation_labels, k)
        except (FloatingPointError, ValueError, RuntimeError, OverflowError):
            candidates.append(_Candidate(k, STATUS_UNSUPPORTED_NUMERICAL, False, False))
            continue
        if not (discovery_support and validation_support):
            candidates.append(
                _Candidate(
                    k,
                    STATUS_UNSUPPORTED_GROUP_SUPPORT,
                    discovery_support,
                    validation_support,
                )
            )
            continue
        try:
            scores = np.asarray(mixture.score_samples(validation_reduced), dtype=float)
            if scores.shape != (len(validation),) or not np.isfinite(scores).all():
                raise FloatingPointError("nonfinite_validation_density")
            mean_density = float(np.mean(scores))
            if not math.isfinite(mean_density):
                raise FloatingPointError("nonfinite_validation_density")
        except (FloatingPointError, ValueError, RuntimeError, OverflowError):
            candidates.append(_Candidate(k, STATUS_UNSUPPORTED_NUMERICAL, True, True))
            continue
        candidate = _Candidate(k, STATUS_SUPPORTED, True, True, mean_density)
        candidates.append(candidate)
        mixtures[k] = mixture

    supported = [candidate for candidate in candidates if candidate.status == STATUS_SUPPORTED]
    if not supported:
        status = _no_supported_status(candidates)
        return MethodResult(
            status,
            method,
            scaler,
            reducer,
            None,
            tuple(candidates),
            None,
            discovery,
            discovery_reduced,
        )

    # This is the old structure-kernel one-SE rule, evaluated
    # only among candidates from this method.
    best = max(supported, key=lambda candidate: float(candidate.mean_log_density))
    best_scores = np.asarray(mixtures[best.k].score_samples(validation_reduced), dtype=float)
    one_se = float(np.std(best_scores, ddof=1) / math.sqrt(len(validation)))
    if not math.isfinite(one_se):
        return MethodResult(
            STATUS_UNSUPPORTED_NUMERICAL,
            method,
            scaler,
            reducer,
            None,
            tuple(candidates),
            None,
            discovery,
            discovery_reduced,
        )
    eligible = (
        candidate
        for candidate in supported
        if float(candidate.mean_log_density) >= float(best.mean_log_density) - one_se
    )
    selected = min(eligible, key=lambda candidate: candidate.k)
    return MethodResult(
        STATUS_SUPPORTED,
        method,
        scaler,
        reducer,
        mixtures[selected.k],
        tuple(candidates),
        selected.k,
        discovery,
        discovery_reduced,
    )


def summarize(result: Any) -> dict[str, Any]:
    """Return the structure aggregate for one fitted method.

    Unsupported fits stay a one-field status, matching the existing BRAN
    structure aggregate convention. Supported fits expose only
    K-level support flags, statuses, and held-out validation mean log density.
    """
    if not isinstance(result, MethodResult):
        raise MethodsInputError("invalid_method_result")
    if result.status != STATUS_SUPPORTED:
        report = {"status": result.status}
        validate_summary(report)
        return report
    if result._selected_k not in K_VALUES:
        raise MethodsInputError("invalid_method_result")
    candidates: dict[str, dict[str, Any]] = {}
    for candidate in result._candidates:
        support = {
            "discovery_each_group_at_least_20": bool(candidate.discovery_support),
            "validation_each_group_at_least_20": bool(candidate.validation_support),
        }
        item: dict[str, Any] = {"support": support, "status": candidate.status}
        if candidate.status == STATUS_SUPPORTED:
            if candidate.mean_log_density is None or not math.isfinite(candidate.mean_log_density):
                raise MethodsInputError("invalid_method_result")
            item["validation_mean_log_density"] = float(candidate.mean_log_density)
        candidates[str(candidate.k)] = item
    report = {"status": STATUS_SUPPORTED, "selected_k": int(result._selected_k), "candidates": candidates}
    validate_summary(report)
    return report


def validate_summary(value: Any) -> bool:
    """Validate the output of :func:`summarize`."""
    if not isinstance(value, dict):
        return False
    status = value.get("status")
    unsupported = {
        STATUS_UNSUPPORTED_INSUFFICIENT_ROWS,
        STATUS_UNSUPPORTED_NOT_CONVERGED,
        STATUS_UNSUPPORTED_GROUP_SUPPORT,
        STATUS_UNSUPPORTED_NUMERICAL,
        STATUS_UNSUPPORTED_DEPENDENCY,
    }
    if status in unsupported:
        return set(value) == {"status"}
    if status != STATUS_SUPPORTED or set(value) != {"status", "selected_k", "candidates"}:
        return False
    if type(value["selected_k"]) is not int or value["selected_k"] not in K_VALUES:
        return False
    candidates = value["candidates"]
    if not isinstance(candidates, dict) or set(candidates) != {str(k) for k in K_VALUES}:
        return False
    selected_supported = False
    for k in K_VALUES:
        item = candidates[str(k)]
        if not isinstance(item, dict) or set(item) - {
            "support", "status", "validation_mean_log_density"
        }:
            return False
        if set(item) not in (
            {"support", "status"},
            {"support", "status", "validation_mean_log_density"},
        ):
            return False
        support = item["support"]
        if (
            not isinstance(support, dict)
            or set(support)
            != {"discovery_each_group_at_least_20", "validation_each_group_at_least_20"}
            or any(type(flag) is not bool for flag in support.values())
        ):
            return False
        candidate_status = item["status"]
        if candidate_status == STATUS_SUPPORTED:
            if set(item) != {"support", "status", "validation_mean_log_density"}:
                return False
            score = item["validation_mean_log_density"]
            if (
                type(score) not in (int, float)
                or isinstance(score, bool)
                or not math.isfinite(float(score))
                or not all(support.values())
            ):
                return False
            selected_supported = selected_supported or k == value["selected_k"]
        elif candidate_status in {
            STATUS_UNSUPPORTED_NOT_CONVERGED,
            STATUS_UNSUPPORTED_GROUP_SUPPORT,
            STATUS_UNSUPPORTED_NUMERICAL,
        }:
            if "validation_mean_log_density" in item:
                return False
        else:
            return False
    return selected_supported


def stability(
    discovery_states: Any,
    validation_states: Any,
    replication_states: Any,
    locked: MethodResult,
) -> StabilityResult:
    """Refit a locked method/K on 20 whole-discovery bootstrap samples.

    The only released stability quantities are bootstrap ARI quantiles for
    validation and replication, convergence/failure aggregates, and the
    original standardized-192 validation silhouette. Bootstrap fits are
    atomic, so a failure in either held-out split counts as one failed draw.
    """
    discovery = _states(discovery_states, "discovery_states")
    validation = _states(validation_states, "validation_states")
    replication = _states(replication_states, "replication_states")
    if not isinstance(locked, MethodResult):
        raise MethodsInputError("invalid_locked_model")
    if (
        len(discovery) < MIN_DISCOVERY_ROWS
        or len(validation) < MIN_VALIDATION_ROWS
        or len(replication) < MIN_REPLICATION_ROWS
    ):
        return StabilityResult(
            STATUS_UNSUPPORTED_INSUFFICIENT_ROWS,
            locked,
            {"status": STATUS_UNSUPPORTED_INSUFFICIENT_ROWS},
        )
    if locked.status != STATUS_SUPPORTED:
        report = {"status": locked.status}
        return StabilityResult(locked.status, locked, report)
    k = locked._selected_k
    if type(k) is not int or k not in K_VALUES:
        report = {"status": STATUS_UNSUPPORTED_NUMERICAL}
        return StabilityResult(STATUS_UNSUPPORTED_NUMERICAL, locked, report)
    if k == 1:
        report = {"status": STATUS_NO_DISCRETE_GROUPS, "selected_k": 1}
        validate_stability_report(report)
        return StabilityResult(STATUS_NO_DISCRETE_GROUPS, locked, report)

    try:
        original_validation_labels = locked.predict(validation)
        original_replication_labels = locked.predict(replication)
        if not _group_support(original_validation_labels, k):
            report = {
                "status": STATUS_UNSUPPORTED_VALIDATION_SUPPORT,
                "selected_k": k,
                "validation_group_support_at_least_20": False,
            }
            validate_stability_report(report)
            return StabilityResult(STATUS_UNSUPPORTED_VALIDATION_SUPPORT, locked, report)
        if not _group_support(original_replication_labels, k):
            report = {
                "status": STATUS_UNSUPPORTED_REPLICATION_SUPPORT,
                "selected_k": k,
                "replication_group_support_at_least_20": False,
            }
            validate_stability_report(report)
            return StabilityResult(STATUS_UNSUPPORTED_REPLICATION_SUPPORT, locked, report)
        standardized_validation = locked._scaler.transform(validation)
        if not np.isfinite(standardized_validation).all():
            raise FloatingPointError("nonfinite_standardized_validation")
        # This is a diagnostic, not a K-selection or reducer-comparison input.
        original_silhouette = float(
            silhouette_score(standardized_validation, original_validation_labels, metric="euclidean")
        )
        if not math.isfinite(original_silhouette) or not -1.0 <= original_silhouette <= 1.0:
            raise FloatingPointError("invalid_validation_silhouette")
    except (FloatingPointError, ValueError, RuntimeError, OverflowError):
        report = {"status": STATUS_UNSUPPORTED_NUMERICAL}
        return StabilityResult(STATUS_UNSUPPORTED_NUMERICAL, locked, report)

    validation_ari: list[float] = []
    replication_ari: list[float] = []
    failed = 0
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(0, len(discovery), size=len(discovery))
        sample = discovery[rows]
        try:
            scaler, reducer, sample_reduced = _fit_representation(sample, locked.method)
            validation_reduced = _transform(scaler, reducer, validation)
            replication_reduced = _transform(scaler, reducer, replication)
            mixture = _fit_gmm(sample_reduced, k)
            if not bool(getattr(mixture, "converged_", False)):
                raise FloatingPointError("bootstrap_not_converged")
            val_labels = np.asarray(mixture.predict(validation_reduced))
            repl_labels = np.asarray(mixture.predict(replication_reduced))
            val_ari = float(adjusted_rand_score(original_validation_labels, val_labels))
            repl_ari = float(adjusted_rand_score(original_replication_labels, repl_labels))
            if (
                not math.isfinite(val_ari)
                or not math.isfinite(repl_ari)
                or not -1.0 <= val_ari <= 1.0
                or not -1.0 <= repl_ari <= 1.0
            ):
                raise FloatingPointError("invalid_bootstrap_ari")
            validation_ari.append(val_ari)
            replication_ari.append(repl_ari)
        except (ImportError, FloatingPointError, ValueError, RuntimeError, OverflowError):
            failed += 1

    successful = BOOTSTRAPS - failed
    available = (
        len(validation_ari) >= MIN_SUCCESSFUL_BOOTSTRAPS
        and len(replication_ari) >= MIN_SUCCESSFUL_BOOTSTRAPS
    )
    report = {
        "status": STATUS_SUPPORTED,
        "selected_k": k,
        "replication_group_support_at_least_20": True,
        "original_standardized192_validation_silhouette": original_silhouette,
        "convergence": {
            "bootstrap_resamples": BOOTSTRAPS,
            "successful_bootstraps": successful,
            "failed_bootstraps": failed,
            "all_bootstraps_converged": failed == 0,
        },
        "fixed_fit_aggregate_stability_available": available,
        "ari_quantiles": {
            "validation": _ari_quantiles(validation_ari) if available else None,
            "replication": _ari_quantiles(replication_ari) if available else None,
        },
    }
    validate_stability_report(report)
    return StabilityResult(STATUS_SUPPORTED, locked, report)


def _ari_quantiles(values: list[float]) -> dict[str, float] | None:
    if len(values) < MIN_SUCCESSFUL_BOOTSTRAPS:
        return None
    q = np.quantile(np.asarray(values, dtype=float), QUANTILES)
    result = {"q025": float(q[0]), "q500": float(q[1]), "q975": float(q[2])}
    if (
        not all(math.isfinite(value) and -1.0 <= value <= 1.0 for value in result.values())
        or not result["q025"] <= result["q500"] <= result["q975"]
    ):
        raise MethodsInputError("invalid_ari_quantiles")
    return result


def aggregate_stability(result: Any) -> dict[str, Any] | None:
    """Return a validated stability aggregate, or ``None``."""
    if not isinstance(result, StabilityResult) or result._aggregate is None:
        return None
    return result._aggregate if validate_stability_report(result._aggregate) else None


# Keep the naming used by the existing BRAN diagnostics kernel available to a
# caller that treats this module as another diagnostic provider.
def aggregate_report(result: Any) -> dict[str, Any] | None:
    return aggregate_stability(result)


def validate_stability_report(value: Any) -> bool:
    """Validate stability output without accepting arrays or patient counts."""
    if not isinstance(value, dict) or isinstance(value.get("status"), bool):
        return False
    status = value.get("status")
    if status in {
        STATUS_UNSUPPORTED_INSUFFICIENT_ROWS,
        STATUS_UNSUPPORTED_NOT_CONVERGED,
        STATUS_UNSUPPORTED_GROUP_SUPPORT,
        STATUS_UNSUPPORTED_DEPENDENCY,
        STATUS_UNSUPPORTED_NUMERICAL,
    }:
        return set(value) == {"status"}
    if status == STATUS_NO_DISCRETE_GROUPS:
        return (
            set(value) == {"status", "selected_k"}
            and type(value["selected_k"]) is int
            and value["selected_k"] == 1
        )
    if status == STATUS_UNSUPPORTED_VALIDATION_SUPPORT:
        return (
            set(value)
            == {"status", "selected_k", "validation_group_support_at_least_20"}
            and type(value["selected_k"]) is int
            and 2 <= value["selected_k"] <= 4
            and value["validation_group_support_at_least_20"] is False
        )
    if status == STATUS_UNSUPPORTED_REPLICATION_SUPPORT:
        return (
            set(value)
            == {"status", "selected_k", "replication_group_support_at_least_20"}
            and type(value["selected_k"]) is int
            and 2 <= value["selected_k"] <= 4
            and value["replication_group_support_at_least_20"] is False
        )
    expected = {
        "status",
        "selected_k",
        "replication_group_support_at_least_20",
        "original_standardized192_validation_silhouette",
        "convergence",
        "fixed_fit_aggregate_stability_available",
        "ari_quantiles",
    }
    if status != STATUS_SUPPORTED or set(value) != expected:
        return False
    if (
        type(value["selected_k"]) is not int
        or not 2 <= value["selected_k"] <= 4
        or value["replication_group_support_at_least_20"] is not True
        or type(value["fixed_fit_aggregate_stability_available"]) is not bool
    ):
        return False
    silhouette = value["original_standardized192_validation_silhouette"]
    if (
        type(silhouette) not in (float, int)
        or isinstance(silhouette, bool)
        or not math.isfinite(float(silhouette))
        or not -1.0 <= float(silhouette) <= 1.0
    ):
        return False
    convergence = value["convergence"]
    if not isinstance(convergence, dict) or set(convergence) != {
        "bootstrap_resamples",
        "successful_bootstraps",
        "failed_bootstraps",
        "all_bootstraps_converged",
    }:
        return False
    if (
        type(convergence["bootstrap_resamples"]) is not int
        or convergence["bootstrap_resamples"] != BOOTSTRAPS
        or type(convergence["successful_bootstraps"]) is not int
        or type(convergence["failed_bootstraps"]) is not int
        or not 0 <= convergence["successful_bootstraps"] <= BOOTSTRAPS
        or not 0 <= convergence["failed_bootstraps"] <= BOOTSTRAPS
        or convergence["successful_bootstraps"] + convergence["failed_bootstraps"] != BOOTSTRAPS
        or type(convergence["all_bootstraps_converged"]) is not bool
        or convergence["all_bootstraps_converged"]
        != (convergence["failed_bootstraps"] == 0)
    ):
        return False
    quantiles = value["ari_quantiles"]
    if not isinstance(quantiles, dict) or set(quantiles) != {"validation", "replication"}:
        return False
    available = convergence["successful_bootstraps"] >= MIN_SUCCESSFUL_BOOTSTRAPS
    if value["fixed_fit_aggregate_stability_available"] != available:
        return False
    for item in quantiles.values():
        if item is None:
            if available:
                return False
            continue
        if not available or not isinstance(item, dict) or set(item) != {"q025", "q500", "q975"}:
            return False
        if (
            any(
                type(number) is not float
                or not math.isfinite(number)
                or not -1.0 <= number <= 1.0
                for number in item.values()
            )
            or not item["q025"] <= item["q500"] <= item["q975"]
        ):
            return False
    return True


def validate_report(value: Any) -> bool:
    return validate_stability_report(value)


def clinical_summary(
    group_labels: Any,
    k: int,
    y: Any,
    observed: Any,
    folds: Any,
    member: Any,
    residual: Any,
) -> dict[str, Any]:
    """Describe raw/residual CGM association for fixed local group labels.

    Validation fold 3 and replication fold 4 are handled independently.  A
    split is released only when every group has at least 20 observed member
    rows. Means and fixed-fit 1,000-resample marginal CIs are released. Group
    counts, proportions, labels, assignments and row-level values are not.
    The Kruskal-Wallis p-values are association tests only.
    """
    labels, target, observed_mask, outer, member_mask, residual_values = _clinical_arrays(
        group_labels, k, y, observed, folds, member, residual
    )
    if type(k) is not int or k not in K_VALUES:
        raise ClinicalInputError("invalid_k")
    if k == 1:
        report = {
            "status": STATUS_NO_DISCRETE_GROUPS,
            "selected_k": 1,
            "association_test_only": True,
            "prediction_claimed": False,
            "causal_effect_claimed": False,
        }
        validate_clinical_report(report)
        return report

    split_reports: dict[str, dict[str, Any]] = {}
    for split_name, fold in (("validation", 3), ("replication", 4)):
        eligible = member_mask & observed_mask & (outer == fold)
        support = {
            "all_groups_at_least_20_observed": bool(
                all(np.sum(eligible & (labels == group)) >= MIN_GROUP_ROWS for group in range(k))
            )
        }
        if not support["all_groups_at_least_20_observed"]:
            split_reports[split_name] = {
                "status": STATUS_UNSUPPORTED_GROUP_SUPPORT,
                "support": support,
            }
            continue
        try:
            split_reports[split_name] = _clinical_split_report(
                labels, target, residual_values, eligible, k
            )
        except (FloatingPointError, ValueError, RuntimeError, OverflowError):
            split_reports[split_name] = {
                "status": STATUS_UNSUPPORTED_NUMERICAL,
                "support": support,
            }

    any_supported = any(item["status"] == STATUS_SUPPORTED for item in split_reports.values())
    top_status = STATUS_SUPPORTED if any_supported else STATUS_UNSUPPORTED_GROUP_SUPPORT
    report = {
        "status": top_status,
        "selected_k": k,
        "association_test_only": True,
        "prediction_claimed": False,
        "causal_effect_claimed": False,
        "clinical_claim": False,
        "novel_claim": False,
        "splits": split_reports,
    }
    validate_clinical_report(report)
    return report


def _clinical_split_report(
    labels: np.ndarray,
    target: np.ndarray,
    residual: np.ndarray,
    eligible: np.ndarray,
    k: int,
) -> dict[str, Any]:
    raw_groups = [target[eligible & (labels == group)] for group in range(k)]
    residual_groups = [residual[eligible & (labels == group)] for group in range(k)]
    if any(len(values) < MIN_GROUP_ROWS for values in raw_groups):
        raise ValueError("insufficient_group_support")
    rng = np.random.default_rng(CLINICAL_BOOTSTRAP_SEED)
    raw = _clinical_measurements(raw_groups, rng)
    residual_measure = _clinical_measurements(residual_groups, rng)
    raw_p = _kruskal_p(raw_groups)
    residual_p = _kruskal_p(residual_groups)
    return {
        "status": STATUS_SUPPORTED,
        "support": {"all_groups_at_least_20_observed": True},
        "raw_cgm": {"groups": raw, "global_kruskal_wallis_p": raw_p},
        "residual_cgm": {
            "groups": residual_measure,
            "global_kruskal_wallis_p": residual_p,
        },
    }


def _clinical_measurements(
    groups: list[np.ndarray], rng: np.random.Generator
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for group, values in enumerate(groups):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or len(values) < MIN_GROUP_ROWS or not np.isfinite(values).all():
            raise FloatingPointError("invalid_clinical_group")
        mean = float(np.mean(values))
        draws = rng.integers(0, len(values), size=(CLINICAL_BOOTSTRAPS, len(values)))
        means = np.mean(values[draws], axis=1)
        if not np.isfinite(means).all() or not math.isfinite(mean):
            raise FloatingPointError("nonfinite_clinical_measure")
        low, high = np.quantile(means, (0.025, 0.975))
        if not math.isfinite(float(low)) or not math.isfinite(float(high)):
            raise FloatingPointError("nonfinite_clinical_ci")
        result[str(group)] = {
            "mean": mean,
            "bootstrap_marginal_95ci": [float(low), float(high)],
            "bootstrap_resamples": CLINICAL_BOOTSTRAPS,
        }
    return result


def _kruskal_p(groups: list[np.ndarray]) -> float:
    if any(len(values) == 0 for values in groups):
        raise ValueError("empty_kruskal_group")
    arrays = [np.asarray(values, dtype=float) for values in groups]
    all_constant_same = all(np.all(values == arrays[0][0]) for values in arrays)
    if all_constant_same:
        return 1.0
    try:
        from scipy.stats import kruskal

        with np.errstate(all="ignore"):
            p_value = float(kruskal(*arrays).pvalue)
    except (ImportError, ValueError, RuntimeError, FloatingPointError):
        # Constant or otherwise degenerate targets have no evidence against
        # the null. Do not let an implementation NaN reach the report.
        if all_constant_same:
            return 1.0
        raise FloatingPointError("kruskal_failed")
    if not math.isfinite(p_value):
        if all_constant_same:
            return 1.0
        raise FloatingPointError("nonfinite_kruskal")
    return float(min(1.0, max(0.0, p_value)))


def validate_clinical_report(value: Any) -> bool:
    """Validate the count-free clinical association report."""
    if not isinstance(value, dict):
        return False
    status = value.get("status")
    if status == STATUS_NO_DISCRETE_GROUPS:
        return (
            set(value)
            == {
                "status",
                "selected_k",
                "association_test_only",
                "prediction_claimed",
                "causal_effect_claimed",
            }
            and value["selected_k"] == 1
            and value["association_test_only"] is True
            and value["prediction_claimed"] is False
            and value["causal_effect_claimed"] is False
        )
    expected = {
        "status",
        "selected_k",
        "association_test_only",
        "prediction_claimed",
        "causal_effect_claimed",
        "clinical_claim",
        "novel_claim",
        "splits",
    }
    if status not in {STATUS_SUPPORTED, STATUS_UNSUPPORTED_GROUP_SUPPORT} or set(value) != expected:
        return False
    if (
        type(value["selected_k"]) is not int
        or not 2 <= value["selected_k"] <= 4
        or value["association_test_only"] is not True
        or value["prediction_claimed"] is not False
        or value["causal_effect_claimed"] is not False
        or value["clinical_claim"] is not False
        or value["novel_claim"] is not False
    ):
        return False
    splits = value["splits"]
    if not isinstance(splits, dict) or set(splits) != {"validation", "replication"}:
        return False
    any_supported = False
    for split in splits.values():
        if not isinstance(split, dict) or "status" not in split or "support" not in split:
            return False
        support = split["support"]
        if (
            not isinstance(support, dict)
            or set(support) != {"all_groups_at_least_20_observed"}
            or type(support["all_groups_at_least_20_observed"]) is not bool
        ):
            return False
        if split["status"] in {STATUS_UNSUPPORTED_GROUP_SUPPORT, STATUS_UNSUPPORTED_NUMERICAL}:
            if set(split) != {"status", "support"}:
                return False
            continue
        if split["status"] != STATUS_SUPPORTED or set(split) != {
            "status",
            "support",
            "raw_cgm",
            "residual_cgm",
        }:
            return False
        if support["all_groups_at_least_20_observed"] is not True:
            return False
        any_supported = True
        for key in ("raw_cgm", "residual_cgm"):
            measure = split[key]
            if not isinstance(measure, dict) or set(measure) != {
                "groups",
                "global_kruskal_wallis_p",
            }:
                return False
            p_value = measure["global_kruskal_wallis_p"]
            if (
                type(p_value) is not float
                or not math.isfinite(p_value)
                or not 0.0 <= p_value <= 1.0
            ):
                return False
            groups = measure["groups"]
            if not isinstance(groups, dict) or set(groups) != {
                str(group) for group in range(value["selected_k"])
            }:
                return False
            for group in groups.values():
                if not isinstance(group, dict) or set(group) != {
                    "mean",
                    "bootstrap_marginal_95ci",
                    "bootstrap_resamples",
                }:
                    return False
                mean = group["mean"]
                ci = group["bootstrap_marginal_95ci"]
                if (
                    type(mean) is not float
                    or not math.isfinite(mean)
                    or not isinstance(ci, list)
                    or len(ci) != 2
                    or any(type(bound) is not float or not math.isfinite(bound) for bound in ci)
                    or ci[0] > ci[1]
                    or type(group["bootstrap_resamples"]) is not int
                    or group["bootstrap_resamples"] != CLINICAL_BOOTSTRAPS
                ):
                    return False
    return value["status"] == STATUS_SUPPORTED and any_supported or value["status"] == STATUS_UNSUPPORTED_GROUP_SUPPORT and not any_supported


def holm_adjust(pvalues: Any) -> list[float]:
    """Return Holm step-down adjusted p-values in the input order.

    This helper accepts any finite family length. The root protocol supplies
    the global 23 x 3 x 2 family and maps unsupported tests to p=1 before
    calling it.
    """
    raw = np.asarray(pvalues)
    if raw.ndim != 1:
        raise ValueError("pvalues must be one-dimensional")
    if raw.dtype.kind not in "fiu" or raw.dtype.kind == "b":
        raise ValueError("pvalues must be numeric")
    values = raw.astype(float, copy=False)
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("pvalues must be finite in [0,1]")
    if len(values) == 0:
        return []
    order = np.argsort(values, kind="mergesort")
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    family = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, float(family - rank) * float(values[index])))
        adjusted[index] = running
    return [float(value) for value in adjusted]


def _method_name(method: Any) -> str:
    if type(method) is not str or method not in METHOD_NAMES:
        raise MethodsInputError("invalid_method")
    return method


def _states(values: Any, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] != STATE_WIDTH:
        raise MethodsInputError(f"{name}_must_be_Nx192")
    if raw.dtype.kind not in "fiu" or raw.dtype.kind == "b":
        raise MethodsInputError(f"{name}_must_be_numeric")
    result = raw.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise MethodsInputError(f"{name}_must_be_finite")
    return result


def _fit_representation(
    discovery: np.ndarray, method: str
) -> tuple[StandardScaler, Any, np.ndarray]:
    scaler = StandardScaler()
    discovery_scaled = np.asarray(scaler.fit_transform(discovery), dtype=float)
    if not np.isfinite(discovery_scaled).all():
        raise FloatingPointError("nonfinite_discovery_standardized")
    if method == "pca8_diag_gmm":
        reducer: Any = PCA(
            n_components=PCA_COMPONENTS, whiten=True, svd_solver="full"
        )
        reduced = reducer.fit_transform(discovery_scaled)
    elif method == "full192_diag_gmm":
        reducer = None
        reduced = discovery_scaled
    elif method == "umap8_diag_gmm":
        if UMAP is None:
            raise ImportError("UMAP dependency is unavailable")
        reducer = UMAP(
            n_components=UMAP_COMPONENTS,
            n_neighbors=UMAP_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE,
            transform_seed=RANDOM_STATE,
            n_jobs=1,
            n_epochs=UMAP_EPOCHS,
        )
        reduced = reducer.fit_transform(discovery_scaled)
    else:  # pragma: no cover - method is checked by _method_name
        raise MethodsInputError("invalid_method")
    reduced = np.asarray(reduced, dtype=float)
    if reduced.ndim != 2 or reduced.shape[0] != len(discovery) or not np.isfinite(reduced).all():
        raise FloatingPointError("invalid_reducer_output")
    return scaler, reducer, reduced


def _transform(scaler: StandardScaler, reducer: Any, values: np.ndarray) -> np.ndarray:
    scaled = np.asarray(scaler.transform(values), dtype=float)
    if not np.isfinite(scaled).all():
        raise FloatingPointError("nonfinite_standardized_transform")
    reduced = scaled if reducer is None else np.asarray(reducer.transform(scaled), dtype=float)
    if reduced.ndim != 2 or reduced.shape[0] != len(values) or not np.isfinite(reduced).all():
        raise FloatingPointError("invalid_reducer_transform")
    return reduced


def _fit_gmm(reduced: np.ndarray, k: int) -> GaussianMixture:
    mixture = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        reg_covar=REG_COVAR,
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    ).fit(reduced)
    return mixture


def _group_support(labels: Any, k: int) -> bool:
    values = np.asarray(labels)
    if values.ndim != 1 or values.dtype.kind not in "iu" or len(values) == 0:
        return False
    return bool(np.all(np.bincount(values.astype(np.int64), minlength=k)[:k] >= MIN_GROUP_ROWS))


def _no_supported_status(candidates: list[_Candidate]) -> str:
    statuses = {candidate.status for candidate in candidates}
    if STATUS_UNSUPPORTED_GROUP_SUPPORT in statuses:
        return STATUS_UNSUPPORTED_GROUP_SUPPORT
    if STATUS_UNSUPPORTED_NOT_CONVERGED in statuses:
        return STATUS_UNSUPPORTED_NOT_CONVERGED
    return STATUS_UNSUPPORTED_NUMERICAL


def _clinical_arrays(
    group_labels: Any,
    k: int,
    y: Any,
    observed: Any,
    folds: Any,
    member: Any,
    residual: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(group_labels)
    target = np.asarray(y)
    observed_mask = np.asarray(observed)
    outer = np.asarray(folds)
    member_mask = np.asarray(member)
    residual_values = np.asarray(residual)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or labels.dtype.kind == "b":
        raise ClinicalInputError("invalid_group_labels")
    n = len(labels)
    if type(k) is not int or k not in K_VALUES:
        raise ClinicalInputError("invalid_k")
    if target.shape != (n,) or residual_values.shape != (n,) or target.dtype.kind not in "f" or residual_values.dtype.kind not in "f":
        raise ClinicalInputError("invalid_targets")
    if observed_mask.shape != member_mask.shape != (n,) or observed_mask.dtype != np.dtype(bool) or member_mask.dtype != np.dtype(bool):
        raise ClinicalInputError("invalid_masks")
    if outer.shape != (n,) or outer.dtype.kind not in "iu" or outer.dtype.kind == "b":
        raise ClinicalInputError("invalid_folds")
    if np.any((outer < 0) | (outer > 4)):
        raise ClinicalInputError("invalid_folds")
    if np.any((labels < 0) | (labels >= k)):
        raise ClinicalInputError("invalid_group_labels")
    target = target.astype(float, copy=False)
    residual_values = residual_values.astype(float, copy=False)
    if not np.isfinite(target[observed_mask]).all() or not np.isfinite(residual_values[observed_mask]).all():
        raise ClinicalInputError("observed_targets_must_be_finite")
    if np.any(target[observed_mask] <= 0.0):
        raise ClinicalInputError("observed_cgm_must_be_positive")
    return labels.astype(np.int64, copy=False), target, observed_mask, outer.astype(np.int64, copy=False), member_mask, residual_values


def _contains_array(value: Any) -> bool:
    """Internal test helper for the report schema check."""
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, dict):
        return any(_contains_array(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_array(item) for item in value)
    return False


__all__ = [
    "STATE_WIDTH",
    "MIN_DISCOVERY_ROWS",
    "MIN_VALIDATION_ROWS",
    "MIN_REPLICATION_ROWS",
    "MIN_GROUP_ROWS",
    "K_VALUES",
    "METHOD_NAMES",
    "RANDOM_STATE",
    "BOOTSTRAPS",
    "MIN_SUCCESSFUL_BOOTSTRAPS",
    "BOOTSTRAP_SEED",
    "CLINICAL_BOOTSTRAPS",
    "STATUS_SUPPORTED",
    "STATUS_UNSUPPORTED_INSUFFICIENT_ROWS",
    "STATUS_UNSUPPORTED_NOT_CONVERGED",
    "STATUS_UNSUPPORTED_GROUP_SUPPORT",
    "STATUS_UNSUPPORTED_NUMERICAL",
    "STATUS_UNSUPPORTED_DEPENDENCY",
    "STATUS_NO_DISCRETE_GROUPS",
    "STATUS_UNSUPPORTED_REPLICATION_SUPPORT",
    "STATUS_UNSUPPORTED_VALIDATION_SUPPORT",
    "MethodsInputError",
    "ClinicalInputError",
    "MethodResult",
    "StabilityResult",
    "fit_method",
    "summarize",
    "validate_summary",
    "stability",
    "aggregate_stability",
    "aggregate_report",
    "validate_stability_report",
    "validate_report",
    "clinical_summary",
    "validate_clinical_report",
    "holm_adjust",
]
