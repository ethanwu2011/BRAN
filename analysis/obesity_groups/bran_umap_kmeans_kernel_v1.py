"""Local fixed-K UMAP8/KMeans subgroup follow-up kernel.

Only caller-provided N x 192 arrays are accepted. UMAP and scaler fitting use
discovery rows only. This module has no outcome, identifier, file or plot I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import bran_subgroup_methods_kernel_v1 as _frozen

STATE_WIDTH = _frozen.STATE_WIDTH
MIN_DISCOVERY_ROWS = _frozen.MIN_DISCOVERY_ROWS
MIN_VALIDATION_ROWS = _frozen.MIN_VALIDATION_ROWS
MIN_REPLICATION_ROWS = _frozen.MIN_REPLICATION_ROWS
MIN_GROUP_ROWS = _frozen.MIN_GROUP_ROWS
K_VALUES = (2, 3, 4)
RANDOM_STATE = _frozen.RANDOM_STATE
BOOTSTRAPS = _frozen.BOOTSTRAPS
MIN_SUCCESSFUL_BOOTSTRAPS = _frozen.MIN_SUCCESSFUL_BOOTSTRAPS
BOOTSTRAP_SEED = _frozen.BOOTSTRAP_SEED
QUANTILES = (0.025, 0.5, 0.975)

KMEANS_N_INIT = 20
KMEANS_MAX_ITER = 300
KMEANS_ALGORITHM = "lloyd"
DISPLAY_COMPONENTS = 2
DISPLAY_GRID_MIN = -4.0
DISPLAY_GRID_MAX = 4.0
DISPLAY_GRID_STEP = 1.0
DISPLAY_GRID_SIZE = 8
DISPLAY_IQR_FLOOR = 1.0e-6

STATUS_SUPPORTED = "supported"
STATUS_UNSUPPORTED_K = "unsupported_k"
STATUS_UNSUPPORTED_INSUFFICIENT_ROWS = "unsupported_insufficient_rows"
STATUS_UNSUPPORTED_GROUP_SUPPORT = "unsupported_group_support"
STATUS_UNSUPPORTED_NOT_CONVERGED = "unsupported_not_converged"
STATUS_UNSUPPORTED_NUMERICAL = "unsupported_numerical_failure"
STATUS_UNSUPPORTED_DEPENDENCY = "unsupported_dependency"
STATUS_EMPTY_DISPLAY = "empty_display"

MethodsInputError = _frozen.MethodsInputError


class _NotConverged(RuntimeError):
    pass


@dataclass(repr=False)
class UmapKMeansResult:
    """Local fit. repr=False keeps state arrays and fitted objects private."""

    status: str
    k: int | None
    can_predict: bool
    _scaler: StandardScaler | None
    _reducer: Any
    _kmeans: KMeans | None
    _fit_states: np.ndarray | None
    _fit_reduced: np.ndarray | None
    _aggregate: dict[str, Any]

    @property
    def selected_k(self) -> int | None:
        return self.k

    def predict(self, states: Any) -> np.ndarray:
        """Predict labels, reusing the exact stored discovery embedding."""
        if not self.can_predict or self._scaler is None or self._kmeans is None:
            raise RuntimeError("fixed UMAP/KMeans model is unavailable")
        values = _states(states, "states")
        if (self._fit_states is not None and self._fit_reduced is not None
                and values.shape == self._fit_states.shape
                and np.array_equal(values, self._fit_states)):
            reduced = self._fit_reduced
        else:
            reduced = _frozen._transform(self._scaler, self._reducer, values)
        try:
            labels = self._kmeans.predict(reduced)
        except (FloatingPointError, ValueError, RuntimeError, OverflowError) as exc:
            raise RuntimeError("fixed UMAP/KMeans prediction failed") from exc
        return _labels(labels, len(values), self.k)


def evaluate(discovery_states: Any, validation_states: Any,
             replication_states: Any, k: int) -> UmapKMeansResult:
    """Fit one discovery-only UMAP8 and one fixed-K KMeans partition."""
    discovery = _states(discovery_states, "discovery_states")
    validation = _states(validation_states, "validation_states")
    replication = _states(replication_states, "replication_states")
    k_value = k if type(k) is int else None
    rows = _row_support(len(discovery), len(validation), len(replication))
    support = {
        **rows,
        "discovery_each_group_at_least_20": False,
        "validation_each_group_at_least_20": False,
        "replication_each_group_at_least_20": False,
    }
    if type(k) is not int or k not in K_VALUES:
        return _failed(k_value, STATUS_UNSUPPORTED_K, support)
    if not all(rows.values()):
        return _failed(k, STATUS_UNSUPPORTED_INSUFFICIENT_ROWS, support)
    try:
        # Fixed scaler and UMAP8 representation with seed 93501.
        scaler, reducer, reduced = _frozen._fit_representation(
            discovery, "umap8_diag_gmm")
        validation_reduced = _frozen._transform(scaler, reducer, validation)
        replication_reduced = _frozen._transform(scaler, reducer, replication)
        kmeans = _fit_kmeans(reduced, k)
        discovery_labels = _labels(kmeans.predict(reduced), len(discovery), k)
        validation_labels = _labels(kmeans.predict(validation_reduced), len(validation), k)
        replication_labels = _labels(kmeans.predict(replication_reduced), len(replication), k)
    except ImportError:
        return _failed(k, STATUS_UNSUPPORTED_DEPENDENCY, support)
    except _NotConverged:
        return _failed(k, STATUS_UNSUPPORTED_NOT_CONVERGED, support)
    except (FloatingPointError, ValueError, RuntimeError, OverflowError):
        return _failed(k, STATUS_UNSUPPORTED_NUMERICAL, support)

    support = {
        **rows,
        "discovery_each_group_at_least_20": _group_support(discovery_labels, k),
        "validation_each_group_at_least_20": _group_support(validation_labels, k),
        "replication_each_group_at_least_20": _group_support(replication_labels, k),
    }
    # A valid fit remains locally predictable if a split loses group support.
    if not all(support[name] for name in (
            "discovery_each_group_at_least_20",
            "validation_each_group_at_least_20",
            "replication_each_group_at_least_20")):
        report = _report(STATUS_UNSUPPORTED_GROUP_SUPPORT, k, support,
                         bootstrap_stats=None, silhouette_value=None)
        return _result(report, k, True, scaler, reducer, kmeans, discovery, reduced)

    try:
        standardized = np.asarray(scaler.transform(validation), dtype=float)
        if not np.isfinite(standardized).all():
            raise FloatingPointError("nonfinite_standardized_validation")
        # Descriptive only. This original standardized-192 value never drives K.
        sil = float(silhouette_score(standardized, validation_labels,
                                     metric="euclidean"))
        if not math.isfinite(sil) or not -1.0 <= sil <= 1.0:
            raise FloatingPointError("invalid_validation_silhouette")
    except (FloatingPointError, ValueError, RuntimeError, OverflowError):
        report = _report(STATUS_UNSUPPORTED_NUMERICAL, k, support,
                         bootstrap_stats=None, silhouette_value=None)
        return _result(report, k, True, scaler, reducer, kmeans, discovery, reduced)

    val_ari, repl_ari, successful, failed = _bootstrap_stability(
        discovery, validation, replication, validation_labels, replication_labels, k)
    stats = {
        "bootstrap_resamples": BOOTSTRAPS,
        "successful_bootstraps": successful,
        "failed_bootstraps": failed,
        "all_bootstraps_converged": failed == 0,
    }
    available = successful >= MIN_SUCCESSFUL_BOOTSTRAPS
    report = _report(
        STATUS_SUPPORTED, k, support, bootstrap_stats=stats,
        silhouette_value=sil,
        ari_quantiles={
            "validation": _ari_quantiles(val_ari) if available else None,
            "replication": _ari_quantiles(repl_ari) if available else None,
        }, stability_available=available)
    return _result(report, k, True, scaler, reducer, kmeans, discovery, reduced)


def summarize(result: Any) -> dict[str, Any]:
    if not isinstance(result, UmapKMeansResult):
        raise MethodsInputError("invalid_umap_kmeans_result")
    report = copy.deepcopy(result._aggregate)
    if not validate_summary(report):
        raise MethodsInputError("invalid_umap_kmeans_aggregate")
    return report


aggregate_report = summarize


def validate_summary(value: Any) -> bool:
    """Validate a summary and reject nested NumPy arrays."""
    if not isinstance(value, dict) or _contains_array(value):
        return False
    if set(value) != {
        "status", "k", "support", "bootstrap_stats",
        "fixed_fit_aggregate_stability_available", "ari_quantiles",
        "original_standardized192_validation_silhouette",
    }:
        return False
    status = value["status"]
    allowed = {
        STATUS_SUPPORTED, STATUS_UNSUPPORTED_K,
        STATUS_UNSUPPORTED_INSUFFICIENT_ROWS, STATUS_UNSUPPORTED_GROUP_SUPPORT,
        STATUS_UNSUPPORTED_NOT_CONVERGED, STATUS_UNSUPPORTED_NUMERICAL,
        STATUS_UNSUPPORTED_DEPENDENCY,
    }
    if status not in allowed:
        return False
    k = value["k"]
    if status == STATUS_UNSUPPORTED_K:
        if k is not None and (type(k) is not int or k in K_VALUES):
            return False
    elif type(k) is not int or k not in K_VALUES:
        return False
    support = value["support"]
    support_keys = {
        "discovery_at_least_80", "validation_at_least_40",
        "replication_at_least_40", "discovery_each_group_at_least_20",
        "validation_each_group_at_least_20", "replication_each_group_at_least_20",
    }
    if (not isinstance(support, dict) or set(support) != support_keys
            or any(type(x) is not bool for x in support.values())):
        return False
    rows_ok = all(support[x] for x in (
        "discovery_at_least_80", "validation_at_least_40", "replication_at_least_40"))
    groups_ok = all(support[x] for x in (
        "discovery_each_group_at_least_20", "validation_each_group_at_least_20",
        "replication_each_group_at_least_20"))
    available = value["fixed_fit_aggregate_stability_available"]
    if type(available) is not bool:
        return False
    sil = value["original_standardized192_validation_silhouette"]
    if sil is not None and (type(sil) not in (float, int) or isinstance(sil, bool)
                             or not math.isfinite(float(sil)) or not -1 <= float(sil) <= 1):
        return False
    stats = value["bootstrap_stats"]
    if stats is None:
        if available:
            return False
    elif (not isinstance(stats, dict) or set(stats) != {
            "bootstrap_resamples", "successful_bootstraps", "failed_bootstraps",
            "all_bootstraps_converged"}):
        return False
    elif (type(stats["bootstrap_resamples"]) is not int
          or stats["bootstrap_resamples"] != BOOTSTRAPS
          or type(stats["successful_bootstraps"]) is not int
          or type(stats["failed_bootstraps"]) is not int
          or not 0 <= stats["successful_bootstraps"] <= BOOTSTRAPS
          or not 0 <= stats["failed_bootstraps"] <= BOOTSTRAPS
          or stats["successful_bootstraps"] + stats["failed_bootstraps"] != BOOTSTRAPS
          or type(stats["all_bootstraps_converged"]) is not bool
          or stats["all_bootstraps_converged"] != (stats["failed_bootstraps"] == 0)
          or available != (stats["successful_bootstraps"] >= MIN_SUCCESSFUL_BOOTSTRAPS)):
        return False
    ari = value["ari_quantiles"]
    if not isinstance(ari, dict) or set(ari) != {"validation", "replication"}:
        return False
    for item in ari.values():
        if item is None:
            if available:
                return False
        elif (not available or not isinstance(item, dict)
              or set(item) != {"q025", "q500", "q975"}
              or any(type(x) is not float or not math.isfinite(x) or not -1 <= x <= 1
                     for x in item.values())
              or not item["q025"] <= item["q500"] <= item["q975"]):
            return False
    if status == STATUS_SUPPORTED:
        return rows_ok and groups_ok and stats is not None and sil is not None
    if status == STATUS_UNSUPPORTED_GROUP_SUPPORT:
        return rows_ok and not groups_ok and stats is None and not available
    return stats is None and not available and ari == {"validation": None, "replication": None}


def display_coordinates(discovery_states: Any) -> np.ndarray:
    """Fit a separate discovery-only UMAP2 and scale its axes by median and IQR."""
    discovery = _states(discovery_states, "discovery_states")
    if len(discovery) < MIN_DISCOVERY_ROWS:
        raise MethodsInputError("discovery_at_least_80_required")
    if _frozen.UMAP is None:
        raise ImportError("UMAP dependency is unavailable")
    try:
        scaler = StandardScaler()
        scaled = np.asarray(scaler.fit_transform(discovery), dtype=float)
        reducer = _frozen.UMAP(
            n_components=DISPLAY_COMPONENTS,
            n_neighbors=_frozen.UMAP_NEIGHBORS,
            min_dist=_frozen.UMAP_MIN_DIST,
            metric=_frozen.UMAP_METRIC,
            random_state=RANDOM_STATE,
            transform_seed=RANDOM_STATE,
            n_jobs=1,
            n_epochs=_frozen.UMAP_EPOCHS,
        )
        embedded = np.asarray(reducer.fit_transform(scaled), dtype=float)
        if embedded.shape != (len(discovery), 2) or not np.isfinite(embedded).all():
            raise FloatingPointError("invalid_display_umap_output")
        median = np.median(embedded, axis=0)
        iqr = np.quantile(embedded, .75, axis=0) - np.quantile(embedded, .25, axis=0)
        coords = (embedded - median) / np.maximum(iqr, DISPLAY_IQR_FLOOR)
        if not np.isfinite(coords).all():
            raise FloatingPointError("invalid_display_coordinates")
        return np.asarray(coords, dtype=float)
    except ImportError:
        raise
    except (FloatingPointError, ValueError, RuntimeError, OverflowError) as exc:
        raise MethodsInputError("display_coordinates_failed") from exc


def aggregate_bins(coordinates: Any, kmeans_labels: Any,
                   k: int) -> list[dict[str, int]]:
    """Release only fixed-grid cells containing at least 20 rows."""
    xy = _coordinates(coordinates)
    labels = _labels(kmeans_labels, len(xy), k)
    counts = np.zeros((k, DISPLAY_GRID_SIZE, DISPLAY_GRID_SIZE), dtype=np.int64)
    inside = np.all((xy >= DISPLAY_GRID_MIN) & (xy <= DISPLAY_GRID_MAX), axis=1)
    if np.any(inside):
        cell = np.floor((xy[inside] - DISPLAY_GRID_MIN) / DISPLAY_GRID_STEP).astype(np.int64)
        cell = np.minimum(cell, DISPLAY_GRID_SIZE - 1)
        np.add.at(counts, (labels[inside], cell[:, 0], cell[:, 1]), 1)
    return [
        {"group": int(group), "xbin": int(xbin), "ybin": int(ybin),
         "count": int(counts[group, xbin, ybin])}
        for group in range(k) for xbin in range(DISPLAY_GRID_SIZE)
        for ybin in range(DISPLAY_GRID_SIZE)
        if counts[group, xbin, ybin] >= MIN_GROUP_ROWS
    ]


def validate_bins(value: Any) -> bool:
    if not isinstance(value, list) or _contains_array(value):
        return False
    seen: set[tuple[int, int, int]] = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"group", "xbin", "ybin", "count"}:
            return False
        if (type(item["group"]) is not int or not 0 <= item["group"] < max(K_VALUES)
                or type(item["xbin"]) is not int or not 0 <= item["xbin"] < 8
                or type(item["ybin"]) is not int or not 0 <= item["ybin"] < 8
                or type(item["count"]) is not int or item["count"] < MIN_GROUP_ROWS):
            return False
        key = (item["group"], item["xbin"], item["ybin"])
        if key in seen:
            return False
        seen.add(key)
    return True


def aggregate_display(discovery_states: Any, kmeans_labels: Any,
                      k: int) -> dict[str, Any]:
    """Fit display UMAP2 and return an aggregate of the released bins."""
    discovery = _states(discovery_states, "discovery_states")
    k_value = k if type(k) is int else None
    row_ok = len(discovery) >= MIN_DISCOVERY_ROWS
    if type(k) is not int or k not in K_VALUES:
        return _display_report(STATUS_UNSUPPORTED_K, k_value, row_ok, False, [], None)
    labels = _labels(kmeans_labels, len(discovery), k)
    groups_ok = _group_support(labels, k)
    if not row_ok:
        return _display_report(STATUS_UNSUPPORTED_INSUFFICIENT_ROWS, k, False,
                               groups_ok, [], None)
    if not groups_ok:
        return _display_report(STATUS_UNSUPPORTED_GROUP_SUPPORT, k, True,
                               False, [], None)
    try:
        coordinates = display_coordinates(discovery)
        bins = aggregate_bins(coordinates, labels, k)
    except ImportError:
        return _display_report(STATUS_UNSUPPORTED_DEPENDENCY, k, True, True, [], None)
    except (MethodsInputError, FloatingPointError, ValueError, RuntimeError, OverflowError):
        return _display_report(STATUS_UNSUPPORTED_NUMERICAL, k, True, True, [], None)
    if not bins:
        return _display_report(STATUS_EMPTY_DISPLAY, k, True, True, [], None)
    return summarize_display(coordinates, labels, k, bins=bins)


def summarize_display(coordinates: Any, kmeans_labels: Any,
                      k: int, *, bins: list[dict[str, int]] | None = None) -> dict[str, Any]:
    """Summarize already-computed normalized display coordinates.

    This is the root-wrapper entry point when it needs one UMAP2 fit for both a
    private local plot and the bin aggregate.
    """
    xy = _coordinates(coordinates)
    if type(k) is not int or k not in K_VALUES:
        return _display_report(STATUS_UNSUPPORTED_K, k if type(k) is int else None,
                               len(xy) >= MIN_DISCOVERY_ROWS, False, [], None)
    labels = _labels(kmeans_labels, len(xy), k)
    row_ok = len(xy) >= MIN_DISCOVERY_ROWS
    groups_ok = _group_support(labels, k)
    if not row_ok:
        return _display_report(STATUS_UNSUPPORTED_INSUFFICIENT_ROWS, k, False,
                               groups_ok, [], None)
    if not groups_ok:
        return _display_report(STATUS_UNSUPPORTED_GROUP_SUPPORT, k, True,
                               False, [], None)
    released = aggregate_bins(xy, labels, k) if bins is None else bins
    if not validate_bins(released):
        raise MethodsInputError("invalid_display_bins")
    if not released:
        return _display_report(STATUS_EMPTY_DISPLAY, k, True, True, [], None)
    release = np.zeros((k, DISPLAY_GRID_SIZE, DISPLAY_GRID_SIZE), dtype=bool)
    for item in released:
        if item["group"] >= k:
            raise MethodsInputError("display_bin_group_out_of_range")
        release[item["group"], item["xbin"], item["ybin"]] = True
    inside = np.all((xy >= DISPLAY_GRID_MIN) & (xy <= DISPLAY_GRID_MAX), axis=1)
    displayed_mask = np.zeros(len(xy), dtype=bool)
    if np.any(inside):
        cell = np.floor((xy[inside] - DISPLAY_GRID_MIN) / DISPLAY_GRID_STEP).astype(np.int64)
        cell = np.minimum(cell, DISPLAY_GRID_SIZE - 1)
        indexes = np.flatnonzero(inside)
        displayed_mask[indexes] = release[labels[inside], cell[:, 0], cell[:, 1]]
    displayed = int(np.sum(displayed_mask))
    undisplayed = len(xy) - displayed
    fraction = (float(displayed / len(xy))
                if displayed >= MIN_GROUP_ROWS and (undisplayed == 0 or undisplayed >= MIN_GROUP_ROWS)
                else None)
    return _display_report(STATUS_SUPPORTED, k, True, True, released, fraction)


aggregate_display_report = aggregate_display


def validate_display(value: Any) -> bool:
    if not isinstance(value, dict) or _contains_array(value):
        return False
    if set(value) != {"status", "k", "support", "bins", "displayed_fraction"}:
        return False
    status = value["status"]
    allowed = {STATUS_SUPPORTED, STATUS_EMPTY_DISPLAY, STATUS_UNSUPPORTED_K,
                STATUS_UNSUPPORTED_INSUFFICIENT_ROWS, STATUS_UNSUPPORTED_GROUP_SUPPORT,
                STATUS_UNSUPPORTED_NUMERICAL, STATUS_UNSUPPORTED_DEPENDENCY}
    if status not in allowed:
        return False
    k = value["k"]
    if status == STATUS_UNSUPPORTED_K:
        if k is not None and (type(k) is not int or k in K_VALUES):
            return False
    elif type(k) is not int or k not in K_VALUES:
        return False
    support = value["support"]
    if (not isinstance(support, dict) or set(support) != {
            "discovery_at_least_80", "all_groups_at_least_20"}
            or any(type(x) is not bool for x in support.values())):
        return False
    bins = value["bins"]
    if not validate_bins(bins):
        return False
    if type(k) is int and any(item["group"] >= k for item in bins):
        return False
    fraction = value["displayed_fraction"]
    if (fraction is not None and (type(fraction) not in (float, int)
            or isinstance(fraction, bool) or not math.isfinite(float(fraction))
            or not 0 <= float(fraction) <= 1)):
        return False
    row_ok = support["discovery_at_least_80"]
    groups_ok = support["all_groups_at_least_20"]
    if status == STATUS_SUPPORTED:
        return row_ok and groups_ok and bool(bins)
    if status == STATUS_EMPTY_DISPLAY:
        return row_ok and groups_ok and not bins and fraction is None
    if status == STATUS_UNSUPPORTED_GROUP_SUPPORT:
        return row_ok and not groups_ok and not bins and fraction is None
    if status == STATUS_UNSUPPORTED_INSUFFICIENT_ROWS:
        return not row_ok and not bins and fraction is None
    return not bins and fraction is None


def _failed(k: int | None, status: str,
            support: dict[str, bool]) -> UmapKMeansResult:
    report = _report(status, k, support, bootstrap_stats=None, silhouette_value=None)
    return _result(report, k, False, None, None, None, None, None)


def _result(report: dict[str, Any], k: int | None, can_predict: bool,
            scaler: Any, reducer: Any, kmeans: Any, fit_states: Any,
            fit_reduced: Any) -> UmapKMeansResult:
    if not validate_summary(report):
        raise MethodsInputError("invalid_umap_kmeans_aggregate")
    return UmapKMeansResult(report["status"], k, bool(can_predict), scaler, reducer,
                            kmeans, fit_states, fit_reduced, report)


def _report(status: str, k: int | None, support: dict[str, bool], *,
            bootstrap_stats: dict[str, Any] | None,
            silhouette_value: float | None,
            ari_quantiles: dict[str, Any] | None = None,
            stability_available: bool = False) -> dict[str, Any]:
    return {
        "status": status,
        "k": k,
        "support": dict(support),
        "bootstrap_stats": copy.deepcopy(bootstrap_stats),
        "fixed_fit_aggregate_stability_available": bool(stability_available),
        "ari_quantiles": copy.deepcopy(ari_quantiles or {"validation": None, "replication": None}),
        "original_standardized192_validation_silhouette": silhouette_value,
    }


def _display_report(status: str, k: int | None, row_ok: bool,
                    groups_ok: bool, bins: list[dict[str, int]],
                    fraction: float | None) -> dict[str, Any]:
    report = {
        "status": status,
        "k": k,
        "support": {"discovery_at_least_80": bool(row_ok),
                    "all_groups_at_least_20": bool(groups_ok)},
        "bins": copy.deepcopy(bins),
        "displayed_fraction": fraction,
    }
    if not validate_display(report):
        raise MethodsInputError("invalid_display_aggregate")
    return report


def _fit_kmeans(reduced: np.ndarray, k: int) -> KMeans:
    model = KMeans(n_clusters=k, n_init=KMEANS_N_INIT,
                   max_iter=KMEANS_MAX_ITER, algorithm=KMEANS_ALGORITHM,
                   random_state=RANDOM_STATE).fit(reduced)
    try:
        iterations = int(model.n_iter_)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise _NotConverged("kmeans_iteration_count_missing") from exc
    if iterations <= 0 or iterations >= KMEANS_MAX_ITER:
        raise _NotConverged("kmeans_reached_max_iter")
    return model


def _bootstrap_stability(discovery: np.ndarray, validation: np.ndarray,
                         replication: np.ndarray, locked_validation: np.ndarray,
                         locked_replication: np.ndarray, k: int) -> tuple[list[float], list[float], int, int]:
    val_scores: list[float] = []
    repl_scores: list[float] = []
    failed = 0
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAPS):
        sample = discovery[rng.integers(0, len(discovery), size=len(discovery))]
        try:
            scaler, reducer, reduced = _frozen._fit_representation(sample, "umap8_diag_gmm")
            val_reduced = _frozen._transform(scaler, reducer, validation)
            repl_reduced = _frozen._transform(scaler, reducer, replication)
            model = _fit_kmeans(reduced, k)
            val = _labels(model.predict(val_reduced), len(validation), k)
            repl = _labels(model.predict(repl_reduced), len(replication), k)
            val_ari = float(adjusted_rand_score(locked_validation, val))
            repl_ari = float(adjusted_rand_score(locked_replication, repl))
            if (not math.isfinite(val_ari) or not math.isfinite(repl_ari)
                    or not -1 <= val_ari <= 1 or not -1 <= repl_ari <= 1):
                raise FloatingPointError("invalid_bootstrap_ari")
            val_scores.append(val_ari)
            repl_scores.append(repl_ari)
        except (ImportError, _NotConverged, FloatingPointError, ValueError,
                RuntimeError, OverflowError):
            failed += 1
    return val_scores, repl_scores, BOOTSTRAPS - failed, failed


def _ari_quantiles(values: list[float]) -> dict[str, float] | None:
    if len(values) < MIN_SUCCESSFUL_BOOTSTRAPS:
        return None
    q = np.quantile(np.asarray(values, dtype=float), QUANTILES)
    result = {"q025": float(q[0]), "q500": float(q[1]), "q975": float(q[2])}
    if (not all(math.isfinite(x) and -1 <= x <= 1 for x in result.values())
            or not result["q025"] <= result["q500"] <= result["q975"]):
        raise MethodsInputError("invalid_ari_quantiles")
    return result


def _row_support(discovery: int, validation: int, replication: int) -> dict[str, bool]:
    return {"discovery_at_least_80": discovery >= MIN_DISCOVERY_ROWS,
            "validation_at_least_40": validation >= MIN_VALIDATION_ROWS,
            "replication_at_least_40": replication >= MIN_REPLICATION_ROWS}


def _states(values: Any, name: str) -> np.ndarray:
    return _frozen._states(values, name)


def _coordinates(values: Any) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise MethodsInputError("coordinates_must_be_Nx2")
    if raw.dtype.kind not in "fiu" or raw.dtype.kind == "b":
        raise MethodsInputError("coordinates_must_be_numeric")
    result = raw.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise MethodsInputError("coordinates_must_be_finite")
    return result


def _labels(values: Any, n: int, k: int | None) -> np.ndarray:
    if type(k) is not int or k not in K_VALUES:
        raise MethodsInputError("invalid_k")
    raw = np.asarray(values)
    if raw.shape != (n,) or raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise MethodsInputError("labels_must_be_integer_vector")
    result = raw.astype(np.int64, copy=False)
    if np.any((result < 0) | (result >= k)):
        raise MethodsInputError("labels_out_of_range")
    return result


def _group_support(labels: Any, k: int) -> bool:
    values = np.asarray(labels)
    if values.ndim != 1 or values.dtype.kind not in "iu" or len(values) == 0:
        return False
    if np.any((values < 0) | (values >= k)):
        return False
    return bool(np.all(np.bincount(values.astype(np.int64), minlength=k)[:k] >= MIN_GROUP_ROWS))


def _contains_array(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, dict):
        return any(_contains_array(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_array(x) for x in value)
    return False


__all__ = [
    "STATE_WIDTH", "MIN_DISCOVERY_ROWS", "MIN_VALIDATION_ROWS", "MIN_REPLICATION_ROWS",
    "MIN_GROUP_ROWS", "K_VALUES", "RANDOM_STATE", "BOOTSTRAPS",
    "MIN_SUCCESSFUL_BOOTSTRAPS", "BOOTSTRAP_SEED", "KMEANS_N_INIT", "KMEANS_MAX_ITER",
    "KMEANS_ALGORITHM", "DISPLAY_COMPONENTS", "DISPLAY_GRID_MIN", "DISPLAY_GRID_MAX",
    "DISPLAY_GRID_STEP", "DISPLAY_GRID_SIZE", "STATUS_SUPPORTED", "STATUS_UNSUPPORTED_K",
    "STATUS_UNSUPPORTED_INSUFFICIENT_ROWS", "STATUS_UNSUPPORTED_GROUP_SUPPORT",
    "STATUS_UNSUPPORTED_NOT_CONVERGED", "STATUS_UNSUPPORTED_NUMERICAL",
    "STATUS_UNSUPPORTED_DEPENDENCY", "STATUS_EMPTY_DISPLAY", "MethodsInputError",
    "UmapKMeansResult", "evaluate", "summarize", "aggregate_report", "validate_summary",
    "display_coordinates", "aggregate_bins", "validate_bins", "aggregate_display",
    "summarize_display", "aggregate_display_report", "validate_display",
]
