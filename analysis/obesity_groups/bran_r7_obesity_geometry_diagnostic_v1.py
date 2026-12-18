"""Private fixed-UMAP geometry capture and K-means-only stability diagnostic.

The capture is in-memory only. Public results contain refit totals and three
ARI quantiles for each held-out role, with no coordinates or label vectors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

import numpy as np


SCHEMA = "bran-r7-obesity-fixed-geometry-diagnostic-v1"
K = 3
BOOTSTRAPS = 20
MIN_SUCCESSFUL_BOOTSTRAPS = 18
BOOTSTRAP_SEED = 97601
QUANTILES = (0.025, 0.5, 0.975)
ROLE_KEYS = ("characterization", "evaluation")
CAPTURE_ERROR = "fixed_geometry_capture_failed"
SUMMARY_ERROR = "fixed_geometry_summary_invalid"


class GeometryDiagnosticError(ValueError):
    """Diagnostic error with no data-dependent text."""

    def __init__(self, code: str):
        super().__init__(code if code in {CAPTURE_ERROR, SUMMARY_ERROR} else SUMMARY_ERROR)

    def __repr__(self) -> str:
        return "<GeometryDiagnosticError>"


@dataclass(frozen=True, slots=True, repr=False)
class PrivateGeometryCapture:
    _discovery_reduced: np.ndarray
    _characterization_reduced: np.ndarray
    _evaluation_reduced: np.ndarray
    _characterization_labels: np.ndarray
    _evaluation_labels: np.ndarray

    def __repr__(self) -> str:
        return "<PrivateR7FixedGeometryCapture>"

    def __reduce__(self):
        raise TypeError(CAPTURE_ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(CAPTURE_ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCaptureResult:
    _target: Any
    _geometry: PrivateGeometryCapture

    def __repr__(self) -> str:
        return "<PrivateR7FixedGeometryReconstruction>"

    def __reduce__(self):
        raise TypeError(CAPTURE_ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(CAPTURE_ERROR)


def _readonly(value: Any, *, ndim: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim or not np.isfinite(array).all():
        raise GeometryDiagnosticError(CAPTURE_ERROR)
    result = np.array(array, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def capture_fixed_geometry(
    combined_state: Any,
    folds: Any,
    eligible: Any,
    characterization_context: Any,
    characterization_y: Any,
    sealed_structure: Any,
    sealed_membership: Any,
    *,
    reconstruct_fn: Callable[..., Any],
    fit_representation: Callable[..., Any],
    transform: Callable[..., Any],
    fit_kmeans: Callable[..., Any],
) -> PrivateCaptureResult:
    """Call the unchanged fixed-target reconstruction with capture-only hooks.

    Hook order remains fit-representation once, transform characterization,
    transform evaluation, fit original K-means once, then the original three
    predictions. The delegates' arguments and return values are unchanged.
    """
    captures: dict[str, Any] = {"fit": [], "transforms": [], "kmeans": 0}

    def hooked_fit(values: Any, method: str):
        result = fit_representation(values, method)
        if type(result) not in (tuple, list) or len(result) != 3:
            raise GeometryDiagnosticError(CAPTURE_ERROR)
        reduced = _readonly(result[2], ndim=2, name="discovery_reduced")
        captures["fit"].append(reduced)
        return result

    def hooked_transform(scaler: Any, reducer: Any, values: Any):
        result = transform(scaler, reducer, values)
        reduced = _readonly(result, ndim=2, name="heldout_reduced")
        captures["transforms"].append(reduced)
        return result

    def hooked_kmeans(values: Any, k: int):
        captures["kmeans"] += 1
        return fit_kmeans(values, k)

    try:
        target = reconstruct_fn(
            combined_state,
            folds,
            eligible,
            characterization_context,
            characterization_y,
            sealed_structure,
            sealed_membership,
            fit_representation=hooked_fit,
            transform=hooked_transform,
            fit_kmeans=hooked_kmeans,
        )
        fold = np.asarray(folds)
        elig = np.asarray(eligible)
        if (fold.ndim != 1 or elig.shape != fold.shape or elig.dtype != np.dtype(bool)
                or fold.dtype.kind not in "iu" or not elig.any()
                or len(captures["fit"]) != 1 or len(captures["transforms"]) != 2
                or captures["kmeans"] != 1):
            raise GeometryDiagnosticError(CAPTURE_ERROR)
        selected = np.flatnonzero(elig)
        role_fold = fold[selected]
        n_discovery = int(np.isin(role_fold, (0, 1, 2)).sum())
        n_char = int((role_fold == 3).sum())
        n_eval = int((role_fold == 4).sum())
        discovery = captures["fit"][0]
        char_reduced, eval_reduced = captures["transforms"]
        if (discovery.shape[0] != n_discovery or char_reduced.shape[0] != n_char
                or eval_reduced.shape[0] != n_eval or discovery.shape[1] != 8
                or char_reduced.shape[1] != 8 or eval_reduced.shape[1] != 8):
            raise GeometryDiagnosticError(CAPTURE_ERROR)
        labels = np.asarray(target._labels)
        if labels.shape != fold.shape:
            raise GeometryDiagnosticError(CAPTURE_ERROR)
        selected_labels = labels[selected]
        char_labels = _readonly(selected_labels[role_fold == 3], ndim=1,
                                name="characterization_labels")
        eval_labels = _readonly(selected_labels[role_fold == 4], ndim=1,
                                name="evaluation_labels")
        for values, expected in ((char_labels, n_char), (eval_labels, n_eval)):
            if (len(values) != expected or not np.equal(values, np.floor(values)).all()
                    or not np.isin(values, (0, 1, 2)).all()):
                raise GeometryDiagnosticError(CAPTURE_ERROR)
        geometry = PrivateGeometryCapture(
            _discovery_reduced=discovery,
            _characterization_reduced=char_reduced,
            _evaluation_reduced=eval_reduced,
            _characterization_labels=char_labels,
            _evaluation_labels=eval_labels,
        )
        return PrivateCaptureResult(_target=target, _geometry=geometry)
    except (KeyboardInterrupt, SystemExit):
        raise
    except GeometryDiagnosticError:
        raise
    except Exception:
        raise GeometryDiagnosticError(CAPTURE_ERROR) from None


def _frozen_kmeans_and_ari():
    import bran_umap_kmeans_kernel_v1 as frozen

    if (frozen.BOOTSTRAPS != BOOTSTRAPS
            or frozen.MIN_SUCCESSFUL_BOOTSTRAPS != MIN_SUCCESSFUL_BOOTSTRAPS
            or frozen.BOOTSTRAP_SEED != BOOTSTRAP_SEED
            or frozen.QUANTILES != QUANTILES
            or frozen.RANDOM_STATE != 93501 or frozen.KMEANS_N_INIT != 20
            or frozen.KMEANS_MAX_ITER != 300 or frozen.KMEANS_ALGORITHM != "lloyd"):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    return frozen._fit_kmeans, frozen.adjusted_rand_score


def summarize_geometry(
    capture: PrivateCaptureResult | PrivateGeometryCapture,
    *,
    fit_kmeans: Callable[..., Any] | None = None,
    adjusted_rand: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run exactly 20 K-means-only bootstrap refits in captured UMAP space."""
    geometry = capture._geometry if isinstance(capture, PrivateCaptureResult) else capture
    if not isinstance(geometry, PrivateGeometryCapture):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    if fit_kmeans is None or adjusted_rand is None:
        default_fit, default_ari = _frozen_kmeans_and_ari()
        fit_kmeans = default_fit if fit_kmeans is None else fit_kmeans
        adjusted_rand = default_ari if adjusted_rand is None else adjusted_rand
    discovery = geometry._discovery_reduced
    char_reduced = geometry._characterization_reduced
    eval_reduced = geometry._evaluation_reduced
    char_true = geometry._characterization_labels
    eval_true = geometry._evaluation_labels
    _validate_capture_arrays(discovery, char_reduced, eval_reduced, char_true, eval_true)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    char_scores: list[float] = []
    eval_scores: list[float] = []
    failed = 0
    for _ in range(BOOTSTRAPS):
        try:
            rows = rng.integers(0, len(discovery), size=len(discovery))
            model = fit_kmeans(discovery[rows], K)
            char_prediction = _validate_predictions(model.predict(char_reduced), len(char_true))
            eval_prediction = _validate_predictions(model.predict(eval_reduced), len(eval_true))
            char_ari = float(adjusted_rand(char_true, char_prediction))
            eval_ari = float(adjusted_rand(eval_true, eval_prediction))
            if (not math.isfinite(char_ari) or not math.isfinite(eval_ari)
                    or not -1.0 <= char_ari <= 1.0 or not -1.0 <= eval_ari <= 1.0):
                raise FloatingPointError(SUMMARY_ERROR)
            char_scores.append(char_ari)
            eval_scores.append(eval_ari)
        except (ImportError, FloatingPointError, ValueError, RuntimeError, OverflowError):
            failed += 1
    succeeded = BOOTSTRAPS - failed
    if len(char_scores) != succeeded or len(eval_scores) != succeeded:
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "supported_conditional_geometry" if succeeded >= MIN_SUCCESSFUL_BOOTSTRAPS
                  else "unsupported_below_18_successes",
        "scope": "fixed_original_scaler_umap8_geometry_kmeans_only_refits",
        "interpretation": "diagnostic_only_original_stability_gate_not_promoted",
        "bootstrap_resamples": BOOTSTRAPS,
        "successful_refits": succeeded,
        "failed_refits": failed,
        "characterization_ari": _quantiles(char_scores) if succeeded >= MIN_SUCCESSFUL_BOOTSTRAPS else None,
        "evaluation_ari": _quantiles(eval_scores) if succeeded >= MIN_SUCCESSFUL_BOOTSTRAPS else None,
    }
    if not validate_summary(result):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    return result


def _validate_capture_arrays(discovery, char_reduced, eval_reduced, char_true, eval_true):
    arrays = (discovery, char_reduced, eval_reduced, char_true, eval_true)
    if any(not isinstance(value, np.ndarray) or value.flags.writeable for value in arrays):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    if (discovery.ndim != 2 or discovery.shape[0] == 0 or discovery.shape[1] != 8
            or char_reduced.shape[1:] != (8,) or eval_reduced.shape[1:] != (8,)
            or char_reduced.shape[0] == 0 or eval_reduced.shape[0] == 0
            or char_true.shape != (char_reduced.shape[0],)
            or eval_true.shape != (eval_reduced.shape[0],)
            or any(not np.isfinite(value).all() for value in arrays)):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    for labels in (char_true, eval_true):
        if (not np.equal(labels, np.floor(labels)).all()
                or not np.isin(labels, (0, 1, 2)).all()):
            raise GeometryDiagnosticError(SUMMARY_ERROR)


def _validate_predictions(values: Any, expected: int) -> np.ndarray:
    labels = np.asarray(values)
    if (labels.shape != (expected,) or labels.dtype.kind not in "iu"
            or not np.isin(labels, (0, 1, 2)).all()):
        raise ValueError(SUMMARY_ERROR)
    return labels


def _quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if (array.ndim != 1 or not MIN_SUCCESSFUL_BOOTSTRAPS <= len(array) <= BOOTSTRAPS
            or not np.isfinite(array).all()):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    q = np.quantile(array, QUANTILES, method="linear")
    result = {"q025": float(q[0]), "q500": float(q[1]), "q975": float(q[2])}
    if (not all(math.isfinite(value) and -1 <= value <= 1 for value in result.values())
            or not result["q025"] <= result["q500"] <= result["q975"]):
        raise GeometryDiagnosticError(SUMMARY_ERROR)
    return result


def validate_summary(value: Any) -> bool:
    """Validate the aggregate-only diagnostic schema."""
    if type(value) is not dict or set(value) != {
        "schema", "status", "scope", "interpretation", "bootstrap_resamples",
        "successful_refits", "failed_refits", "characterization_ari", "evaluation_ari",
    }:
        return False
    if (value["schema"] != SCHEMA
            or value["scope"] != "fixed_original_scaler_umap8_geometry_kmeans_only_refits"
            or value["interpretation"] != "diagnostic_only_original_stability_gate_not_promoted"
            or type(value["bootstrap_resamples"]) is not int
            or value["bootstrap_resamples"] != BOOTSTRAPS
            or type(value["successful_refits"]) is not int
            or type(value["failed_refits"]) is not int
            or not 0 <= value["successful_refits"] <= BOOTSTRAPS
            or not 0 <= value["failed_refits"] <= BOOTSTRAPS
            or value["successful_refits"] + value["failed_refits"] != BOOTSTRAPS):
        return False
    supported = value["successful_refits"] >= MIN_SUCCESSFUL_BOOTSTRAPS
    if supported:
        if value["status"] != "supported_conditional_geometry":
            return False
        for key in ("characterization_ari", "evaluation_ari"):
            quantiles = value[key]
            if type(quantiles) is not dict or set(quantiles) != {"q025", "q500", "q975"}:
                return False
            vals = [quantiles[name] for name in ("q025", "q500", "q975")]
            if (any(type(x) not in (int, float) or not math.isfinite(float(x)) or not -1 <= x <= 1
                    for x in vals) or not vals[0] <= vals[1] <= vals[2]):
                return False
        return True
    return (value["status"] == "unsupported_below_18_successes"
            and value["characterization_ari"] is None and value["evaluation_ari"] is None)
