"""Rank-aware analysis adapter, version 2, for the R7 obesity modality kernel.

The v1 preparation, summaries, support checks, bootstrap recipe and report
schema are unchanged. This module substitutes only the target-beta
solver during analysis and adds a separate all-eligible evaluation membership
summary. It performs no file, source or model I/O.
"""
from __future__ import annotations

from threading import RLock
from typing import Any

import numpy as np

import bran_r7_obesity_modality_v1 as _v1


# Names re-exported for the runner. The original v1 schemas are kept for these
# functions and constants.
ROUTES = _v1.ROUTES
CONTEXT_NAMES = _v1.CONTEXT_NAMES
STATE_CONTRACT = _v1.STATE_CONTRACT
K = _v1.K
STATE_WIDTH = _v1.STATE_WIDTH
MIN_ROWS = _v1.MIN_ROWS
MIN_GROUP = _v1.MIN_GROUP
STABILITY_REPLICATES = _v1.STABILITY_REPLICATES
MIN_STABILITY_SUCCESSES = _v1.MIN_STABILITY_SUCCESSES
MIN_STABILITY_MEDIAN = _v1.MIN_STABILITY_MEDIAN
MIN_STABILITY_Q025 = _v1.MIN_STABILITY_Q025
BOOTSTRAP_REPLICATES = _v1.BOOTSTRAP_REPLICATES
MIN_BOOTSTRAP_SUCCESSES = _v1.MIN_BOOTSTRAP_SUCCESSES
BOOTSTRAP_SEED = _v1.BOOTSTRAP_SEED
CHECKPOINT_SHA256 = _v1.CHECKPOINT_SHA256
InputError = _v1.InputError
Prepared = _v1.Prepared
prepare = _v1.prepare
summarize_structure = _v1.summarize_structure
validate_structure_summary = _v1.validate_structure_summary
validate_analysis_report = _v1.validate_analysis_report

_ANALYSIS_LOCK = RLock()


def _load_helper(helper: Any = None):
    if helper is None:
        import bran_r7_obesity_estimability_v2 as helper
    if not callable(getattr(helper, "ols_target_beta", None)):
        raise InputError("rank_aware_helper_missing_ols_target_beta")
    if not callable(getattr(helper, "diagnose_design", None)):
        raise InputError("rank_aware_helper_missing_diagnose_design")
    return helper


def analyze(prepared: Prepared, test_y: Any, *, helper: Any = None) -> dict[str, Any]:
    """Run the unchanged v1 recipe with rank-aware coefficient estimation.

    The original solver is replaced only during the wrapped call and
    is restored even if validation, analysis or report validation raises.
    """
    rank_helper = _load_helper(helper)
    v1 = _v1
    v1._check_prepared(prepared)
    y_full = v1._float_vector(test_y, "test_y", prepared._original_n)
    y = y_full[prepared._original_indices]
    if np.isinf(y_full).any() or np.isfinite(y_full[prepared._original_folds != 4]).any():
        raise InputError("test_outcome_must_be_finite_only_on_fold_4")

    if prepared._structural_status == "supported":
        evaluation = prepared._folds == 4
        observed = evaluation & np.isfinite(y)
        if observed.any() and len(prepared._context_design) == len(y):
            row_indices = np.flatnonzero(observed)
            y_observed = y[row_indices]
            context = prepared._context_design[row_indices]
            eligible_routes = []
            estimable_routes = []
            for route in ROUTES:
                target = prepared._target_route[route]
                if prepared._route_status[route] != "supported" or target is None:
                    continue
                h = (prepared._route_labels[route][row_indices] == target).astype(float)
                h_n = int(h.sum())
                if h_n < MIN_GROUP or len(row_indices) - h_n < MIN_GROUP:
                    continue
                eligible_routes.append(route)
                metadata = rank_helper.diagnose_design(context, h)
                if metadata.get("estimable") is True:
                    # Confirm that the outcome-specific solve also succeeds.
                    if rank_helper.ols_target_beta(y_observed, context, h) is not None:
                        estimable_routes.append(route)
            if not eligible_routes:
                return v1._empty_analysis(
                    prepared, "unsupported_evaluation_target_support",
                    common_bootstrap_successes=0)
            if not estimable_routes:
                return v1._empty_analysis(
                    prepared, "unsupported_rank_failure",
                    common_bootstrap_successes=0)

    with _ANALYSIS_LOCK:
        original_solver = v1._ols_target_beta
        try:
            v1._ols_target_beta = rank_helper.ols_target_beta
            return v1.analyze(prepared, test_y)
        finally:
            v1._ols_target_beta = original_solver


def membership_summary(prepared: Prepared) -> dict[str, Any]:
    """Return all-eligible fold-4 route membership with suppression-checked H recovery.

    H-specific ratios are released only when the corresponding original 3x3
    overlap table is fully disclosed. Ratios are computed from exact in-memory
    counts after checking the same original suppression result.
    """
    _v1._check_prepared(prepared)
    base = _v1._membership_summary(prepared, role="evaluation")
    h_recovery: dict[str, Any] = {}
    combined_h = prepared._target_combined
    for route in ("blood", "retinal"):
        key = f"combined_vs_{route}"
        table = base["overlap_fractions"][key]
        route_h = prepared._target_route[route]
        if (combined_h is None or route_h is None
                or any(cell is None for row in table for cell in row)):
            h_recovery[route] = {
                "status": "unavailable_or_suppressed",
                "precision_route_h_in_combined_h": None,
                "recall_combined_h_recovered_by_route_h": None,
                "jaccard": None,
            }
            continue
        role_mask = prepared._folds == 4
        combined_labels = prepared._route_labels["combined"]
        route_labels = prepared._route_labels[route]
        combined_count = int(np.sum(role_mask & (combined_labels == combined_h)))
        route_count = int(np.sum(role_mask & (route_labels == route_h)))
        overlap = int(np.sum(role_mask & (combined_labels == combined_h)
                             & (route_labels == route_h)))
        union = combined_count + route_count - overlap
        if min(combined_count, route_count, overlap) < 0 or union <= 0:
            h_recovery[route] = {
                "status": "unavailable_or_suppressed",
                "precision_route_h_in_combined_h": None,
                "recall_combined_h_recovered_by_route_h": None,
                "jaccard": None,
            }
        else:
            h_recovery[route] = {
                "status": "available",
                "precision_route_h_in_combined_h": round(overlap / route_count, 3),
                "recall_combined_h_recovered_by_route_h": round(overlap / combined_count, 3),
                "jaccard": round(overlap / union, 3),
            }
    report = {
        "schema": "bran-r7-obesity-modality-membership-v2",
        "status": "supported",
        "membership": base,
        "h_recovery": h_recovery,
        "heldout_outcomes_used": False,
    }
    if not validate_membership_summary(report):
        raise InputError("invalid_membership_summary")
    return report


def validate_membership_summary(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {
            "schema", "status", "membership", "h_recovery", "heldout_outcomes_used"}:
        return False
    if (value["schema"] != "bran-r7-obesity-modality-membership-v2"
            or value["status"] != "supported"
            or value["heldout_outcomes_used"] is not False
            or not _v1._validate_membership(value["membership"])):
        return False
    recovery = value["h_recovery"]
    if not isinstance(recovery, dict) or set(recovery) != {"blood", "retinal"}:
        return False
    for route, item in recovery.items():
        if not isinstance(item, dict) or set(item) != {
                "status", "precision_route_h_in_combined_h",
                "recall_combined_h_recovered_by_route_h", "jaccard"}:
            return False
        table = value["membership"]["overlap_fractions"][f"combined_vs_{route}"]
        table_suppressed = any(cell is None for row in table for cell in row)
        vals = (item["precision_route_h_in_combined_h"],
                item["recall_combined_h_recovered_by_route_h"], item["jaccard"])
        if item["status"] == "unavailable_or_suppressed":
            if any(v is not None for v in vals):
                return False
            # The generator may also use this status when the target label is
            # unavailable, even when the overlap table itself is released.
        elif item["status"] == "available":
            if table_suppressed or any(type(v) not in (int, float) or not 0 <= v <= 1
                                       for v in vals):
                return False
            precision, recall, jaccard = map(float, vals)
            denominator = precision + recall - precision * recall
            if (denominator <= 0
                    or abs(jaccard - precision * recall / denominator) > 0.005):
                return False
        else:
            return False
    return True
