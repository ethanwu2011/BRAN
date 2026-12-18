"""Check whether the target coefficient of the obesity OLS model can be estimated.

The intercept and every context column stay in the nuisance span, and an SVD basis
represents that span when columns are redundant. The rank tolerance is NumPy's float64
matrix-rank default, s_max * max(matrix_shape) * eps. Nothing here selects variables,
regularizes or changes the design based on the outcome.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


_REASONS = frozenset({
    "ok", "context_shape", "context_type", "context_nonfinite",
    "target_not_provided", "target_shape", "target_type", "target_nonfinite",
    "svd_failure", "target_not_identifiable", "no_residual_degrees_of_freedom",
})


def _metadata(*, context_shape_valid: bool, context_finite: bool,
              context_rows: int | None, context_columns: int | None,
              target_shape_valid: bool | None, target_finite: bool | None,
              target_length: int | None, nuisance_rank: int | None,
              augmented_rank: int | None, target_adds_one_rank: bool | None,
              residual_df: int | None, estimable: bool, reason: str) -> dict[str, Any]:
    if reason not in _REASONS:
        reason = "svd_failure"
    return {
        "context_shape_valid": bool(context_shape_valid),
        "context_finite": bool(context_finite),
        "context_rows": context_rows,
        "context_columns": context_columns,
        "target_shape_valid": target_shape_valid,
        "target_finite": target_finite,
        "target_length": target_length,
        "nuisance_rank": nuisance_rank,
        "augmented_rank": augmented_rank,
        "target_adds_one_rank": target_adds_one_rank,
        "residual_df": residual_df,
        "estimable": bool(estimable),
        "reason": reason,
    }


def _float_array(value: Any) -> np.ndarray | None:
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            return None
        return np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None


def _svd_rank(matrix: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Return rank, left singular vectors, and singular values at NumPy tolerance."""
    u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if singular.size == 0:
        return 0, u, singular
    tolerance = float(singular[0]) * max(matrix.shape, default=0) * np.finfo(np.float64).eps
    rank = int(np.count_nonzero(singular > tolerance))
    return rank, u, singular


def _design(context: Any, h: Any = None) -> tuple[np.ndarray | None, np.ndarray | None,
                                                   dict[str, Any]]:
    context_array = _float_array(context)
    if context_array is None:
        return None, None, _metadata(
            context_shape_valid=False, context_finite=False, context_rows=None,
            context_columns=None, target_shape_valid=None, target_finite=None,
            target_length=None, nuisance_rank=None, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="context_type")
    if context_array.ndim != 2:
        return None, None, _metadata(
            context_shape_valid=False, context_finite=bool(np.isfinite(context_array).all()),
            context_rows=None, context_columns=None, target_shape_valid=None,
            target_finite=None, target_length=None, nuisance_rank=None,
            augmented_rank=None, target_adds_one_rank=None, residual_df=None,
            estimable=False, reason="context_shape")

    n_rows, n_columns = context_array.shape
    finite_context = bool(np.isfinite(context_array).all())
    if not finite_context:
        return None, None, _metadata(
            context_shape_valid=True, context_finite=False, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=None, target_finite=None,
            target_length=None, nuisance_rank=None, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="context_nonfinite")

    nuisance = np.column_stack((np.ones(n_rows, dtype=np.float64), context_array))
    try:
        nuisance_rank, nuisance_u, _ = _svd_rank(nuisance)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return None, None, _metadata(
            context_shape_valid=True, context_finite=True, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=None, target_finite=None,
            target_length=None, nuisance_rank=None, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="svd_failure")

    if h is None:
        return nuisance, None, _metadata(
            context_shape_valid=True, context_finite=True, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=None, target_finite=None,
            target_length=None, nuisance_rank=nuisance_rank, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="target_not_provided")

    target = _float_array(h)
    if target is None:
        return None, None, _metadata(
            context_shape_valid=True, context_finite=True, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=False, target_finite=False,
            target_length=None, nuisance_rank=nuisance_rank, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="target_type")
    if target.ndim != 1 or target.shape != (n_rows,):
        return None, None, _metadata(
            context_shape_valid=True, context_finite=True, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=False,
            target_finite=bool(np.isfinite(target).all()), target_length=(
                int(target.shape[0]) if target.ndim == 1 else None),
            nuisance_rank=nuisance_rank, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="target_shape")
    finite_target = bool(np.isfinite(target).all())
    if not finite_target:
        return None, None, _metadata(
            context_shape_valid=True, context_finite=True, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=True, target_finite=False,
            target_length=n_rows, nuisance_rank=nuisance_rank, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="target_nonfinite")

    augmented = np.column_stack((nuisance, target))
    try:
        augmented_rank, _, _ = _svd_rank(augmented)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return None, None, _metadata(
            context_shape_valid=True, context_finite=True, context_rows=n_rows,
            context_columns=n_columns, target_shape_valid=True, target_finite=True,
            target_length=n_rows, nuisance_rank=nuisance_rank, augmented_rank=None,
            target_adds_one_rank=None, residual_df=None, estimable=False,
            reason="svd_failure")

    adds_rank = augmented_rank == nuisance_rank + 1
    residual_df = n_rows - augmented_rank
    if not adds_rank:
        reason = "target_not_identifiable"
    elif residual_df <= 0:
        reason = "no_residual_degrees_of_freedom"
    else:
        reason = "ok"
    metadata = _metadata(
        context_shape_valid=True, context_finite=True, context_rows=n_rows,
        context_columns=n_columns, target_shape_valid=True, target_finite=True,
        target_length=n_rows, nuisance_rank=nuisance_rank,
        augmented_rank=augmented_rank, target_adds_one_rank=adds_rank,
        residual_df=residual_df, estimable=(reason == "ok"), reason=reason)
    return nuisance, target, metadata


def diagnose_design(context: Any, h: Any = None) -> dict[str, Any]:
    """Return the rank and estimability summary of a design without its values."""
    return _design(context, h)[2]


def ols_target_beta(y: Any, context: Any, h: Any) -> float | None:
    """Estimate the target coefficient by Frisch-Waugh-Lovell over the full nuisance span.

    Redundant nuisance columns are handled by an orthonormal SVD basis of their column
    space. The target must add exactly one rank and the full design must leave positive
    residual degrees of freedom. Returns None otherwise.
    """
    nuisance, target, metadata = _design(context, h)
    if not metadata["estimable"] or nuisance is None or target is None:
        return None
    outcome = _float_array(y)
    if outcome is None or outcome.ndim != 1 or outcome.shape != target.shape:
        return None
    if not np.isfinite(outcome).all():
        return None

    try:
        nuisance_rank, nuisance_u, _ = _svd_rank(nuisance)
        q = nuisance_u[:, :nuisance_rank]
        residual_target = target - q @ (q.T @ target)
        residual_outcome = outcome - q @ (q.T @ outcome)
        denominator = float(residual_target @ residual_target)
        numerator = float(residual_target @ residual_outcome)
        if not math.isfinite(denominator) or not math.isfinite(numerator) or denominator <= 0:
            return None
        coefficient = numerator / denominator
        return float(coefficient) if math.isfinite(coefficient) else None
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
        return None
