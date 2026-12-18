"""Capture the private identity order at the paired-source alignment step (D42).

Call only inside a locked runner with output suppressed at the file-descriptor
level. This module writes no files and returns no identities, source values or
arrays.
"""

from dataclasses import dataclass
import copy

import numpy as np

from bran_cgm_effect_assembly_d32 import AuthenticatedPrivateOrder


ERROR = "bran_fixed_frame_order_d42_contract_failed"


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _same(a, b, *, byte_exact=False):
    if (type(a) is not np.ndarray or type(b) is not np.ndarray
            or a.shape != b.shape or a.dtype != b.dtype
            or a.dtype.kind not in "biufc"):
        return False
    if byte_exact:
        return a.tobytes(order="C") == b.tobytes(order="C")
    return np.array_equal(a, b, equal_nan=True)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFrameOrder:
    order: AuthenticatedPrivateOrder
    _canonical_ids: tuple[str, ...]
    _original_folds: np.ndarray

    def __repr__(self):
        return "<PrivateFrameOrder withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _capture(bound, source_binding, canonical_ids, original_folds,
             *, endpoint_names, align, native_source):
    """Injected alignment boundary for synthetic isolation tests."""
    try:
        require(type(source_binding) is dict and bound.receipt() == source_binding)
        require(type(canonical_ids) is tuple and len(canonical_ids) == len(set(canonical_ids))
                and all(type(item) is str and item for item in canonical_ids))
        require(type(original_folds) is np.ndarray and original_folds.ndim == 1
                and original_folds.dtype.kind in "iu"
                and len(original_folds) == len(canonical_ids)
                and set(original_folds.tolist()) == set(range(5)))
        names = endpoint_names(bound.paired, bound.context)
        receipt_before = copy.deepcopy(native_source.io.source_receipt())
        aligned = align(bound.paired, native_source, names, bound.context)
        require(type(aligned) is tuple and len(aligned) == 11)
        ctx, folds, c, cm, eligible, r, rm, ages, registry, labels, masks = aligned
        require(type(ctx) is dict)
        raw_ids = tuple(map(str, ctx["raw_cohort"].patient_ids))
        feature_ids = tuple(map(str, ctx["feature_cohort"].patient_ids))
        require(raw_ids == feature_ids == canonical_ids
                and len(set(raw_ids)) == len(raw_ids))
        require(set(ctx["raw_cohort"].split_labels) <= {"train", "val"})
        paired = bound.paired
        require(_same(folds, paired.folds) and _same(folds, original_folds)
                and _same(c, paired.c) and _same(cm, paired.cm)
                and _same(r, paired.r, byte_exact=True) and _same(rm, paired.rm)
                and tuple(registry) == tuple(paired.names))
        require(type(eligible) is np.ndarray and eligible.dtype == np.dtype(bool)
                and eligible.shape == c.shape and len(c) == len(raw_ids)
                and np.array_equal(eligible, np.broadcast_to(eligible[0], eligible.shape))
                and tuple(map(int, np.flatnonzero(eligible[0]))) == tuple(paired.eligible_indices))
        expected_ages = np.asarray(ages, dtype=np.float64)
        expected_kind = np.where(np.isfinite(expected_ages) & (expected_ages >= 0), 0, 3).astype(np.int64)
        expected_ages = expected_ages.copy()
        expected_ages[expected_kind == 3] = np.nan
        require(_same(expected_ages, paired.age_value))
        require(type(paired.age_kind) is np.ndarray and paired.age_kind.dtype == np.dtype(np.int64))
        require(_same(expected_kind, paired.age_kind))
        for index, name in enumerate(names):
            require(_same(np.asarray(labels[name], dtype=np.float64), paired.labels[:, index])
                    and _same(np.asarray(masks[name], dtype=bool), paired.labelmask[:, index]))
        require(native_source.io.source_receipt() == receipt_before
                and bound.receipt() == source_binding)
        order = AuthenticatedPrivateOrder(raw_ids, original_folds, source_binding)
        order_folds = order._original_folds
        immutable_order_folds = np.frombuffer(
            order_folds.tobytes(order="C"), dtype=order_folds.dtype
        ).reshape(order_folds.shape)
        object.__setattr__(order, "_original_folds", immutable_order_folds)
        folds_copy = np.frombuffer(original_folds.tobytes(order="C"), dtype=original_folds.dtype)
        folds_copy.setflags(write=False)
        return PrivateFrameOrder(order, raw_ids, folds_copy)
    except (KeyboardInterrupt, SystemExit, MemoryError):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def capture(bound, source_binding, canonical_ids, original_folds):
    """Reload the original identity-bearing context and verify bound tensors."""
    import bran_multisource_reference_predictions_v2 as references
    import bran_multisource_reference_roles_v2 as roles

    return _capture(bound, source_binding, canonical_ids, original_folds,
                    endpoint_names=references._endpoint_names,
                    align=references._align,
                    native_source=roles.old.origin.native.source)


def private_equal(left, right):
    require(type(left) is PrivateFrameOrder and type(right) is PrivateFrameOrder)
    return (left._canonical_ids == right._canonical_ids
            and _same(left._original_folds, right._original_folds)
            and left.order._source_binding == right.order._source_binding)
