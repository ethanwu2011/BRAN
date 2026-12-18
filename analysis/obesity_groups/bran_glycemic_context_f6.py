"""Familiar clinical context fitted on discovery rows, for the F6 CGM analysis."""

from dataclasses import dataclass
import numpy as np

import bran_cgm_variability_effect_d32 as d32
from bran_cgm_added_value_kernel_v1 import _support_flags
from bran_platelet_course_d12 import _spline

ERROR = "bran_glycemic_context_f6_invalid"


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateContext:
    status: str
    reason: str | None
    matrix: np.ndarray | None

    def __repr__(self):
        return "<PrivateF6ClinicalContext>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def build(frame, hba1c, cgm_mean, bmi, eligible):
    """Never accepts CV targets. Knots use eligible discovery rows only."""
    try:
        n = len(frame.original_folds)
        require(type(eligible) is np.ndarray and eligible.dtype == bool
                and eligible.shape == (n,))
        for value in (hba1c, cgm_mean, bmi):
            require(type(value) is np.ndarray and value.dtype == np.float64
                    and value.shape == (n,) and np.isfinite(value[eligible]).all()
                    and (value[eligible] > 0).all())
        folds = frame.original_folds
        require(type(folds) is np.ndarray and folds.shape == (n,)
                and folds.dtype.kind in "iu" and np.isin(folds, range(5)).all())
        require(frame.clinical_observed.shape == (n, 43)
                and frame.clinical_observed.dtype == bool)
        if not all(_support_flags(eligible, folds).values()):
            return PrivateContext("unsupported", "role_support", None)
        discovery = eligible & (folds <= 2)
        knots_h = np.quantile(hba1c[discovery], (.1, .5, .9))
        knots_m = np.quantile(cgm_mean[discovery], (.1, .5, .9))
        if not np.all(np.diff(knots_h) > 0):
            return PrivateContext("unsupported", "hba1c_knots", None)
        if not np.all(np.diff(knots_m) > 0):
            return PrivateContext("unsupported", "mean_knots", None)
        selected = np.column_stack((
            _spline(hba1c[eligible], knots_h),
            _spline(cgm_mean[eligible], knots_m),
            d32._typed_age(frame, eligible),
            bmi[eligible],
            frame.clinical_observed[eligible].mean(axis=1),
        ))
        require(np.isfinite(selected).all())
        matrix = np.zeros((n, selected.shape[1]), dtype=np.float64)
        matrix[eligible] = selected
        matrix.setflags(write=False)
        return PrivateContext("supported", None, matrix)
    except (KeyboardInterrupt, SystemExit, MemoryError):
        raise
    except Exception:
        raise ValueError(ERROR) from None
