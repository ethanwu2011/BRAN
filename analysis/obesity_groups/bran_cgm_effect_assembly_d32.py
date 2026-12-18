"""Assembly of the D30 visits that passed the source checks, for the fixed D32 effect.

The bound context and the paired run record do not expose person IDs or a
person-order hash. A runner must supply AuthenticatedPrivateOrder from the
source-alignment step, in the same order as the paired rows. The adapter checks
the order's record and folds and aligns every visit against it, but it cannot
prove on its own that the supplied IDs came from that step. Never build this
order object from the D30 metric list.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
import copy

import numpy as np

import bran_cgm_fixed_r7_d31 as d31
import bran_cgm_variability_effect_d32 as d32
import bran_cgm_visit_window_d30 as d30


ERROR = "bran_cgm_effect_assembly_d32_invalid"
BMI_NAME = "vit_bmi_vsorres"


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _fail():
    raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class VisitMetrics:
    """Private identity wrapper for one D30 visit that passed the checks."""

    person_id: str
    canonical_visit_id: str | None
    study_visit_date: date | None
    cgm: d30.LocalVisitCGM | None
    hba1c: d30.LocalVisitHbA1c | None

    def __repr__(self):
        return "<PrivateD32VisitMetrics>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class AuthenticatedPrivateOrder:
    """Runner-supplied identity crosswalk captured during source alignment."""

    _person_ids: tuple[str, ...]
    _original_folds: np.ndarray
    _source_binding: dict

    def __post_init__(self):
        ids = tuple(self._person_ids)
        require(all(type(person_id) is str and person_id for person_id in ids)
                and len(ids) == len(set(ids)))
        require(type(self._original_folds) is np.ndarray
                and self._original_folds.ndim == 1
                and np.issubdtype(self._original_folds.dtype, np.integer)
                and np.isin(self._original_folds, range(5)).all())
        require(type(self._source_binding) is dict)
        object.__setattr__(self, "_person_ids", ids)
        object.__setattr__(self, "_original_folds", _readonly(self._original_folds))
        object.__setattr__(self, "_source_binding", copy.deepcopy(self._source_binding))

    def __repr__(self):
        return "<PrivateAuthenticatedD32Order>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class AssembledInputs:
    _person_ids: tuple[str, ...]
    _visits: tuple[VisitMetrics, ...]
    _frame: d31.PrivateCGMFrame
    _hba1c: np.ndarray
    _cgm_mean: np.ndarray
    _bmi: np.ndarray
    _bmi_observed: np.ndarray
    _type2_window: np.ndarray

    def __repr__(self):
        return "<PrivateD32AssembledInputs>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PreparedEffect:
    _inputs: AssembledInputs
    _prepared: d32.Prepared

    def __repr__(self):
        return "<PrivateD32PreparedEffect>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)

    @property
    def status(self):
        return self._prepared.status

    @property
    def reason(self):
        return self._prepared.reason


def _validate_cgm(metric, study_visit_date):
    if metric is None:
        return
    require(type(metric) is d30.LocalVisitCGM)
    expected_start = datetime.combine(
        study_visit_date + timedelta(days=1), time.min, tzinfo=timezone.utc)
    duration = d30.CONTRACT["slot_seconds"] * d30.CONTRACT["nominal_slots"]
    expected_end = expected_start + timedelta(seconds=duration)
    require(type(metric.window_start_utc) is datetime
            and type(metric.window_end_exclusive_utc) is datetime
            and metric.window_start_utc == expected_start
            and metric.window_end_exclusive_utc == expected_end
            and metric.window_start_utc.tzinfo is timezone.utc
            and metric.window_end_exclusive_utc.tzinfo is timezone.utc)
    numbers = (metric.mean_glucose_mg_dl, metric.sd_glucose_mg_dl,
               metric.cv_fraction)
    require(all(type(value) is float and math.isfinite(value) for value in numbers)
            and metric.mean_glucose_mg_dl > 0
            and metric.sd_glucose_mg_dl >= 0
            and metric.cv_fraction >= 0
            and metric.cv_fraction == metric.sd_glucose_mg_dl / metric.mean_glucose_mg_dl)
    require(type(metric.occupied_slots) is int
            and metric.occupied_slots >= d30.CONTRACT["minimum_occupied_slots"]
            and metric.occupied_slots <= d30.CONTRACT["nominal_slots"]
            and type(metric.has_pre_window_points) is bool
            and type(metric.has_post_window_points) is bool)


def _validate_hba1c(metric, visit):
    if metric is None:
        return
    require(type(metric) is d30.LocalVisitHbA1c
            and type(metric.value_percent) is float
            and math.isfinite(metric.value_percent) and metric.value_percent > 0
            and type(metric.reported_measurement_date) is date
            and type(metric.study_visit_date) is date
            and metric.reported_measurement_date == visit.study_visit_date
            and metric.study_visit_date == visit.study_visit_date
            and metric.unit_source_value == "%"
            and metric.unit_concept_id in {"", "0", "8554"}
            and type(metric.recorded_visit_id) is str
            and type(metric.date_join_with_unlinked_visit_id) is bool
            and type(metric.recorded_measurement_datetime) is str
            and type(metric.recorded_measurement_time) is str)
    unlinked = metric.recorded_visit_id in {"", "0"}
    require(metric.date_join_with_unlinked_visit_id is unlinked)
    if not unlinked:
        require(type(visit.canonical_visit_id) is str
                and visit.canonical_visit_id not in {"", "0"}
                and metric.recorded_visit_id == visit.canonical_visit_id)


def _validate_frame(bound, source_binding, original_binding, order,
                    frame, visits, type2_window):
    receipt = bound.receipt()
    require(type(receipt) is dict and type(source_binding) is dict
            and type(original_binding) is dict
            and receipt == source_binding == original_binding)
    require(type(order) is AuthenticatedPrivateOrder
            and order._source_binding == source_binding)
    paired_person_ids = order._person_ids
    original_folds = order._original_folds
    paired = bound.paired
    require(type(frame) is d31.PrivateCGMFrame
            and type(original_folds) is np.ndarray
            and np.issubdtype(original_folds.dtype, np.integer)
            and original_folds.ndim == 1
            and len(original_folds) > 0
            and np.isin(original_folds, range(5)).all())
    n, eligible, visible, paired_age = d31._validate_paired(paired, original_folds)
    ids = tuple(paired_person_ids)
    rows = tuple(visits)
    require(len(ids) == n and len(rows) == n
            and all(type(person_id) is str and person_id for person_id in ids)
            and len(set(ids)) == n
            and all(type(row) is VisitMetrics for row in rows)
            and tuple(row.person_id for row in rows) == ids
            and len({(row.person_id, row.canonical_visit_id) for row in rows}) == n)
    for row in rows:
        require(type(row.person_id) is str and row.person_id
                and (row.canonical_visit_id is None
                     or type(row.canonical_visit_id) is str)
                and (type(row.study_visit_date) is date
                     or (row.study_visit_date is None and row.canonical_visit_id is None
                         and row.cgm is None and row.hba1c is None)))
        _validate_cgm(row.cgm, row.study_visit_date)
        _validate_hba1c(row.hba1c, row)
    require(type(type2_window) is np.ndarray and type2_window.dtype == np.dtype(bool)
            and type2_window.shape == (n,))
    require(np.array_equal(frame.original_folds, original_folds)
            and np.array_equal(paired.folds, original_folds))
    require(type(frame.state192) is np.ndarray and frame.state192.shape == (n, 192)
            and type(frame.both_available) is np.ndarray
            and frame.both_available.dtype == np.dtype(bool)
            and frame.both_available.shape == (n,)
            and type(frame.clinical_values) is np.ndarray
            and frame.clinical_values.shape == (n, d31.ELIGIBLE_COUNT)
            and type(frame.clinical_observed) is np.ndarray
            and frame.clinical_observed.dtype == np.dtype(bool)
            and frame.clinical_observed.shape == (n, d31.ELIGIBLE_COUNT)
            and type(frame.retinal_present) is np.ndarray
            and frame.retinal_present.dtype == np.dtype(bool)
            and frame.retinal_present.shape == (n,)
            and np.isfinite(frame.state192[frame.both_available]).all()
            and np.isnan(frame.state192[~frame.both_available]).all())
    expected_observed = paired.cm[:, eligible]
    expected_clinical = np.where(expected_observed, paired.c[:, eligible], np.nan)
    require(np.array_equal(frame.clinical_observed, expected_observed)
            and np.array_equal(frame.clinical_values, expected_clinical, equal_nan=True)
            and np.array_equal(frame.retinal_present, paired.rm)
            and np.array_equal(frame.age_value, paired_age[0], equal_nan=True)
            and np.array_equal(frame.age_lower, paired_age[1], equal_nan=True)
            and np.array_equal(frame.age_upper, paired_age[2], equal_nan=True)
            and np.array_equal(frame.age_kind, paired_age[3]))
    names = tuple(paired.names)
    require(names.count(BMI_NAME) == 1)
    bmi_raw_index = names.index(BMI_NAME)
    require(bmi_raw_index in eligible)
    bmi_observed = paired.cm[:, bmi_raw_index] & type2_window & frame.both_available
    bmi = np.where(bmi_observed, paired.c[:, bmi_raw_index], np.nan)
    hba1c = np.full(n, np.nan, dtype=np.float64)
    mean = np.full(n, np.nan, dtype=np.float64)
    for index, row in enumerate(rows):
        if not type2_window[index] or not frame.both_available[index]:
            continue
        if row.hba1c is not None:
            hba1c[index] = row.hba1c.value_percent
        if row.cgm is not None:
            mean[index] = row.cgm.mean_glucose_mg_dl
    return (ids, rows, _readonly(hba1c, np.float64),
            _readonly(mean, np.float64), _readonly(bmi, np.float64),
            _readonly(bmi_observed, bool), _readonly(type2_window, bool))


def assemble(bound, source_binding, original_binding, order,
             frame, visits, type2_window) -> AssembledInputs:
    """Bind aligned private D30 metrics to the verified paired row order."""
    try:
        ids, rows, hba1c, mean, bmi, bmi_observed, type2 = _validate_frame(
            bound, source_binding, original_binding, order,
            frame, visits, type2_window)
        return AssembledInputs(ids, rows, frame, hba1c, mean, bmi,
                               bmi_observed, type2)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def prepare_effect(inputs) -> PreparedEffect:
    """Fit discovery targets in folds zero through two and fix the design."""
    try:
        require(type(inputs) is AssembledInputs)
        n = len(inputs._person_ids)
        folds = inputs._frame.original_folds
        discovery = np.full(n, np.nan, dtype=np.float64)
        selected = (inputs._type2_window & inputs._frame.both_available
                    & np.isfinite(inputs._hba1c) & np.isfinite(inputs._cgm_mean)
                    & (inputs._hba1c > 0) & (inputs._cgm_mean > 0))
        train = selected & (folds <= 2)
        for index in np.flatnonzero(train):
            metric = inputs._visits[int(index)].cgm
            require(metric is not None)
            discovery[index] = d32.cv_percentage_points(metric.cv_fraction)
        discovery.setflags(write=False)
        prepared = d32.prepare(
            inputs._frame, inputs._hba1c, inputs._cgm_mean, inputs._bmi,
            inputs._bmi_observed, BMI_NAME, inputs._type2_window, discovery)
        return PreparedEffect(inputs, prepared)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def analyze_effect(run) -> dict:
    """Reveal fold four targets only at the prepared test positions."""
    try:
        require(type(run) is PreparedEffect)
        prepared = run._prepared
        inputs = run._inputs
        n = len(inputs._person_ids)
        if prepared.status != "supported":
            return d32.closed(prepared.reason)
        indices = prepared.test_index
        require(type(indices) is np.ndarray and indices.ndim == 1
                and len(indices) > 0 and np.issubdtype(indices.dtype, np.integer)
                and np.unique(indices).size == len(indices)
                and np.all((indices >= 0) & (indices < n)))
        folds = inputs._frame.original_folds
        require(np.all(folds[indices] == 4)
                and np.all(inputs._type2_window[indices])
                and np.all(inputs._frame.both_available[indices])
                and np.isfinite(inputs._hba1c[indices]).all()
                and np.isfinite(inputs._cgm_mean[indices]).all())
        fold4 = np.full(n, np.nan, dtype=np.float64)
        for index in indices:
            metric = inputs._visits[int(index)].cgm
            require(metric is not None)
            fold4[int(index)] = d32.cv_percentage_points(metric.cv_fraction)
        return d32.analyze(prepared, fold4)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()
