"""D32 association of the fixed R7 state with the observed CGM coefficient of variation. No source I/O."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from sklearn.linear_model import Ridge

import bran_platelet_course_d12 as d12
import bran_platelet_course_d14 as d14


ERROR = "bran_cgm_variability_effect_d32_invalid"
SCHEMA = "bran-cgm-variability-effect-d32-v1"
ALPHA = 100.0
DRAW_COUNT = 1000
MIN_VALID = 900
SEED = 103032
REASONS = frozenset(("role_support", "hba1c_knots", "mean_knots", "bmi_fill",
                     "score_fit", "score_scale", "score_rank", "residual_df",
                     "primary_fit", "bootstrap_validity"))
FLAGS = {"patient_values_exported": False, "state_exported": False,
         "bootstrap_draws_exported": False, "clinical_effect_established": False,
         "encoder_updated": False, "score_tuned": False}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def private_copy(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def cv_percentage_points(cv_fraction):
    """Convert the D30 fraction at the runner boundary."""
    require(type(cv_fraction) is float and math.isfinite(cv_fraction) and cv_fraction >= 0)
    result = 100.0 * cv_fraction
    require(math.isfinite(result))
    return result


@dataclass(frozen=True, slots=True, repr=False)
class Prepared:
    status: str
    reason: str | None
    original_size: int
    test_index: np.ndarray | None
    test_score: np.ndarray | None
    primary: np.ndarray | None
    secondary: np.ndarray | None
    secondary_reason: str | None
    scale: float | None
    support_floor20: tuple[int, int, int] | None

    def __repr__(self):
        return "<PrivateD32Prepared>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def unsupported(reason, n):
    require(reason in REASONS)
    return Prepared("unsupported", reason, n, None, None, None, None, None, None, None)


def closed(reason):
    require(reason in REASONS)
    return {"schema": SCHEMA, "status": "unsupported", "reason": reason, **FLAGS}


def _typed_age(frame, rows):
    kind = frame.age_kind[rows]
    value = frame.age_value[rows]
    lower = frame.age_lower[rows]
    upper = frame.age_upper[rows]
    require(np.isin(kind, (0, 1, 2, 3)).all()
            and np.isfinite(value[kind == 0]).all()
            and np.isfinite(lower[(kind == 1) | (kind == 2)]).all()
            and np.isfinite(upper[kind == 1]).all()
            and (lower[kind == 1] <= upper[kind == 1]).all())
    return np.column_stack((
        np.where(kind == 0, value, 0.0),
        np.where((kind == 1) | (kind == 2), lower, 0.0),
        np.where(kind == 1, upper, 0.0),
        *(kind == code for code in range(4))))


def _standardize(values, train):
    mean = np.mean(values[train], axis=0)
    scale = np.std(values[train], axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    result = (values - mean) / scale
    require(np.isfinite(result).all())
    return result


def _raw_secondary(frame, selected, train):
    values = np.asarray(frame.clinical_values[selected], dtype=np.float64)
    observed = np.asarray(frame.clinical_observed[selected], dtype=bool)
    if not observed[train].any(axis=0).all():
        return None
    medians = np.array([np.median(values[train & observed[:, col], col])
                        for col in range(values.shape[1])])
    filled = np.where(observed, values, medians[None, :])
    require(np.isfinite(filled).all())
    return np.column_stack((_standardize(filled, train), observed.astype(float)))


def prepare(frame, hba1c, cgm_mean, bmi, bmi_observed, bmi_name,
            type2_window, discovery_cv):
    """Fit score using folds 0 to 2 targets only and scale without outcomes."""
    try:
        n = len(frame.original_folds)
        require(type(bmi_name) is str and bmi_name == "vit_bmi_vsorres")
        require(frame.state192.shape == (n, 192)
                and frame.clinical_values.shape == frame.clinical_observed.shape == (n, 43))
        for value in (hba1c, cgm_mean, bmi, discovery_cv):
            require(type(value) is np.ndarray and value.dtype == np.float64 and value.shape == (n,))
        for value in (bmi_observed, type2_window, frame.both_available, frame.retinal_present):
            require(type(value) is np.ndarray and value.dtype == bool and value.shape == (n,))
        folds = frame.original_folds
        require(folds.shape == (n,) and np.issubdtype(folds.dtype, np.integer)
                and np.isin(folds, range(5)).all())
        selected = type2_window & frame.both_available & np.isfinite(hba1c) & \
            np.isfinite(cgm_mean) & (hba1c > 0) & (cgm_mean > 0)
        require(np.isfinite(frame.state192[selected]).all()
                and np.isfinite(bmi[selected & bmi_observed]).all()
                and np.isfinite(frame.clinical_values[
                    selected[:, None] & frame.clinical_observed]).all())
        train = selected & (folds <= 2)
        scale_rows = selected & (folds == 3)
        test = selected & (folds == 4)
        require(np.isfinite(discovery_cv[train]).all()
                and (discovery_cv[train] >= 0).all()
                and np.isnan(discovery_cv[~train]).all())
        counts = (int(train.sum()), int(scale_rows.sum()), int(test.sum()))
        if counts[0] < 80 or counts[1] < 40 or counts[2] < 40 or \
                any(int(np.sum(train & (folds == fold))) < 10 for fold in range(3)):
            return unsupported("role_support", n)
        knots_h = np.quantile(hba1c[train], (.1, .5, .9))
        knots_m = np.quantile(cgm_mean[train], (.1, .5, .9))
        if not np.all(np.diff(knots_h) > 0):
            return unsupported("hba1c_knots", n)
        if not np.all(np.diff(knots_m) > 0):
            return unsupported("mean_knots", n)
        if not (selected & bmi_observed & (folds <= 2)).any():
            return unsupported("bmi_fill", n)
        bmi_fill = float(np.median(bmi[train & bmi_observed]))
        local_train = train[selected]
        local_scale = scale_rows[selected]
        local_test = test[selected]
        local_bmi = np.where(bmi_observed[selected], bmi[selected], bmi_fill)
        local_age = _typed_age(frame, selected)
        context = np.column_stack((
            d12._spline(hba1c[selected], knots_h),
            d12._spline(cgm_mean[selected], knots_m),
            local_age, local_bmi, bmi_observed[selected].astype(float),
            frame.clinical_observed[selected].mean(axis=1),
            frame.retinal_present[selected].astype(float)))
        require(np.isfinite(context).all())
        context_scaled = _standardize(context, local_train)
        state_scaled = _standardize(frame.state192[selected], local_train)
        augmented = np.column_stack((context_scaled, state_scaled))
        y = discovery_cv[selected][local_train]
        try:
            familiar = Ridge(alpha=ALPHA, fit_intercept=True).fit(context_scaled[local_train], y)
            full = Ridge(alpha=ALPHA, fit_intercept=True).fit(augmented[local_train], y)
            score = np.asarray(full.predict(augmented) - familiar.predict(context_scaled),
                               dtype=np.float64)
        except (KeyboardInterrupt, SystemExit, MemoryError):
            raise
        except Exception:
            return unsupported("score_fit", n)
        if not np.isfinite(score).all():
            return unsupported("score_fit", n)
        score_scale = float(np.std(score[local_scale]))
        precision = np.finfo(float).eps * max(1.0, float(np.max(np.abs(score))))
        if not math.isfinite(score_scale) or score_scale <= precision:
            return unsupported("score_scale", n)
        test_score = score[local_test] / score_scale
        primary = np.column_stack((np.ones(int(test.sum())), context_scaled[local_test]))
        raw = _raw_secondary(frame, selected, local_train)
        secondary = None if raw is None else np.column_stack((primary, raw[local_test]))
        reason = d12._rank_support(primary, test_score)
        if reason is not None:
            return unsupported(reason, n)
        return Prepared("supported", None, n, private_copy(np.flatnonzero(test)),
            private_copy(test_score), private_copy(primary),
            None if secondary is None else private_copy(secondary),
            "raw_median_missing" if raw is None else None, score_scale,
            tuple(count // 20 * 20 for count in counts))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _analyze(prepared, fold4_cv, *, draws, min_valid):
    require(type(prepared) is Prepared and type(fold4_cv) is np.ndarray
            and fold4_cv.dtype == np.float64 and fold4_cv.shape == (prepared.original_size,)
            and type(draws) is int and type(min_valid) is int
            and 0 < min_valid <= draws)
    if prepared.status != "supported":
        require(np.isnan(fold4_cv).all())
        return closed(prepared.reason)
    outside = np.ones(prepared.original_size, dtype=bool)
    outside[prepared.test_index] = False
    require(np.isnan(fold4_cv[outside]).all()
            and np.isfinite(fold4_cv[prepared.test_index]).all()
            and (fold4_cv[prepared.test_index] >= 0).all())
    y = fold4_cv[prepared.test_index]
    point = d12._slope(prepared.primary, prepared.test_score, y)
    if point is None:
        return closed("primary_fit")
    rng = np.random.default_rng(SEED)
    slopes = []
    for _ in range(draws):
        rows = rng.integers(0, len(y), len(y))
        beta = d14._bootstrap_beta(prepared.primary[rows], prepared.test_score[rows], y[rows])
        if beta is not None:
            slopes.append(beta)
    if len(slopes) < min_valid:
        return closed("bootstrap_validity")
    interval = np.quantile(np.asarray(slopes), (.025, .975))
    secondary_reason = prepared.secondary_reason
    secondary = None
    if prepared.secondary is not None:
        secondary_reason = d12._rank_support(prepared.secondary, prepared.test_score)
        if secondary_reason is None:
            secondary = d12._slope(prepared.secondary, prepared.test_score, y)
            if secondary is None:
                secondary_reason = "hc3_fit"
    report = {"schema": SCHEMA, "status": "supported", "reason": None,
        "support_floor20": list(prepared.support_floor20),
        "score_scale_cv_percentage_points": float(prepared.scale),
        "primary_effect_cv_percentage_points": float(point[0]),
        "primary_hc3_ci95_cv_percentage_points": [float(value) for value in point[1]],
        "primary_bootstrap_ci95_cv_percentage_points": [float(value) for value in interval],
        "primary_hc3_p_exploratory": float(point[2]),
        "secondary_fullraw_status": "unestimable" if secondary is None else "estimated",
        "secondary_fullraw_reason": secondary_reason,
        "secondary_fullraw_effect_cv_percentage_points": None if secondary is None else float(secondary[0]),
        "secondary_fullraw_hc3_ci95_cv_percentage_points": None if secondary is None
            else [float(value) for value in secondary[1]],
        "valid_bootstrap_draws_floor100": int(len(slopes) // 100 * 100), **FLAGS}
    validate_report(report)
    return report


def analyze(prepared, fold4_cv):
    """Read fold 4 CV only after discovery fitting and scale are fixed."""
    return _analyze(prepared, fold4_cv, draws=DRAW_COUNT, min_valid=MIN_VALID)


def validate_report(report):
    require(type(report) is dict and report.get("schema") == SCHEMA
            and all(type(report.get(key)) is type(value) and report[key] == value
                    for key, value in FLAGS.items()))
    if report.get("status") == "unsupported":
        require(set(report) == {"schema", "status", "reason", *FLAGS}
                and report["reason"] in REASONS)
        return
    expected = {"schema", "status", "reason", "support_floor20",
        "score_scale_cv_percentage_points", "primary_effect_cv_percentage_points",
        "primary_hc3_ci95_cv_percentage_points",
        "primary_bootstrap_ci95_cv_percentage_points", "primary_hc3_p_exploratory",
        "secondary_fullraw_status", "secondary_fullraw_effect_cv_percentage_points",
        "secondary_fullraw_reason",
        "secondary_fullraw_hc3_ci95_cv_percentage_points",
        "valid_bootstrap_draws_floor100", *FLAGS}
    require(set(report) == expected and report["status"] == "supported"
            and report["reason"] is None)
    counts = report["support_floor20"]
    require(type(counts) is list and len(counts) == 3
            and all(type(value) is int and value >= minimum and value % 20 == 0
                    for value, minimum in zip(counts, (80, 40, 40))))
    require(type(report["valid_bootstrap_draws_floor100"]) is int
            and 900 <= report["valid_bootstrap_draws_floor100"] <= 1000
            and report["valid_bootstrap_draws_floor100"] % 100 == 0)
    for key in ("score_scale_cv_percentage_points", "primary_effect_cv_percentage_points"):
        require(type(report[key]) is float and math.isfinite(report[key]))
    require(report["score_scale_cv_percentage_points"] > 0
            and type(report["primary_hc3_p_exploratory"]) is float
            and 0 <= report["primary_hc3_p_exploratory"] <= 1)
    for key in ("primary_hc3_ci95_cv_percentage_points",
                "primary_bootstrap_ci95_cv_percentage_points"):
        interval = report[key]
        require(type(interval) is list and len(interval) == 2
                and all(type(value) is float and math.isfinite(value) for value in interval)
                and interval[0] <= interval[1])
    secondary = report["secondary_fullraw_status"]
    require(secondary in ("estimated", "unestimable"))
    reason = report["secondary_fullraw_reason"]
    require((secondary == "estimated" and reason is None)
            or (secondary == "unestimable" and reason in
                {"raw_median_missing", "score_rank", "residual_df", "hc3_fit"}))
    effect = report["secondary_fullraw_effect_cv_percentage_points"]
    interval = report["secondary_fullraw_hc3_ci95_cv_percentage_points"]
    require((secondary == "unestimable" and effect is None and interval is None)
            or (secondary == "estimated" and type(effect) is float and math.isfinite(effect)
                and type(interval) is list and len(interval) == 2
                and all(type(value) is float and math.isfinite(value) for value in interval)
                and interval[0] <= interval[1]))


__all__ = ["Prepared", "prepare", "analyze", "validate_report", "cv_percentage_points", "ERROR", "SCHEMA"]
