"""D102 repeat-OGTT slopes in the selected NHANES III cohort, with family-cluster inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t


ERROR = "bran_repeat_ogtt_effect_d102_invalid"
SCHEMA = "bran-repeat-ogtt-effect-d102-v1"
EFFECT_KEYS = ("repeat_bran_erased", "repeat_raw_erased")
INPUT_KEYS = frozenset({
    "family", "eligible", "source_supported", "g2r", "g1p", "g2p",
    "ghp", "bmi", "age_years", "female", "smoking", "method",
    "observed_fraction15", "days_between_exams", "age_spline4",
    "bran_score", "raw_score", "state_available",
})
MIN_PEOPLE = 200
MIN_FAMILIES = 50
MIN_RESIDUAL_DF = 30
RELATIVE_TOL = 1e-10
INTERVAL_PERCENT = 97.5
REASONS = frozenset(("source", "support", "input_unavailable", "design",
                     "unestimable", "variance"))
CELL_KEYS = frozenset((
    "status", "reason", "beta_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
    "ci97_5_low_mg_dl", "ci97_5_high_mg_dl", "p_unadjusted", "p_holm",
    "adjustment_input_p",
))


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _frozen(value: object, dtype=None) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True, order="C")
    require(array.dtype.kind != "O")
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _same(left: object, right: object) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and left.shape == right.shape
                and left.tobytes(order="C") == right.tobytes(order="C"))
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and tuple(left) == tuple(right)
                and all(_same(left[key], right[key]) for key in left))
    if isinstance(left, tuple) or isinstance(right, tuple):
        return (isinstance(left, tuple) and isinstance(right, tuple)
                and len(left) == len(right)
                and all(_same(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD102RepeatOGTTEffectAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _validate_input(a: Mapping) -> None:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    eligible = a["eligible"]
    require(type(eligible) is np.ndarray and eligible.ndim == 1
            and eligible.dtype == np.dtype(bool) and len(eligible) > 0)
    n = len(eligible)
    for key in ("family", "female", "smoking", "method"):
        value = a[key]
        require(type(value) is np.ndarray and value.shape == (n,)
                and value.dtype.kind in "iu")
    for key in ("g2r", "g1p", "g2p", "ghp", "bmi", "age_years",
                "observed_fraction15", "days_between_exams", "bran_score",
                "raw_score"):
        value = a[key]
        require(type(value) is np.ndarray and value.shape == (n,)
                and value.dtype.kind == "f")
    require(type(a["age_spline4"]) is np.ndarray
            and a["age_spline4"].shape == (n, 4)
            and a["age_spline4"].dtype.kind == "f")
    require(type(a["state_available"]) is np.ndarray
            and a["state_available"].shape == (n,)
            and a["state_available"].dtype == np.dtype(bool))
    require(type(a["source_supported"]) is np.ndarray
            and a["source_supported"].shape == ()
            and a["source_supported"].dtype == np.dtype(bool))


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_mg_dl_per_original_AI_reference_SD": None, "se_mg_dl": None,
            "ci97_5_low_mg_dl": None, "ci97_5_high_mg_dl": None,
            "p_unadjusted": None, "p_holm": None,
            "adjustment_input_p": 1.0}


def _supported(beta: float, variance: float, families: int) -> dict:
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(.9875, families - 1))
    p = float(2 * student_t.sf(abs(beta / se), families - 1))
    low, high = beta - critical * se, beta + critical * se
    if not all(math.isfinite(item) for item in (se, critical, p, low, high)):
        return _unsupported("variance")
    return {"status": "supported", "reason": None,
            "beta_mg_dl_per_original_AI_reference_SD": float(beta),
            "se_mg_dl": float(se), "ci97_5_low_mg_dl": float(low),
            "ci97_5_high_mg_dl": float(high), "p_unadjusted": p,
            "p_holm": None, "adjustment_input_p": p}


def _holm(effects: dict) -> None:
    order = sorted(EFFECT_KEYS, key=lambda key: effects[key]["adjustment_input_p"])
    running = 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["adjustment_input_p"]))
        if effects[key]["status"] == "supported":
            effects[key]["p_holm"] = float(running)


def _categories(value: np.ndarray, allowed: tuple[int, ...]) -> list[np.ndarray]:
    require(np.isin(value, allowed).all())
    present = sorted(set(value.tolist()))
    return [(value == level).astype(np.float64) for level in present[1:]]


def _nuisance(a: Mapping, ix: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    n = len(ix)
    columns = [np.ones(n, np.float64)]
    names = ["intercept"]

    def add(name: str, value: np.ndarray) -> None:
        columns.append(np.asarray(value, np.float64))
        names.append(name)

    spline = a["age_spline4"][ix]
    for j in range(4):
        add(f"age_spline_{j + 1}", spline[:, j])
    sex = a["female"][ix]
    for j, column in enumerate(_categories(sex, (0, 1))):
        add(f"female_contrast_{j + 1}", column)
    for field, divisor in (("g1p", 100.0), ("ghp", 1.0),
                           ("g2p", 100.0), ("bmi", 5.0)):
        linear = a[field][ix] / divisor
        add(field, linear)
        add(field + "_square", linear ** 2)
    smoking = a["smoking"][ix]
    for j, column in enumerate(_categories(smoking, (0, 1, 2))):
        add(f"smoking_contrast_{j + 1}", column)
    fraction = a["observed_fraction15"][ix]
    if not np.all(fraction == fraction[0]):
        add("observed_fraction15", fraction)
    days = a["days_between_exams"][ix] / 14.0
    add("days_over14", days)
    add("days_over14_square", days ** 2)
    method = a["method"][ix]
    for j, column in enumerate(_categories(method, (1, 2, 3, 4))):
        add(f"method_contrast_{j + 1}", column)
    matrix = np.column_stack(columns)
    require(matrix.shape == (n, len(names)) and np.isfinite(matrix).all())
    scale = np.std(matrix[:, 1:], axis=0, ddof=0)
    require(np.isfinite(scale).all() and np.all(scale > 0))
    matrix[:, 1:] = (matrix[:, 1:] - np.mean(matrix[:, 1:], axis=0)) / scale
    require(np.isfinite(matrix).all())
    return matrix, tuple(names)


def _basis(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    require(np.isfinite(singular).all() and len(singular) > 0)
    rank = int(np.count_nonzero(singular > RELATIVE_TOL * singular[0]))
    return u[:, :rank], rank


def _profile_design_valid(matrix: np.ndarray, score: np.ndarray) -> bool:
    """Qualify both profile-augmented column spaces before seeing the outcome."""
    try:
        residual = score - matrix @ np.linalg.lstsq(matrix, score, rcond=None)[0]
        x = np.column_stack((matrix, score))
        singular = np.linalg.svd(x, compute_uv=False)
    except np.linalg.LinAlgError:
        return False
    return bool(
        np.isfinite(residual).all() and np.isfinite(singular).all()
        and len(singular) == x.shape[1]
        and np.linalg.norm(residual) > RELATIVE_TOL * np.linalg.norm(score)
        and singular[-1] > RELATIVE_TOL * singular[0]
    )


def _fit(matrix: np.ndarray, y: np.ndarray, score: np.ndarray,
         family: np.ndarray, families: int) -> tuple[dict, Mapping | None]:
    n, nuisance_p = matrix.shape
    score_residual = score - matrix @ np.linalg.lstsq(matrix, score, rcond=None)[0]
    if not (np.isfinite(score_residual).all()
            and np.linalg.norm(score_residual) > RELATIVE_TOL * np.linalg.norm(score)):
        return _unsupported("unestimable"), None
    x = np.column_stack((matrix, score))
    p = nuisance_p + 1
    if n - p < MIN_RESIDUAL_DF:
        return _unsupported("unestimable"), None
    try:
        u, singular, vt = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        return _unsupported("unestimable"), None
    if (not np.isfinite(singular).all() or len(singular) != p
            or singular[-1] <= RELATIVE_TOL * singular[0]):
        return _unsupported("unestimable"), None
    beta_vector = vt.T @ ((u.T @ y) / singular)
    residual = y - x @ beta_vector
    if not (np.isfinite(beta_vector).all() and np.isfinite(residual).all()):
        return _unsupported("variance"), None
    bread = (vt.T / (singular ** 2)) @ vt
    cluster, inverse = np.unique(family, return_inverse=True)
    require(len(cluster) == families)
    scores = np.zeros((families, p), np.float64)
    np.add.at(scores, inverse, x * residual[:, None])
    meat = scores.T @ scores
    factor = families / (families - 1) * (n - 1) / (n - p)
    covariance = factor * bread @ meat @ bread
    variance = float(covariance[-1, -1])
    cell = _supported(float(beta_vector[-1]), variance, families)
    trace = MappingProxyType({
        "x": _frozen(x), "beta_vector": _frozen(beta_vector),
        "residual": _frozen(residual), "family_scores": _frozen(scores),
        "covariance": _frozen(covariance), "cluster": _frozen(cluster),
        "p": p, "correction": float(factor),
    })
    return cell, trace


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Fit the fixed two-cell family without source or model access."""
    _validate_input(a)
    inputs = MappingProxyType({key: _frozen(a[key]) for key in sorted(INPUT_KEYS)})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    trace: dict = {}
    if bool(a["source_supported"][()]):
        ix = np.flatnonzero(a["eligible"])
        fam = a["family"][ix]
        families = len(np.unique(fam))
        if len(ix) < MIN_PEOPLE or families < MIN_FAMILIES:
            effects = {key: _unsupported("support") for key in EFFECT_KEYS}
        else:
            numeric = ("g2r", "g1p", "g2p", "ghp", "bmi", "age_years",
                       "age_spline4", "observed_fraction15", "days_between_exams",
                       "bran_score", "raw_score")
            valid = (all(np.isfinite(a[key][ix]).all() for key in numeric)
                     and np.all(a["state_available"][ix])
                     and np.all(fam > 0)
                     and np.isin(a["female"][ix], (0, 1)).all()
                     and np.isin(a["smoking"][ix], (0, 1, 2)).all()
                     and np.isin(a["method"][ix], (1, 2, 3, 4)).all()
                     and np.all((a["g2r"][ix] > 0) & (a["g1p"][ix] > 0)
                                & (a["g2p"][ix] > 0) & (a["ghp"][ix] > 0)
                                & (a["bmi"][ix] > 0))
                     and np.all((a["age_years"][ix] >= 40)
                                & (a["age_years"][ix] < 75))
                     and np.all((a["observed_fraction15"][ix] > 0)
                                & (a["observed_fraction15"][ix] <= 1))
                     and np.all((a["days_between_exams"][ix] >= 1)
                                & (a["days_between_exams"][ix] <= 52)))
            if not valid:
                effects = {key: _unsupported("input_unavailable") for key in EFFECT_KEYS}
            else:
                try:
                    nuisance, names = _nuisance(a, ix)
                    _, rank = _basis(nuisance)
                    require(rank == nuisance.shape[1]
                            and len(ix) - nuisance.shape[1] - 1 >= MIN_RESIDUAL_DF)
                except (ValueError, np.linalg.LinAlgError):
                    effects = {key: _unsupported("design") for key in EFFECT_KEYS}
                else:
                    if not all(_profile_design_valid(nuisance, a[key][ix])
                               for key in ("bran_score", "raw_score")):
                        effects = {key: _unsupported("design") for key in EFFECT_KEYS}
                    else:
                        y = a["g2r"][ix]
                        effects[EFFECT_KEYS[0]], first = _fit(
                            nuisance, y, a["bran_score"][ix], fam, families)
                        if effects[EFFECT_KEYS[0]]["reason"] == "unestimable":
                            effects = {key: _unsupported("design") for key in EFFECT_KEYS}
                        else:
                            effects[EFFECT_KEYS[1]], second = _fit(
                                nuisance, y, a["raw_score"][ix], fam, families)
                            if effects[EFFECT_KEYS[1]]["reason"] == "unestimable":
                                effects = {key: _unsupported("design") for key in EFFECT_KEYS}
                            else:
                                trace = {
                                    "selected": _frozen(ix),
                                    "nuisance": _frozen(nuisance),
                                    "nuisance_names": names, "families": families,
                                    "fits": MappingProxyType({EFFECT_KEYS[0]: first,
                                                               EFFECT_KEYS[1]: second}),
                                }
    _holm(effects)
    aggregate = {
        "schema": SCHEMA, "status": "completed_fixed_family",
        "outcome": "recorded_repeat_second_draw_glucose_mg_dl",
        "effect_units": "mg_dl_per_original_AI_reference_SD",
        "family_size": len(EFFECT_KEYS), "interval_percent": float(INTERVAL_PERCENT),
        "cluster_unit": "DMPFSEQ_family", "cluster_covariance": "CR1",
        "weights_used": False, "survey_inference": False,
        "same_source_eligible_domain": True,
        "posthoc_selected_returnees": True,
        "effects": effects, "patient_content_emitted": False,
    }
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(trace), aggregate)


def validate_report(report: dict) -> bool:
    require(type(report) is dict and set(report) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "cluster_unit", "cluster_covariance",
        "weights_used", "survey_inference", "same_source_eligible_domain",
        "posthoc_selected_returnees", "effects", "patient_content_emitted"})
    require(report["schema"] == SCHEMA and report["status"] == "completed_fixed_family"
            and report["outcome"] == "recorded_repeat_second_draw_glucose_mg_dl"
            and report["effect_units"] == "mg_dl_per_original_AI_reference_SD"
            and type(report["family_size"]) is int
            and report["family_size"] == len(EFFECT_KEYS)
            and type(report["interval_percent"]) is float
            and report["interval_percent"] == INTERVAL_PERCENT
            and report["cluster_unit"] == "DMPFSEQ_family"
            and report["cluster_covariance"] == "CR1"
            and report["weights_used"] is False and report["survey_inference"] is False
            and report["same_source_eligible_domain"] is True
            and report["posthoc_selected_returnees"] is True
            and report["patient_content_emitted"] is False)
    effects = report["effects"]
    require(type(effects) is dict and set(effects) == set(EFFECT_KEYS))
    for key in EFFECT_KEYS:
        cell = effects[key]
        require(type(cell) is dict and set(cell) == CELL_KEYS
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in (
                        "beta_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
                        "ci97_5_low_mg_dl", "ci97_5_high_mg_dl", "p_unadjusted", "p_holm"))
                    and type(cell["adjustment_input_p"]) is float
                    and cell["adjustment_input_p"] == 1.0)
        else:
            values = tuple(cell[name] for name in (
                "beta_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
                "ci97_5_low_mg_dl", "ci97_5_high_mg_dl", "p_unadjusted",
                "p_holm", "adjustment_input_p"))
            require(cell["reason"] is None
                    and all(type(item) is float and math.isfinite(item) for item in values))
            beta, se, low, high, p, adjusted, input_p = values
            require(se > 0 and low < beta < high and p == input_p
                    and 0 <= p <= adjusted <= 1
                    and math.isclose(beta - low, high - beta,
                                     rel_tol=1e-12, abs_tol=1e-12))
    expected = {key: dict(cell) for key, cell in effects.items()}
    _holm(expected)
    require(all(effects[key]["p_holm"] is None if expected[key]["p_holm"] is None
                else math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                                  rel_tol=1e-12, abs_tol=1e-15)
                for key in EFFECT_KEYS))
    json.dumps(report, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (_same(left.input_arrays, right.input_arrays)
            and _same(left.traces, right.traces)
            and _same(left.aggregate, right.aggregate))


__all__ = ["SCHEMA", "ERROR", "INPUT_KEYS", "EFFECT_KEYS", "PrivateAnalysis",
           "analyze_family", "validate_report", "same_private_analysis"]
