"""D113 cystatin C effects in the same people, with full-roster survey inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_cystatin_effect_d95 as d95
import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87


ERROR = "bran_renal_context_effect_d113_invalid"
SCHEMA = "bran-renal-context-effect-d113-v1"
NEW_KEYS = frozenset({"lean_kg", "height_cm", "urine_albumin_ug_ml",
                      "urine_creatinine_mg_dl"})
INPUT_KEYS = d95.INPUT_KEYS | NEW_KEYS
FAMILY_KEYS = ("joint_bran", "joint_raw", "change_bran", "change_raw")
BASE_KEYS = ("bran", "raw")
FIT_KEYS = ("bran_base", "bran_joint", "raw_base", "raw_joint")
INTERVAL_PERCENT = 98.75
MIN_CYCLE_N = 200
MIN_RESIDUAL_DF = 20
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "context_aliased", "unestimable", "variance"})


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _private(value: np.ndarray) -> np.ndarray:
    return d87._private(value)


def _freeze(value):
    if type(value) is np.ndarray:
        return _private(value)
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return value


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    _aggregate: Mapping = field(repr=False)

    @property
    def aggregate(self) -> dict:
        return _plain(self._aggregate)

    def __repr__(self) -> str:
        return "<PrivateD113RenalContextEffectAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _validate(a: Mapping) -> None:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    d95._validate({key: a[key] for key in d95.INPUT_KEYS})
    n = len(a["cycle"])
    for key in NEW_KEYS:
        d95._array(a[key], (n,), "f")


def _empty_family(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_log_cystatin_per_original_AI_reference_SD": None,
            "se_log_cystatin": None, "ci98_75_low_log_cystatin": None,
            "ci98_75_high_log_cystatin": None, "percent_difference": None,
            "ci98_75_low_percent_difference": None,
            "ci98_75_high_percent_difference": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _empty_base(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_log_cystatin_per_original_AI_reference_SD": None}


def _supported(beta: float, variance: float, df: int, *, percent: bool) -> dict:
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _empty_family("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(FAMILY_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    low, high = beta - critical * se, beta + critical * se
    if not all(map(math.isfinite, (se, critical, p, low, high))):
        return _empty_family("unestimable")
    result = {"status": "supported", "reason": None,
              "beta_log_cystatin_per_original_AI_reference_SD": float(beta),
              "se_log_cystatin": float(se),
              "ci98_75_low_log_cystatin": float(low),
              "ci98_75_high_log_cystatin": float(high),
              "percent_difference": None,
              "ci98_75_low_percent_difference": None,
              "ci98_75_high_percent_difference": None,
              "p_unadjusted": p, "p_holm": None}
    if percent:
        try:
            values = tuple(100.0 * math.expm1(x) for x in (beta, low, high))
        except OverflowError:
            return _empty_family("unestimable")
        if not all(map(math.isfinite, values)) or not values[1] < values[0] < values[2]:
            return _empty_family("unestimable")
        result["percent_difference"], result["ci98_75_low_percent_difference"], \
            result["ci98_75_high_percent_difference"] = map(float, values)
    return result


def _holm_all(family: dict) -> None:
    ordered = sorted(FAMILY_KEYS, key=lambda key: family[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(FAMILY_KEYS) - i)
                                   * family[key]["p_unadjusted"]))
        family[key]["p_holm"] = float(running)


def _contexts(a: Mapping, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height = (a["height_cm"][ix] - 170.0) / 10.0
    base = np.column_stack((d95._nuisance(a, ix), height, height * height))
    joint = np.column_stack((base, (a["lean_kg"][ix] - 20.0) / 5.0,
                             np.log(a["urine_albumin_ug_ml"][ix]),
                             np.log(a["urine_creatinine_mg_dl"][ix])))
    return base, joint


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Return four fixed effects and private, immutable replay material."""
    _validate(a)
    copied = _freeze(a)
    family = {key: _empty_family("source") for key in FAMILY_KEYS}
    base = {key: _empty_base("source") for key in BASE_KEYS}
    trace = {}
    if bool(a["source_supported"].item()):
        ix = np.flatnonzero(a["eligible"])
        reason = None
        if any(np.count_nonzero(a["cycle"][ix] == code) < MIN_CYCLE_N
               for code in (0, 1)):
            reason = "support"
        else:
            finite_fields = ("cystatin_mg_l", "age_years", "age_spline4",
                             "bmi_kg_m2", "creatinine_mg_dl", "albumin_g_dl",
                             "wbc_1000_ul", "observed_fraction19", "bran_score",
                             "raw_score", "weights", *tuple(sorted(NEW_KEYS)))
            valid = (all(np.isfinite(a[key][ix]).all() for key in finite_fields)
                     and np.all((a["cystatin_mg_l"][ix] > 0)
                                & (a["age_years"][ix] >= 60)
                                & (a["age_years"][ix] <= 79)
                                & (a["bmi_kg_m2"][ix] > 0)
                                & (a["creatinine_mg_dl"][ix] > 0)
                                & (a["albumin_g_dl"][ix] > 0)
                                & (a["wbc_1000_ul"][ix] >= 0)
                                & (a["observed_fraction19"][ix] >= 0)
                                & (a["observed_fraction19"][ix] <= 1)
                                & (a["weights"][ix] > 0)
                                & (a["height_cm"][ix] > 0)
                                & (a["lean_kg"][ix] > 0)
                                & (a["urine_albumin_ug_ml"][ix] > 0)
                                & (a["urine_creatinine_mg_dl"][ix] > 0))
                     and np.isin(a["female"][ix], (0, 1)).all()
                     and np.isin(a["race"][ix], (1, 2, 3, 4, 5)).all()
                     and np.isin(a["education"][ix], (0, 1, 2, 3)).all()
                     and np.isin(a["pir"][ix], (0, 1, 2, 3)).all()
                     and np.isin(a["smoking"][ix], (0, 1, 2, 3)).all())
            if not valid:
                reason = "input_unavailable"
        if reason is None:
            try:
                design = d95._design(a)
            except ValueError:
                reason = "design"
        if reason is None:
            y = np.log(a["cystatin_mg_l"][ix])
            context_base, context_joint = _contexts(a, ix)
            normalized = a["weights"][ix] / float(a["weights"][ix].mean())
            require(context_base.shape == (len(ix), 29)
                    and context_joint.shape == (len(ix), 32)
                    and np.isfinite(context_joint).all()
                    and np.isfinite(normalized).all()
                    and d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF)
            q_base, rank_base, root, threshold_base = d80._basis(context_base, normalized)
            q_joint, rank_joint, joint_root, threshold_joint = d80._basis(
                context_joint, normalized)
            require(np.array_equal(root, joint_root) and rank_joint >= rank_base)
            context_ok = rank_joint == rank_base + 3
            fits = {}
            for branch in BASE_KEYS:
                score = a[branch + "_score"][ix]
                fits[branch + "_base"] = d87._fit_projection(
                    score, y, q_base, rank_base, root, threshold_base)
                fits[branch + "_joint"] = (d87._fit_projection(
                    score, y, q_joint, rank_joint, root, threshold_joint)
                    if context_ok else None)
            active = [key for key in FIT_KEYS if fits[key] is not None]
            covariance = np.full((4, 4), np.nan, dtype=np.float64)
            if active:
                influence = np.column_stack([fits[key]["influence"] for key in active])
                meat = d80._survey_module().design_meat(
                    influence, a["design_index"][ix], design)
                require(meat.shape == (len(active), len(active)))
                for j, first in enumerate(active):
                    for k, second in enumerate(active):
                        covariance[FIT_KEYS.index(first), FIT_KEYS.index(second)] = meat[j, k]
            for branch in BASE_KEYS:
                bname, jname = branch + "_base", branch + "_joint"
                bfit, jfit = fits[bname], fits[jname]
                bi, ji = FIT_KEYS.index(bname), FIT_KEYS.index(jname)
                if bfit is not None and math.isfinite(bfit["beta"]):
                    base[branch] = {"status": "supported", "reason": None,
                                    "beta_log_cystatin_per_original_AI_reference_SD":
                                    float(bfit["beta"])}
                else:
                    base[branch] = _empty_base("unestimable")
                if jfit is None:
                    fit_reason = "context_aliased" if not context_ok else "unestimable"
                    family["joint_" + branch] = _empty_family(fit_reason)
                    family["change_" + branch] = _empty_family(fit_reason)
                else:
                    family["joint_" + branch] = _supported(
                        jfit["beta"], float(covariance[ji, ji]), design.df,
                        percent=True)
                    if bfit is None:
                        family["change_" + branch] = _empty_family("unestimable")
                    else:
                        variance = float(covariance[ji, ji] + covariance[bi, bi]
                                         - 2.0 * covariance[ji, bi])
                        family["change_" + branch] = _supported(
                            jfit["beta"] - bfit["beta"], variance, design.df,
                            percent=False)
            trace = {"selected": _private(ix), "base_context": _private(context_base),
                     "joint_context": _private(context_joint),
                     "normalized_weight": _private(normalized),
                     "native_stratum": _private(a["roster_stratum"]),
                     "native_psu": _private(a["roster_psu"]),
                     "design_df": design.df, "base_rank": rank_base,
                     "joint_rank": rank_joint, "joint_context_estimable": context_ok,
                     "covariance": _private(covariance), "fits": _freeze(fits)}
        if reason is not None:
            family = {key: _empty_family(reason) for key in FAMILY_KEYS}
            base = {key: _empty_base(reason) for key in BASE_KEYS}
    _holm_all(family)
    aggregate = {"schema": SCHEMA, "status": "completed_fixed_family",
                 "outcome": "log_observed_sscypc_mg_l",
                 "effect_units": "log_cystatin_per_original_AI_reference_SD",
                 "family_size": len(FAMILY_KEYS),
                 "interval_percent": float(INTERVAL_PERCENT),
                 "family": family, "descriptive_base": base,
                 "same_person_domain": True, "full_subsample_roster_taylor": True,
                 "native_pooled_strata": True, "paired_covariance": True,
                 "frozen_original_profiles": True, "cross_sectional_only": True,
                 "patient_content_emitted": False}
    validate_report(aggregate)
    return PrivateAnalysis(copied, _freeze(trace), _freeze(aggregate))


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "family", "descriptive_base", "same_person_domain",
        "full_subsample_roster_taylor", "native_pooled_strata",
        "paired_covariance", "frozen_original_profiles", "cross_sectional_only",
        "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "log_observed_sscypc_mg_l"
            and result["effect_units"] == "log_cystatin_per_original_AI_reference_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(FAMILY_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[key] is True for key in (
                "same_person_domain", "full_subsample_roster_taylor",
                "native_pooled_strata", "paired_covariance",
                "frozen_original_profiles", "cross_sectional_only"))
            and result["patient_content_emitted"] is False)
    family, base = result["family"], result["descriptive_base"]
    require(type(family) is dict and set(family) == set(FAMILY_KEYS)
            and type(base) is dict and set(base) == set(BASE_KEYS))
    for key in FAMILY_KEYS:
        cell = family[key]
        require(type(cell) is dict and set(cell) == set(_empty_family("source"))
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS and all(cell[name] is None for name in (
                "beta_log_cystatin_per_original_AI_reference_SD", "se_log_cystatin",
                "ci98_75_low_log_cystatin", "ci98_75_high_log_cystatin",
                "percent_difference", "ci98_75_low_percent_difference",
                "ci98_75_high_percent_difference"))
                and type(cell["p_unadjusted"]) is float
                and type(cell["p_holm"]) is float
                and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
            continue
        beta, se, low, high, p, holm = (cell[name] for name in (
            "beta_log_cystatin_per_original_AI_reference_SD", "se_log_cystatin",
            "ci98_75_low_log_cystatin", "ci98_75_high_log_cystatin",
            "p_unadjusted", "p_holm"))
        require(cell["reason"] is None
                and all(type(x) is float and math.isfinite(x)
                        for x in (beta, se, low, high, p, holm))
                and se > 0 and low < beta < high and 0 <= p <= holm <= 1)
        percent_names = ("percent_difference", "ci98_75_low_percent_difference",
                         "ci98_75_high_percent_difference")
        if key.startswith("joint_"):
            require(all(type(cell[name]) is float and math.isfinite(cell[name])
                        for name in percent_names)
                    and all(math.isclose(cell[name], 100 * math.expm1(value),
                                         rel_tol=1e-12, abs_tol=1e-12)
                            for name, value in zip(percent_names, (beta, low, high))))
        else:
            require(all(cell[name] is None for name in percent_names))
    for key in BASE_KEYS:
        cell = base[key]
        require(type(cell) is dict and set(cell) == set(_empty_base("source"))
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and cell["beta_log_cystatin_per_original_AI_reference_SD"] is None)
        else:
            beta = cell["beta_log_cystatin_per_original_AI_reference_SD"]
            require(cell["reason"] is None and type(beta) is float and math.isfinite(beta))
    for branch in BASE_KEYS:
        joint, change, initial = (family["joint_" + branch],
                                  family["change_" + branch], base[branch])
        if all(cell["status"] == "supported" for cell in (joint, change, initial)):
            name = "beta_log_cystatin_per_original_AI_reference_SD"
            require(math.isclose(change[name], joint[name] - initial[name],
                                 rel_tol=1e-12, abs_tol=1e-12))
    expected = {key: dict(value) for key, value in family.items()}
    _holm_all(expected)
    require(all(math.isclose(family[key]["p_holm"], expected[key]["p_holm"],
                             rel_tol=1e-12, abs_tol=1e-15) for key in FAMILY_KEYS))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (d87._same(left.input_arrays, right.input_arrays)
            and d87._same(left.traces, right.traces)
            and d87._same(left._aggregate, right._aggregate))
