"""Pure D114 serum-creatinine functional-form sensitivity estimators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np

import bran_cystatin_effect_d95 as d95
import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87
import bran_renal_context_effect_d113 as d113


ERROR = "bran_renal_functional_form_effect_d114_invalid"
SCHEMA = "bran-renal-functional-form-effect-d114-v1"
INPUT_KEYS = d113.INPUT_KEYS
FAMILY_KEYS = ("flexible_bran", "flexible_raw", "change_bran", "change_raw")
REFERENCE_KEYS = ("bran", "raw")
FIT_KEYS = ("bran_reference", "bran_flexible", "raw_reference", "raw_flexible")
KNOT_PROBABILITIES = np.asarray((.05, .275, .5, .725, .95), dtype=np.float64)
INTERVAL_PERCENT = 98.75
MIN_CYCLE_N = 200
MIN_RESIDUAL_DF = 20
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "knot_ties", "context_aliased", "unestimable", "variance"})


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    _aggregate: Mapping = field(repr=False)

    @property
    def aggregate(self) -> dict:
        return d113._plain(self._aggregate)

    def __repr__(self) -> str:
        return "<PrivateD114RenalFunctionalFormAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _empty_family(reason: str) -> dict:
    require(reason in REASONS)
    result = d113._empty_family("source")
    result["reason"] = reason
    return result


def _empty_reference(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_log_cystatin_per_original_AI_reference_SD": None}


def _holm_all(family: dict) -> None:
    ordered = sorted(FAMILY_KEYS, key=lambda key: family[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(FAMILY_KEYS) - i)
                                   * family[key]["p_unadjusted"]))
        family[key]["p_holm"] = float(running)


def _spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Fixed restricted cubic basis in log creatinine with linear tails."""
    require(type(x) is np.ndarray and x.ndim == 1 and x.dtype == np.float64
            and type(knots) is np.ndarray and knots.shape == (5,)
            and knots.dtype == np.float64 and np.isfinite(x).all()
            and np.isfinite(knots).all() and np.all(np.diff(knots) > 0))
    k1, _, _, k4, k5 = knots
    scale = (k5 - k1) ** 2
    columns = [x]
    for kj in knots[:3]:
        column = (np.maximum(x - kj, 0.0) ** 3
                  - np.maximum(x - k4, 0.0) ** 3 * (k5 - kj) / (k5 - k4)
                  + np.maximum(x - k5, 0.0) ** 3 * (k4 - kj) / (k5 - k4)) / scale
        columns.append(column)
    basis = np.column_stack(columns)
    require(basis.shape == (len(x), 4) and np.isfinite(basis).all())
    return basis


def _contexts(a: Mapping, ix: np.ndarray):
    """Construct contexts and knots without reading outcome or profile arrays."""
    _, reference = d113._contexts(a, ix)
    require(reference.shape == (len(ix), 32))
    x = np.log(a["creatinine_mg_dl"][ix].astype(np.float64))
    knots = np.quantile(x, KNOT_PROBABILITIES, method="linear").astype(np.float64)
    if not (np.isfinite(knots).all() and np.all(np.diff(knots) > 0)):
        return reference, None, None, knots
    without = np.column_stack((reference[:, :20], reference[:, 22:]))
    spline = _spline_basis(x, knots)
    flexible = np.column_stack((reference[:, :20], spline, reference[:, 22:]))
    require(without.shape == (len(ix), 30) and flexible.shape == (len(ix), 34)
            and np.isfinite(without).all() and np.isfinite(flexible).all())
    return reference, flexible, without, knots


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Estimate the fixed four-effect family on the unchanged D113 domain."""
    d113._validate(a)
    copied = d113._freeze(a)
    family = {key: _empty_family("source") for key in FAMILY_KEYS}
    reference = {key: _empty_reference("source") for key in REFERENCE_KEYS}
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
                             "raw_score", "weights", *tuple(sorted(d113.NEW_KEYS)))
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
            reference_context, flexible_context, without, knots = _contexts(a, ix)
            if flexible_context is None:
                reason = "knot_ties"
        if reason is None:
            normalized = a["weights"][ix] / float(a["weights"][ix].mean())
            require(np.isfinite(normalized).all() and d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF)
            q_without, rank_without, root, _ = d80._basis(without, normalized)
            q_reference, rank_reference, root_ref, threshold_reference = d80._basis(
                reference_context, normalized)
            q_flexible, rank_flexible, root_flex, threshold_flexible = d80._basis(
                flexible_context, normalized)
            require(np.array_equal(root, root_ref) and np.array_equal(root, root_flex))
            contexts_ok = (rank_reference == rank_without + 2
                           and rank_flexible == rank_without + 4)
            if not contexts_ok:
                reason = "context_aliased"
        if reason is None:
            y = np.log(a["cystatin_mg_l"][ix])
            fits = {}
            for branch in REFERENCE_KEYS:
                score = a[branch + "_score"][ix]
                fits[branch + "_reference"] = d87._fit_projection(
                    score, y, q_reference, rank_reference, root, threshold_reference)
                fits[branch + "_flexible"] = d87._fit_projection(
                    score, y, q_flexible, rank_flexible, root, threshold_flexible)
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
            for branch in REFERENCE_KEYS:
                rname, fname = branch + "_reference", branch + "_flexible"
                rfit, ffit = fits[rname], fits[fname]
                ri, fi = FIT_KEYS.index(rname), FIT_KEYS.index(fname)
                if rfit is not None:
                    reference[branch] = {"status": "supported", "reason": None,
                                         "beta_log_cystatin_per_original_AI_reference_SD":
                                         float(rfit["beta"])}
                else:
                    reference[branch] = _empty_reference("unestimable")
                family["flexible_" + branch] = (
                    d113._supported(ffit["beta"], float(covariance[fi, fi]),
                                    design.df, percent=True)
                    if ffit is not None else _empty_family("unestimable"))
                if rfit is None or ffit is None:
                    family["change_" + branch] = _empty_family("unestimable")
                else:
                    variance = float(covariance[fi, fi] + covariance[ri, ri]
                                     - 2.0 * covariance[fi, ri])
                    family["change_" + branch] = d113._supported(
                        ffit["beta"] - rfit["beta"], variance, design.df,
                        percent=False)
            trace = {"selected": d113._private(ix),
                     "reference_context": d113._private(reference_context),
                     "flexible_context": d113._private(flexible_context),
                     "without_creatinine_context": d113._private(without),
                     "knots": d113._private(knots),
                     "normalized_weight": d113._private(normalized),
                     "native_stratum": d113._private(a["roster_stratum"]),
                     "native_psu": d113._private(a["roster_psu"]),
                     "design_df": design.df, "rank_without_creatinine": rank_without,
                     "rank_reference": rank_reference, "rank_flexible": rank_flexible,
                     "covariance": d113._private(covariance), "fits": d113._freeze(fits)}
        if reason is not None:
            family = {key: _empty_family(reason) for key in FAMILY_KEYS}
            reference = {key: _empty_reference(reason) for key in REFERENCE_KEYS}
    _holm_all(family)
    aggregate = {"schema": SCHEMA, "status": "completed_fixed_family",
                 "outcome": "log_observed_sscypc_mg_l",
                 "effect_units": "log_cystatin_per_original_AI_reference_SD",
                 "family_size": len(FAMILY_KEYS),
                 "interval_percent": float(INTERVAL_PERCENT),
                 "family": family, "descriptive_reference": reference,
                 "same_person_domain": True, "full_subsample_roster_taylor": True,
                 "native_pooled_strata": True, "paired_covariance": True,
                 "frozen_original_profiles": True, "cross_sectional_only": True,
                 "outcome_blind_fixed_knots": True, "patient_content_emitted": False}
    validate_report(aggregate)
    return PrivateAnalysis(copied, d113._freeze(trace), d113._freeze(aggregate))


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "family", "descriptive_reference", "same_person_domain",
        "full_subsample_roster_taylor", "native_pooled_strata", "paired_covariance",
        "frozen_original_profiles", "cross_sectional_only",
        "outcome_blind_fixed_knots", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "log_observed_sscypc_mg_l"
            and result["effect_units"] == "log_cystatin_per_original_AI_reference_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(FAMILY_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[key] is True for key in (
                "same_person_domain", "full_subsample_roster_taylor",
                "native_pooled_strata", "paired_covariance", "frozen_original_profiles",
                "cross_sectional_only", "outcome_blind_fixed_knots"))
            and result["patient_content_emitted"] is False)
    family, reference = result["family"], result["descriptive_reference"]
    require(type(family) is dict and set(family) == set(FAMILY_KEYS)
            and type(reference) is dict and set(reference) == set(REFERENCE_KEYS))
    fields = set(_empty_family("source"))
    for key in FAMILY_KEYS:
        cell = family[key]
        require(type(cell) is dict and set(cell) == fields
                and cell["status"] in ("supported", "unsupported"))
        numeric = ("beta_log_cystatin_per_original_AI_reference_SD",
                   "se_log_cystatin", "ci98_75_low_log_cystatin",
                   "ci98_75_high_log_cystatin")
        percent_names = ("percent_difference", "ci98_75_low_percent_difference",
                         "ci98_75_high_percent_difference")
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in numeric + percent_names)
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
            continue
        beta, se, low, high = (cell[name] for name in numeric)
        p, holm = cell["p_unadjusted"], cell["p_holm"]
        require(cell["reason"] is None
                and all(type(x) is float and math.isfinite(x)
                        for x in (beta, se, low, high, p, holm))
                and se > 0 and low < beta < high and 0 <= p <= holm <= 1)
        if key.startswith("flexible_"):
            require(all(type(cell[name]) is float and math.isfinite(cell[name])
                        for name in percent_names)
                    and all(math.isclose(cell[name], 100 * math.expm1(value),
                                         rel_tol=1e-12, abs_tol=1e-12)
                            for name, value in zip(percent_names, (beta, low, high))))
        else:
            require(all(cell[name] is None for name in percent_names))
    for key in REFERENCE_KEYS:
        cell = reference[key]
        require(type(cell) is dict and set(cell) == set(_empty_reference("source"))
                and cell["status"] in ("supported", "unsupported"))
        beta = cell["beta_log_cystatin_per_original_AI_reference_SD"]
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS and beta is None)
        else:
            require(cell["reason"] is None and type(beta) is float and math.isfinite(beta))
    name = "beta_log_cystatin_per_original_AI_reference_SD"
    for branch in REFERENCE_KEYS:
        flex, change, ref = (family["flexible_" + branch],
                             family["change_" + branch], reference[branch])
        if all(cell["status"] == "supported" for cell in (flex, change, ref)):
            require(math.isclose(change[name], flex[name] - ref[name],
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
