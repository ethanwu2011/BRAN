"""Outcome-blind descriptive profile of the fixed D50 fatigue score (D59).

The caller supplies verified in-memory discovery and characterization
projections. This module reads no files, fits no fatigue score, selects no
fields from their associations, and returns only a fixed-schema aggregate.
"""

from __future__ import annotations

import math

import numpy as np

from bran_knhanes_input_kernel_v1 import (
    ADMITTED_CANONICAL_INDICES,
    CANONICAL_INDEX,
    CANONICAL_NAMES,
)
from bran_clinical_semantics_v1 import CBC_FIELDS, CANONICAL_UNITS as CBC_UNITS
from bran_clinical_chemistry_semantics_v1 import (
    CHEMISTRY_FIELDS,
    CANONICAL_UNITS as CHEMISTRY_UNITS,
)
from bran_nhanes_joint_labs_v1 import FIELDS as SOURCE_FIELDS
from bran_nhanes_chemistry_binding_v1 import NHANES_BIOPRO_RULES


ERROR = "bran_nhanes_fatigue_profile_d59_invalid"
SCHEMA = "bran-nhanes-fatigue-profile-d59-v1"
DRAW_COUNT = 1000
MIN_VALID = 900
MIN_FIELD_SUPPORT = 200
MIN_RESIDUAL_DF = 20
SEED = 105059
CANONICAL_43 = tuple(CANONICAL_NAMES[i]
                     for i in sorted(ADMITTED_CANONICAL_INDICES))
FIELD_NAMES = tuple(SOURCE_FIELDS)
FIELD_INDEX = tuple(CANONICAL_INDEX[name] for name in FIELD_NAMES)
FIELD_COLUMN = tuple(CANONICAL_43.index(name) for name in FIELD_NAMES)
FIELD_UNITS = {**CBC_UNITS, **CHEMISTRY_UNITS}
UNQUALIFIED_UNIT_FIELDS = tuple(
    name for name in FIELD_NAMES
    if name in CHEMISTRY_UNITS
    and any(NHANES_BIOPRO_RULES[cycle][name].deferred_reason is not None
            for cycle in ("D", "E")))
CONTEXT_FIELDS = frozenset(("hemoglobin",))
UNSUPPORTED_REASONS = frozenset((
    "discovery_field_support",
    "discovery_field_constant",
    "effect_field_support",
    "effect_field_design_support",
    "not_separable_from_fixed_context",
    "bootstrap_validity",
    "bootstrap_scale",
    "source_unit_not_qualified",
    "conditioned_on_field",
))
FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "fatigue_scores_or_predictions_exported": False,
    "bootstrap_draws_exported": False,
    "feature_selection_by_association": False,
    "unique_or_causal_contributions_claimed": False,
    "validation_claimed": False,
    "clinical_admission": False,
}


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _floor20(value):
    return int(value) // 20 * 20


def _field_unit(name):
    return None if name in UNQUALIFIED_UNIT_FIELDS else FIELD_UNITS[name]


def _weighted_mean_sd(values, weights):
    total = float(np.sum(weights))
    require(math.isfinite(total) and total > 0)
    mean = float(np.dot(weights, values) / total)
    variance = float(np.dot(weights, (values - mean) ** 2) / total)
    require(math.isfinite(mean) and math.isfinite(variance))
    return mean, math.sqrt(max(0.0, variance))


def _design(roster_weights, roster_stratum, roster_psu):
    require(type(roster_weights) is np.ndarray
            and roster_weights.dtype == np.dtype(np.float64)
            and roster_weights.ndim == 1 and len(roster_weights) > 0
            and np.isfinite(roster_weights).all()
            and (roster_weights > 0).all())
    for value in (roster_stratum, roster_psu):
        require(type(value) is np.ndarray and value.ndim == 1
                and value.shape == roster_weights.shape
                and value.dtype.kind in "iu")
    pairs, inverse = np.unique(
        np.column_stack((roster_stratum, roster_psu)),
        axis=0, return_inverse=True)
    blocks = []
    for stratum in np.unique(roster_stratum):
        block = np.flatnonzero(pairs[:, 0] == stratum)
        require(len(block) >= 2)
        blocks.append(block)
    return blocks, inverse, len(pairs)


def _field_design_support(observed, stratum, psu):
    if int(observed.sum()) < MIN_FIELD_SUPPORT:
        return False
    selected_strata = np.unique(stratum)
    for level in selected_strata:
        if len(np.unique(psu[observed & (stratum == level)])) < 2:
            return False
    return True


def _slope(y, controls, x, weights):
    active = weights > 0
    if int(active.sum()) < controls.shape[1] + 1 + MIN_RESIDUAL_DF:
        return None
    root = np.sqrt(weights[active])
    nuisance = controls[active] * root[:, None]
    full = np.column_stack((controls[active], x[active])) * root[:, None]
    if (not np.isfinite(nuisance).all() or not np.isfinite(full).all()
            or not np.isfinite(y[active]).all()):
        return None
    rank = int(np.linalg.matrix_rank(nuisance))
    if rank != nuisance.shape[1] or int(np.linalg.matrix_rank(full)) != rank + 1:
        return None
    if int(active.sum()) - rank - 1 < MIN_RESIDUAL_DF:
        return None
    solution = np.linalg.lstsq(full, y[active] * root, rcond=None)[0]
    beta = float(solution[-1])
    return beta if math.isfinite(beta) else None


def _base(status, reason, profiles):
    return {
        "schema": SCHEMA,
        "status": status,
        "reason": reason,
        "estimand": "E-cycle fixed D50 score outcome regressed on each measured field per native source unit and per D-cycle weighted field SD, adjusted for the fixed D50 nuisance matrix, among respondents with that field observed",
        "interpretation": "descriptive conditional co-movement, not a unique, causal, or independent field contribution",
        "uncertainty": "1000 shared full-roster PSU-within-stratum m-minus-one bootstrap draws with 95 percent max-standardized-deviation simultaneous intervals across estimable source fields",
        "multiplicity_family": "all 21 NHANES source fields in bran_nhanes_joint_labs_v1.FIELDS order, with source-unit and context exclusions fixed before characterization estimates",
        "temporal_scope": "cross-sectional NHANES cycle E; cycle E DPQ040 is not the profile outcome or a field-selection input; D50 companion symptoms and complete-DPQ eligibility remain inherited",
        "exposure_scope": "source-adapter canonical units; CBC and BIOPRO measures are examination-cycle observations, not proven same-day physiology",
        "score_scope": "original D50 discovery readouts and score replayed unchanged; no alternate readout or target-based field selection",
        "profiles": profiles,
        **FLAGS,
    }


def _empty_profiles():
    return [{"field": name, "status": "unsupported",
             "reason": "discovery_field_support",
             "canonical_index": FIELD_INDEX[i],
             "admitted_column_index": FIELD_COLUMN[i],
             "unit": _field_unit(name),
             "discovery_support_floor20": None,
             "effect_support_floor20": None,
             "discovery_weighted_sd": None,
             "score_units_per_native_unit": None,
             "score_units_per_discovery_field_sd": None,
             "native_unit_ci95": None,
             "discovery_sd_ci95": None}
            for i, name in enumerate(FIELD_NAMES)]


def analyze_profile(discovery_values, discovery_observed, discovery_weights,
                    effect_values, effect_observed, effect_score,
                    effect_nuisance, effect_weights, effect_design_index,
                    roster_weights, roster_stratum, roster_psu):
    """Estimate the prespecified source-field descriptive profile.

    Arrays use the fixed 43-column canonical order. This kernel selects the
    21 fields in ``bran_nhanes_joint_labs_v1.FIELDS`` order. Discovery values
    determine each field's weighted center and scale only. Characterization-
    cycle score values are never paired with DPQ responses. Each field uses
    its observed characterization subset and the same fixed D50 nuisance
    matrix. Missing values are not imputed.
    """
    profiles = _empty_profiles()
    try:
        require(FIELD_NAMES == tuple(CBC_FIELDS) + tuple(CHEMISTRY_FIELDS)
                and len(FIELD_NAMES) == 21
                and len(set(FIELD_COLUMN)) == len(FIELD_COLUMN)
                and all(index in range(len(CANONICAL_43))
                        for index in FIELD_COLUMN))
        require(type(discovery_values) is np.ndarray
                and discovery_values.ndim == 2
                and discovery_values.shape[1] == len(CANONICAL_43)
                and discovery_values.dtype == np.dtype(np.float64))
        require(type(discovery_observed) is np.ndarray
                and discovery_observed.dtype == np.dtype(bool)
                and discovery_observed.shape == discovery_values.shape)
        require(type(discovery_weights) is np.ndarray
                and discovery_weights.dtype == np.dtype(np.float64)
                and discovery_weights.shape == (len(discovery_values),)
                and np.isfinite(discovery_weights).all()
                and (discovery_weights > 0).all())
        require(type(effect_values) is np.ndarray
                and effect_values.ndim == 2
                and effect_values.shape[1] == len(CANONICAL_43)
                and effect_values.dtype == np.dtype(np.float64))
        n = len(effect_values)
        require(type(effect_observed) is np.ndarray
                and effect_observed.dtype == np.dtype(bool)
                and effect_observed.shape == effect_values.shape)
        require(type(effect_score) is np.ndarray
                and effect_score.dtype == np.dtype(np.float64)
                and effect_score.shape == (n,)
                and np.isfinite(effect_score).all())
        require(type(effect_nuisance) is np.ndarray
                and effect_nuisance.dtype == np.dtype(np.float64)
                and effect_nuisance.ndim == 2
                and effect_nuisance.shape[0] == n
                and effect_nuisance.shape[1] >= 1
                and np.isfinite(effect_nuisance).all())
        require(type(effect_weights) is np.ndarray
                and effect_weights.dtype == np.dtype(np.float64)
                and effect_weights.shape == (n,)
                and np.isfinite(effect_weights).all()
                and (effect_weights > 0).all())
        require(type(effect_design_index) is np.ndarray
                and effect_design_index.shape == (n,)
                and effect_design_index.dtype.kind in "iu")
        blocks, inverse, pair_count = _design(
            roster_weights, roster_stratum, roster_psu)
        require(type(effect_design_index) is np.ndarray
                and (effect_design_index >= 0).all()
                and (effect_design_index < len(roster_weights)).all()
                and len(np.unique(effect_design_index)) == n
                and np.array_equal(roster_weights[effect_design_index],
                                   effect_weights))
        selected_stratum = roster_stratum[effect_design_index]
        selected_psu = roster_psu[effect_design_index]
        require(np.isfinite(discovery_values[discovery_observed]).all()
                and np.isfinite(effect_values[effect_observed]).all())

        fitted = []
        for j, name in enumerate(FIELD_NAMES):
            canonical = FIELD_COLUMN[j]
            if name in UNQUALIFIED_UNIT_FIELDS:
                profiles[j]["status"] = "unsupported"
                profiles[j]["reason"] = "source_unit_not_qualified"
                continue
            if name in CONTEXT_FIELDS:
                profiles[j]["status"] = "unsupported"
                profiles[j]["reason"] = "conditioned_on_field"
                continue
            dmask = discovery_observed[:, canonical]
            emask = effect_observed[:, canonical]
            dcount = int(dmask.sum())
            profiles[j]["discovery_support_floor20"] = (
                _floor20(dcount) if dcount >= MIN_FIELD_SUPPORT else None)
            if dcount < MIN_FIELD_SUPPORT:
                profiles[j]["reason"] = "discovery_field_support"
                continue
            mean, sd = _weighted_mean_sd(
                discovery_values[dmask, canonical], discovery_weights[dmask])
            if not math.isfinite(sd) or sd <= 0:
                profiles[j]["reason"] = "discovery_field_constant"
                continue
            ecount = int(emask.sum())
            profiles[j]["effect_support_floor20"] = (
                _floor20(ecount) if ecount >= MIN_FIELD_SUPPORT else None)
            if ecount < MIN_FIELD_SUPPORT:
                profiles[j]["reason"] = "effect_field_support"
                continue
            if not _field_design_support(emask, selected_stratum, selected_psu):
                profiles[j]["reason"] = "effect_field_design_support"
                continue
            standardized = np.zeros(n, dtype=np.float64)
            standardized[emask] = (effect_values[emask, canonical] - mean) / sd
            point = _slope(effect_score, effect_nuisance, standardized,
                           effect_weights * emask)
            if point is None:
                profiles[j]["reason"] = "not_separable_from_fixed_context"
                continue
            profiles[j].update({"status": "pending_uncertainty",
                                "reason": None,
                                "discovery_weighted_sd": sd,
                                "score_units_per_native_unit": point / sd,
                                "score_units_per_discovery_field_sd": point})
            fitted.append((j, mean, sd, emask, standardized, point))

        if not fitted:
            result = _base("unsupported", "no_estimable_fields", profiles)
            validate_aggregate(result)
            return result

        rng = np.random.default_rng(SEED)
        replicates = []
        for _ in range(DRAW_COUNT):
            multiplicity = np.zeros(pair_count, dtype=np.float64)
            for block in blocks:
                m = len(block)
                sampled = rng.choice(block, m - 1, replace=True)
                multiplicity += (np.bincount(sampled, minlength=pair_count)
                                 * (m / (m - 1)))
            row_multiplier = multiplicity[inverse[effect_design_index]]
            replicate = []
            valid = True
            for j, _, _, observed, standardized, _ in fitted:
                weights = effect_weights * row_multiplier * observed
                beta = _slope(effect_score, effect_nuisance,
                              standardized, weights)
                if beta is None:
                    valid = False
                    break
                replicate.append(beta)
            if valid:
                replicates.append(replicate)

        if len(replicates) < MIN_VALID:
            for profile in profiles:
                if profile["status"] == "pending_uncertainty":
                    profile.update({"status": "unsupported",
                                    "reason": "bootstrap_validity",
                                    "discovery_weighted_sd": None,
                                    "score_units_per_native_unit": None,
                                    "score_units_per_discovery_field_sd": None})
            result = _base("unsupported", "bootstrap_validity", profiles)
            validate_aggregate(result)
            return result
        draws = np.asarray(replicates, dtype=np.float64)
        points = np.asarray([item[5] for item in fitted], dtype=np.float64)
        scale = np.std(draws, axis=0, ddof=1)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            for profile in profiles:
                if profile["status"] == "pending_uncertainty":
                    profile.update({"status": "unsupported",
                                    "reason": "bootstrap_scale",
                                    "discovery_weighted_sd": None,
                                    "score_units_per_native_unit": None,
                                    "score_units_per_discovery_field_sd": None})
            result = _base("unsupported", "bootstrap_scale", profiles)
            validate_aggregate(result)
            return result
        maximum = np.max(np.abs((draws - points) / scale), axis=1)
        critical = float(np.quantile(maximum, .95))
        require(math.isfinite(critical) and critical >= 0)
        for local, item in enumerate(fitted):
            j = item[0]
            sd = item[2]
            low = float(points[local] - critical * scale[local])
            high = float(points[local] + critical * scale[local])
            profiles[j]["status"] = "supported"
            profiles[j]["native_unit_ci95"] = [low / sd, high / sd]
            profiles[j]["discovery_sd_ci95"] = [low, high]
        result = _base("supported", None, profiles)
        result["valid_bootstrap_draws_floor100"] = len(replicates) // 100 * 100
        validate_aggregate(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_aggregate(value):
    require(type(value) is dict)
    base_keys = {
        "schema", "status", "reason", "estimand", "interpretation",
        "uncertainty", "multiplicity_family", "temporal_scope",
        "exposure_scope", "score_scope", "profiles", *FLAGS,
    }
    expected_keys = (base_keys | {"valid_bootstrap_draws_floor100"}
                     if value.get("status") == "supported" else base_keys)
    require(set(value) == expected_keys)
    require(value["schema"] == SCHEMA
            and value["status"] in ("supported", "unsupported")
            and value["reason"] in (None, "no_estimable_fields",
                                     "bootstrap_validity", "bootstrap_scale")
            and value["estimand"]
            == "E-cycle fixed D50 score outcome regressed on each measured field per native source unit and per D-cycle weighted field SD, adjusted for the fixed D50 nuisance matrix, among respondents with that field observed"
            and value["interpretation"]
            == "descriptive conditional co-movement, not a unique, causal, or independent field contribution"
            and value["uncertainty"]
            == "1000 shared full-roster PSU-within-stratum m-minus-one bootstrap draws with 95 percent max-standardized-deviation simultaneous intervals across estimable source fields"
            and value["multiplicity_family"]
            == "all 21 NHANES source fields in bran_nhanes_joint_labs_v1.FIELDS order, with source-unit and context exclusions fixed before characterization estimates"
            and value["temporal_scope"]
            == "cross-sectional NHANES cycle E; cycle E DPQ040 is not the profile outcome or a field-selection input; D50 companion symptoms and complete-DPQ eligibility remain inherited"
            and value["exposure_scope"]
            == "source-adapter canonical units; CBC and BIOPRO measures are examination-cycle observations, not proven same-day physiology"
            and value["score_scope"]
            == "original D50 discovery readouts and score replayed unchanged; no alternate readout or target-based field selection"
            and type(value["profiles"]) is list
            and len(value["profiles"]) == len(FIELD_NAMES)
            and all(type(value.get(flag)) is bool and value[flag] is False
                    for flag in FLAGS))
    for name, profile in zip(FIELD_NAMES, value["profiles"]):
        require(type(profile) is dict and set(profile) == {
            "field", "status", "reason", "canonical_index",
            "admitted_column_index", "unit",
            "discovery_support_floor20", "effect_support_floor20",
            "discovery_weighted_sd", "score_units_per_native_unit",
            "score_units_per_discovery_field_sd", "native_unit_ci95",
            "discovery_sd_ci95"}
            and profile["field"] == name
            and profile["canonical_index"] == FIELD_INDEX[FIELD_NAMES.index(name)]
            and profile["admitted_column_index"] == FIELD_COLUMN[FIELD_NAMES.index(name)]
            and profile["unit"] == _field_unit(name)
            and profile["status"] in ("supported", "unsupported")
            and (profile["reason"] is None
                 or profile["reason"] in UNSUPPORTED_REASONS))
        for key in ("discovery_support_floor20", "effect_support_floor20"):
            item = profile[key]
            require(item is None or (type(item) is int and item >= MIN_FIELD_SUPPORT
                                     and item % 20 == 0))
        if profile["status"] == "supported":
            require(profile["reason"] is None
                    and type(profile["discovery_weighted_sd"]) is float
                    and math.isfinite(profile["discovery_weighted_sd"])
                    and profile["discovery_weighted_sd"] > 0
                    and type(profile["score_units_per_native_unit"]) is float
                    and math.isfinite(profile["score_units_per_native_unit"])
                    and type(profile["score_units_per_discovery_field_sd"]) is float
                    and math.isfinite(profile["score_units_per_discovery_field_sd"])
                    and math.isclose(
                        profile["score_units_per_native_unit"]
                        * profile["discovery_weighted_sd"],
                        profile["score_units_per_discovery_field_sd"],
                        rel_tol=1e-8, abs_tol=1e-10)
                    and type(profile["native_unit_ci95"]) is list
                    and type(profile["discovery_sd_ci95"]) is list
                    and all(len(interval) == 2
                            and all(type(x) is float and math.isfinite(x)
                                    for x in interval)
                            and interval[0] <= interval[1]
                            for interval in (profile["native_unit_ci95"],
                                             profile["discovery_sd_ci95"]))
                    and profile["native_unit_ci95"][0]
                    <= profile["score_units_per_native_unit"]
                    <= profile["native_unit_ci95"][1]
                    and profile["discovery_sd_ci95"][0]
                    <= profile["score_units_per_discovery_field_sd"]
                    <= profile["discovery_sd_ci95"][1]
                    and profile["discovery_support_floor20"] is not None
                    and profile["effect_support_floor20"] is not None)
        else:
            require(profile["reason"] in UNSUPPORTED_REASONS
                    and profile["discovery_weighted_sd"] is None
                    and profile["score_units_per_native_unit"] is None
                    and profile["score_units_per_discovery_field_sd"] is None
                    and profile["native_unit_ci95"] is None
                    and profile["discovery_sd_ci95"] is None)
    if value["status"] == "supported":
        require(value["reason"] is None
                and any(p["status"] == "supported" for p in value["profiles"])
                and type(value.get("valid_bootstrap_draws_floor100")) is int
                and value["valid_bootstrap_draws_floor100"] >= 900
                and value["valid_bootstrap_draws_floor100"] <= DRAW_COUNT
                and value["valid_bootstrap_draws_floor100"] % 100 == 0)
    else:
        require(value["reason"] in ("no_estimable_fields", "bootstrap_validity",
                                     "bootstrap_scale")
                and not any(p["status"] == "supported"
                            for p in value["profiles"])
                and "valid_bootstrap_draws_floor100" not in value)
