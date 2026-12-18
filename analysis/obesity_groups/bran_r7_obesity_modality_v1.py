"""R7 obesity route-comparison kernel.

This module accepts caller-provided states and covariates only. It performs no
file, model-checkpoint, identifier, or plotting I/O. Prepared instances retain
patient-derived arrays privately and cannot be pickled. Public summaries use
fixed aggregate schemas with small-cell suppression.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # Small-K exhaustive fallback supports synthetic-only environments.
    linear_sum_assignment = None
try:
    import bran_umap_kmeans_kernel_v1 as _umap
except ModuleNotFoundError:  # Allow schema and synthetic tests without model dependencies.
    _umap = None


ROUTES = ("blood", "retinal", "combined")
CONTEXT_NAMES = ("age", "bmi", "hba1c", "clinical_availability_fraction")
STATE_CONTRACT = "shared_age_all_routes_33_canonical_blood_slots_no_BMI_or_vitals_in_state"
K = 3
STATE_WIDTH = 192
MIN_ROWS = {"discovery": 80, "characterization": 40, "evaluation": 40}
MIN_GROUP = 20
STABILITY_REPLICATES = 20
MIN_STABILITY_SUCCESSES = 18
MIN_STABILITY_MEDIAN = 0.75
MIN_STABILITY_Q025 = 0.50
BOOTSTRAP_REPLICATES = 1000
MIN_BOOTSTRAP_SUCCESSES = 900
BOOTSTRAP_SEED = 106122
CHECKPOINT_SHA256 = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"


class InputError(ValueError):
    """Raised when caller-provided arrays are invalid."""


@dataclass(repr=False, frozen=True)
class Prepared:
    """Private prepared analysis. Never serialize or expose its attributes."""

    _route_labels: Mapping[str, np.ndarray]
    _route_status: Mapping[str, str]
    _route_stability: Mapping[str, Any]
    _route_support: Mapping[str, Any]
    _crosswalks: Mapping[str, Mapping[int, int] | None]
    _target_combined: int | None
    _target_route: Mapping[str, int | None]
    _folds: np.ndarray
    _context_raw: np.ndarray
    _context_design: np.ndarray
    _context_terms: tuple[str, ...]
    _characterization_y: np.ndarray
    _original_indices: np.ndarray
    _original_n: int
    _original_folds: np.ndarray
    _checkpoint_sha256: str
    _structural_status: str

    def __repr__(self) -> str:
        return "<Prepared R7 obesity modality analysis, private>"

    def __reduce__(self) -> Any:
        raise TypeError("prepared_patient_derived_state_is_not_serializable")


def prepare(
    states: Mapping[str, Any],
    folds: Any,
    eligible: Any,
    context: Any,
    characterization_y: Any,
    *,
    checkpoint_sha256: str,
    context_names: Sequence[str] = CONTEXT_NAMES,
) -> Prepared:
    """Fit fixed K=3 route partitions and lock the target before fold-4 outcomes.

    `states` must contain aligned N by 192 arrays from one caller-pinned R7
    fold-4 checkpoint. Each route uses shared age, with the 33 canonical blood
    slots in the blood route and no BMI or vital signs in any route state.
    `eligible` must already
    define the obesity cohort with all three route states and all four context
    fields observed. `characterization_y` may be finite only on fold 3. It is
    used only to select the combined-route target group. No evaluation outcome
    is accepted by this function.
    """
    if not isinstance(states, Mapping) or set(states) != set(ROUTES):
        raise InputError("states_must_have_exact_blood_retinal_combined_routes")
    if (not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in checkpoint_sha256)):
        raise InputError("checkpoint_sha256_must_be_64_lowercase_hex_characters")
    fold = _integer_vector(folds, "folds")
    n = len(fold)
    eligible_mask = _boolean_vector(eligible, "eligible", n)
    if not np.isin(fold, (0, 1, 2, 3, 4)).all():
        raise InputError("folds_must_be_0_through_4")
    y_char_full = _float_vector(characterization_y, "characterization_y", n)
    if np.isinf(y_char_full).any() or np.isfinite(y_char_full[fold != 3]).any():
        raise InputError("characterization_outcome_must_be_finite_only_on_fold_3")
    names = tuple(context_names)
    if len(names) != len(CONTEXT_NAMES) or set(names) != set(CONTEXT_NAMES):
        raise InputError("context_names_must_match_fixed_schema")
    context_full = np.asarray(context, dtype=float)
    if context_full.shape != (n, len(CONTEXT_NAMES)):
        raise InputError("context_shape_mismatch")
    if not np.isfinite(context_full[eligible_mask]).all():
        raise InputError("eligible_context_must_be_finite")
    context_full = context_full[:, [names.index(name) for name in CONTEXT_NAMES]]
    if np.any(context_full[eligible_mask, _context_index("bmi")] <= 0) or np.any(
            context_full[eligible_mask, _context_index("hba1c")] <= 0):
        raise InputError("eligible_bmi_and_hba1c_must_be_positive")
    if checkpoint_sha256 != CHECKPOINT_SHA256:
        raise InputError("checkpoint_sha256_does_not_match_frozen_r7_contract")

    idx = np.flatnonzero(eligible_mask)
    fold_e = fold[idx].copy()
    y_char = y_char_full[idx].copy()
    context_e = context_full[idx].copy()
    route_states: dict[str, np.ndarray] = {}
    for route in ROUTES:
        arr = np.asarray(states[route], dtype=float)
        if arr.shape != (n, STATE_WIDTH):
            raise InputError(f"{route}_states_must_be_N_by_192")
        if not np.isfinite(arr[idx]).all():
            raise InputError(f"eligible_{route}_states_must_be_finite")
        route_states[route] = arr[idx].copy()

    role_masks = {
        "discovery": np.isin(fold_e, (0, 1, 2)),
        "characterization": fold_e == 3,
        "evaluation": fold_e == 4,
    }
    row_support = {role: int(mask.sum()) >= MIN_ROWS[role]
                   for role, mask in role_masks.items()}

    context_design, context_terms = _build_context_design(context_e, role_masks["discovery"], names)
    route_labels: dict[str, np.ndarray] = {}
    route_status: dict[str, str] = {}
    route_stability: dict[str, Any] = {}
    route_support: dict[str, Any] = {}
    for route in ROUTES:
        if not all(row_support.values()):
            route_labels[route] = _readonly(np.full(len(idx), -1, dtype=int))
            route_status[route] = "unsupported_cohort_rows"
            route_stability[route] = {"status": "not_run"}
            route_support[route] = _support_report(role_masks, None)
            continue
        if _umap is None:
            raise RuntimeError("fixed_umap_kmeans_kernel_dependencies_unavailable")
        result = _umap.evaluate(
            route_states[route][role_masks["discovery"]],
            route_states[route][role_masks["characterization"]],
            route_states[route][role_masks["evaluation"]], K)
        report = _umap.summarize(result)
        route_support[route] = _support_report(role_masks, report)
        if (report["status"] != "supported" or not result.can_predict
                or not all(route_support[route]["all_groups_at_least_20"].values())):
            route_status[route] = "unsupported_structure"
            route_labels[route] = _readonly(np.full(len(idx), -1, dtype=int))
            route_stability[route] = {"status": "not_available"}
            continue
        labels = np.full(len(idx), -1, dtype=int)
        for role in ("discovery", "characterization", "evaluation"):
            labels[role_masks[role]] = result.predict(route_states[route][role_masks[role]])
        if np.any(labels < 0):
            raise InputError("internal_route_label_assignment_incomplete")
        route_labels[route] = _readonly(labels)
        ari = report["ari_quantiles"]
        boot = report["bootstrap_stats"]
        stable = bool(
            boot is not None
            and boot["successful_bootstraps"] >= MIN_STABILITY_SUCCESSES
            and _ari_gate(ari.get("validation"))
            and _ari_gate(ari.get("replication")))
        route_stability[route] = {
            "status": "stable" if stable else "stability_gate_failed",
            "successful_bootstraps": (boot["successful_bootstraps"] if boot else 0),
            "required_successful_bootstraps": MIN_STABILITY_SUCCESSES,
            "characterization_ari": _safe_ari(ari.get("validation")),
            "evaluation_ari": _safe_ari(ari.get("replication")),
            "median_minimum": MIN_STABILITY_MEDIAN,
            "q025_minimum": MIN_STABILITY_Q025,
        }
        route_status[route] = "supported"

    crosswalks: dict[str, Mapping[int, int] | None] = {"combined": {0: 0, 1: 1, 2: 2}}
    combined_labels = route_labels["combined"]
    combined_ready = route_status["combined"] == "supported"
    for route in ("blood", "retinal"):
        if combined_ready and route_status[route] == "supported":
            crosswalks[route] = _align_to_combined(
                combined_labels[role_masks["discovery"]],
                route_labels[route][role_masks["discovery"]])
        else:
            crosswalks[route] = None

    target_combined: int | None = None
    target_route: dict[str, int | None] = {route: None for route in ROUTES}
    structural_status = "supported"
    if not combined_ready:
        structural_status = route_status["combined"]
    else:
        char_mask = role_masks["characterization"]
        means = []
        char_group_support = []
        for group in range(K):
            vals = y_char[char_mask & (combined_labels == group)]
            vals = vals[np.isfinite(vals)]
            char_group_support.append(len(vals))
            if len(vals):
                means.append((float(np.mean(vals)), group))
        if any(n < MIN_GROUP for n in char_group_support):
            structural_status = "unsupported_characterization_group_support"
        elif not means:
            structural_status = "unsupported_characterization_outcome"
        else:
            target_combined = min(means, key=lambda pair: (-pair[0], pair[1]))[1]
            target_route["combined"] = target_combined
            for route in ("blood", "retinal"):
                cw = crosswalks[route]
                if cw is not None:
                    # Crosswalk maps reference combined labels to route labels.
                    target_route[route] = cw[target_combined]
            for route in ROUTES:
                target_label = target_route[route]
                if target_label is None:
                    continue
                observed = role_masks["characterization"] & np.isfinite(y_char)
                group_n = int(np.sum(observed & (route_labels[route] == target_label)))
                comp_n = int(np.sum(observed & (route_labels[route] != target_label)))
                if group_n < MIN_GROUP or comp_n < MIN_GROUP:
                    target_route[route] = None
    return Prepared(
        _route_labels=_frozen_mapping({k: _readonly(v) for k, v in route_labels.items()}),
        _route_status=_frozen_mapping(route_status),
        _route_stability=_frozen_mapping(route_stability),
        _route_support=_frozen_mapping(route_support),
        _crosswalks=_frozen_mapping({k: None if v is None else _frozen_mapping(v)
                                     for k, v in crosswalks.items()}),
        _target_combined=target_combined,
        _target_route=_frozen_mapping(target_route),
        _folds=_readonly(fold_e),
        _context_raw=_readonly(context_e),
        _context_design=_readonly(context_design),
        _context_terms=tuple(context_terms),
        _characterization_y=_readonly(y_char),
        _original_indices=_readonly(idx),
        _original_n=n,
        _original_folds=_readonly(fold),
        _checkpoint_sha256=checkpoint_sha256,
        _structural_status=structural_status)


def summarize_structure(prepared: Prepared) -> dict[str, Any]:
    """Return only structure, support and fold-3 profiles, after suppression."""
    _check_prepared(prepared)
    profiles = _profiles(prepared, role="characterization", y=prepared._characterization_y)
    report = {
        "schema": "bran-r7-obesity-modality-structure-v1",
        "status": prepared._structural_status,
        "checkpoint_sha256": prepared._checkpoint_sha256,
        "state_contract": STATE_CONTRACT,
        "k": K,
        "routes": {route: {
            "status": prepared._route_status[route],
            "support": prepared._route_support[route],
            "stability": prepared._route_stability[route],
            "combined_label_to_route_label": _plain_crosswalk(prepared._crosswalks[route]),
            "target_label": prepared._target_route[route],
            "profiles": profiles[route],
        } for route in ROUTES},
        "target_combined_label": prepared._target_combined,
        "membership": _membership_summary(prepared, role="characterization"),
        "context_terms": list(prepared._context_terms),
        "heldout_outcomes_used": False,
    }
    if not validate_structure_summary(report):
        raise InputError("invalid_structure_summary")
    return report


def analyze(prepared: Prepared, test_y: Any) -> dict[str, Any]:
    """Evaluate the fixed target once on fold 4 with a paired route bootstrap."""
    _check_prepared(prepared)
    y_full = _float_vector(test_y, "test_y", prepared._original_n)
    y = y_full[prepared._original_indices]
    if np.isinf(y_full).any() or np.isfinite(y_full[prepared._original_folds != 4]).any():
        raise InputError("test_outcome_must_be_finite_only_on_fold_4")

    if prepared._structural_status != "supported":
        return _empty_analysis(prepared, prepared._structural_status)
    evaluation = prepared._folds == 4
    observed = evaluation & np.isfinite(y)
    if not observed.any():
        return _unsupported_analysis(prepared, "unsupported_evaluation_outcome")
    groups = {r: prepared._route_labels[r] for r in ROUTES}
    target = prepared._target_route
    for route in ROUTES:
        if prepared._route_status[route] != "supported" or target[route] is None:
            continue
        h = observed & (groups[route] == target[route])
        comp = observed & (groups[route] != target[route])
        if int(h.sum()) < MIN_GROUP or int(comp.sum()) < MIN_GROUP:
            continue
    if len(prepared._context_design) != len(y):
        return _unsupported_analysis(prepared, "unsupported_context_alignment")

    row_indices = np.flatnonzero(observed)
    y_obs = y[row_indices]
    context = prepared._context_design[row_indices]
    route_h = {r: (groups[r][row_indices] == target[r]).astype(float) for r in ROUTES}
    route_eligible = {}
    for route in ROUTES:
        h_n = int(np.sum(route_h[route])) if target[route] is not None else 0
        route_eligible[route] = bool(
            prepared._route_status[route] == "supported" and target[route] is not None
            and h_n >= MIN_GROUP and len(row_indices) - h_n >= MIN_GROUP)
    estimates: dict[str, float | None] = {}
    for route in ROUTES:
        if not route_eligible[route]:
            estimates[route] = None
        else:
            estimates[route] = _ols_target_beta(y_obs, context, route_h[route])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap: dict[str, list[float]] = {key: [] for key in
        (*ROUTES, "combined_minus_blood", "combined_minus_retinal")}
    pair_routes = {"combined_minus_blood": ("combined", "blood"),
                   "combined_minus_retinal": ("combined", "retinal")}
    active = {r for r in ROUTES if estimates[r] is not None}
    active.update(k for k, (a, b) in pair_routes.items()
                  if estimates[a] is not None and estimates[b] is not None)
    common_successes = 0
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = rng.integers(0, len(row_indices), size=len(row_indices))
        draw = {}
        valid = True
        for route in ROUTES:
            if route not in active:
                continue
            value = _ols_target_beta(y_obs[sample], context[sample], route_h[route][sample])
            if value is None:
                valid = False
                break
            draw[route] = value
        if not valid:
            continue
        common_successes += 1
        for route in ROUTES:
            if route in active:
                bootstrap[route].append(draw[route])
        for key, (a, b) in pair_routes.items():
            if key in active:
                bootstrap[key].append(draw[a] - draw[b])
    if common_successes < MIN_BOOTSTRAP_SUCCESSES:
        return _empty_analysis(prepared, "unsupported_common_bootstrap_support",
                               common_bootstrap_successes=common_successes)

    observed_values: dict[str, float | None] = dict(estimates)
    for key, (a, b) in pair_routes.items():
        observed_values[key] = (estimates[a] - estimates[b]
                                if estimates[a] is not None and estimates[b] is not None else None)
    p_raw = {key: (_bootstrap_tail_p(bootstrap[key], float(value))
                   if key in active and value is not None else 1.0)
             for key, value in observed_values.items()}
    p_holm = _holm_adjust(p_raw)
    report = {
        "schema": "bran-r7-obesity-modality-analysis-v1",
        "status": "supported",
        "checkpoint_sha256": prepared._checkpoint_sha256,
        "target_combined_label": prepared._target_combined,
        "membership": _membership_summary(prepared, role="evaluation", outcome_mask=observed),
        "evaluation_n": "40+",
        "common_bootstrap_successes": common_successes,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "inference": "paired_participant_bootstrap_conditional_on_fixed_routes_and_groups",
        "interpretation": "exploratory_fixed_partition_association_no_stable_subtype_claim",
        "estimates": {key: (_estimate_record(float(observed_values[key]), bootstrap[key], p_raw[key], p_holm[key])
                            if observed_values[key] is not None and key in active
                            else _unsupported_estimate(p_holm[key]))
                      for key in ("blood", "retinal", "combined",
                                  "combined_minus_blood", "combined_minus_retinal")},
        "multiplicity": {
            "family_size": 5,
            "members": ["blood", "retinal", "combined", "combined_minus_blood", "combined_minus_retinal"],
            "holm_applied_to_bootstrap_tail_p": True,
            "marginal_interval_level": 0.95,
            "bonferroni_interval_level": 0.99,
        },
        "profiles": _profiles(prepared, role="evaluation", y=y),
        "heldout_outcomes_used": True,
    }
    if not validate_analysis_report(report):
        raise InputError("invalid_analysis_report")
    return report


def validate_structure_summary(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {
            "schema", "status", "checkpoint_sha256", "state_contract", "k",
            "routes", "target_combined_label", "membership", "context_terms", "heldout_outcomes_used"}:
        return False
    if value["schema"] != "bran-r7-obesity-modality-structure-v1" or value["k"] != K:
        return False
    if not _valid_hash(value["checkpoint_sha256"]) or value["state_contract"] != STATE_CONTRACT:
        return False
    if value["heldout_outcomes_used"] is not False or set(value["routes"]) != set(ROUTES):
        return False
    for route in ROUTES:
        item = value["routes"][route]
        if not isinstance(item, dict) or set(item) != {
                "status", "support", "stability", "combined_label_to_route_label",
                "target_label", "profiles"}:
            return False
        if not _validate_support(item["support"]):
            return False
        if not _validate_stability(item["stability"]):
            return False
        if not _validate_route_profiles(item["profiles"]):
            return False
        cw = item["combined_label_to_route_label"]
        if cw is not None and (set(cw) != {"0", "1", "2"}
                               or sorted(cw.values()) != [0, 1, 2]):
            return False
        target_label = item["target_label"]
        if target_label is not None and (type(target_label) is not int or not 0 <= target_label < K):
            return False
    h = value["target_combined_label"]
    if h is not None and (type(h) is not int or not 0 <= h < K):
        return False
    if not _validate_membership(value["membership"]):
        return False
    return isinstance(value["context_terms"], list) and all(type(x) is str for x in value["context_terms"])


def validate_analysis_report(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {
            "schema", "status", "checkpoint_sha256", "target_combined_label", "evaluation_n",
            "common_bootstrap_successes", "bootstrap_replicates", "inference", "membership",
            "interpretation", "estimates", "multiplicity", "profiles", "heldout_outcomes_used"}:
        return False
    if value["schema"] != "bran-r7-obesity-modality-analysis-v1":
        return False
    if not _valid_hash(value["checkpoint_sha256"]):
        return False
    if value["status"] != "supported":
        return _validate_unsupported_analysis(value)
    if value["interpretation"] != "exploratory_fixed_partition_association_no_stable_subtype_claim":
        return False
    if (value["heldout_outcomes_used"] is not True
            or value["evaluation_n"] != "40+"
            or type(value["common_bootstrap_successes"]) is not int
            or value["common_bootstrap_successes"] < MIN_BOOTSTRAP_SUCCESSES
            or type(value["bootstrap_replicates"]) is not int
            or value["bootstrap_replicates"] != BOOTSTRAP_REPLICATES
            or value["inference"] != "paired_participant_bootstrap_conditional_on_fixed_routes_and_groups"):
        return False
    estimates = value["estimates"]
    keys = ("blood", "retinal", "combined", "combined_minus_blood", "combined_minus_retinal")
    if not isinstance(estimates, dict) or set(estimates) != set(keys):
        return False
    if not all(_validate_estimate(estimates[k]) for k in keys):
        return False
    mult = value["multiplicity"]
    if (not isinstance(mult, dict) or set(mult) != {
            "family_size", "members", "holm_applied_to_bootstrap_tail_p",
            "marginal_interval_level", "bonferroni_interval_level"}
            or mult["family_size"] != 5 or mult["members"] != list(keys)
            or mult["holm_applied_to_bootstrap_tail_p"] is not True
            or mult["marginal_interval_level"] != 0.95
            or mult["bonferroni_interval_level"] != 0.99):
        return False
    return _validate_profile_groups(value["profiles"]) and _validate_membership(value["membership"])


def _validate_unsupported_analysis(value: dict[str, Any]) -> bool:
    if value["status"] not in {
            "unsupported_route", "unsupported_cohort_rows", "unsupported_structure",
            "unsupported_characterization_outcome", "unsupported_route_alignment",
            "unsupported_characterization_target_support", "unsupported_characterization_group_support", "unsupported_evaluation_outcome",
            "unsupported_evaluation_target_support", "unsupported_context_alignment",
            "unsupported_rank_failure", "unsupported_common_bootstrap_support",
            "unsupported_stability"}:
        return False
    if value["estimates"] is not None:
        return False
    if value["multiplicity"] is not None:
        return False
    if value["common_bootstrap_successes"] is not None and (
            type(value["common_bootstrap_successes"]) is not int
            or value["common_bootstrap_successes"] < 0):
        return False
    return (value.get("heldout_outcomes_used") is False
            and value.get("evaluation_n") is None
            and value.get("interpretation") == "exploratory_fixed_partition_association_no_stable_subtype_claim"
            and _validate_membership(value.get("membership")))


def _unsupported_analysis(prepared: Prepared, status: str,
                          common_bootstrap_successes: int | None = None) -> dict[str, Any]:
    return {
        "schema": "bran-r7-obesity-modality-analysis-v1",
        "status": status,
        "checkpoint_sha256": prepared._checkpoint_sha256,
        "target_combined_label": prepared._target_combined,
        "membership": _membership_summary(prepared, role="evaluation"),
        "evaluation_n": None,
        "common_bootstrap_successes": common_bootstrap_successes,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "inference": "paired_participant_bootstrap_conditional_on_fixed_routes_and_groups",
        "interpretation": "exploratory_fixed_partition_association_no_stable_subtype_claim",
        "estimates": None,
        "multiplicity": None,
        "profiles": {},
        "heldout_outcomes_used": False,
    }


def _empty_analysis(prepared: Prepared, status: str,
                    common_bootstrap_successes: int | None = None) -> dict[str, Any]:
    report = _unsupported_analysis(prepared, status, common_bootstrap_successes)
    if not validate_analysis_report(report):
        raise InputError("invalid_unsupported_analysis_report")
    return report


def _profiles(prepared: Prepared, *, role: str, y: np.ndarray) -> dict[str, Any]:
    mask_role = {"characterization": prepared._folds == 3,
                 "evaluation": prepared._folds == 4}[role]
    result: dict[str, Any] = {}
    for route in ROUTES:
        cw = prepared._crosswalks[route]
        route_result: dict[str, Any] = {}
        if cw is None or prepared._route_status[route] != "supported":
            result[route] = {"status": "unsupported", "groups": {}}
            continue
        groups: dict[str, Any] = {}
        for ref_group in range(K):
            source_group = cw[ref_group]
            mask = mask_role & (prepared._route_labels[route] == source_group)
            n_context = int(mask.sum())
            item: dict[str, Any] = {
                "age": _mean_cell(prepared._context_raw[mask, _context_index("age")]),
                "bmi": _mean_cell(prepared._context_raw[mask, _context_index("bmi")]),
                "hba1c": _mean_cell(prepared._context_raw[mask, _context_index("hba1c")]),
                "raw_cgm": _mean_cell(y[mask]),
            }
            item["support"] = "supported" if n_context >= MIN_GROUP else "suppressed_below_20"
            groups[str(ref_group)] = item
        route_result["status"] = "supported"
        route_result["groups"] = groups
        result[route] = route_result
    return result


def _membership_summary(prepared: Prepared, *, role: str,
                        outcome_mask: np.ndarray | None = None) -> dict[str, Any]:
    role_mask = {"discovery": np.isin(prepared._folds, (0, 1, 2)),
                 "characterization": prepared._folds == 3,
                 "evaluation": prepared._folds == 4}[role]
    if outcome_mask is not None:
        role_mask = role_mask & outcome_mask
    counts: dict[str, list[int | None]] = {}
    for route in ROUTES:
        counts[route] = [int(np.sum(role_mask & (prepared._route_labels[route] == g)))
                         if prepared._route_status[route] == "supported" else None
                         for g in range(K)]
    overlaps: dict[str, Any] = {}
    for route in ("blood", "retinal"):
        table = []
        for cg in range(K):
            row = []
            for rg in range(K):
                if counts[route][rg] is None:
                    row.append(None)
                else:
                    n = int(np.sum(role_mask & (prepared._route_labels["combined"] == cg)
                                   & (prepared._route_labels[route] == rg)))
                    row.append(n if n >= MIN_GROUP else None)
            table.append(row)
        overlaps[f"combined_vs_{route}"] = table
    denom = int(np.sum(role_mask))
    group_fractions = {}
    for route in ROUTES:
        vals = counts[route]
        # Suppress the entire vector if one group is small, which also prevents
        # totals or complementary values from exposing a hidden group.
        if any(v is None or v < MIN_GROUP for v in vals) or denom == 0:
            group_fractions[route] = {str(g): None for g in range(K)}
        else:
            group_fractions[route] = {str(g): round(float(vals[g] / denom), 3) for g in range(K)}
    overlap_fractions = {}
    for route in ("blood", "retinal"):
        table = overlaps[f"combined_vs_{route}"]
        # Complementary suppression applies to the full table and the related
        # marginals, so no row/column sum can recover a small cell.
        if any(cell is None for row in table for cell in row) or denom == 0:
            overlap_fractions[f"combined_vs_{route}"] = [[None] * K for _ in range(K)]
            group_fractions["combined"] = {str(g): None for g in range(K)}
            group_fractions[route] = {str(g): None for g in range(K)}
        else:
            overlap_fractions[f"combined_vs_{route}"] = [
                [round(float(cell / denom), 3) for cell in row] for row in table]
    return {"role": role, "group_fractions": group_fractions,
            "overlap_fractions": overlap_fractions,
            "small_cells_suppressed_below": MIN_GROUP}


def _validate_membership(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {
            "role", "group_fractions", "overlap_fractions", "small_cells_suppressed_below"}:
        return False
    if value["role"] not in {"characterization", "evaluation"} or value["small_cells_suppressed_below"] != MIN_GROUP:
        return False
    gc = value["group_fractions"]
    if not isinstance(gc, dict) or set(gc) != set(ROUTES):
        return False
    for route in ROUTES:
        if not isinstance(gc[route], dict) or set(gc[route]) != {"0", "1", "2"}:
            return False
        if any(x is not None and (type(x) not in (int, float) or not 0 <= x <= 1)
               for x in gc[route].values()):
            return False
    ov = value["overlap_fractions"]
    if not isinstance(ov, dict) or set(ov) != {"combined_vs_blood", "combined_vs_retinal"}:
        return False
    for matrix in ov.values():
        if (not isinstance(matrix, list) or len(matrix) != K
                or any(not isinstance(row, list) or len(row) != K for row in matrix)
                or any(x is not None and (type(x) not in (int, float) or not 0 <= x <= 1)
                       for row in matrix for x in row)):
            return False
    return True


def _mean_cell(values: Any) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < MIN_GROUP:
        return {"status": "suppressed_below_20"}
    return {"status": "reported", "mean": float(np.mean(x))}


def _validate_profile_groups(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != set(ROUTES):
        return False
    return all(_validate_route_profiles(value[route]) for route in ROUTES)


def _validate_route_profiles(item: Any) -> bool:
    if not isinstance(item, dict) or set(item) != {"status", "groups"}:
        return False
    if item["status"] == "unsupported":
        return item["groups"] == {}
    if item["status"] != "supported" or not isinstance(item["groups"], dict) \
            or set(item["groups"]) != {"0", "1", "2"}:
        return False
    for group in item["groups"].values():
        if not isinstance(group, dict) or set(group) != {"age", "bmi", "hba1c", "raw_cgm", "support"}:
            return False
        if group["support"] not in {"supported", "suppressed_below_20"}:
            return False
        for field in ("age", "bmi", "hba1c", "raw_cgm"):
            cell = group[field]
            if cell == {"status": "suppressed_below_20"}:
                continue
            if (not isinstance(cell, dict) or set(cell) != {"status", "mean"}
                    or cell["status"] != "reported" or type(cell["mean"]) not in (float, int)
                    or not math.isfinite(float(cell["mean"]))):
                return False
    return True


def _validate_estimate(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {
            "status", "estimate", "ci95", "ci99", "bootstrap_tail_p", "holm_p"}:
        return False
    if value["status"] == "unsupported":
        return (value["estimate"] is None and value["ci95"] is None and value["ci99"] is None
                and value["bootstrap_tail_p"] == 1.0
                and type(value["holm_p"]) in (int, float) and 0 <= value["holm_p"] <= 1)
    if value["status"] != "reported":
        return False
    est = value["estimate"]
    if type(est) not in (float, int) or not math.isfinite(float(est)):
        return False
    for key in ("ci95", "ci99"):
        interval = value[key]
        if (not isinstance(interval, list) or len(interval) != 2
                or not all(type(x) in (float, int) and math.isfinite(float(x)) for x in interval)
                or interval[0] > interval[1]):
            return False
    return all(type(value[k]) in (float, int) and 0 <= value[k] <= 1
               for k in ("bootstrap_tail_p", "holm_p"))


def _estimate_record(estimate: float, samples: Sequence[float], p: float, p_adj: float) -> dict[str, Any]:
    a = np.asarray(samples, dtype=float)
    ci95 = np.quantile(a, [.025, .975])
    ci99 = np.quantile(a, [.005, .995])
    return {"status": "reported", "estimate": float(estimate),
            "ci95": [float(ci95[0]), float(ci95[1])],
            "ci99": [float(ci99[0]), float(ci99[1])],
            "bootstrap_tail_p": float(p), "holm_p": float(p_adj)}


def _unsupported_estimate(p_adj: float) -> dict[str, Any]:
    return {"status": "unsupported", "estimate": None, "ci95": None, "ci99": None,
            "bootstrap_tail_p": 1.0, "holm_p": float(p_adj)}


def _ols_target_beta(y: np.ndarray, context: np.ndarray, h: np.ndarray) -> float | None:
    yv = np.asarray(y, dtype=float)
    cv = np.asarray(context, dtype=float)
    hv = np.asarray(h, dtype=float)
    if yv.ndim != 1 or cv.ndim != 2 or hv.shape != yv.shape or cv.shape[0] != len(yv):
        return None
    if not np.isfinite(yv).all() or not np.isfinite(cv).all() or not np.isfinite(hv).all():
        return None
    x = np.column_stack((np.ones(len(yv)), cv, hv))
    if len(yv) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
        return None
    beta, _, rank, _ = np.linalg.lstsq(x, yv, rcond=None)
    if rank != x.shape[1] or not np.isfinite(beta).all():
        return None
    return float(beta[-1])


def _bootstrap_tail_p(samples: Sequence[float], estimate: float) -> float:
    x = np.asarray(samples, dtype=float)
    if not len(x) or not np.isfinite(x).all() or not math.isfinite(estimate):
        raise InputError("invalid_bootstrap_distribution")
    centered = x - estimate
    extreme = int(np.sum(np.abs(centered) >= abs(estimate)))
    return float(min(1.0, (extreme + 1) / (len(x) + 1)))


def _holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    if len(pvalues) != 5 or any(not 0 <= p <= 1 for p in pvalues.values()):
        raise InputError("holm_family_must_contain_five_tests")
    ordered = sorted(pvalues, key=lambda key: (pvalues[key], key))
    adjusted: dict[str, float] = {}
    running = 0.0
    m = len(ordered)
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        adjusted[key] = float(running)
    return adjusted


def _align_to_combined(combined: np.ndarray, candidate: np.ndarray) -> dict[int, int]:
    ref = _labels(combined)
    cand = _labels(candidate)
    if ref.shape != cand.shape or len(ref) == 0:
        raise InputError("label_alignment_input_mismatch")
    table = np.zeros((K, K), dtype=np.int64)
    np.add.at(table, (ref, cand), 1)
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(-table)
        optimum = int(table[rows, cols].sum())
    else:
        optimum = max(sum(int(table[ref_group, candidate_group])
                          for ref_group, candidate_group in enumerate(choice))
                      for choice in permutations(range(K)))
    for candidate_for_reference in permutations(range(K)):
        score = sum(int(table[ref_group, candidate_for_reference[ref_group]])
                    for ref_group in range(K))
        if score == optimum:
            return {ref_group: int(candidate_for_reference[ref_group]) for ref_group in range(K)}
    raise InputError("deterministic_label_alignment_failed")


def _build_context_design(context: np.ndarray, discovery: np.ndarray,
                          names: Sequence[str]) -> tuple[np.ndarray, tuple[str, ...]]:
    if int(np.sum(discovery)) < MIN_ROWS["discovery"]:
        return np.zeros((len(context), 0), dtype=float), ()
    pos = {name: i for i, name in enumerate(names)}
    primitive: dict[str, np.ndarray] = {}
    primitive_stats: dict[str, tuple[float, float]] = {}
    raw_terms = ("age", "bmi", "hba1c", "clinical_availability_fraction")
    for name in raw_terms:
        v = context[:, pos[name]]
        mean = float(np.mean(v[discovery]))
        sd = float(np.std(v[discovery], ddof=0))
        primitive_stats[name] = (mean, sd)
        primitive[name] = np.zeros_like(v) if sd <= 1e-12 else (v - mean) / sd
    candidates: list[tuple[str, np.ndarray]] = [
        ("age", primitive["age"]),
        ("bmi", primitive["bmi"]),
        ("hba1c", primitive["hba1c"]),
        ("age_squared", primitive["age"] ** 2),
        ("bmi_squared", primitive["bmi"] ** 2),
        ("hba1c_squared", primitive["hba1c"] ** 2),
        ("clinical_availability_fraction", primitive["clinical_availability_fraction"]),
    ]
    columns: list[np.ndarray] = []
    terms: list[str] = []
    discovery_matrix = np.ones((int(np.sum(discovery)), 1), dtype=float)
    current_rank = int(np.linalg.matrix_rank(discovery_matrix))
    for name, v in candidates:
        center = float(np.mean(v[discovery]))
        scale = float(np.std(v[discovery], ddof=0))
        if scale <= 1e-12:
            continue
        standardized = (v - center) / scale
        trial = np.column_stack((discovery_matrix, standardized[discovery]))
        next_rank = int(np.linalg.matrix_rank(trial))
        if next_rank <= current_rank:
            continue
        columns.append(standardized)
        terms.append(name)
        discovery_matrix = trial
        current_rank = next_rank
    matrix = np.column_stack(columns) if columns else np.zeros((len(context), 0), dtype=float)
    if not np.isfinite(matrix).all():
        raise InputError("context_design_nonfinite")
    return matrix, tuple(terms)


def _support_report(role_masks: Mapping[str, np.ndarray], summary: dict[str, Any] | None) -> dict[str, Any]:
    totals = {role: int(mask.sum()) for role, mask in role_masks.items()}
    rows = {role: totals[role] >= MIN_ROWS[role] for role in MIN_ROWS}
    groups = {}
    if summary is not None:
        s = summary.get("support", {})
        groups = {
            "discovery": bool(s.get("discovery_each_group_at_least_20", False)),
            "characterization": bool(s.get("validation_each_group_at_least_20", False)),
            "evaluation": bool(s.get("replication_each_group_at_least_20", False)),
        }
    else:
        groups = {role: False for role in role_masks}
    return {"cohort_rows": {role: (totals[role] if totals[role] >= 20 else None)
                             for role in role_masks},
            "cohort_row_support": rows,
            "all_groups_at_least_20": groups}


def _validate_support(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {
            "cohort_rows", "cohort_row_support", "all_groups_at_least_20"}:
        return False
    roles = set(MIN_ROWS)
    for key in ("cohort_rows", "cohort_row_support", "all_groups_at_least_20"):
        if not isinstance(value[key], dict) or set(value[key]) != roles:
            return False
    for role in roles:
        n = value["cohort_rows"][role]
        if n is not None and (type(n) is not int or n < 20):
            return False
        if type(value["cohort_row_support"][role]) is not bool or type(value["all_groups_at_least_20"][role]) is not bool:
            return False
    return True


def _validate_stability(value: Any) -> bool:
    if not isinstance(value, dict) or "status" not in value:
        return False
    if value["status"] in {"not_run", "not_available"}:
        return set(value) == {"status"}
    if set(value) != {"status", "successful_bootstraps", "required_successful_bootstraps",
                      "characterization_ari", "evaluation_ari", "median_minimum", "q025_minimum"}:
        return False
    if value["status"] not in {"stable", "stability_gate_failed"}:
        return False
    if (type(value["successful_bootstraps"]) is not int or value["successful_bootstraps"] < 0
            or value["successful_bootstraps"] > STABILITY_REPLICATES
            or type(value["required_successful_bootstraps"]) is not int
            or value["required_successful_bootstraps"] != MIN_STABILITY_SUCCESSES
            or value["median_minimum"] != MIN_STABILITY_MEDIAN
            or value["q025_minimum"] != MIN_STABILITY_Q025):
        return False
    ari = (value["characterization_ari"], value["evaluation_ari"])
    if any(item is not None and not _validate_ari(item) for item in ari):
        return False
    if value["status"] == "stable":
        return (value["successful_bootstraps"] >= MIN_STABILITY_SUCCESSES
                and all(_ari_gate(item) for item in ari))
    return True


def _validate_ari(value: Any) -> bool:
    return (isinstance(value, dict) and set(value) == {"q025", "q500", "q975"}
            and all(type(x) is float and math.isfinite(x) and -1 <= x <= 1 for x in value.values())
            and value["q025"] <= value["q500"] <= value["q975"])


def _ari_gate(value: Any) -> bool:
    return (_validate_ari(value) and value["q500"] >= MIN_STABILITY_MEDIAN
            and value["q025"] >= MIN_STABILITY_Q025)


def _safe_ari(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict) or not _validate_ari(value):
        return None
    return {k: float(value[k]) for k in ("q025", "q500", "q975")}


def _plain_crosswalk(value: Mapping[int, int] | None) -> dict[str, int] | None:
    return None if value is None else {str(k): int(v) for k, v in value.items()}


def _labels(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.dtype.kind not in "iu" or not np.isin(arr, (0, 1, 2)).all():
        raise InputError("labels_must_be_integer_0_1_2")
    return arr.astype(int, copy=False)


def _integer_vector(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise InputError(f"{name}_must_be_integer_vector")
    return arr.astype(int, copy=True)


def _boolean_vector(value: Any, name: str, n: int) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.shape != (n,) or arr.dtype.kind != "b":
        raise InputError(f"{name}_must_be_boolean_vector")
    return arr.astype(bool, copy=True)


def _float_vector(value: Any, name: str, n: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 1 or arr.shape != (n,):
        raise InputError(f"{name}_must_be_aligned_vector")
    return arr.copy()


def _readonly(value: Any) -> np.ndarray:
    arr = np.asarray(value).copy()
    arr.setflags(write=False)
    return arr


def _frozen_mapping(value: Mapping[Any, Any]) -> Mapping[Any, Any]:
    return MappingProxyType(dict(value))


def _context_index(name: str) -> int:
    return CONTEXT_NAMES.index(name)


def _check_prepared(value: Any) -> None:
    if not isinstance(value, Prepared):
        raise InputError("invalid_prepared_analysis")


def _valid_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


