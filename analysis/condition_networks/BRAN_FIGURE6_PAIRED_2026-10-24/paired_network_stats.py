"""Paired contrast summaries for the Figure 6 condition network.

Inputs are in-memory cosine arrays from the upstream run. Outputs contain only
aggregate estimates and condition labels. This module does no I/O or logging.
"""
from __future__ import annotations

import numpy as np


ERROR = "paired_network_input_or_result_invalid"
ROUTES = ("both", "clinical", "retinal")
N_CONDITIONS = 26
N_PAIRS = 325
BOOTSTRAP_DRAWS = 1000
MIN_VALID = 900
INTERVAL_LEVEL = 0.95
PAIR_INDICES = tuple((i, j) for i in range(N_CONDITIONS)
                     for j in range(i + 1, N_CONDITIONS))


def _require(ok):
    if not ok:
        raise ValueError(ERROR)


def _validate(point, bootstrap, pair_indices, endpoint_names):
    _require(type(point) is np.ndarray and point.dtype == np.float64
             and point.shape == (len(ROUTES), N_PAIRS))
    _require(type(bootstrap) is np.ndarray and bootstrap.dtype == np.float64
             and bootstrap.shape == (BOOTSTRAP_DRAWS, len(ROUTES), N_PAIRS))
    _require(not np.isinf(point).any() and not np.isinf(bootstrap).any())
    _require(type(pair_indices) in (tuple, list) and len(pair_indices) == N_PAIRS)
    for supplied, expected in zip(pair_indices, PAIR_INDICES):
        _require(type(supplied) in (tuple, list) and len(supplied) == 2
                 and all(type(x) is int for x in supplied)
                 and tuple(supplied) == expected)
    _require(type(endpoint_names) in (tuple, list)
             and len(endpoint_names) == N_CONDITIONS
             and all(type(s) is str and s and len(s) <= 120 and s.isprintable()
                     for s in endpoint_names)
             and len(set(endpoint_names)) == N_CONDITIONS)


def _finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def _summarize(point, bootstrap, pair_indices, endpoint_names):
    _validate(point, bootstrap, pair_indices, endpoint_names)
    point_supported = np.isfinite(point[0]) & np.isfinite(point[1])
    joint_valid = np.isfinite(bootstrap[:, 0]) & np.isfinite(bootstrap[:, 1])
    with np.errstate(over="ignore", invalid="ignore"):
        delta = point[0] - point[1]
        draw_delta = bootstrap[:, 0] - bootstrap[:, 1]
    _require(np.isfinite(delta[point_supported]).all()
             and np.isfinite(draw_delta[joint_valid]).all())

    valid_counts = joint_valid.sum(axis=0)
    candidate_slots = np.flatnonzero(point_supported)
    marginal_se = np.full(N_PAIRS, np.nan, dtype=np.float64)
    pairs = []
    for slot, (left, right) in enumerate(PAIR_INDICES):
        supported = bool(point_supported[slot])
        record = {
            "slot": slot,
            "condition_indices": [left, right],
            "conditions": [endpoint_names[left], endpoint_names[right]],
            "cosines": {route: _finite_or_none(point[r, slot])
                        for r, route in enumerate(ROUTES)},
            "support_status": "supported" if supported else "unsupported_point",
            "paired_status": "insufficient_paired_draws" if supported else "unsupported_point",
            "paired_valid_draws": int(valid_counts[slot]) if supported else None,
            "delta": float(delta[slot]) if supported else None,
            "paired_percentile95_ci": None,
            "paired_bootstrap_se": None,
            "simultaneous95_ci": None,
            "adjusted_bootstrap_tail": None,
            "direction": "unresolved",
        }
        if supported and valid_counts[slot] >= MIN_VALID:
            values = draw_delta[joint_valid[:, slot], slot]
            # Exact constancy must not acquire a small artificial SE through
            # floating point mean subtraction inside the variance routine.
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                se = (0.0 if np.all(values == values[0])
                      else float(np.std(values, ddof=1)))
                bounds = np.quantile(values, (0.025, 0.975), method="linear")
            _require(np.isfinite(bounds).all())
            marginal_se[slot] = se
            record["paired_status"] = "available"
            record["paired_percentile95_ci"] = [float(bounds[0]), float(bounds[1])]
            record["paired_bootstrap_se"] = _finite_or_none(se)
        pairs.append(record)

    family = {
        "status": "unavailable_no_supported_pairs",
        "family_slots": N_PAIRS,
        "point_evaluable_pairs": int(len(candidate_slots)),
        "descriptive_pairs": sum(p["paired_status"] == "available" for p in pairs),
        "complete_valid_draws": 0,
        "critical_value": None,
        "interval_level": INTERVAL_LEVEL,
        "increased_pairs": 0,
        "decreased_pairs": 0,
    }
    if len(candidate_slots):
        # Candidate membership is determined by the finite point contrasts.
        # Dropping a candidate with failed draws or SE would change the family.
        complete = np.all(joint_valid[:, candidate_slots], axis=1)
        complete_count = int(complete.sum())
        family["complete_valid_draws"] = complete_count
        if complete_count < MIN_VALID:
            family["status"] = "unavailable_incomplete_bootstrap_family"
        elif (not np.isfinite(marginal_se[candidate_slots]).all()
              or not (marginal_se[candidate_slots] > 0).all()):
            family["status"] = "unavailable_degenerate_standard_error"
        else:
            scales = marginal_se[candidate_slots]
            point_delta = delta[candidate_slots]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                complete_delta = draw_delta[complete][:, candidate_slots]
                max_error = np.max(np.abs((complete_delta - point_delta) / scales), axis=1)
                observed = np.abs(point_delta / scales)
                critical = float(np.quantile(max_error, INTERVAL_LEVEL, method="higher"))
                lower = point_delta - critical * scales
                upper = point_delta + critical * scales
            if not (np.isfinite(max_error).all() and np.isfinite(observed).all()
                    and np.isfinite(critical) and np.isfinite(lower).all()
                    and np.isfinite(upper).all()):
                family["status"] = "unavailable_numerical_calibration"
            else:
                family["status"] = "available"
                family["critical_value"] = critical
                for offset, slot in enumerate(candidate_slots):
                    record = pairs[int(slot)]
                    tail = float((1 + np.count_nonzero(max_error >= observed[offset]))
                                 / (complete_count + 1))
                    record["simultaneous95_ci"] = [float(lower[offset]), float(upper[offset])]
                    record["adjusted_bootstrap_tail"] = tail
                    if lower[offset] > 0.0 and tail <= 0.05:
                        record["direction"] = "increased"
                        family["increased_pairs"] += 1
                    elif upper[offset] < 0.0 and tail <= 0.05:
                        record["direction"] = "decreased"
                        family["decreased_pairs"] += 1

    return {
        "schema": "bran-figure6-paired-network-summary-v1",
        "endpoint_names": list(endpoint_names),
        "routes": list(ROUTES),
        "contrast": {"numerator": "both", "reference": "clinical", "label": "both_minus_clinical"},
        "declarations": {
            "analysis_frame": "retained_R7_fold0",
            "upstream_analysis_release": "BRAN_FIGURE_REVISION_2026-10-21_V2",
            "upstream_support_mask_required": True,
            "upstream_minimum_population": 100,
            "upstream_minimum_cases_and_noncases": 20,
            "support_counts_reverified_here": False,
            "paired_route_draws_required": True,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "minimum_valid_draws": MIN_VALID,
            "single_primary_contrast_family_slots": N_PAIRS,
            "family_inference_applies_to": "all_finite_upstream_supported_point_contrasts",
            "unsupported_slots_retained": True,
            "family_subset_rescue_permitted": False,
            "family_method": "maximum_absolute_centered_bootstrap_error_with_fixed_marginal_se",
            "marginal_se_method": "paired_valid_draw_standard_deviation_ddof_1",
            "pairwise_ci_method": "paired_percentile_0.025_0.975_linear",
            "family_critical_method": "empirical_0.95_quantile_higher",
            "adjusted_tail_method": "one_plus_maximum_exceedance_count_divided_by_complete_draws_plus_one",
            "direction_rule": "simultaneous_interval_strictly_excludes_zero_and_adjusted_tail_at_most_0.05",
            "fully_studentized_bootstrap": False,
            "exact_randomization_p_values": False,
            "finite_sample_fwer_guarantee": False,
            "simultaneous_bounds_clipped": False,
            "conditional_on_fixed_encoder": True,
            "encoder_refitted": False,
            "encoder_training_uncertainty_included": False,
            "model_selection_uncertainty_included": False,
            "population": "AI_READI_exposed_development_including_encoder_training_people",
            "held_out_validation": False,
            "post_result_developmental_follow_up": True,
            "confirmatory_discovery": False,
            "graph_edge_selection_used_for_inference": False,
            "patient_level_output_emitted": False,
            "bootstrap_draw_output_emitted": False,
        },
        "family": family,
        "pairs": pairs,
    }


def summarize(point, bootstrap, pair_indices, endpoint_names):
    """Return JSON safe aggregate summaries without mutating the inputs.

    Arrays must be float64 with fixed route and pair order. Upstream support
    failures must already be masked by NaN. Support counts cannot be checked
    through this interface. Every exception has a fixed message with no data.
    """
    try:
        return _summarize(point, bootstrap, pair_indices, endpoint_names)
    except Exception:
        raise ValueError(ERROR) from None
