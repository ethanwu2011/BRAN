"""Array kernel for the Figure 4 clinical-use analysis of low hemoglobin.

The clinical question is whether a retinal photograph can flag low hemoglobin
when no blood count is available. Scores are the held-out hemoglobin values of
the sealed eye_blood_completion run, rebuilt by importing its kernel. This
module does no file, network or console I/O. Functions return in-memory arrays
for the caller or aggregates that pass small-cell checks.

Settings, all in the complete-CBC cohort with visible retinal features
  eye_plus_remaining   context (i)   blood count hidden, retina and remaining measurements visible
  eye_and_age          context (iii) all clinical values hidden, retina and typed age visible
  remaining_no_eye     context (ii)  blood count hidden, retina hidden
  age_only             reference (iv) ridge on the fold typed-age encoding

Every arm except age_only takes its fold-k cuts and risk map from the held-out
scores of the other four folds. Reference (iv) selects the largest ridge
penalty in most folds, so its held-out scores are dominated by fold-specific
intercepts and cuts taken from other folds would flag or skip whole folds. For
age_only the fold-k ridge is replayed exactly and its own training-fold scores
set the fold-k cuts and risk map. Every operating point is checked against its
target and a missed target makes the point non-contrastable.
"""
from __future__ import annotations

import math

import numpy as np

import ebc_kernel as ebc

SCHEMA_AGGREGATE = 'bran-r7-fig4-low-hb-clinical-use-aggregate-v1'
SCHEMA_PROTOCOL = 'bran-r7-fig4-low-hb-clinical-use-protocol-v1'
FLOOR = 20
DRAWS = ebc.DRAWS
MIN_VALID = ebc.MIN_VALID
BOOTSTRAP_SEED = ebc.BOOTSTRAP_SEED
HB = ebc.HB
ADMISSION_MIN_PER_CLASS = 50
RECONCILE_TOLERANCE = 1e-6
DECIMALS = 3
RATE_DECIMALS = 0
PT_GRID = tuple(round(0.05 + 0.01 * i, 2) for i in range(46))
PRIMARY_PT = 0.10
SECONDARY_PT = 0.20
HEADLINE_PT = (PRIMARY_PT, SECONDARY_PT)
ATTAINMENT_FLOOR = 0.02
ATTAINMENT_STANDARD_ERRORS = 2.0
AGE_REPLAY_TOLERANCE = 1e-9
LOGIT_CLIP = 1e-6
NEWTON_MAX_ITER = 100
NEWTON_TOL = 1e-10
NEWTON_MAX_STEP = 5.0

PRIMARY_MODEL = 'logistic_recalibration'
SENSITIVITY_MODEL = 'gaussian_residual'
PROB_MODELS = (PRIMARY_MODEL, SENSITIVITY_MODEL)
RULES = ('specificity_0.90', 'sensitivity_0.80', 'prevalence_matched')
RULE_TARGETS = {'specificity_0.90': ('specificity', 0.90), 'sensitivity_0.80': ('sensitivity', 0.80),
                'prevalence_matched': ('flag_rate', 'prevalence')}
SEX_ARM_NAME = 'ridge_age_and_predicted_sex'
AGE_ONLY = 'age_only'
SETTINGS = ('eye_plus_remaining', 'eye_and_age', 'remaining_no_eye', AGE_ONLY)
PRIMARY_ROLE = 'primary_eye_against_matched_no_eye'

# name, source arm in eye_blood_completion, role
ARMS = (
    ('eye_plus_remaining', ebc.BRAN_I, 'setting_with_eye'),
    ('eye_and_age', ebc.BRAN_III, 'setting_with_eye'),
    ('remaining_no_eye', ebc.BRAN_II, 'setting_without_eye'),
    ('age_only', ebc.REF_IV, 'setting_without_eye'),
    ('ridge_remaining_plus_retinal_pca64', ebc.RIDGE_BOTH, 'reference_with_eye'),
    ('ridge_retinal_pca64_and_age', ebc.RIDGE_PCA, 'reference_with_eye'),
    ('ridge_remaining_no_eye', ebc.RIDGE_CLIN, 'reference_without_eye'),
    (SEX_ARM_NAME, ebc.RIDGE_AGE_SEX, 'reference_eye_through_predicted_sex_only'),
)
ARM_SOURCE = {name: arm for name, arm, _ in ARMS}
ARM_ROLE = {name: role for name, _, role in ARMS}
OPTIONAL_ARMS = (SEX_ARM_NAME,)

CONTRASTS = (
    ('eye_plus_remaining_minus_remaining_no_eye', 'eye_plus_remaining', 'remaining_no_eye',
     'primary_eye_against_matched_no_eye'),
    ('eye_and_age_minus_age_only', 'eye_and_age', 'age_only', 'primary_eye_against_matched_no_eye'),
    ('eye_and_age_minus_remaining_no_eye', 'eye_and_age', 'remaining_no_eye', 'secondary_eye_against_no_eye'),
    ('eye_plus_remaining_minus_age_only', 'eye_plus_remaining', 'age_only', 'secondary_eye_against_no_eye'),
    ('eye_plus_remaining_minus_ridge_remaining_plus_retinal_pca64', 'eye_plus_remaining',
     'ridge_remaining_plus_retinal_pca64', 'adverse_comparator'),
    ('eye_and_age_minus_ridge_retinal_pca64_and_age', 'eye_and_age', 'ridge_retinal_pca64_and_age',
     'adverse_comparator'),
    ('remaining_no_eye_minus_ridge_remaining_no_eye', 'remaining_no_eye', 'ridge_remaining_no_eye',
     'adverse_comparator'),
    ('eye_and_age_minus_ridge_age_and_predicted_sex', 'eye_and_age', SEX_ARM_NAME, 'adverse_comparator'),
    ('eye_plus_remaining_minus_ridge_remaining_no_eye', 'eye_plus_remaining', 'ridge_remaining_no_eye',
     'raw_lab_analog'),
    ('ridge_remaining_plus_retinal_pca64_minus_ridge_remaining_no_eye', 'ridge_remaining_plus_retinal_pca64',
     'ridge_remaining_no_eye', 'reference_eye_against_no_eye'),
    ('ridge_retinal_pca64_and_age_minus_age_only', 'ridge_retinal_pca64_and_age', 'age_only',
     'reference_eye_against_no_eye'),
)

CUTOFFS = {
    'below_12': {
        'g_dl': 12.0, 'role': 'primary',
        'definition': 'haemoglobin_below_12_g_dl',
        'who_logic': ('below_the_WHO_2024_cutoff_for_non_pregnant_women_12_0_g_dl_and_for_men_13_0_g_dl_aged_15_to_65'
                      '_so_every_case_is_below_the_WHO_cutoff_whatever_the_sex'),
        'cases_missed_by_construction': 'men_with_haemoglobin_12_0_to_12_9_g_dl',
        'naming_rule': 'write_haemoglobin_below_12_g_dl_and_not_anaemia',
    },
    'below_11': {
        'g_dl': 11.0, 'role': 'who_sex_free_fallback',
        'definition': 'haemoglobin_below_11_g_dl',
        'who_logic': ('WHO_2024_moderate_or_severe_band_below_11_0_g_dl_is_the_same_for_non_pregnant_women_and_men_'
                      'aged_15_to_65_so_below_11_g_dl_is_sex_free'),
        'cases_missed_by_construction': 'mild_low_haemoglobin_11_0_and_above',
        'naming_rule': 'write_haemoglobin_below_11_g_dl_the_WHO_moderate_or_severe_band',
        'admission': 'analysed_only_if_admitted_otherwise_PLACEHOLDER',
    },
}
WHO_SEX_SPECIFIC = {
    'status': 'not_applicable',
    'reason': 'AI_READI_participant_sex_is_not_held_in_the_bound_R7_sources',
    'cutoffs_not_applied_g_dl': {'non_pregnant_women_15_to_65': 12.0, 'men_15_to_65': 13.0},
    'predicted_sex_used_to_assign_cutoffs': False,
    'adjustments_not_applied': ['pregnancy', 'altitude', 'smoking'],
    'source': 'WHO_2024_guideline_on_haemoglobin_cutoffs_to_define_anaemia_in_individuals_and_populations',
    'source_verification': 'checked_against_a_secondary_summary_only_confirm_against_the_WHO_document_before_citation',
    'unresolved': 'WHO_adult_cutoffs_are_stated_for_ages_15_to_65_and_their_use_above_65_was_not_verified_in_this_lane',
}

PARAMETERS = {
    'analysis': 'fig4_low_hb_clinical_use',
    'clinical_question': 'retinal_photograph_flags_low_haemoglobin_when_no_blood_count_is_available',
    'figure_target': 'Figure_4_clinical_use_panel_letter_assigned_by_the_author',
    'source_analysis': {
        'name': 'eye_blood_completion_execute_attempt_1',
        'reuse': 'loaders_folds_native_scores_and_comparators_rebuilt_by_import_of_ebc_kernel_and_ebc_backend',
        'reconciliation': {'tolerance': RECONCILE_TOLERANCE, 'fail_closed': True,
                           'cells': ['regression_cbc_cohort_with_retina_hemoglobin_arms',
                                     'hb_detection_cbc_cohort_with_retina_below_12_counts_and_arms',
                                     'populations_cbc_cohort_coverage']},
    },
    'encoder_version': 'R7', 'encoder_updated': False, 'native_heads_refit': False, 'outer_folds': 5,
    'population': 'complete_cbc_cohort_with_visible_retinal_features_U2_rule',
    'scoring': 'each_participant_scored_once_by_its_held_out_outer_fold_checkpoint_or_outer_fold_ridge',
    'score': 'predicted_haemoglobin_g_dl_lower_means_higher_risk',
    'settings': {
        'eye_plus_remaining': 'context_i_blood_count_values_and_flags_hidden_retina_and_remaining_measurements_visible',
        'eye_and_age': 'context_iii_all_43_clinical_values_and_flags_hidden_retina_and_typed_age_visible',
        'remaining_no_eye': 'context_ii_blood_count_values_and_flags_hidden_retina_hidden',
        'age_only': 'reference_iv_ridge_on_fold_typed_age7_because_the_native_model_abstains_without_physiology',
    },
    'reference_arms': {
        'ridge_remaining_plus_retinal_pca64': 'ridge_on_U1_noncbc_design_retinal_pca64_and_retina_indicator',
        'ridge_retinal_pca64_and_age': 'ridge_on_retinal_pca64_age7_and_retina_indicator',
        'ridge_remaining_no_eye': 'ridge_on_U1_noncbc_design_with_age7',
        SEX_ARM_NAME: ('ridge_on_age7_and_BRSET_classifier_predicted_female_probability_from_the_retina_'
                       'PLACEHOLDER_if_the_BRSET_sex_binding_fails'),
    },
    'arm_source': dict(ARM_SOURCE),
    'contrasts': {name: {'left': left, 'right': right, 'role': role} for name, left, right, role in CONTRASTS},
    'cutoffs': CUTOFFS,
    'who_sex_specific_cutoffs': WHO_SEX_SPECIFIC,
    'not_analysed': {'below_13': 'WHO_cutoff_for_men_only_and_would_count_women_with_12_0_to_12_9_g_dl_as_cases'},
    'admission': {'minimum_per_class': ADMISSION_MIN_PER_CLASS,
                  'every_outer_fold_has_both_classes': True,
                  'not_admitted': 'cutoff_reported_as_PLACEHOLDER_with_floored_counts'},
    'age_only_reference': {
        'reason': ('reference_iv_selected_the_largest_ridge_penalty_in_most_sealed_folds_so_its_held_out_scores_are_'
                   'dominated_by_fold_specific_intercepts_and_cuts_or_risk_maps_from_other_folds_flag_or_skip_whole_'
                   'folds_instead_of_acting_on_age'),
        'replay': ('fold_k_ridge_refitted_with_the_ebc_kernel_fit_comparators_donors_inner_folds_and_penalty_grid_and_'
                   'its_held_out_predictions_must_equal_the_imported_reference_iv'),
        'replay_tolerance_g_dl': AGE_REPLAY_TOLERANCE, 'fail_closed': True,
        'training_scores': 'the_same_fold_k_ridge_applied_to_the_training_folds_of_the_evaluation_population',
        'used_for': ['operating_point_cuts', 'logistic_risk_map', 'normal_residual_risk_map'],
        'held_out_scores_and_auroc': 'unchanged_reference_iv',
        'scores_released': False,
    },
    'probability_models': {
        PRIMARY_MODEL: ('per_outer_fold_logistic_regression_of_case_status_on_standardised_predicted_haemoglobin_'
                        'fitted_on_the_held_out_scores_of_the_other_four_folds_and_applied_to_the_held_out_fold'),
        SENSITIVITY_MODEL: ('per_outer_fold_normal_probability_of_true_haemoglobin_below_the_cutoff_given_the_score_'
                            'with_residual_sd_from_the_other_four_folds'),
        'age_only_fit_scores': 'training_fold_scores_of_the_fold_k_age_only_ridge_in_place_of_other_folds_held_out_scores',
        'fitting': 'unpenalised_newton_steps_capped_at_5_tolerance_1e_minus_10_maximum_100_iterations',
    },
    'score_diagnostics': {
        'held_out_score_between_fold_variance_share': ('share_of_held_out_score_variance_explained_by_outer_fold_'
                                                       'means_in_the_evaluation_population_per_arm'),
    },
    'calibration': {
        'calibration_in_the_large_intercept': 'logistic_intercept_with_logit_risk_as_offset_ideal_0',
        'calibration_slope': 'logistic_slope_on_logit_risk_ideal_1',
        'observed_to_expected_ratio': 'observed_cases_over_summed_risk_ideal_1',
        'brier_score': 'mean_squared_difference_of_risk_and_case_status',
        'mean_predicted_risk': 'mean_out_of_fold_risk',
        'logit_clip': LOGIT_CLIP,
        'pooling': 'out_of_fold_risks_pooled_over_the_five_held_out_folds',
    },
    'operating_points': {
        'role': 'descriptive_because_no_operating_rule_is_named_primary',
        'flag_rule': 'flag_when_predicted_haemoglobin_is_below_the_fold_cut',
        'cut_source': 'held_out_scores_of_the_other_four_outer_folds_in_the_evaluation_population',
        'age_only_cut_source': 'training_fold_scores_of_the_fold_k_age_only_ridge_in_the_evaluation_population',
        'specificity_0.90': 'quantile_0_10_of_non_case_reference_scores_identical_to_ebc_kernel_threshold_flags',
        'sensitivity_0.80': 'quantile_0_80_of_case_scores',
        'prevalence_matched': 'quantile_of_all_scores_at_the_training_fold_case_fraction',
        'minimum_reference_people': FLOOR,
        'attainment': {
            'checked_quantity': {'specificity_0.90': 'realised_specificity_against_0_90',
                                 'sensitivity_0.80': 'realised_sensitivity_against_0_80',
                                 'prevalence_matched': 'realised_flag_rate_against_the_evaluation_prevalence'},
            'tolerance': 'larger_of_0_02_and_two_binomial_standard_errors_at_the_target_for_the_realised_denominator',
            'tolerance_rationale': ('in_simulation_valid_cuts_stray_from_the_target_by_a_quarter_to_one_binomial_'
                                    'standard_error_while_whole_fold_flagging_misses_by_far_more_and_a_flat_0_02_band_'
                                    'fails_valid_cuts_by_chance_at_the_80_percent_sensitivity_rule'),
            'failure': 'point_released_with_status_target_not_attained_and_every_contrast_using_it_not_estimable',
            'released': 'attained_flag_only_because_the_tolerance_value_encodes_the_denominator',
        },
        'metrics': ['sensitivity', 'specificity', 'ppv', 'npv', 'referred_per_1000', 'cases_found_per_1000',
                    'false_referrals_per_1000', 'missed_cases_per_1000', 'referrals_per_case_found'],
    },
    'decision_curve': {
        'risk_thresholds': [PT_GRID[0], PT_GRID[-1], 0.01],
        'treat_rule': 'treat_when_out_of_fold_risk_is_at_or_above_the_threshold',
        'net_benefit': 'true_positives_over_n_minus_false_positives_over_n_times_threshold_odds',
        'treat_all': 'prevalence_minus_one_minus_prevalence_times_threshold_odds',
        'treat_none': 'zero_so_net_benefit_is_the_difference_against_treat_none',
        'reported': ['net_benefit', 'net_benefit_minus_treat_all', 'treat_all_net_benefit'],
        'primary_claim_threshold': PRIMARY_PT,
        'secondary_threshold': SECONDARY_PT,
        'other_thresholds': 'descriptive',
        'threshold_rationale': 'a_confirmatory_blood_count_is_low_harm_so_low_risk_thresholds_are_clinically_relevant',
    },
    'auroc': 'participant_weighted_outer_fold_auroc_reused_from_run_bran_overnight_diagnostic_v1',
    'bootstrap': {'draws': DRAWS, 'seed': BOOTSTRAP_SEED, 'minimum_valid': MIN_VALID,
                  'sampling': 'paired_participant_within_outer_fold_bran_external_cbc_evaluation_v1_paired_counts',
                  'interval': 'percentile_95',
                  'paired_differences': 'left_minus_right_on_the_same_draw',
                  'scope': 'fixed_scores_risk_maps_and_cuts_not_their_fitting_uncertainty'},
    'interpretation_rules': {
        'primary_contrasts': [c[0] for c in CONTRASTS if c[3] == PRIMARY_ROLE],
        'primary_probability_model': PRIMARY_MODEL,
        'primary_claim_threshold': PRIMARY_PT,
        'eye_gain_claim': ('an_eye_setting_adds_clinical_value_over_its_matched_no_eye_setting_only_when_the_paired_'
                           'net_benefit_interval_of_that_primary_contrast_under_the_logistic_risk_map_is_above_zero_'
                           'at_the_primary_threshold_0_10'),
        'secondary_threshold': 'the_same_interval_at_0_20_is_supporting_evidence_only_and_never_a_claim_on_its_own',
        'other_thresholds': 'every_other_decision_curve_threshold_is_descriptive',
        'sensitivity_model': 'the_normal_residual_risk_map_is_a_sensitivity_analysis_and_never_a_claim_on_its_own',
        'multiplicity': ('one_threshold_and_one_risk_map_per_primary_contrast_and_the_two_primary_contrasts_answer_'
                         'distinct_settings_so_their_intervals_are_not_adjusted'),
        'operating_point_claim': 'operating_point_deltas_are_descriptive_because_no_operating_rule_is_named_primary',
        'target_not_attained': 'an_operating_point_that_misses_its_target_is_shown_but_never_contrasted',
        'useful_flag_claim': ('at_the_primary_threshold_0_10_the_net_benefit_interval_and_the_net_benefit_minus_'
                              'treat_all_interval_are_both_above_zero'),
        'adverse_comparators': 'reported_with_equal_prominence_and_never_omitted',
        'sex_proxy_not_beaten': ('if_eye_and_age_does_not_beat_age_and_predicted_sex_say_that_sex_could_explain_the_'
                                 'retinal_signal'),
        'sex_proxy_beaten': ('beating_age_and_predicted_sex_never_excludes_sex_as_the_source_of_the_retinal_'
                             'haemoglobin_signal_because_the_proxy_has_unverified_AI_READI_accuracy_and_the_sealed_'
                             'run_found_that_it_labels_most_AI_READI_participants_female'),
    },
    'disclosure': {'floor': FLOOR,
                   'operating_point_cells': 'all_four_confusion_cells_zero_or_at_least_20_or_the_point_is_suppressed',
                   'decision_curve_cells': ('true_and_false_positives_each_zero_or_at_least_20_or_the_threshold_is_'
                                            'suppressed_because_net_benefit_uses_only_those_two_cells'),
                   'counts': 'released_only_as_lower_bounds_floored_to_20',
                   'rounding': 'metrics_and_intervals_to_3_decimals_and_per_1000_rates_to_whole_numbers',
                   'rounding_rationale': ('cells_under_20_are_suppressed_and_exact_counts_of_released_cells_may_be_'
                                          'derivable_from_rounded_rates'),
                   'differencing_caution': ('the_exact_evaluation_population_size_may_be_derivable_from_rounded_'
                                            'rates_so_it_must_never_be_published_beside_an_exact_enclosing_cohort_'
                                            'count_whose_complement_is_below_20'),
                   'predicted_sex_fraction': 'released_only_when_both_predicted_classes_hold_at_least_20_people',
                   'row_level_output': False},
    'patient_level_output_permitted': False,
}

LIMITATIONS = [
    'reused_development_population_not_external_validation',
    'selected_complete_cbc_population_not_a_screening_population',
    'ppv_npv_yield_and_net_benefit_depend_on_the_diabetes_enriched_AI_READI_case_mix',
    'risk_maps_and_cuts_use_other_folds_scores_from_checkpoints_that_saw_the_held_out_fold_so_not_fully_nested',
    'intervals_cover_fixed_scores_risk_maps_and_cuts_not_their_fitting_uncertainty',
    'WHO_sex_specific_cutoffs_not_applied_because_AI_READI_sex_is_not_held',
    'WHO_adult_cutoff_use_above_age_65_not_verified',
    'age_only_reference_is_a_fitted_ridge_not_the_native_model',
    'age_only_cuts_and_risk_maps_use_its_own_fold_model_training_scores_while_other_arms_use_other_folds_scores',
    'predicted_sex_is_a_retina_derived_BRSET_classifier_proxy_not_measured_sex',
    ('beating_the_retina_predicted_sex_proxy_does_not_exclude_sex_as_the_source_of_the_retinal_haemoglobin_signal_'
     'because_the_sealed_run_found_that_the_proxy_labels_most_AI_READI_participants_female'),
    'operating_point_deltas_are_descriptive_and_only_net_benefit_at_0_10_carries_the_eye_gain_claim',
    'released_values_rounded_and_counts_floored_for_disclosure',
    'exact_counts_of_released_cells_and_the_evaluation_population_size_may_be_derivable_from_rounded_rates',
]


def require(ok, code='fig4_clinical_use_contract_failed'):
    if not ok:
        raise ebc.ContractFailure(code)


# Helpers for reported cells

def rounded(x, digits=DECIMALS):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    value = round(x, digits)
    return 0.0 if value == 0 else value


def cell(point, draws, digits=DECIMALS):
    point = float(point)
    if not math.isfinite(point):
        return {'value': None, 'ci95': None}
    ci = ebc.interval(np.asarray(draws, dtype=np.float64))
    return {'value': rounded(point, digits),
            'ci95': None if ci is None else [rounded(ci[0], digits), rounded(ci[1], digits)]}


def cells_releasable(*counts):
    return all(int(c) == 0 or int(c) >= FLOOR for c in counts)


def pt_key(pt):
    return f'{pt:.2f}'


# Logistic fits

def logistic_newton(x, y, weights, free_slope=True):
    """Weighted logistic regression of y on an intercept and x, one fit per weight row.

    With free_slope False, x is an offset with coefficient 1 and only the
    intercept is fitted. Returns intercept and slope arrays, NaN where the
    Newton steps did not converge.
    """
    from scipy.special import expit
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    require(x.ndim == 1 and y.shape == x.shape and w.shape[1] == len(x) and np.isfinite(x).all()
            and np.isin(y, (0.0, 1.0)).all() and np.isfinite(w).all() and (w >= 0).all(), 'logistic_input_contract')
    d = w.shape[0]
    sw = w.sum(axis=1)
    ok = sw > 0
    a = np.zeros(d)
    b = np.zeros(d) if free_slope else np.ones(d)
    if free_slope:
        with np.errstate(divide='ignore', invalid='ignore'):
            prev = np.clip((w @ y) / sw, 1e-6, 1 - 1e-6)
        a = np.where(ok, np.log(prev / (1 - prev)), 0.0)
    done = np.zeros(d, dtype=bool)
    for _ in range(NEWTON_MAX_ITER):
        eta = a[:, None] + b[:, None] * x[None, :]
        mu = expit(eta)
        r = w * (y[None, :] - mu)
        v = w * (mu * (1.0 - mu))
        ga = r.sum(axis=1)
        haa = v.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            if free_slope:
                gb = r @ x
                hab = v @ x
                hbb = v @ (x * x)
                det = haa * hbb - hab * hab
                da = (hbb * ga - hab * gb) / det
                db = (haa * gb - hab * ga) / det
            else:
                da = ga / haa
                db = np.zeros(d)
        size = np.maximum(np.abs(da), np.abs(db))
        bad = ~(np.isfinite(da) & np.isfinite(db))
        ok &= ~bad | done
        active = ok & ~done
        scale = np.where(size > NEWTON_MAX_STEP, NEWTON_MAX_STEP / np.where(size > 0, size, 1.0), 1.0)
        a = np.where(active, a + scale * np.nan_to_num(da), a)
        b = np.where(active, b + scale * np.nan_to_num(db), b)
        done |= active & (size < NEWTON_TOL)
        if not (ok & ~done).any():
            break
    good = ok & done
    return np.where(good, a, np.nan), np.where(good, b, np.nan)


def calibration_draws(p, y, weights):
    """Calibration statistics for one weight row per draw. Local arrays only."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'risk_not_a_probability')
    q = np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)
    logit = np.log(q / (1 - q))
    _, slope = logistic_newton(logit, y, w, free_slope=True)
    citl, _ = logistic_newton(logit, y, w, free_slope=False)
    sw = w.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'calibration_in_the_large_intercept': citl, 'calibration_slope': slope,
                'observed_to_expected_ratio': (w @ y) / (w @ p),
                'brier_score': (w @ ((p - y) ** 2)) / sw,
                'mean_predicted_risk': (w @ p) / sw}


CALIBRATION_METRICS = ('calibration_in_the_large_intercept', 'calibration_slope', 'observed_to_expected_ratio',
                       'brier_score', 'mean_predicted_risk')
CALIBRATION_DELTAS = ('calibration_in_the_large_intercept', 'calibration_slope', 'brier_score')


# Decision curve

def threshold_odds(grid=PT_GRID):
    g = np.asarray(grid, dtype=np.float64)
    return g / (1.0 - g)


def net_benefit_draws(p, y, weights, grid=PT_GRID):
    """Net benefit per weight row and threshold. Treat when risk is at or above the threshold."""
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    pos = np.asarray(y, dtype=np.float64) > 0.5
    flags = np.asarray(p, dtype=np.float64)[:, None] >= np.asarray(grid, dtype=np.float64)[None, :]
    tp = w @ (flags & pos[:, None]).astype(np.float64)
    fp = w @ (flags & ~pos[:, None]).astype(np.float64)
    return (tp - fp * threshold_odds(grid)[None, :]) / w.sum(axis=1)[:, None]


def treat_all_draws(y, weights, grid=PT_GRID):
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    prev = (w @ np.asarray(y, dtype=np.float64)) / w.sum(axis=1)
    return prev[:, None] - (1.0 - prev)[:, None] * threshold_odds(grid)[None, :]


def net_benefit_releasable(p, y, grid=PT_GRID):
    """Net benefit uses only true and false positives, so those two cells carry the floor."""
    pos = np.asarray(y, dtype=np.float64) > 0.5
    out = []
    for pt in grid:
        flag = np.asarray(p) >= pt
        out.append(cells_releasable((flag & pos).sum(), (flag & ~pos).sum()))
    return np.asarray(out, dtype=bool)


# Operating points

def _reference_scores(score, fold_scores, k):
    """Scores that set the fold-k cut and risk map. Other folds' held-out scores unless the arm has fold models."""
    return score if fold_scores is None else fold_scores[k]


def rule_flags(score, positive, rows, folds, rule, fold_scores=None):
    """Flags for held-out people from cuts set in the training folds. Local arrays only.

    Without fold_scores the cut comes from the other four folds' held-out scores.
    With fold_scores the fold-k cut comes from fold_scores[k] on the training
    folds, the scores of the same fold model that scored the held-out fold.
    """
    score = np.asarray(score, dtype=np.float64)
    require(rule in RULES, 'unknown_operating_rule')
    if rule == 'specificity_0.90' and fold_scores is None:
        return ebc._threshold_flags(score, positive, rows, folds, 0.9)
    flags = np.zeros(len(score), dtype=bool)
    ok = True
    for k in range(5):
        reference = rows & (folds != k)
        if rule == 'specificity_0.90':
            group, q = reference & ~positive, 1.0 - 0.9
        elif rule == 'sensitivity_0.80':
            group, q = reference & positive, 0.80
        else:
            group = reference
            q = float(positive[reference].mean()) if reference.any() else float('nan')
        if int(group.sum()) < FLOOR or not math.isfinite(q):
            ok = False
            continue
        cut = float(np.quantile(_reference_scores(score, fold_scores, k)[group], q))
        held = rows & (folds == k)
        flags[held] = score[held] < cut
    return flags, ok


def target_attained(rule, flags, pos):
    """True when the realized target quantity lies within the prespecified tolerance of the target.

    The tolerance is the larger of 0.02 and two binomial standard errors at the
    target for the realized denominator. Local arrays only, returns a boolean.
    """
    f = np.asarray(flags, dtype=bool)
    p = np.asarray(pos, dtype=bool)
    n = len(p)
    cases = int(p.sum())
    non_cases = n - cases
    require(n > 0 and cases > 0 and non_cases > 0, 'attainment_support')
    if rule == 'specificity_0.90':
        target, realised, m = 0.90, float((~f & ~p).sum()) / non_cases, non_cases
    elif rule == 'sensitivity_0.80':
        target, realised, m = 0.80, float((f & p).sum()) / cases, cases
    else:
        require(rule == 'prevalence_matched', 'unknown_operating_rule')
        target, realised, m = cases / n, float(f.mean()), n
    tolerance = max(ATTAINMENT_FLOOR, ATTAINMENT_STANDARD_ERRORS * math.sqrt(target * (1.0 - target) / m))
    return bool(abs(realised - target) <= tolerance + 1e-12)


def between_fold_variance_share(score, rows, folds):
    """Share of held-out score variance explained by outer-fold means. Returns a scalar only."""
    s = np.asarray(score, dtype=np.float64)[rows]
    f = np.asarray(folds)[rows]
    centre = float(s.mean())
    total = float(((s - centre) ** 2).sum())
    if not total > 0:
        return float('nan')
    between = sum(int((f == k).sum()) * (float(s[f == k].mean()) - centre) ** 2 for k in range(5) if (f == k).any())
    return between / total


def age_only_fold_models(base, age7, reference):
    """Replay reference (iv) and score every person with each outer-fold ridge. Local arrays only.

    Uses the donors, inner folds and penalty grid of ebc_kernel.fit_comparators,
    so the held-out predictions must equal the imported reference (iv). The
    fold-k ridge is then applied to everyone, which gives the training-fold
    scores that set the fold-k cuts and risk maps from the same model.
    """
    reference = np.asarray(reference, dtype=np.float64)
    require(reference.shape == (base.n,), 'age_only_reference_contract')
    fold_scores = np.full((5, base.n), np.nan)
    alphas, worst = [], 0.0
    for k in range(5):
        train = base.folds != k
        test = base.folds == k
        donor = train & base.some_noncbc & base.observed[:, HB]
        require(int(donor.sum()) >= FLOOR, 'age_only_donor_support')
        x = np.asarray(age7[k], dtype=np.float64)
        require(x.ndim == 2 and x.shape[0] == base.n and np.isfinite(x).all(), 'age_only_design_contract')
        y = base.target[donor, HB]
        ids = ebc.inner_assignment(int(donor.sum()), k, HB)
        held, alpha = ebc.tuned_ridge(x[donor], y, x[test], ids)
        everyone = ebc.ridge_path(x[donor], y, x, [alpha])[:, 0]
        require(np.isfinite(reference[test]).all() and np.isfinite(everyone).all(), 'age_only_replay_not_finite')
        worst = max(worst, float(np.max(np.abs(held - reference[test]))),
                    float(np.max(np.abs(everyone[test] - held))))
        fold_scores[k] = everyone
        fold_scores[k, test] = reference[test]
        alphas.append(float(alpha))
    require(worst <= AGE_REPLAY_TOLERANCE, 'age_only_fold_model_replay_mismatch')
    return {'fold_scores': fold_scores, 'selected_alpha_by_fold': alphas, 'max_abs_difference': worst}


OPERATING_METRICS = ('sensitivity', 'specificity', 'ppv', 'npv', 'referred_per_1000', 'cases_found_per_1000',
                     'false_referrals_per_1000', 'missed_cases_per_1000', 'referrals_per_case_found')
OPERATING_DELTAS = ('sensitivity', 'specificity', 'ppv', 'npv', 'referred_per_1000', 'cases_found_per_1000',
                    'false_referrals_per_1000', 'missed_cases_per_1000')
RATE_METRICS = {'referred_per_1000', 'cases_found_per_1000', 'false_referrals_per_1000', 'missed_cases_per_1000'}


def operating_draws(flags, pos, weights):
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    f = np.asarray(flags, dtype=bool)
    p = np.asarray(pos, dtype=bool)
    tp = w @ (f & p).astype(np.float64)
    fp = w @ (f & ~p).astype(np.float64)
    fn = w @ (~f & p).astype(np.float64)
    tn = w @ (~f & ~p).astype(np.float64)
    n = w.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'sensitivity': tp / (tp + fn), 'specificity': tn / (tn + fp), 'ppv': tp / (tp + fp),
                'npv': tn / (tn + fn), 'referred_per_1000': 1000.0 * (tp + fp) / n,
                'cases_found_per_1000': 1000.0 * tp / n, 'false_referrals_per_1000': 1000.0 * fp / n,
                'missed_cases_per_1000': 1000.0 * fn / n, 'referrals_per_case_found': (tp + fp) / tp}


def _digits(metric):
    return RATE_DECIMALS if metric in RATE_METRICS else DECIMALS


# Risk maps

def out_of_fold_risks(score, hb, positive, rows, folds, cutoff, fold_scores=None):
    """Risk of hemoglobin below the cutoff for held-out people. Local arrays only.

    The fold-k maps are fitted on the training-fold reference scores, which are
    other folds' held-out scores or, with fold_scores, the fold-k model's own
    training scores, and are applied to the held-out scores of fold k.
    """
    from scipy.special import expit, ndtr
    n = len(score)
    risks = {m: np.full(n, np.nan) for m in PROB_MODELS}
    slopes, sds = [], []
    for k in range(5):
        train = rows & (folds != k)
        test = rows & (folds == k)
        s = _reference_scores(score, fold_scores, k)[train]
        centre, spread = float(s.mean()), float(s.std())
        require(spread > 0 and math.isfinite(spread), 'score_constant_in_training_folds')
        a, b = logistic_newton((s - centre) / spread, positive[train].astype(np.float64),
                               np.ones((1, int(train.sum()))), free_slope=True)
        require(np.isfinite(a[0]) and np.isfinite(b[0]), 'risk_recalibration_not_converged')
        risks[PRIMARY_MODEL][test] = expit(a[0] + b[0] * (score[test] - centre) / spread)
        sigma = float(np.sqrt(np.mean((hb[train] - s) ** 2)))
        require(sigma > 0 and math.isfinite(sigma), 'residual_sd_not_positive')
        risks[SENSITIVITY_MODEL][test] = ndtr((cutoff - score[test]) / sigma)
        slopes.append(rounded(b[0]))
        sds.append(rounded(sigma))
    diagnostics = {'logistic_recalibration_slope_per_sd_of_predicted_haemoglobin_by_fold': slopes,
                   'gaussian_residual_sd_g_dl_by_fold': sds}
    return risks, diagnostics


# Per-arm statistics

def arm_statistics(score, hb, positive, rows, folds, counts, cutoff, fold_scores=None):
    """Point values and draws for one arm. Internal only, the caller builds the reported cells."""
    import run_bran_overnight_diagnostic_v1 as auc
    cols = np.flatnonzero(rows)
    weights = counts[:, cols].astype(np.float64)
    ones = np.ones((1, len(cols)))
    y = positive[cols].astype(np.float64)
    pos = positive[cols]
    require(np.isfinite(score[rows]).all(), 'clinical_use_score_not_finite')
    if fold_scores is not None:
        fold_scores = np.asarray(fold_scores, dtype=np.float64)
        require(fold_scores.shape == (5, len(score)) and all(
            np.isfinite(fold_scores[k][rows]).all() and np.array_equal(fold_scores[k][rows & (folds == k)],
                                                                       score[rows & (folds == k)])
            for k in range(5)), 'fold_scores_contract')
    y_all = positive.astype(np.float64)
    neg_score = np.where(rows, -score, np.nan)
    stats = {'auroc': (auc.fold_weighted_auc(y_all, neg_score, rows, folds),
                     auc._weighted_auc_draws(y_all, neg_score, rows, folds, counts)),
             'models': {}, 'rules': {},
             'cut_source': ('own_fold_model_training_scores' if fold_scores is not None
                            else 'other_folds_held_out_scores'),
             'between_fold_share': between_fold_variance_share(score, rows, folds)}
    risks, diagnostics = out_of_fold_risks(score, hb, positive, rows, folds, cutoff, fold_scores)
    stats['risk_diagnostics'] = diagnostics
    for model in PROB_MODELS:
        p = risks[model][cols]
        require(np.isfinite(p).all(), 'out_of_fold_risk_not_finite')
        point = calibration_draws(p, y, ones)
        draws = calibration_draws(p, y, weights)
        nb_point = net_benefit_draws(p, y, ones)[0]
        nb_draws = net_benefit_draws(p, y, weights)
        all_point = treat_all_draws(y, ones)[0]
        all_draws = treat_all_draws(y, weights)
        stats['models'][model] = {
            'scalar': {m: (float(point[m][0]), draws[m]) for m in CALIBRATION_METRICS},
            'net_benefit': (nb_point, nb_draws),
            'net_benefit_minus_treat_all': (nb_point - all_point, nb_draws - all_draws),
            'releasable': net_benefit_releasable(p, y),
        }
    for rule in RULES:
        flags, ok = rule_flags(score, positive, rows, folds, rule, fold_scores)
        if not ok:
            stats['rules'][rule] = {'status': 'unsupported_training_reference_below_20'}
            continue
        f = flags[cols]
        if not cells_releasable((f & pos).sum(), (f & ~pos).sum(), (~f & pos).sum(), (~f & ~pos).sum()):
            stats['rules'][rule] = {'status': 'suppressed_cell_below_20'}
            continue
        point = operating_draws(f, pos, ones)
        draws = operating_draws(f, pos, weights)
        stats['rules'][rule] = {'status': 'supported' if target_attained(rule, f, pos) else 'target_not_attained',
                                'metrics': {m: (float(point[m][0]), draws[m]) for m in OPERATING_METRICS}}
    return stats


def release_arm(stats, name):
    out = {'source_arm': ARM_SOURCE[name], 'role': ARM_ROLE[name], 'auroc': cell(*stats['auroc']),
           'cut_and_risk_map_source': stats['cut_source'],
           'held_out_score_between_fold_variance_share': rounded(stats['between_fold_share']),
           'probability_models': {}, 'operating_points': {},
           'risk_model_fit': stats['risk_diagnostics']}
    for model, block in stats['models'].items():
        released = {m: cell(*block['scalar'][m]) for m in CALIBRATION_METRICS}
        for key in ('net_benefit', 'net_benefit_minus_treat_all'):
            point, draws = block[key]
            released[key] = {pt_key(pt): (cell(point[i], draws[:, i]) if block['releasable'][i]
                                          else {'status': 'suppressed_cell_below_20'})
                             for i, pt in enumerate(PT_GRID)}
        out['probability_models'][model] = released
    for rule, block in stats['rules'].items():
        if 'metrics' not in block:
            out['operating_points'][rule] = {'status': block['status']}
            continue
        quantity, target = RULE_TARGETS[rule]
        out['operating_points'][rule] = {'status': block['status'],
                                         'attainment': {'quantity': quantity, 'target': target,
                                                        'attained': block['status'] == 'supported'},
                                         **{m: cell(*block['metrics'][m], digits=_digits(m))
                                            for m in OPERATING_METRICS}}
    return out


def release_contrast(left, right, left_name, right_name, role):
    out = {'left': left_name, 'right': right_name, 'role': role,
           'delta_auroc': cell(left['auroc'][0] - right['auroc'][0], left['auroc'][1] - right['auroc'][1]),
           'probability_models': {}, 'operating_points': {}}
    for model in PROB_MODELS:
        lm, rm = left['models'][model], right['models'][model]
        block = {'delta_' + m: cell(lm['scalar'][m][0] - rm['scalar'][m][0], lm['scalar'][m][1] - rm['scalar'][m][1])
                 for m in CALIBRATION_DELTAS}
        lp, ld = lm['net_benefit']
        rp, rd = rm['net_benefit']
        block['delta_net_benefit'] = {
            pt_key(pt): (cell(lp[i] - rp[i], ld[:, i] - rd[:, i])
                         if lm['releasable'][i] and rm['releasable'][i] else {'status': 'suppressed_cell_below_20'})
            for i, pt in enumerate(PT_GRID)}
        out['probability_models'][model] = block
    for rule in RULES:
        lr, rr = left['rules'][rule], right['rules'][rule]
        if lr['status'] != 'supported' or rr['status'] != 'supported':
            attained_only = all('metrics' in b for b in (lr, rr))
            out['operating_points'][rule] = {'status': ('not_estimable_target_not_attained' if attained_only
                                                        else 'not_estimable_an_arm_is_not_supported')}
            continue
        out['operating_points'][rule] = {
            'status': 'supported', 'role': 'descriptive',
            **{'delta_' + m: cell(lr['metrics'][m][0] - rr['metrics'][m][0],
                                  lr['metrics'][m][1] - rr['metrics'][m][1], digits=_digits(m))
               for m in OPERATING_DELTAS}}
    return out


# Cutoff block

def _interval_above_zero(c):
    if not isinstance(c, dict) or c.get('value') is None or not c.get('ci95'):
        return 'not_estimable'
    return 'criterion_met' if c['ci95'][0] > 0 else 'criterion_not_met'


def prespecified_claims(block):
    """Apply the prespecified claim rules to the reported cells only."""
    t = pt_key(PRIMARY_PT)
    out = {'threshold': PRIMARY_PT, 'probability_model': PRIMARY_MODEL, 'eye_gain': {}, 'useful_flag': {}}
    for cname, _, _, role in CONTRASTS:
        if role != PRIMARY_ROLE:
            continue
        c = block['contrasts'][cname]
        out['eye_gain'][cname] = ('PLACEHOLDER' if c.get('status') == 'PLACEHOLDER' else
                                  _interval_above_zero(c['probability_models'][PRIMARY_MODEL]['delta_net_benefit'][t]))
    for name in SETTINGS:
        m = block['arms'][name]['probability_models'][PRIMARY_MODEL]
        parts = (_interval_above_zero(m['net_benefit'][t]), _interval_above_zero(m['net_benefit_minus_treat_all'][t]))
        out['useful_flag'][name] = ('not_estimable' if 'not_estimable' in parts else
                                    'criterion_met' if parts == ('criterion_met', 'criterion_met')
                                    else 'criterion_not_met')
    return out


def cutoff_block(key, hb, rows, folds, counts, predictions, arm_names, sex_status, fold_scores_by_arm=None):
    fold_scores_by_arm = fold_scores_by_arm or {}
    spec = CUTOFFS[key]
    cutoff = spec['g_dl']
    positive = np.zeros(len(hb), dtype=bool)
    positive[rows] = hb[rows] < cutoff
    total = int(rows.sum())
    below = int((rows & positive).sum())
    block = {'cutoff_g_dl': cutoff, 'role': spec['role'], 'definition': spec['definition'],
             'counts': ebc.release_counts(total, below, total - below, exact=False)}
    if below < ADMISSION_MIN_PER_CLASS or total - below < ADMISSION_MIN_PER_CLASS:
        block.update({'status': 'not_admitted_fewer_than_50_in_a_class', 'result': 'PLACEHOLDER'})
        return block
    if any(not ((rows & (folds == k) & positive).any() and (rows & (folds == k) & ~positive).any())
           for k in range(5)):
        block.update({'status': 'not_admitted_fold_without_both_classes', 'result': 'PLACEHOLDER'})
        return block
    cols = np.flatnonzero(rows)
    weights = counts[:, cols].astype(np.float64)
    ones = np.ones((1, len(cols)))
    y = positive[cols].astype(np.float64)
    all_point = treat_all_draws(y, ones)[0]
    all_draws = treat_all_draws(y, weights)
    block.update({
        'status': 'admitted',
        'prevalence': cell(float(y.mean()), weights @ y / weights.sum(axis=1)),
        'treat_all_net_benefit': {pt_key(pt): cell(all_point[i], all_draws[:, i]) for i, pt in enumerate(PT_GRID)},
        'treat_none_net_benefit': 0.0,
        'arms': {}, 'contrasts': {}})
    stats = {}
    for name in arm_names:
        score = predictions[ARM_SOURCE[name]][:, HB]
        stats[name] = arm_statistics(score, hb, positive, rows, folds, counts, cutoff, fold_scores_by_arm.get(name))
        block['arms'][name] = release_arm(stats[name], name)
    for name in OPTIONAL_ARMS:
        if name not in stats:
            block['arms'][name] = {'source_arm': ARM_SOURCE[name], 'role': ARM_ROLE[name], 'status': 'PLACEHOLDER',
                                   'reason': str(sex_status)}
    for cname, left, right, role in CONTRASTS:
        if left in stats and right in stats:
            block['contrasts'][cname] = release_contrast(stats[left], stats[right], left, right, role)
        else:
            block['contrasts'][cname] = {'left': left, 'right': right, 'role': role, 'status': 'PLACEHOLDER',
                                         'reason': str(sex_status)}
    block['prespecified_claims'] = prespecified_claims(block)
    return block


# Reconciliation with the sealed run

def reconcile_ebc(base, predictions, counts, sealed):
    """Rebuild sealed eye_blood_completion cells from the imported scores and raise on any difference."""
    from bran_missingness_stress_metrics_v1 import safe_coverage
    require(isinstance(sealed, dict) and sealed.get('schema') == ebc.SCHEMA_AGGREGATE, 'ebc_reference_contract')
    rows = base.cohort & base.rm
    cols = np.flatnonzero(rows)
    weights = counts[:, cols].astype(np.float64)
    arms = tuple(ARM_SOURCE[name] for name, _, _ in ARMS if ARM_SOURCE[name] in predictions)
    reg_arms = (ebc.MEDIAN,) + arms
    local = {a: predictions[a][cols, HB] for a in reg_arms}
    reg = ebc.regression_cell(base.target[cols, HB], local, weights, reg_arms, ())
    det = ebc.detection_cell(np.nan_to_num(base.target[:, HB]), predictions, rows, base.folds, counts, 12.0, arms,
                             (), exact_counts=False)
    try:
        sealed_reg = sealed['regression'][ebc.RETINA]['hemoglobin']
        sealed_det = sealed['hb_detection'][ebc.RETINA]['below_12']
        right = {'cohort_coverage': sealed['populations'][ebc.COHORT]['coverage_of_paired_development_people'],
                 'regression_status': sealed_reg['status'],
                 'regression_arms': {a: sealed_reg['arms'][a] for a in reg_arms},
                 'detection_status': sealed_det['status'], 'detection_counts': sealed_det['counts'],
                 'detection_arms': {a: sealed_det['arms'][a] for a in arms}}
    except (KeyError, TypeError):
        raise ebc.ContractFailure('ebc_reconciliation_structure_mismatch') from None
    require(reg.get('status') == 'supported' and det.get('status') == 'admitted', 'ebc_reconciliation_not_supported')
    left = {'cohort_coverage': safe_coverage(base.cohort), 'regression_status': reg['status'],
            'regression_arms': {a: reg['arms'][a] for a in reg_arms}, 'detection_status': det['status'],
            'detection_counts': det['counts'], 'detection_arms': {a: det['arms'][a] for a in arms}}
    try:
        numbers, worst = ebc.compare_trees(left, right, RECONCILE_TOLERANCE)
    except ebc.ContractFailure as exc:
        raise ebc.ContractFailure('ebc_reconciliation_value_mismatch' if 'value' in exc.code
                                  else 'ebc_reconciliation_structure_mismatch') from None
    require(numbers > 0, 'ebc_reconciliation_empty')
    return {'status': 'matched', 'compared_numbers': int(numbers), 'max_abs_difference': float(worst),
            'tolerance': RECONCILE_TOLERANCE, 'source_arms_compared': list(arms),
            'cells': PARAMETERS['source_analysis']['reconciliation']['cells']}


# Aggregate

def predicted_sex_reference(sex_ok, sex_status, sex_diagnostics, evaluated):
    """Reported diagnostics of the retina-predicted sex proxy. Scalars only."""
    if not sex_ok:
        return {'status': 'PLACEHOLDER', 'reason': str(sex_status)}
    d = sex_diagnostics or {}
    frac = d.get('aireadi_fraction_predicted_female')
    if frac is None or not math.isfinite(float(frac)):
        frac_out = None
    elif min(float(frac), 1.0 - float(frac)) * evaluated >= FLOOR + 0.0005 * evaluated:
        frac_out = rounded(frac)
    else:
        frac_out = 'suppressed_cell_below_20'
    return {'status': 'computed', 'role': 'adverse_comparator_retina_derived_sex_proxy',
            'brset_person_cv_auroc_selected_C': rounded(d.get('person_cv_auroc_selected_C')),
            'brset_cv_auroc_includes_C_selection_optimism': True,
            'aireadi_fraction_predicted_female': frac_out,
            'aireadi_mean_predicted_female_probability': rounded(d.get('aireadi_mean_predicted_female_probability')),
            'aireadi_sex_truth_available': False,
            'interpretation': PARAMETERS['interpretation_rules']['sex_proxy_beaten']}


def summarize(base, predictions, counts, *, sex_status, sex_diagnostics=None, age_only, reconciliation,
              inference_checks):
    from bran_missingness_stress_metrics_v1 import safe_coverage
    from bran_multisource_outcome_metrics_v2 import validate_counts
    validate_counts(counts, base.folds)
    rows = base.cohort & base.rm
    require(int(rows.sum()) >= 100, 'population_support_below_100')
    hb = np.where(rows, base.target[:, HB], np.nan)
    require(np.isfinite(hb[rows]).all(), 'haemoglobin_target_not_finite')
    names = [name for name, arm, _ in ARMS if arm in predictions]
    require(all(name in names for name, _, _ in ARMS if name not in OPTIONAL_ARMS), 'required_arm_absent')
    sex_ok = SEX_ARM_NAME in names
    require(sex_ok == (sex_status == 'computed'), 'predicted_sex_status_mismatch')
    require(isinstance(age_only, dict) and np.shape(age_only.get('fold_scores')) == (5, base.n)
            and float(age_only.get('max_abs_difference', np.inf)) <= AGE_REPLAY_TOLERANCE, 'age_only_models_contract')
    fold_scores_by_arm = {AGE_ONLY: age_only['fold_scores']}
    result = {
        'schema': SCHEMA_AGGREGATE, 'analysis': 'fig4_low_hb_clinical_use', 'encoder_version': 'R7',
        'figure_target': PARAMETERS['figure_target'],
        'population': {'definition': PARAMETERS['population'],
                       'evaluated_lower_bound_20': int(rows.sum()) // FLOOR * FLOOR,
                       'coverage_within_cbc_cohort': safe_coverage(base.rm[base.cohort])},
        'settings': dict(PARAMETERS['settings']),
        'reference_arms': dict(PARAMETERS['reference_arms']),
        'cutoff_definitions': CUTOFFS,
        'who_sex_specific_cutoffs': WHO_SEX_SPECIFIC,
        'predicted_sex_reference': predicted_sex_reference(sex_ok, sex_status, sex_diagnostics, int(rows.sum())),
        'age_only_reference': {
            'status': 'replayed', 'source_arm': ebc.REF_IV,
            'max_abs_difference_g_dl': float(age_only['max_abs_difference']),
            'tolerance_g_dl': AGE_REPLAY_TOLERANCE,
            'selected_alpha_by_fold': [float(a) for a in age_only['selected_alpha_by_fold']],
            'cut_and_risk_map_source': 'own_fold_model_training_scores',
            'reason': PARAMETERS['age_only_reference']['reason']},
        'cutoffs': {key: cutoff_block(key, hb, rows, base.folds, counts, predictions, names, sex_status,
                                      fold_scores_by_arm)
                    for key in CUTOFFS},
        'ebc_reconciliation': reconciliation,
        'inference_checks': dict(inference_checks),
        'bootstrap': {'draws': DRAWS, 'seed': BOOTSTRAP_SEED, 'minimum_valid': MIN_VALID,
                      'sampling': 'paired_participant_within_outer_fold'},
        'disclosure': dict(PARAMETERS['disclosure']),
        'limitations': list(LIMITATIONS),
        'encoder_updated': False, 'native_heads_refit': False, 'patient_level_output_emitted': False,
    }
    return result


TOP_LEVEL = {'schema', 'analysis', 'encoder_version', 'figure_target', 'population', 'settings', 'reference_arms',
             'cutoff_definitions', 'who_sex_specific_cutoffs', 'predicted_sex_reference', 'age_only_reference', 'cutoffs',
             'ebc_reconciliation', 'inference_checks', 'bootstrap', 'disclosure', 'limitations', 'encoder_updated',
             'native_heads_refit', 'patient_level_output_emitted'}
COUNT_KEYS = {'supported', 'total', 'evaluated', 'below_cutoff', 'at_or_above_cutoff', 'evaluated_lower_bound_20',
              'below_cutoff_lower_bound_20', 'at_or_above_cutoff_lower_bound_20'}


def validate_aggregate(value):
    """Check the fixed top-level keys, scalar-only values, count floor and rounding of reported cells."""
    require(type(value) is dict and set(value) == TOP_LEVEL and value['schema'] == SCHEMA_AGGREGATE,
            'aggregate_top_level')
    require(value['patient_level_output_emitted'] is False and value['encoder_updated'] is False
            and value['native_heads_refit'] is False, 'aggregate_flags')
    require(set(value['cutoffs']) == set(CUTOFFS), 'aggregate_cutoffs')
    for key, block in value['cutoffs'].items():
        require(block.get('status') == 'admitted' or block.get('result') == 'PLACEHOLDER', 'aggregate_placeholder')
        if key == 'below_12':
            require(block.get('status') == 'admitted', 'primary_cutoff_not_admitted')

    def walk(x, key=None, in_cells=False):
        require(type(x) in (dict, list, str, bool, int, float, type(None)), 'aggregate_value_type')
        if type(x) is dict:
            require(all(type(k) is str for k in x), 'aggregate_key_type')
            for k, v in x.items():
                walk(v, k, in_cells)
        elif type(x) is list:
            require(len(x) <= 16, 'aggregate_list_too_long')
            for v in x:
                walk(v, key, in_cells)
        elif type(x) is float:
            require(math.isfinite(x), 'aggregate_nonfinite')
            if in_cells and key in ('value', 'ci95'):
                require(round(x, DECIMALS) == x, 'aggregate_value_not_rounded')
        elif type(x) is int and not isinstance(x, bool) and key in COUNT_KEYS:
            require(x == 0 or x >= FLOOR, 'aggregate_small_count')

    for k, v in value.items():
        walk(v, k, in_cells=(k == 'cutoffs'))
