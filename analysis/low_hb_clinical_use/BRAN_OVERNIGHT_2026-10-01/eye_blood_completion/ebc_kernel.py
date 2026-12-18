"""Array kernel for the BRAN R7 eye_blood_completion analysis.

This module does no file, network or console I/O. The caller checks source and
checkpoint hashes and holds the machine-wide heavy-job lock. Functions return
in-memory arrays for the caller or aggregates that pass small-cell checks.

Contexts scored with the held-out fold checkpoint of every participant
  (i)   whole CBC hidden (values and flags), retina visible
  (ii)  whole CBC hidden, retina hidden
  (iii) all 43 clinical values and flags hidden, retina and typed age visible
  (iv)  age-only reference, a fitted ridge on the fold typed-age encoding,
        because the native model abstains when no physiology is visible
"""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np

from bran_clinical_semantics_v1 import CBC_FIELDS, CANONICAL_UNITS

SCHEMA_AGGREGATE = 'bran-r7-eye-blood-completion-aggregate-v1'
SCHEMA_PROTOCOL = 'bran-r7-eye-blood-completion-protocol-v1'
FLOOR = 20
DRAWS = 1000
MIN_VALID = 900
BOOTSTRAP_SEED = 99221          # identical to U2 so U2 cells reconcile exactly
INNER_SEED = 20261001
SEX_SEED = 20261002
ALPHAS = tuple(float(10.0 ** (i / 2.0 - 2.0)) for i in range(13))
INNER_FOLDS = 5
PCA_COMPONENTS = 64
HB_CUTOFFS = (12.0, 13.0)
SPECIFICITY_TARGETS = (0.8, 0.9)
DETECTION_MIN_CASES = 50
CALIBRATION_EDGES = (11.0, 12.0, 13.0, 14.0, 15.0, 16.0)
SEX_C_GRID = (0.001, 0.01, 0.1, 1.0)
SEX_MIN_CLASS_PEOPLE = 200
U2_TOLERANCE = 1e-6
HB = CBC_FIELDS.index('hemoglobin')

BRAN_I = 'bran_i_cbc_hidden_with_retina'
BRAN_II = 'bran_ii_cbc_hidden_no_retina'
BRAN_III = 'bran_iii_retina_and_age_only'
REF_IV = 'ref_iv_age_only'
MEDIAN = 'training_median'
RIDGE_CLIN = 'ridge_noncbc_age'
RIDGE_PCA = 'ridge_pca64_age'
RIDGE_BOTH = 'ridge_noncbc_pca64_age'
RIDGE_AGE_SEX = 'ridge_age_predsex'
RIDGE_CLIN_SEX = 'ridge_noncbc_age_predsex'
RIDGE_BOTH_SEX = 'ridge_noncbc_pca64_age_predsex'
STACK_II = 'stack_ii_age'
STACK_II_SEX = 'stack_ii_age_predsex'
U2_RIDGE = 'u2_ridge_alpha1'

NATIVE_ARMS = (BRAN_I, BRAN_II, BRAN_III)
MAIN_COMPARATORS = (REF_IV, MEDIAN, RIDGE_CLIN, RIDGE_PCA, RIDGE_BOTH)
SEX_ARMS = (RIDGE_AGE_SEX, RIDGE_CLIN_SEX, RIDGE_BOTH_SEX, STACK_II, STACK_II_SEX)
COHORT = 'cbc_cohort'
RETINA = 'cbc_cohort_with_retina'
POPULATION_ARMS = {
    COHORT: (BRAN_I, BRAN_II, REF_IV, MEDIAN, RIDGE_CLIN, RIDGE_BOTH),
    RETINA: (BRAN_I, BRAN_II, BRAN_III, REF_IV, MEDIAN, RIDGE_CLIN, RIDGE_PCA, RIDGE_BOTH),
}
CONTRASTS = {
    COHORT: (
        ('i_minus_ii', BRAN_I, BRAN_II),
        ('ii_minus_ridge_noncbc_age', BRAN_II, RIDGE_CLIN),
        ('i_minus_ridge_noncbc_pca64_age', BRAN_I, RIDGE_BOTH),
        ('i_minus_training_median', BRAN_I, MEDIAN),
        ('ii_minus_training_median', BRAN_II, MEDIAN),
    ),
    RETINA: (
        ('i_minus_ii', BRAN_I, BRAN_II),
        ('iii_minus_iv', BRAN_III, REF_IV),
        ('iii_minus_training_median', BRAN_III, MEDIAN),
        ('iii_minus_ridge_pca64_age', BRAN_III, RIDGE_PCA),
        ('ii_minus_ridge_noncbc_age', BRAN_II, RIDGE_CLIN),
        ('i_minus_ridge_noncbc_pca64_age', BRAN_I, RIDGE_BOTH),
    ),
}
SEX_CONTRASTS = (
    ('iii_minus_ridge_age_predsex', BRAN_III, RIDGE_AGE_SEX),
    ('ridge_noncbc_age_predsex_minus_ridge_noncbc_age', RIDGE_CLIN_SEX, RIDGE_CLIN),
    ('stack_ii_age_predsex_minus_stack_ii_age', STACK_II_SEX, STACK_II),
    ('i_minus_stack_ii_age_predsex', BRAN_I, STACK_II_SEX),
)
DETECTION_EXCLUDED = (MEDIAN, U2_RIDGE)
FULL_METRICS = ('mae', 'bias', 'rmse', 'r2', 'pearson_r', 'mae_skill_vs_training_median',
                'mse_skill_vs_training_median')
STRATUM_METRICS = ('mae', 'bias', 'rmse')
DELTA_METRICS = ('mae', 'rmse', 'r2', 'mae_skill_vs_training_median')
FIGURE_PANEL_MAP = {
    '2c': 'context_iii_retina_and_age_only_against_iv_age_only_for_nine_fields',
    '4b': 'paired_i_minus_ii_for_nine_fields_and_hb_strata',
    '4c': 'nine_fields_whole_cbc_hidden_against_training_median_and_ridge_comparators',
    '4d': 'hb_below_12_and_13_detection_from_predicted_hb_in_i_ii_iii',
}

PARAMETERS = {
    'analysis': 'eye_blood_completion',
    'figures': ['2c', '4b', '4c', '4d'],
    'figure_panel_map': dict(FIGURE_PANEL_MAP),
    'encoder_version': 'R7', 'checkpoint_role': 'R', 'outer_folds': 5,
    'scoring': 'each_participant_scored_once_by_its_held_out_outer_fold_checkpoint',
    'checkpoint_replay': 'every_fold_checkpoint_reloaded_and_all_three_contexts_replayed_exactly',
    'cohort_rule': 'all_nine_cbc_originally_observed_and_some_noncbc_physiology_present_U2_rule',
    'retina_population': 'cbc_cohort_with_visible_retinal_features',
    'contexts': {
        'i': 'whole_cbc_values_and_flags_erased_retina_visible_native_cbc_head',
        'ii': 'whole_cbc_values_and_flags_erased_retina_hidden_native_cbc_head',
        'iii': 'all_43_clinical_values_and_flags_erased_retina_and_typed_age_visible_native_cbc_head',
        'iv': 'age_only_reference_ridge_on_fold_typed_age7_because_native_model_abstains_without_physiology',
    },
    'comparators': {
        MEDIAN: 'outer_training_field_median_U1_donor_rule',
        REF_IV: 'ridge_on_fold_typed_age7',
        RIDGE_CLIN: 'ridge_on_U1_noncbc_design_train_median_filled_values_masks_age7',
        RIDGE_PCA: 'ridge_on_retinal_pca64_scores_age7_and_retina_indicator',
        RIDGE_BOTH: 'ridge_on_U1_noncbc_design_retinal_pca64_scores_and_retina_indicator',
    },
    'sex_interpretation_arms': {
        RIDGE_AGE_SEX: 'ridge_on_age7_predicted_female_probability_and_retina_indicator',
        RIDGE_CLIN_SEX: 'ridge_on_U1_noncbc_design_predicted_female_probability_and_retina_indicator',
        RIDGE_BOTH_SEX: 'ridge_on_U1_noncbc_design_pca64_predicted_female_probability_and_retina_indicator',
        STACK_II: 'ridge_on_cross_fitted_context_ii_prediction_age7_and_retina_indicator',
        STACK_II_SEX: 'ridge_on_cross_fitted_context_ii_prediction_age7_predicted_female_probability_and_retina_indicator',
    },
    'reconciliation_only_arm': {U2_RIDGE: 'U1_fixed_ridge_alpha1_recipe_used_only_to_reconcile_U2'},
    'ridge': {'alphas': list(ALPHAS), 'inner_folds': INNER_FOLDS, 'inner_seed': INNER_SEED,
              'selection': 'minimum_pooled_inner_mse_ties_to_larger_alpha',
              'scaling': 'donor_standardization_population_sd', 'fit_intercept': True,
              'donors': 'outer_training_with_field_observed_and_some_noncbc_physiology_U1_rule',
              'solver': 'exact_svd_path_equivalent_to_StandardScaler_plus_sklearn_Ridge'},
    'retinal_pca': {'components': PCA_COMPONENTS, 'input': 'fold_checkpoint_retinal_standardization',
                    'fit_rows': 'outer_training_with_visible_retina', 'svd_solver': 'full',
                    'missing_retina': 'scores_zero_with_retina_indicator'},
    'bootstrap': {'draws': DRAWS, 'seed': BOOTSTRAP_SEED, 'minimum_valid': MIN_VALID,
                  'sampling': 'paired_participant_within_outer_fold', 'interval': 'percentile_95',
                  'scope': 'fixed_fits_not_model_selection_uncertainty'},
    'metrics': {'mae': 'mean_absolute_error_original_units', 'bias': 'mean_prediction_minus_truth',
                'rmse': 'root_mean_squared_error', 'r2': 'one_minus_mse_over_evaluation_variance',
                'pearson_r': 'pearson_correlation', 'mae_skill_vs_training_median': 'one_minus_mae_over_median_mae',
                'mse_skill_vs_training_median': 'one_minus_mse_over_median_mse'},
    'hb_detection': {'cutoffs_g_dl': list(HB_CUTOFFS), 'score': 'negative_predicted_hemoglobin',
                     'contexts': ['i', 'ii', 'iii'], 'auroc': 'participant_weighted_outer_fold_auroc',
                     'specificity_targets': list(SPECIFICITY_TARGETS),
                     'threshold_rule': 'quantile_of_held_out_predictions_of_outer_training_non_cases',
                     'roc_read_sensitivity': 'descriptive_pooled_evaluation_roc_point',
                     'admission_minimum_per_class': DETECTION_MIN_CASES},
    'hb_calibration_band_edges_g_dl': list(CALIBRATION_EDGES),
    'hb_regression_strata_g_dl': [12.0],
    'sex_interpretation': {'role': 'understanding_not_a_gate', 'source': 'BRSET_patient_sex_codebook_1_male_2_female',
                           'features': 'authenticated_BRSET_V2_retinal_feature_cache_person_mean',
                           'classifier': 'StandardScaler_L2_logistic_lbfgs_max5000',
                           'c_grid': list(SEX_C_GRID), 'person_cv_folds': 5, 'seed': SEX_SEED,
                           'selection': 'maximum_person_cv_auroc_ties_to_smaller_C',
                           'minimum_people_per_class': SEX_MIN_CLASS_PEOPLE,
                           'application': 'unchanged_classifier_on_AI_READI_raw_pooled_retinal_features',
                           'missing_inputs': 'PLACEHOLDER_with_fixed_reason_code'},
    'u2_reconciliation': {'tolerance': U2_TOLERANCE, 'fail_closed': True,
                          'cells': 'U1_completion_metric_on_cohort_for_median_ridge_alpha1_i_ii'},
    'disclosure': {'floor': FLOOR, 'rule': 'counts_below_20_suppressed_with_complement',
                   'nested_population_counts': 'released_as_lower_bounds_floored_to_20',
                   'row_level_output': False},
    'encoder_updated': False, 'native_heads_refit': False,
    'patient_level_output_permitted': False,
}


class ContractFailure(ValueError):
    """Technical failure with a fixed code. The code never contains row values."""

    def __init__(self, code):
        super().__init__(code)
        self.code = str(code)


class SexUnavailable(ValueError):
    """The sex interpretation input could not be bound. Reported as PLACEHOLDER."""

    def __init__(self, code):
        super().__init__(code)
        self.code = str(code)


def require(ok, code='eye_blood_completion_contract_failed'):
    if not ok:
        raise ContractFailure(code)


# Cohort

def cbc_slots(paired):
    names = tuple(getattr(paired, 'names', ()))
    require(len(names) == 59 and all(f in names for f in CBC_FIELDS), 'cbc_field_names_absent')
    return tuple(names.index(f) for f in CBC_FIELDS)


def cohort_arrays(paired):
    """Replicates the U1 cohort, erasure and target rules exactly."""
    import bran_v5_completion_utility_readout_u1 as readout
    folds = np.asarray(getattr(paired, 'folds', None))
    require(folds.ndim == 1 and folds.dtype.kind in 'iu' and len(folds) >= 100
            and set(np.unique(folds).tolist()) == set(range(5)), 'outer_fold_contract')
    n = len(folds)
    slots = cbc_slots(paired)
    c = np.asarray(paired.c)
    cm = np.asarray(paired.cm)
    require(c.shape == (n, 59) and c.dtype.kind == 'f' and cm.shape == (n, 59) and cm.dtype == np.bool_,
            'clinical_container_contract')
    eligible = tuple(int(x) for x in paired.eligible_indices)
    require(len(eligible) == 43 and len(set(eligible)) == 43 and all(0 <= x < 48 for x in eligible)
            and set(slots) <= set(eligible), 'eligible_input_contract')
    r = np.asarray(paired.r)
    rm = np.asarray(paired.rm)
    require(r.shape == (n, 384) and r.dtype.kind == 'f' and rm.shape == (n,) and rm.dtype == np.bool_
            and np.isfinite(r[rm]).all(), 'retinal_input_contract')
    values = c.astype(float, copy=False)
    erased_c, erased_cm = readout.erase_cbc(values, cm, slots, eligible)
    require(not erased_cm[:, slots].any() and np.all(erased_c[:, slots] == 0), 'cbc_erasure_failed')
    noncbc = tuple(s for s in eligible if s not in set(slots))
    observed = cm[:, slots] & np.isfinite(values[:, slots])
    target = np.where(observed, values[:, slots], np.nan)
    some_noncbc = erased_cm[:, noncbc].any(axis=1)
    cohort = observed.all(axis=1) & some_noncbc
    require(int(cohort.sum()) >= 100 and int((cohort & rm).sum()) >= 100, 'cohort_support_below_100')
    return SimpleNamespace(n=n, folds=folds.astype(np.int64), slots=slots, eligible=eligible, noncbc=noncbc,
                           erased_c=erased_c, erased_cm=erased_cm, observed=observed, target=target,
                           some_noncbc=some_noncbc, cohort=cohort, rm=rm.copy(), r=r)


# Native inference

def _infer_contexts(model, t, hidden, mask, paired, age, rows, slots):
    import torch
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_inference_v2 import infer_native
    from bran_multisource_outcomes_v2 import subset_age
    c, cm = t.clinical(hidden, mask)
    r, rm = t.retinal(paired.r, paired.rm)
    require(not cm[:, slots].any(), 'cbc_flags_visible_after_transform')
    local_age = subset_age(age, rows)
    args = (tensor(c[rows]), tensor(cm[rows], torch.bool), tensor(r[rows]), tensor(rm[rows], torch.bool),
            local_age, t.age_mean, t.age_scale)
    out = {}
    for arm, route in ((BRAN_I, 'both'), (BRAN_II, 'clinical')):
        item = infer_native(model, *args, route=route)
        # Exactly the U2 back-transformation, so U2 cells reconcile bit for bit.
        out[arm] = (item.cbc_standardized.numpy() * t.clinical_iqr[list(slots)] + t.clinical_median[list(slots)])
        visible = cm[rows].any(axis=1) | (rm[rows] if route == 'both' else False)
        require(np.array_equal(item.abstained.numpy(), ~visible), 'unexpected_abstention_pattern')
    erased = np.zeros_like(c[rows])
    erased_mask = np.zeros_like(cm[rows])
    item = infer_native(model, tensor(erased), tensor(erased_mask, torch.bool), args[2], args[3],
                        local_age, t.age_mean, t.age_scale, route='retinal')
    require(np.array_equal(item.abstained.numpy(), ~rm[rows]), 'context_iii_abstention_not_retina_only')
    out[BRAN_III] = (item.cbc_standardized.numpy() * t.clinical_iqr[list(slots)] + t.clinical_median[list(slots)])
    return out, r


def native_contexts(paired, provider, progress=None):
    """Held-out native CBC predictions in original units for contexts i, ii and iii.

    Every fold checkpoint is loaded twice and all three contexts are replayed
    with exact equality. Returns local arrays only.
    """
    import bran_r7_fixed_state_p1 as p1
    import bran_v5_completion_utility_readout_u1 as readout
    from bran_multisource_age_v2 import normalize_age
    from bran_multisource_outcomes_v2 import original_age
    base = cohort_arrays(paired)
    p1.validate_evaluation_inputs(paired, provider)
    slots = base.slots
    hidden, mask = readout.erase_cbc(paired.c, paired.cm, slots, paired.eligible_indices)
    require(not mask[:, slots].any() and np.all(hidden[:, slots] == 0), 'cbc_erasure_failed')
    age = original_age(paired)
    n = base.n
    predictions = {arm: np.full((n, 9), np.nan) for arm in NATIVE_ARMS}
    age7, retina_std = {}, {}
    for fold in range(5):
        rows = np.flatnonzero(base.folds == fold)
        require(len(rows) > 0, 'empty_outer_fold')
        if progress:
            progress('native_inference', fold)
        model, t = provider(fold)
        before, pin, grad = p1._validate_r7(model, t, fold, slots, paired.transforms[fold])
        values, r_std = _infer_contexts(model, t, hidden, mask, paired, age, rows, slots)
        require(p1._role_unchanged(before, pin, grad, model, t), 'checkpoint_changed_during_inference')
        age7[fold] = normalize_age(age, t.age_mean, t.age_scale).numpy().astype(np.float64)
        retina_std[fold] = np.asarray(r_std, dtype=np.float64)
        if progress:
            progress('checkpoint_replay', fold)
        reloaded, rt = provider(fold)
        require(reloaded is not model, 'checkpoint_replay_not_independent')
        rb, rp, rg = p1._validate_r7(reloaded, rt, fold, slots, paired.transforms[fold])
        replay, _ = _infer_contexts(reloaded, rt, hidden, mask, paired, age, rows, slots)
        require(all(np.array_equal(values[a], replay[a], equal_nan=True) for a in NATIVE_ARMS),
                'checkpoint_replay_mismatch')
        require(p1._role_unchanged(rb, rp, rg, reloaded, rt), 'checkpoint_changed_during_replay')
        for arm in NATIVE_ARMS:
            predictions[arm][rows] = values[arm]
        del model, reloaded
    require(all(np.isfinite(predictions[a][base.cohort]).all() for a in (BRAN_I, BRAN_II)),
            'native_cohort_predictions_not_finite')
    require(np.isfinite(predictions[BRAN_III][base.cohort & base.rm]).all()
            and np.isnan(predictions[BRAN_III][~base.rm]).all(), 'context_iii_support_contract')
    checks = {'all_five_checkpoints_replayed_exactly': True,
              'cbc_values_and_flags_erased_in_i_and_ii': True,
              'all_clinical_values_and_flags_erased_in_iii': True,
              'context_iii_abstains_exactly_without_retina': True,
              'no_abstention_in_cbc_cohort_for_i_and_ii': True}
    return predictions, age7, retina_std, checks


# Ridge

def _standardize(train, test):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return (train - mean) / scale, (test - mean) / scale


def ridge_path(x_train, y_train, x_test, alphas):
    """Exact ridge predictions for several penalties.

    Equivalent to StandardScaler followed by sklearn Ridge(fit_intercept=True).
    """
    xtr = np.asarray(x_train, dtype=np.float64)
    xte = np.asarray(x_test, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64)
    require(xtr.ndim == 2 and xte.ndim == 2 and xtr.shape[1] == xte.shape[1] and ytr.shape == (len(xtr),)
            and len(xtr) >= 2 and np.isfinite(xtr).all() and np.isfinite(xte).all() and np.isfinite(ytr).all(),
            'ridge_input_contract')
    s_tr, s_te = _standardize(xtr, xte)
    y_mean = float(ytr.mean())
    u, s, vt = np.linalg.svd(s_tr, full_matrices=False)
    uy = u.T @ (ytr - y_mean)
    alphas = np.asarray(alphas, dtype=np.float64)
    shrink = s[:, None] / (s[:, None] ** 2 + alphas[None, :])
    coefficients = vt.T @ (shrink * uy[:, None])
    return s_te @ coefficients + y_mean


def inner_assignment(count, outer_fold, field):
    rng = np.random.default_rng([INNER_SEED, int(outer_fold), int(field), int(count)])
    order = rng.permutation(count)
    ids = np.empty(count, dtype=np.int64)
    ids[order] = np.arange(count) % INNER_FOLDS
    return ids


def tuned_ridge(x_train, y_train, x_test, inner_ids, alphas=ALPHAS):
    require(len(np.unique(inner_ids)) == INNER_FOLDS, 'inner_cv_support')
    loss = np.zeros(len(alphas))
    for f in range(INNER_FOLDS):
        fit = inner_ids != f
        held = ~fit
        pred = ridge_path(x_train[fit], y_train[fit], x_train[held], alphas)
        loss += ((pred - y_train[held, None]) ** 2).sum(axis=0)
    loss /= len(y_train)
    best = float(loss.min())
    index = max(i for i in range(len(alphas)) if loss[i] <= best * (1 + 1e-12) + 1e-15)
    prediction = ridge_path(x_train, y_train, x_test, [alphas[index]])[:, 0]
    return prediction, float(alphas[index])


def fit_comparators(base, age7, retina_std, native_ii, p_female=None, progress=None):
    """Outer-fold comparator predictions in original units. Local arrays only."""
    from sklearn.decomposition import PCA
    import bran_v5_completion_utility_readout_u1 as readout
    n = base.n
    arms = (MEDIAN, U2_RIDGE, *[a for a in MAIN_COMPARATORS if a != MEDIAN])
    if p_female is not None:
        p_female = np.asarray(p_female, dtype=np.float64)
        require(p_female.shape == (n,) and np.isfinite(p_female[base.rm]).all()
                and np.isnan(p_female[~base.rm]).all(), 'predicted_sex_contract')
        arms = arms + SEX_ARMS
    native_ii = np.asarray(native_ii, dtype=np.float64)
    require(native_ii.shape == (n, 9), 'native_ii_contract')
    out = {a: np.full((n, 9), np.nan) for a in arms}
    alpha_log = {a: {f: [] for f in CBC_FIELDS} for a in arms if a not in (MEDIAN, U2_RIDGE)}
    pca_variance = []
    rmf = base.rm.astype(np.float64)[:, None]
    for k in range(5):
        if progress:
            progress('comparator_fit', k)
        train = base.folds != k
        test = base.folds == k
        test_cohort = test & base.cohort
        design = readout._noncbc_design(base.erased_c, base.erased_cm, base.noncbc, train, age7[k])
        age = age7[k]
        rs = retina_std[k]
        fit_rows = train & base.rm
        require(int(fit_rows.sum()) > PCA_COMPONENTS + 1, 'pca_support')
        pca = PCA(n_components=PCA_COMPONENTS, svd_solver='full').fit(rs[fit_rows])
        pca_variance.append(float(np.sum(pca.explained_variance_ratio_)))
        scores = np.zeros((n, PCA_COMPONENTS))
        scores[base.rm] = pca.transform(rs[base.rm])
        blocks = {REF_IV: age, RIDGE_CLIN: design,
                  RIDGE_PCA: np.hstack((scores, age, rmf)),
                  RIDGE_BOTH: np.hstack((design, scores, rmf))}
        pf = None
        if p_female is not None:
            fill = float(np.mean(p_female[fit_rows]))
            pf = np.where(base.rm, p_female, fill)[:, None]
            blocks.update({RIDGE_AGE_SEX: np.hstack((age, pf, rmf)),
                           RIDGE_CLIN_SEX: np.hstack((design, pf, rmf)),
                           RIDGE_BOTH_SEX: np.hstack((design, scores, pf, rmf))})
        for j in range(9):
            donor = train & base.some_noncbc & base.observed[:, j]
            require(int(donor.sum()) >= FLOOR, 'comparator_donor_support')
            y = base.target[donor, j]
            out[MEDIAN][test, j] = float(np.median(y))
            if test_cohort.any():
                out[U2_RIDGE][test_cohort, j] = readout._ridge_predict(design, donor, base.target[:, j], test_cohort)
            ids = inner_assignment(int(donor.sum()), k, j)
            for arm, x in blocks.items():
                pred, alpha = tuned_ridge(x[donor], y, x[test], ids)
                out[arm][test, j] = pred
                alpha_log[arm][CBC_FIELDS[j]].append(alpha)
            if pf is not None:
                # Cross-fitted stacking. Donor inputs are the donors' own held-out
                # context ii predictions from their own outer-fold checkpoints.
                native = native_ii[:, j]
                stack_donor = donor & np.isfinite(native)
                stack_test = test & np.isfinite(native)
                require(int(stack_donor.sum()) >= FLOOR, 'stack_donor_support')
                filled = np.nan_to_num(native)[:, None]
                stack_blocks = {STACK_II: np.hstack((filled, age, rmf)),
                                STACK_II_SEX: np.hstack((filled, age, pf, rmf))}
                sids = inner_assignment(int(stack_donor.sum()), k, 100 + j)
                for arm, x in stack_blocks.items():
                    pred, alpha = tuned_ridge(x[stack_donor], base.target[stack_donor, j], x[stack_test], sids)
                    out[arm][stack_test, j] = pred
                    alpha_log[arm][CBC_FIELDS[j]].append(alpha)
    diagnostics = {'selected_alpha_by_fold': alpha_log,
                   'pca64_explained_variance_by_fold': pca_variance}
    return out, diagnostics


# BRSET sex

SEX_CODE_MAP = {'1': 0.0, '2': 1.0}


def bind_brset_sex(header, rows, source_rows, relative_paths):
    """Align BRSET patient_sex codes to feature rows. Female indicator, NaN if blank."""
    header = list(header)
    require(len(header) == len(set(header)) and 'image_id' in header, 'brset_header_contract')
    if 'patient_sex' not in header:
        raise SexUnavailable('brset_patient_sex_column_absent')
    image_index, sex_index = header.index('image_id'), header.index('patient_sex')
    require(all(len(row) == len(header) for row in rows), 'brset_row_width_contract')
    source_rows = np.asarray(source_rows)
    require(source_rows.ndim == 1 and source_rows.dtype.kind in 'iu' and len(source_rows) == len(relative_paths)
            and len(source_rows) > 0 and int(source_rows.min()) >= 0 and int(source_rows.max()) < len(rows)
            and len(np.unique(source_rows)) == len(source_rows), 'brset_source_row_contract')
    if any(str(rows[int(s)][image_index]) + '.jpg' != str(p) for s, p in zip(source_rows, relative_paths)):
        raise SexUnavailable('brset_row_alignment_failed')
    codes = [str(rows[int(s)][sex_index]).strip() for s in source_rows]
    if set(codes) - set(SEX_CODE_MAP) - {''}:
        raise SexUnavailable('brset_patient_sex_unexpected_code')
    return np.asarray([SEX_CODE_MAP.get(code, np.nan) for code in codes], dtype=np.float64)


def person_level(features, groups, female):
    features = np.asarray(features, dtype=np.float64)
    groups = np.asarray(groups)
    female = np.asarray(female, dtype=np.float64)
    require(features.ndim == 2 and features.shape[1] == 384 and groups.shape == (len(features),)
            and female.shape == (len(features),) and np.isfinite(features).all(), 'brset_feature_contract')
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.zeros((len(unique), 384))
    np.add.at(sums, inverse, features)
    means = sums / counts[:, None]
    known = np.isfinite(female)
    ones = np.bincount(inverse[known], weights=female[known], minlength=len(unique))
    seen = np.bincount(inverse[known], minlength=len(unique))
    label = np.full(len(unique), np.nan)
    consistent = (seen > 0) & ((ones == 0) | (ones == seen))
    label[consistent] = (ones[consistent] == seen[consistent]).astype(float)
    inconsistent = int(((seen > 0) & ~consistent).sum())
    return means, label, inconsistent, int(len(features))


def fit_sex_classifier(x_people, y_people):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    keep = np.isfinite(y_people)
    x, y = x_people[keep], y_people[keep].astype(int)
    if min(int((y == 0).sum()), int((y == 1).sum())) < SEX_MIN_CLASS_PEOPLE:
        raise SexUnavailable('brset_sex_support_insufficient')
    rng = np.random.default_rng(SEX_SEED)
    ids = np.empty(len(y), dtype=np.int64)
    ids[rng.permutation(len(y))] = np.arange(len(y)) % 5

    def build(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver='lbfgs', max_iter=5000))

    def fit(model, xx, yy):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(xx, yy)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise SexUnavailable('brset_sex_classifier_not_converged')
        return model

    scores = {}
    for c in SEX_C_GRID:
        oof = np.full(len(y), np.nan)
        for f in range(5):
            tr, te = ids != f, ids == f
            oof[te] = fit(build(c), x[tr], y[tr]).predict_proba(x[te])[:, 1]
        scores[c] = float(roc_auc_score(y, oof))
    best = max(scores.values())
    chosen = min(c for c in SEX_C_GRID if scores[c] >= best - 1e-12)
    model = fit(build(chosen), x, y)
    diagnostics = {'selected_C': float(chosen), 'person_cv_auroc_selected_C': scores[chosen],
                   'person_cv_auroc_by_C': {str(c): scores[c] for c in SEX_C_GRID},
                   'cv_auroc_includes_C_selection_optimism': True,
                   'people_lower_bound_20': int(len(y)) // FLOOR * FLOOR,
                   'female_fraction': round(float(y.mean()), 3)}
    return model, diagnostics


def apply_sex_classifier(model, r, rm):
    r = np.asarray(r, dtype=np.float64)
    rm = np.asarray(rm, dtype=bool)
    p = np.full(len(r), np.nan)
    if rm.any():
        p[rm] = model.predict_proba(r[rm])[:, 1]
    require(np.isfinite(p[rm]).all(), 'predicted_sex_not_finite')
    return p


def sex_inputs_from_brset(features, groups, female, r, rm, cohort):
    """Fit on BRSET people, apply to AI-READI. Returns p_female and aggregate diagnostics."""
    means, label, inconsistent, images = person_level(features, groups, female)
    model, diagnostics = fit_sex_classifier(means, label)
    p = apply_sex_classifier(model, r, rm)
    from bran_missingness_stress_metrics_v1 import safe_coverage
    rows = cohort & rm
    diagnostics.update({
        'images_lower_bound_20': images // FLOOR * FLOOR,
        'people_with_inconsistent_sex_codes': (inconsistent if inconsistent >= FLOOR else
                                               ('none' if inconsistent == 0 else 'fewer_than_20')),
        'aireadi_retina_population_coverage': safe_coverage(rows[cohort]),
        'aireadi_mean_predicted_female_probability': round(float(np.mean(p[rows])), 3),
        'aireadi_fraction_predicted_female': round(float(np.mean(p[rows] >= 0.5)), 3),
        'aireadi_sex_truth_available': False,
    })
    return p, diagnostics


# Metrics

def interval(draws):
    draws = np.asarray(draws, dtype=np.float64)
    require(draws.shape == (DRAWS,), 'draw_shape')
    finite = draws[np.isfinite(draws)]
    if len(finite) < MIN_VALID:
        return None
    return [float(x) for x in np.quantile(finite, [0.025, 0.975])]


def _value(point, draws):
    point = float(point)
    return {'value': point if math.isfinite(point) else None,
            'ci95': interval(draws) if math.isfinite(point) else None}


def _regression_stats(weights, y, predictions, arms, reference):
    sw = weights.sum(axis=1)
    centre = float(np.mean(y))
    yc = y - centre
    ybar = weights @ yc / sw
    vy = weights @ (yc * yc) / sw - ybar ** 2
    out = {}
    for arm in arms:
        p = predictions[arm] - centre
        e = p - yc
        mae = weights @ np.abs(e) / sw
        mse = weights @ (e * e) / sw
        pbar = weights @ p / sw
        vp = weights @ (p * p) / sw - pbar ** 2
        cov = weights @ (yc * p) / sw - ybar * pbar
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.where(vp > 1e-12 * np.maximum(1.0, vy), cov / np.sqrt(vy * np.maximum(vp, 1e-300)), np.nan)
            r2 = 1.0 - mse / vy
        out[arm] = {'mae': mae, 'bias': weights @ e / sw, 'rmse': np.sqrt(mse), 'mse': mse, 'r2': r2,
                    'pearson_r': r}
    if reference in out:
        for arm in arms:
            with np.errstate(divide='ignore', invalid='ignore'):
                out[arm]['mae_skill_vs_training_median'] = 1.0 - out[arm]['mae'] / out[reference]['mae']
                out[arm]['mse_skill_vs_training_median'] = 1.0 - out[arm]['mse'] / out[reference]['mse']
    return out


def regression_cell(y, predictions, weights, arms, contrasts, metrics=FULL_METRICS):
    y = np.asarray(y, dtype=np.float64)
    require(np.isfinite(y).all() and all(np.isfinite(predictions[a]).all() for a in arms), 'regression_inputs')
    if len(y) < FLOOR:
        return {'status': 'unsupported_below_20'}
    point = _regression_stats(np.ones((1, len(y))), y, predictions, arms, MEDIAN)
    draws = _regression_stats(weights, y, predictions, arms, MEDIAN)
    result = {'status': 'supported', 'arms': {}, 'contrasts': {}}
    for arm in arms:
        result['arms'][arm] = {m: _value(point[arm][m][0], draws[arm][m]) for m in metrics if m in point[arm]}
    for name, left, right in contrasts:
        if left not in arms or right not in arms:
            continue
        cell = {'left': left, 'right': right}
        for m in DELTA_METRICS:
            if m in metrics and m in point[left]:
                cell['delta_' + m] = _value(point[left][m][0] - point[right][m][0], draws[left][m] - draws[right][m])
        result['contrasts'][name] = cell
    return result


def mae_point_and_draws(y, prediction, weights):
    e = np.abs(np.asarray(prediction, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    return float(e.mean()), weights @ e / weights.sum(axis=1)


def release_counts(total, below, above, exact=True):
    """Exact counts for the primary population. Nested populations get lower bounds.

    Lower bounds for a nested population stop exact small cells being derived
    by subtracting its counts from the exact counts of the enclosing cohort.
    """
    require(below + above == total, 'count_reconciliation_failed')
    if min(total, below, above) < FLOOR:
        return {'status': 'withheld_cell_below_20', 'reconciled': True}
    if exact:
        return {'status': 'released', 'evaluated': int(total), 'below_cutoff': int(below),
                'at_or_above_cutoff': int(above), 'reconciled': True}
    return {'status': 'released_lower_bound_20', 'evaluated_lower_bound_20': int(total) // FLOOR * FLOOR,
            'below_cutoff_lower_bound_20': int(below) // FLOOR * FLOOR,
            'at_or_above_cutoff_lower_bound_20': int(above) // FLOOR * FLOOR, 'reconciled': True}


def _threshold_flags(pred, positive, rows, folds, specificity):
    flagged = np.zeros(len(pred), dtype=bool)
    thresholds_ok = True
    for k in range(5):
        reference = rows & (folds != k) & ~positive
        if int(reference.sum()) < FLOOR:
            thresholds_ok = False
            continue
        cut = float(np.quantile(pred[reference], 1.0 - specificity))
        held = rows & (folds == k)
        flagged[held] = pred[held] < cut
    return flagged, thresholds_ok


def roc_sensitivity_at_specificity(pred, positive, weights, specificity):
    order = np.argsort(pred, kind='mergesort')
    ordered = pred[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    w = weights[:, order]
    cp = np.cumsum(w * positive[order][None, :], axis=1)[:, ends]
    cn = np.cumsum(w * (~positive[order])[None, :], axis=1)[:, ends]
    npos, nneg = cp[:, -1:], cn[:, -1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        spec = 1.0 - cn / nneg
        sens = cp / npos
    feasible = spec >= specificity - 1e-12
    value = np.where(feasible, sens, 0.0).max(axis=1)
    value[(npos[:, 0] <= 0) | (nneg[:, 0] <= 0)] = np.nan
    return value


def detection_cell(hb, predictions, rows, folds, counts, cutoff, arms, contrasts, exact_counts=True):
    import run_bran_overnight_diagnostic_v1 as auc
    positive = np.zeros(len(hb), dtype=bool)
    positive[rows] = hb[rows] < cutoff
    total = int(rows.sum())
    below = int((rows & positive).sum())
    block = {'cutoff_g_dl': float(cutoff), 'counts': release_counts(total, below, total - below, exact_counts)}
    if below < DETECTION_MIN_CASES or total - below < DETECTION_MIN_CASES:
        block['status'] = 'not_admitted_fewer_than_50_in_a_class'
        return block
    if any(not ((rows & (folds == k) & positive).any() and (rows & (folds == k) & ~positive).any())
           for k in range(5)):
        block['status'] = 'unsupported_fold_without_both_classes'
        return block
    y = positive.astype(np.float64)
    cols = np.flatnonzero(rows)
    weights = counts[:, cols].astype(np.float64)
    pos_c = positive[cols]
    block.update({'status': 'admitted', 'arms': {}, 'contrasts': {}})
    points, draws = {}, {}
    for arm in arms:
        pred = predictions[arm][:, HB]
        require(np.isfinite(pred[rows]).all(), 'detection_prediction_not_finite')
        score = np.where(rows, -pred, np.nan)
        points[arm] = auc.fold_weighted_auc(y, score, rows, folds)
        draws[arm] = auc._weighted_auc_draws(y, score, rows, folds, counts)
        cell = {'auroc': _value(points[arm], draws[arm]), 'training_fold_threshold': {}, 'roc_read_sensitivity': {}}
        pc = pred[cols]
        for spec in SPECIFICITY_TARGETS:
            flagged, ok = _threshold_flags(pred, positive, rows, folds, spec)
            key = f'specificity_target_{spec:.2f}'
            if not ok:
                cell['training_fold_threshold'][key] = {'status': 'unsupported'}
            else:
                fc = flagged[cols]
                tp = (fc & pos_c).astype(float)
                tn = (~fc & ~pos_c).astype(float)
                sens_d = weights @ tp / (weights @ pos_c.astype(float))
                spec_d = weights @ tn / (weights @ (~pos_c).astype(float))
                cell['training_fold_threshold'][key] = {
                    'status': 'supported',
                    'sensitivity': _value(tp.sum() / pos_c.sum(), sens_d),
                    'specificity': _value(tn.sum() / (~pos_c).sum(), spec_d)}
            ones = np.ones((1, len(cols)))
            cell['roc_read_sensitivity'][key] = _value(
                roc_sensitivity_at_specificity(pc, pos_c, ones, spec)[0],
                roc_sensitivity_at_specificity(pc, pos_c, weights, spec))
        block['arms'][arm] = cell
    for name, left, right in contrasts:
        if left in points and right in points:
            block['contrasts'][name] = {'left': left, 'right': right,
                                        'delta_auroc': _value(points[left] - points[right], draws[left] - draws[right])}
    return block


def calibration_bands(hb, predictions, weights_all, rows, arms):
    edges = (-np.inf, *CALIBRATION_EDGES, np.inf)
    out = {}
    cols = np.flatnonzero(rows)
    y = hb[cols]
    for lo, hi in zip(edges[:-1], edges[1:]):
        label = ('below_' + f'{hi:g}' if not np.isfinite(lo) else
                 f'{lo:g}_and_above' if not np.isfinite(hi) else f'{lo:g}_to_{hi:g}')
        band = (y >= lo) & (y < hi)
        if int(band.sum()) < FLOOR:
            out[label] = {'status': 'suppressed_below_20'}
            continue
        w = weights_all[:, cols[band]].astype(np.float64)
        cell = {'status': 'supported', 'arms': {}}
        for arm in arms:
            pred = predictions[arm][cols[band], HB]
            e = pred - y[band]
            cell['arms'][arm] = {'mean_prediction': round(float(pred.mean()), 6),
                                 'mean_bias': _value(e.mean(), w @ e / w.sum(axis=1)),
                                 'mae': round(float(np.abs(e).mean()), 6)}
        out[label] = cell
    return out


RATIO_NOT_ESTIMABLE = 'not_estimable_eye_increment_interval_not_above_zero'


def _ratio(num_point, num_draws, den_point, den_draws):
    """A recovered fraction is defined only when the eye increment is clearly positive."""
    den_ci = interval(den_draws)
    if den_ci is None or den_ci[0] <= 0 or den_point <= 0:
        return {'value': None, 'ci95': None, 'interval_status': RATIO_NOT_ESTIMABLE}
    with np.errstate(divide='ignore', invalid='ignore'):
        draws = num_draws / den_draws
    point = num_point / den_point
    return {'value': float(point), 'ci95': interval(draws), 'interval_status': 'percentile'}


def sex_increments(target, predictions, rows, counts):
    """MAE increments, positive means the named addition lowers error."""
    cols = np.flatnonzero(rows)
    weights = counts[:, cols].astype(np.float64)
    out = {}
    for j, field in enumerate(CBC_FIELDS):
        y = target[cols, j]
        m = {a: mae_point_and_draws(y, predictions[a][cols, j], weights)
             for a in (BRAN_I, BRAN_II, BRAN_III, REF_IV, RIDGE_CLIN, RIDGE_BOTH, *SEX_ARMS)}

        def gain(worse, better):
            return m[worse][0] - m[better][0], m[worse][1] - m[better][1]
        eye = gain(BRAN_II, BRAN_I)
        sex_ridge = gain(RIDGE_CLIN, RIDGE_CLIN_SEX)
        sex_bran = gain(STACK_II, STACK_II_SEX)
        cell = {
            'eye_increment_bran_ii_minus_i': _value(*eye),
            'sex_increment_ridge_noncbc_age': _value(*sex_ridge),
            'recovered_fraction_ridge_sex_over_bran_eye': _ratio(*sex_ridge, *eye),
            'sex_increment_on_bran_ii_stack': _value(*sex_bran),
            'recovered_fraction_stack_sex_over_bran_eye': _ratio(*sex_bran, *eye),
            'residual_eye_increment_stack_ii_age_predsex_minus_i': _value(*gain(STACK_II_SEX, BRAN_I)),
            'ridge_eye_increment_noncbc_age_minus_noncbc_pca64_age': _value(*gain(RIDGE_CLIN, RIDGE_BOTH)),
            'ridge_eye_increment_after_predsex': _value(*gain(RIDGE_CLIN_SEX, RIDGE_BOTH_SEX)),
            'predsex_increment_over_age_only': _value(*gain(REF_IV, RIDGE_AGE_SEX)),
            'eye_alone_iii_increment_over_age_plus_predsex': _value(*gain(RIDGE_AGE_SEX, BRAN_III)),
        }
        out[field] = cell
    return out


def u2_recipe_check(base, predictions, counts):
    """The exact U1/U2 measurement metric on the cohort, for reconciliation."""
    from bran_multisource_outcome_metrics_v2 import completion
    import bran_v5_completion_utility_metrics_u1 as u1_metrics
    observed = np.repeat(base.cohort[:, None], 9, axis=1)
    mapping = {'median': MEDIAN, 'ridge': U2_RIDGE, 'native_no_retina': BRAN_II, 'native_with_retina': BRAN_I}
    from bran_missingness_stress_metrics_v1 import safe_coverage
    masked = {key: np.where(observed, predictions[arm], np.nan) for key, arm in mapping.items()}
    target = np.where(observed, base.target, np.nan)
    return {'measurement_completion': completion(masked, np.nan_to_num(target), observed, base.folds, counts,
                                                 contrasts=u1_metrics.CONTRASTS, low_hb=True),
            'cohort_coverage': safe_coverage(base.cohort)}


def compare_trees(left, right, tolerance, path='root'):
    """Return (compared_numbers, max_abs_difference) or raise on structural mismatch."""
    if isinstance(left, dict):
        require(isinstance(right, dict) and set(left) == set(right), 'u2_reconciliation_structure_mismatch')
        total, worst = 0, 0.0
        for key in left:
            n, d = compare_trees(left[key], right[key], tolerance, path + '.' + key)
            total, worst = total + n, max(worst, d)
        return total, worst
    if isinstance(left, list):
        require(isinstance(right, list) and len(left) == len(right), 'u2_reconciliation_structure_mismatch')
        total, worst = 0, 0.0
        for a, b in zip(left, right):
            n, d = compare_trees(a, b, tolerance, path)
            total, worst = total + n, max(worst, d)
        return total, worst
    if isinstance(left, bool) or isinstance(left, str) or left is None:
        require(left == right, 'u2_reconciliation_value_mismatch')
        return 0, 0.0
    require(type(right) in (int, float) and not isinstance(right, bool), 'u2_reconciliation_structure_mismatch')
    difference = abs(float(left) - float(right))
    require(difference <= tolerance, 'u2_reconciliation_value_mismatch')
    return 1, difference


def reconcile_u2(check, u2_aggregate):
    report = u2_aggregate.get('report', {}) if isinstance(u2_aggregate, dict) else {}
    require(isinstance(report, dict) and 'measurement_completion' in report, 'u2_aggregate_contract')
    numbers, worst = compare_trees(check['measurement_completion'], report['measurement_completion'], U2_TOLERANCE)
    require(check['cohort_coverage'] == report['cohort_coverage'], 'u2_reconciliation_cohort_mismatch')
    return {'status': 'matched', 'compared_numbers': int(numbers), 'max_abs_difference': float(worst),
            'tolerance': U2_TOLERANCE, 'cohort_coverage_matched': True}


# Aggregate

def summarize(base, predictions, counts, *, inference_checks, comparator_diagnostics,
              sex_status, sex_diagnostics, u2_check_status=None):
    from bran_missingness_stress_metrics_v1 import safe_coverage
    from bran_multisource_outcome_metrics_v2 import validate_counts
    validate_counts(counts, base.folds)
    sex_available = sex_status == 'computed'
    populations = {COHORT: base.cohort, RETINA: base.cohort & base.rm}
    result = {
        'schema': SCHEMA_AGGREGATE, 'analysis': 'eye_blood_completion', 'encoder_version': 'R7',
        'figure_panel_map': dict(FIGURE_PANEL_MAP),
        'populations': {COHORT: {'coverage_of_paired_development_people': safe_coverage(base.cohort)},
                        RETINA: {'coverage_within_cbc_cohort': safe_coverage(base.rm[base.cohort])}},
        'units': {f: CANONICAL_UNITS[f] for f in CBC_FIELDS},
        'regression': {}, 'hb_below_12_stratum': {}, 'hb_detection': {}, 'hb_calibration_by_true_band': {},
        'inference_checks': dict(inference_checks),
        'comparator_diagnostics': comparator_diagnostics,
    }
    for pop, rows in populations.items():
        arms = POPULATION_ARMS[pop] + (SEX_ARMS if sex_available and pop == RETINA else ())
        contrasts = CONTRASTS[pop] + (SEX_CONTRASTS if sex_available and pop == RETINA else ())
        cols = np.flatnonzero(rows)
        weights = counts[:, cols].astype(np.float64)
        result['regression'][pop] = {}
        for j, field in enumerate(CBC_FIELDS):
            local = {a: predictions[a][cols, j] for a in arms}
            result['regression'][pop][field] = regression_cell(base.target[cols, j], local, weights, arms, contrasts)
        hb = base.target[:, HB]
        low = rows & (hb < 12.0)
        high = rows & (hb >= 12.0)
        if min(int(low.sum()), int(high.sum())) >= FLOOR:
            lc = np.flatnonzero(low)
            local = {a: predictions[a][lc, HB] for a in arms}
            result['hb_below_12_stratum'][pop] = regression_cell(
                hb[lc], local, counts[:, lc].astype(np.float64), arms, contrasts, metrics=STRATUM_METRICS)
        else:
            result['hb_below_12_stratum'][pop] = {'status': 'suppressed_below_20'}
        detect_arms = tuple(a for a in arms if a not in DETECTION_EXCLUDED)
        result['hb_detection'][pop] = {f'below_{c:g}': detection_cell(
            np.nan_to_num(hb), predictions, rows, base.folds, counts, c, detect_arms, contrasts,
            exact_counts=(pop == COHORT)) for c in HB_CUTOFFS}
        result['hb_calibration_by_true_band'][pop] = calibration_bands(
            np.nan_to_num(hb), predictions, counts, rows, detect_arms)
    if sex_available:
        sex_block = {'status': 'computed', 'role': 'understanding_not_a_gate',
                     'population': RETINA, 'brset_classifier': sex_diagnostics,
                     'increments_mae_positive_means_lower_error': sex_increments(
                         base.target, predictions, populations[RETINA], counts)}
    else:
        sex_block = {'status': 'PLACEHOLDER', 'role': 'understanding_not_a_gate',
                     'reason': str(sex_status)}
    result['sex_interpretation'] = sex_block
    result['u2_reconciliation'] = u2_check_status if u2_check_status is not None else {'status': 'pending'}
    result.update({'bootstrap': {'draws': DRAWS, 'seed': BOOTSTRAP_SEED, 'minimum_valid': MIN_VALID,
                                 'sampling': 'paired_participant_within_outer_fold'},
                   'limitations': ['reused_development_population_not_external_validation',
                                   'selected_complete_cbc_population_not_natural_missingness',
                                   'intervals_cover_fixed_fits_not_model_selection',
                                   'age_only_reference_is_a_fitted_ridge_not_the_native_model',
                                   'predicted_sex_is_a_proxy_from_a_BRSET_classifier_not_measured_AI_READI_sex',
                                   'hb_cutoffs_are_research_strata_not_WHO_sex_specific_anaemia'],
                   'encoder_updated': False, 'native_heads_refit': False,
                   'patient_level_output_emitted': False})
    return result


COUNT_KEYS = {'supported', 'total', 'evaluated', 'below_cutoff', 'at_or_above_cutoff',
              'people_lower_bound_20', 'images_lower_bound_20', 'evaluated_lower_bound_20',
              'below_cutoff_lower_bound_20', 'at_or_above_cutoff_lower_bound_20'}


def validate_aggregate(value):
    """Check the fixed top-level keys, the flags and that every nested value is a scalar."""
    require(type(value) is dict, 'aggregate_type')
    top = {'schema', 'analysis', 'encoder_version', 'figure_panel_map', 'populations', 'units', 'regression',
           'hb_below_12_stratum', 'hb_detection', 'hb_calibration_by_true_band', 'inference_checks',
           'comparator_diagnostics', 'sex_interpretation', 'u2_reconciliation', 'bootstrap', 'limitations',
           'encoder_updated', 'native_heads_refit', 'patient_level_output_emitted'}
    require(set(value) == top and value['schema'] == SCHEMA_AGGREGATE, 'aggregate_top_level')
    require(value['patient_level_output_emitted'] is False and value['encoder_updated'] is False
            and value['native_heads_refit'] is False, 'aggregate_flags')
    require(value['sex_interpretation']['status'] in ('computed', 'PLACEHOLDER'), 'sex_status')

    def walk(x, key=None):
        require(type(x) in (dict, list, str, bool, int, float, type(None)), 'aggregate_value_type')
        if type(x) is dict:
            require(all(type(k) is str for k in x), 'aggregate_key_type')
            for k, v in x.items():
                walk(v, k)
        elif type(x) is list:
            require(len(x) <= 16, 'aggregate_list_too_long')
            for v in x:
                walk(v, key)
        elif type(x) is float:
            require(math.isfinite(x), 'aggregate_nonfinite')
        elif type(x) is int and not isinstance(x, bool) and key in COUNT_KEYS:
            require(x == 0 or x >= FLOOR, 'aggregate_small_count')
    walk(value)
