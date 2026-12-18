"""Run BRAN and four mask-trained baselines under the M2 masks.

No I/O. The caller supplies the paired source object, a checkpoint provider,
canonical inner-fold assignments and (in execute mode) the sealed M2 native
result. The return value is a single aggregate dictionary. Predictions,
designs and bootstrap draws stay inside this module.

Reused project code (imported unchanged)
  bran_multisource_inference_v2   infer_native (BRAN native heads)
  bran_multisource_batches_v2     tensor
  bran_multisource_outcomes_v2    original_age, subset_age (typed age)
  bran_r7_fixed_state_p1          validate_evaluation_inputs, _validate_r7, _role_unchanged
  bran_external_cbc_evaluation_v1 paired_counts (M2 participant bootstrap within fold)
  bran_clinical_semantics_v1      CBC_FIELDS
"""
from __future__ import annotations

import numpy as np
import torch

import bran_multisource_outcome_metrics_v2 as metrics
import bran_r7_fixed_state_p1 as p1
from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_external_cbc_evaluation_v1 import paired_counts
from bran_multisource_batches_v2 import tensor
from bran_multisource_inference_v2 import infer_native
from bran_multisource_outcomes_v2 import original_age, subset_age

import mb_kernel as K
import mb_metrics as M

ERROR = 'missingness_baselines_evaluation_failed'
SCHEMA = 'bran-overnight-missingness-baselines-aggregate-v1'
FLAGS = {'patient_level_output_emitted': False, 'bootstrap_draws_emitted': False,
         'predictions_emitted': False, 'embeddings_or_states_emitted': False,
         'encoder_updated': False, 'thresholds_or_populations_changed': False,
         'secondary_contrasts_multiplicity_adjusted': False}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _noop(*_args, **_kwargs):
    return None


def bran_predictions(model, transform, hidden, rows, age_rows):
    """Exactly the M2 stress call in bran_source_pattern_evaluation_v6._infer_fold."""
    out = {}
    for pattern in K.PATTERNS:
        h = hidden[pattern]
        result = infer_native(model, tensor(h.clinical[rows]), tensor(h.clinical_mask[rows], torch.bool),
                              tensor(h.retinal[rows]), tensor(h.retinal_mask[rows], torch.bool), age_rows,
                              transform.age_mean, transform.age_scale)
        require(np.array_equal(~result.abstained.numpy(), h.available[rows]))
        out[pattern] = result.screening_probability.numpy()
    return out


def _equal(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def _bran_fold(provider, paired, fold, slots, hidden, rows, age_rows):
    model, transform = provider(fold)
    before, pin, grads = p1._validate_r7(model, transform, fold, slots, paired.transforms[fold])
    value = bran_predictions(model, transform, hidden, rows, age_rows)
    require(p1._role_unchanged(before, pin, grads, model, transform))
    replay, replay_transform = provider(fold)
    require(replay is not model)
    rb, rp, rg = p1._validate_r7(replay, replay_transform, fold, slots, paired.transforms[fold])
    require(_equal(value, bran_predictions(replay, replay_transform, hidden, rows, age_rows)))
    require(p1._role_unchanged(rb, rp, rg, replay, replay_transform))
    return value, transform


LOGISTIC_KEYS = ('MEDIAN_LR', 'MICE_LR', 'LATE_FUSION_clinical', 'LATE_FUSION_retinal')


def new_diagnostics():
    return {'selected_C': {k: {str(c): 0 for c in (0.01, 0.1, 1.0, 10.0)} for k in LOGISTIC_KEYS},
            'tuning_outcome': {k: {o: 0 for o in K.TUNING_OUTCOMES} for k in LOGISTIC_KEYS},
            'mice_imputers_reaching_max_iter': 0}


def _record(diag, key, chosen, how):
    diag['selected_C'][key][str(float(chosen))] += 1
    diag['tuning_outcome'][key][how] += 1


def _baseline_fold(paired, fold, transform, c, cm, r, rm, hidden, inner_train, age, progress, diag,
                   arms=K.COMPARATORS):
    folds = np.asarray(paired.folds)
    n = len(folds)
    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    eligible = tuple(paired.eligible_indices)
    require(inner_train.shape == (len(train),) and inner_train.dtype.kind in 'iu'
            and np.all(inner_train >= 0) and len(np.unique(inner_train)) >= 2)
    inner_full = np.full(n, -1, np.int64); inner_full[train] = inner_train

    progress('augmentation', fold)
    aug = K.augment_training(cm, rm, train, age, K.SEEDS['augmentation'] + fold)
    require(np.isin(aug.src, train).all() and not np.isin(aug.src, test).any())
    pca = K.FoldPCA(r, rm, train)
    natural = train[cm[train].any(1) | rm[train]]
    nat_b = K.blocks(c[natural], cm[natural], r[natural], rm[natural],
                     K.age7(subset_age(age, natural), transform), eligible, pca)
    aug_b = K.blocks(c[aug.src], aug.visible_c, r[aug.src], aug.visible_r,
                     K.age7(aug.age, transform), eligible, pca)

    # Stack every pattern's BRAN-supported held-out rows into one scoring design.
    segments, rows_all, vc_all, vr_all = {}, [], [], []
    start = 0
    for pattern in K.PATTERNS:
        h = hidden[pattern]
        rows = test[h.available[test]]
        segments[pattern] = (rows, slice(start, start + len(rows)))
        start += len(rows)
        rows_all.append(rows); vc_all.append(h.clinical_mask[rows]); vr_all.append(h.retinal_mask[rows])
    rows_all = np.concatenate(rows_all); vc_all = np.concatenate(vc_all); vr_all = np.concatenate(vr_all)
    require(np.isin(rows_all, test).all())
    test_b = K.blocks(c[rows_all], vc_all, r[rows_all], vr_all,
                      K.age7(subset_age(age, rows_all), transform), eligible, pca)
    clin_present = vc_all[:, list(eligible)].any(1)
    require(np.all(clin_present | vr_all))

    labels, labelmask = paired.labels, paired.labelmask
    y_aug, obs_aug, inner_aug = labels[aug.src], labelmask[aug.src], inner_full[aug.src]
    out = {arm: np.full((len(rows_all), 26), np.nan) for arm in arms}

    if 'GBM' in arms:
        progress('fit_gbm', fold)
        x_aug, x_test = K.gbm_design(aug_b), K.gbm_design(test_b)
        for j in range(26):
            fit = np.flatnonzero(obs_aug[:, j])
            out['GBM'][:, j] = K.fit_gbm(x_aug, y_aug[:, j], fit, x_test, K.SEEDS['gbm'] + fold)
    median = K.MedianImputer(nat_b)
    if 'MEDIAN_LR' in arms:
        progress('fit_median_logistic', fold)
        x_aug, x_test = median.full(aug_b), median.full(test_b)
        for j in range(26):
            p, chosen, how = K.tuned_logistic(x_aug, y_aug[:, j], obs_aug[:, j], inner_aug, x_test)
            out['MEDIAN_LR'][:, j] = p
            _record(diag, 'MEDIAN_LR', chosen, how)
    if 'MICE_LR' in arms:
        progress('mice_imputation', fold)
        mice = K.MiceImputer(nat_b, K.SEEDS['mice'] + 10 * fold)
        diag['mice_imputers_reaching_max_iter'] += mice.max_iter_reached
        designs = [(mice.full(aug_b, m), mice.full(test_b, m)) for m in range(len(mice.models))]
        progress('fit_mice_logistic', fold)
        for j in range(26):
            p0, chosen, how = K.tuned_logistic(designs[0][0], y_aug[:, j], obs_aug[:, j], inner_aug, designs[0][1])
            ps = [p0] + [K.refit_logistic(xa, y_aug[:, j], obs_aug[:, j], xt, chosen) for xa, xt in designs[1:]]
            out['MICE_LR'][:, j] = np.mean(ps, axis=0)
            _record(diag, 'MICE_LR', chosen, how)
        del designs
    if 'LATE_FUSION' in arms:
        progress('fit_late_fusion', fold)
        clin_rows = aug.visible_c[:, list(eligible)].any(1)
        ret_rows = aug.visible_r
        xc_aug, xc_test = median.clinical(aug_b)[clin_rows], median.clinical(test_b)
        xr_aug, xr_test = median.retinal(aug_b)[ret_rows], median.retinal(test_b)
        for j in range(26):
            pc, cc, hc = K.tuned_logistic(xc_aug, y_aug[clin_rows, j], obs_aug[clin_rows, j], inner_aug[clin_rows], xc_test)
            pr, cr, hr = K.tuned_logistic(xr_aug, y_aug[ret_rows, j], obs_aug[ret_rows, j], inner_aug[ret_rows], xr_test)
            out['LATE_FUSION'][:, j] = K.late_fusion(pc, pr, clin_present, vr_all)
            _record(diag, 'LATE_FUSION_clinical', cc, hc)
            _record(diag, 'LATE_FUSION_retinal', cr, hr)
    return {pattern: {arm: out[arm][sl] for arm in arms} for pattern, (rows, sl) in segments.items()}, segments


def _fold_frame(paired, fold, slots):
    transform = paired.transforms[fold]
    c, cm = transform.clinical(paired.c, paired.cm)
    r, rm = transform.retinal(paired.r, paired.rm)
    return transform, c, cm, r, rm, K.pattern_masks(c, cm, r, rm, slots)


def early_m2_replay(bran, labels, observed, folds, names, m2_reference):
    """BRAN-only replay of every sealed M2 R7 cell, run before any comparator is fitted.

    The single-arm cells use the same reused functions, rows, endpoint rules and
    bootstrap counts as the final five-arm cells, so a mismatch stops the run
    early instead of after all fitting.
    """
    counts = paired_counts(np.asarray(folds), draws=1000, seed=K.SEEDS['bootstrap_m2'])
    profiles = {p: metrics.screening({'BRAN': bran[p]}, labels, observed, np.asarray(folds), tuple(names),
                                     counts, {}) for p in K.PATTERNS}
    primary, _ = M.stress_summary_arms({p: {'BRAN': bran[p]} for p in K.PRIMARY_PATTERNS}, labels, observed,
                                       np.asarray(folds), tuple(names), counts, arms=('BRAN',), contrasts={})
    return M.m2_replay(m2_reference, primary, profiles, tuple(names))


def predict_all(paired, provider, inner_folds, progress=None, m2_reference=None):
    """In-memory predictions for every pattern and arm, the M2 support masks and fit diagnostics.

    BRAN is inferred for all folds first. When a sealed M2 reference is given,
    the BRAN-only replay must pass before any comparator is fitted.
    """
    progress = progress or _noop
    K.check_bran_recipe()
    p1.validate_evaluation_inputs(paired, lambda *a: None)
    folds = np.asarray(paired.folds)
    n = len(folds)
    require(set(inner_folds) == set(range(5)))
    slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
    age = original_age(paired)
    predictions = {p: {a: np.full((n, 26), np.nan) for a in K.ARMS} for p in K.PATTERNS}
    supported = {p: None for p in K.PATTERNS}
    diag = new_diagnostics()
    for fold in range(5):
        rows = np.flatnonzero(folds == fold)
        _, _, _, _, _, hidden = _fold_frame(paired, fold, slots)
        for p in K.PATTERNS:
            # Support is a property of the inputs alone and must not vary by fold frame.
            if supported[p] is None:
                supported[p] = hidden[p].available.copy()
            require(np.array_equal(supported[p], hidden[p].available))
        progress('bran_inference', fold)
        bran, _ = _bran_fold(provider, paired, fold, slots, hidden, rows, subset_age(age, rows))
        for p in K.PATTERNS:
            predictions[p]['BRAN'][rows] = bran[p]
        del bran, hidden
    early = None
    if m2_reference is not None:
        progress('m2_early_replay', None)
        early = early_m2_replay({p: predictions[p]['BRAN'] for p in K.PATTERNS}, paired.labels,
                                paired.labelmask, folds, paired.endpoint_names, m2_reference)
    for fold in range(5):
        transform, c, cm, r, rm, hidden = _fold_frame(paired, fold, slots)
        for p in K.PATTERNS:
            require(np.array_equal(supported[p], hidden[p].available))
        base, segments = _baseline_fold(paired, fold, transform, c, cm, r, rm, hidden,
                                        np.asarray(inner_folds[fold]), age, progress, diag)
        for p, (prow, _) in segments.items():
            for arm in K.COMPARATORS:
                predictions[p][arm][prow] = base[p][arm]
        del base, hidden
    for p in K.PATTERNS:
        for arm in K.ARMS:
            finite = np.isfinite(predictions[p][arm]).all(1)
            require(np.array_equal(finite, supported[p]) and np.isnan(predictions[p][arm][~finite]).all())
    return predictions, supported, diag, early


def _floored(table):
    return {k: {kk: M.floor20(vv) for kk, vv in v.items()} for k, v in table.items()}


def summarize(predictions, supported, labels, observed, folds, names, diag, m2_reference=None,
              progress=None, *, require_m2=True, early_replay=None):
    """Aggregate-only summary. Draws stay in memory and are discarded before return."""
    progress = progress or _noop
    progress('aggregate_bootstrap', None)
    folds = np.asarray(folds)
    names = tuple(names)
    require(len(names) == 26 and set(supported) == set(K.PATTERNS))
    counts = paired_counts(folds, draws=1000, seed=K.SEEDS['bootstrap_m2'])
    profiles, private = {}, {}
    for p in K.PATTERNS:
        profiles[p] = metrics.screening(predictions[p], labels, observed, folds, names, counts, K.CONTRASTS)
        macro = profiles[p]['macro']
        private[p] = None
        if macro is not None and macro.get('status') == 'supported':
            private[p] = M.profile_private(predictions[p], labels, observed, folds, names, counts)
            # The in-memory draws must reproduce the reported macro cell exactly.
            require(private[p] is not None
                    and metrics._cell(*private[p], K.CONTRASTS, 'auroc') == macro)
    primary, primary_private = M.stress_summary_arms(
        {p: predictions[p] for p in K.PRIMARY_PATTERNS}, labels, observed, folds, names, counts)
    del counts
    drops = M.drops_from_reference(private)
    del private, primary_private
    if m2_reference is not None:
        replay = M.m2_replay(m2_reference, primary, profiles, names)
        require(early_replay is not None and early_replay['status'] == 'passed'
                and early_replay['cells_checked'] == replay['cells_checked'])
        replay = {**replay, 'early_bran_only_check': early_replay}
    else:
        require(not require_m2)
        replay = {'status': 'not_run_synthetic_selftest'}
    decision = M.decide(primary.get('summary'))
    coverage = {p: M.coverage_cell(supported[p]) for p in K.PATTERNS}
    aggregate = {
        'schema': SCHEMA, 'status': 'completed',
        'arms': list(K.ARMS), 'patterns': list(K.PATTERNS), 'primary_patterns': list(K.PRIMARY_PATTERNS),
        'reference_pattern': K.REFERENCE_PATTERN, 'endpoint_names': list(names),
        'primary': {'estimand': 'BRAN five-pattern mean macro AUROC minus mask-trained gradient boosting',
                    'contrast': K.PRIMARY_CONTRAST, **decision},
        'five_pattern': primary, 'profiles': profiles, 'drops_from_available': drops,
        'coverage': coverage, 'm2_replay': replay,
        # Fit counts are not person counts, but they are floored to 20 as well for a uniform rule.
        'diagnostics': {'selected_C_fits': _floored(diag['selected_C']),
                        'tuning_outcome_fits': _floored(diag['tuning_outcome']),
                        'mice_imputer_fits_reaching_max_iter': M.floor20(diag['mice_imputers_reaching_max_iter']),
                        'copies_per_training_participant': len(K.BRAN_ROUTES),
                        'baselines_scored_on_bran_supported_rows_only': True},
        **FLAGS}
    M.assert_disclosure_safe(aggregate)
    return aggregate


def evaluate(paired, provider, inner_folds, m2_reference=None, progress=None, *, require_m2=True):
    """Return the aggregate. provider(fold) returns (fixed R7 model, its fold transform)."""
    predictions, supported, diag, early = predict_all(paired, provider, inner_folds, progress, m2_reference)
    aggregate = summarize(predictions, supported, paired.labels, paired.labelmask, paired.folds,
                          paired.endpoint_names, diag, m2_reference, progress, require_m2=require_m2,
                          early_replay=early)
    del predictions
    return aggregate
