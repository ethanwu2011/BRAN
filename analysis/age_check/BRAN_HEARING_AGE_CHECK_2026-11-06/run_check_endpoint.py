#!/usr/bin/env python3
"""Hearing impairment, retina beyond age. Prints aggregates only."""
import fcntl, json, sys
import numpy as np
HERE = '$BRAN_WORKSPACE/BRAN_HEARING_AGE_CHECK_2026-11-06'
ENDPOINT = sys.argv[1]
ROOT = '$BRAN_WORKSPACE'
sys.path.insert(0, ROOT)
import run_bran_r7_modality_atlas_a3 as A
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


def auroc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]
    p = y.sum(); n = len(y) - p
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def main():
    import torch
    import bran_r7_fixed_state_p1 as p1
    import run_bran_robust_clinical_r7 as r7
    import bran_r7_modality_atlas_a3 as kernel
    from bran_clinical_semantics_v1 import CBC_FIELDS
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_outcomes_v2 import original_age
    from bran_v5_state_routes import state_routes
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(2)
    binding = A.authenticate()
    bound = A.sources(binding)
    paired = bound.paired
    folds = np.asarray(paired.folds)
    age = original_age(paired)
    slots = tuple(paired.names.index(f) for f in CBC_FIELDS)
    k = list(paired.endpoint_names).index(ENDPOINT)
    route = 'retinal'
    assert route in kernel.ROUTES
    pred = np.full(len(folds), np.nan)
    manifest = binding['i1_binding']['checkpoint_manifest']
    _, private = r7.paths('fit', 1)
    for fold in range(5):
        item = manifest['folds'][fold]
        model, transform = r7.load_checkpoint(private / f'fold{fold}_R.pt', item['checkpoint_sha256'], item['binding'])
        p1._validate_r7(model, transform, fold, slots, paired.transforms[fold])
        c, cm = transform.clinical(paired.c, paired.cm)
        r, rm = transform.retinal(paired.r, paired.rm)
        routed = state_routes(model, tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool), age, transform.age_mean, transform.age_scale)
        prob = A._native_route_probabilities(model, routed)[route][:, k].numpy()
        avail = routed.available[route].numpy()
        held = (folds == fold) & avail
        pred[held] = prob[held]
    kind = np.asarray(age.kind); a = np.asarray(age.value, dtype=float)
    y = np.asarray(paired.labels)[:, k]; m = np.asarray(paired.labelmask)[:, k].astype(bool)
    ok = m & (kind == 0) & np.isfinite(a) & np.isfinite(pred) & np.isfinite(y)
    y, a, pr, f = y[ok].astype(int), a[ok], np.clip(pred[ok], 1e-6, 1 - 1e-6), folds[ok]
    z = (a - a.mean()) / a.std()
    XA = np.c_[z, z ** 2]; XB = np.c_[z, z ** 2, np.log(pr / (1 - pr))]
    sa, sb = np.empty(len(y)), np.empty(len(y))
    for fold in range(5):
        te, tr = f == fold, f != fold
        sa[te] = LogisticRegression(max_iter=2000).fit(XA[tr], y[tr]).decision_function(XA[te])
        sb[te] = LogisticRegression(max_iter=2000).fit(XB[tr], y[tr]).decision_function(XB[te])
    rng = np.random.default_rng(20261106)
    diffs = []
    idx_by_fold = [np.flatnonzero(f == q) for q in range(5)]
    for _ in range(1000):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_fold])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(auroc(y[idx], sb[idx]) - auroc(y[idx], sa[idx]))
    diffs = np.array(diffs)
    out = {'n_floor20': int(len(y) // 20 * 20), 'cases_floor20': int(y.sum() // 20 * 20), 'noncases_floor20': int((1 - y).sum() // 20 * 20),
           'auroc_age': round(float(auroc(y, sa)), 4), 'auroc_bran_retinal_only': round(float(auroc(y, pr)), 4),
           'auroc_age_plus_retina': round(float(auroc(y, sb)), 4),
           'difference_age_plus_retina_minus_age': round(float(auroc(y, sb) - auroc(y, sa)), 4),
           'difference_ci95': [round(float(np.quantile(diffs, .025)), 4), round(float(np.quantile(diffs, .975)), 4)],
           'valid_draws': int(len(diffs)), 'patient_level_output_emitted': False}
    return out


if __name__ == '__main__':
    with open(LOCK, 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with quiet():
            result = main()
    print(json.dumps(result))
    open(f'{HERE}/RESULT_{ENDPOINT}.json', 'w').write(json.dumps(result, indent=1))
