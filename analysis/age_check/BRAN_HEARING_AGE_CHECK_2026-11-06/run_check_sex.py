#!/usr/bin/env python3
"""Retina beyond age and sex for three endpoints. Prints aggregates only."""
import csv, fcntl, json, sys
import numpy as np
HERE = '$BRAN_WORKSPACE/BRAN_HEARING_AGE_CHECK_2026-11-06'
ROOT = '$BRAN_WORKSPACE'
DATA = '/Volumes/Extreme/AIREADI_raw/aireadi-container/849e8f67-8355-4ded-a48e-019320371848/dataset'
sys.path.insert(0, ROOT)
import run_bran_r7_modality_atlas_a3 as A
from run_bran_multisource_retinal_features_v2 import LOCK, quiet
ENDPOINTS = ('mhoccur_ear', 'mhoccur_oa', 'mhterm_dm2')


def auroc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    p = y.sum(); n = len(y) - p
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def table(path, key, cols, delim):
    out = {}
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh, delimiter=delim):
            out[str(row[key])] = tuple(row[c] for c in cols)
    return out


def onehot(values, floor=20):
    vals = np.asarray(values, dtype=object)
    keep = [v for v in sorted(set(vals)) if (vals == v).sum() >= floor]
    vals = np.where(np.isin(vals, keep), vals, '__pooled__')
    cats = sorted(set(vals))
    return np.stack([(vals == c).astype(float) for c in cats[1:]], axis=1) if len(cats) > 1 else np.zeros((len(vals), 0))


def contrast(y, f, XA, XB, seed):
    from sklearn.linear_model import LogisticRegression
    sa, sb = np.empty(len(y)), np.empty(len(y))
    for q in range(5):
        te, tr = f == q, f != q
        sa[te] = LogisticRegression(max_iter=4000).fit(XA[tr], y[tr]).decision_function(XA[te])
        sb[te] = LogisticRegression(max_iter=4000).fit(XB[tr], y[tr]).decision_function(XB[te])
    rng = np.random.default_rng(seed); by = [np.flatnonzero(f == q) for q in range(5)]; diffs = []
    for _ in range(1000):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(auroc(y[idx], sb[idx]) - auroc(y[idx], sa[idx]))
    diffs = np.asarray(diffs)
    return {'auroc_base': round(float(auroc(y, sa)), 4), 'auroc_base_plus_retina': round(float(auroc(y, sb)), 4),
            'difference': round(float(auroc(y, sb) - auroc(y, sa)), 4),
            'difference_ci95': [round(float(np.quantile(diffs, .025)), 4), round(float(np.quantile(diffs, .975)), 4)],
            'valid_draws': int(len(diffs))}


def main():
    import torch
    import bran_r7_fixed_state_p1 as p1
    import run_bran_robust_clinical_r7 as r7
    import bran_september_push_io_v1 as source
    from bran_clinical_semantics_v1 import CBC_FIELDS
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_outcomes_v2 import original_age
    from bran_v5_state_routes import state_routes
    torch.set_num_threads(2)
    binding = A.authenticate(); bound = A.sources(binding); paired = bound.paired
    folds = np.asarray(paired.folds); age = original_age(paired)
    ctx = source.load_context()[0]
    ids = list(map(str, ctx['raw_cohort'].patient_ids))
    raw_ages = np.asarray(ctx['raw_cohort'].ages, dtype=float)
    assert len(ids) == len(folds) == len(set(ids))
    kind = np.asarray(age.kind); a = np.asarray(age.value, dtype=float)
    both = (kind == 0) & np.isfinite(a) & np.isfinite(raw_ages)
    assert both.sum() >= 100 and np.allclose(a[both], raw_ages[both], atol=1e-6), 'person_id link failed the age check'
    person = table(DATA + '/clinical_data/person.csv', 'person_id', ('gender_concept_id', 'race_concept_id'), ',')
    part = table(DATA + '/participants.tsv', 'person_id', ('clinical_site',), '\t')
    gender = np.array([person.get(i, ('', ''))[0] for i in ids]); race = [person.get(i, ('', ''))[1] for i in ids]
    site = [part.get(i, ('',))[0] for i in ids]
    sex_ok = np.isin(gender, ['8507', '8532']); male = (gender == '8507').astype(float)
    slots = tuple(paired.names.index(x) for x in CBC_FIELDS)
    manifest = binding['i1_binding']['checkpoint_manifest']; _, private = r7.paths('fit', 1)
    ks = [list(paired.endpoint_names).index(e) for e in ENDPOINTS]
    pred = np.full((len(folds), len(ks)), np.nan)
    for fold in range(5):
        item = manifest['folds'][fold]
        model, transform = r7.load_checkpoint(private / f'fold{fold}_R.pt', item['checkpoint_sha256'], item['binding'])
        p1._validate_r7(model, transform, fold, slots, paired.transforms[fold])
        c, cm = transform.clinical(paired.c, paired.cm); r, rm = transform.retinal(paired.r, paired.rm)
        routed = state_routes(model, tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool), age, transform.age_mean, transform.age_scale)
        prob = A._native_route_probabilities(model, routed)['retinal'][:, ks].numpy()
        held = (folds == fold) & routed.available['retinal'].numpy()
        pred[held] = prob[held]
    out = {'protocol': 'PROTOCOL_SEX.md', 'link_checked_against_age': True, 'sex_recorded_floor20': int(sex_ok.sum() // 20 * 20),
           'patient_level_output_emitted': False}
    for j, e in enumerate(ENDPOINTS):
        y = np.asarray(paired.labels)[:, ks[j]]; m = np.asarray(paired.labelmask)[:, ks[j]].astype(bool)
        ok = m & (kind == 0) & np.isfinite(a) & sex_ok & np.isfinite(pred[:, j]) & np.isfinite(y)
        yy, ff = y[ok].astype(int), folds[ok]
        z = (a[ok] - a[ok].mean()) / a[ok].std()
        pr = np.clip(pred[ok, j], 1e-6, 1 - 1e-6); lg = np.log(pr / (1 - pr))[:, None]
        base = np.c_[z, z ** 2, male[ok]]
        rows = np.flatnonzero(ok)
        full = np.c_[base, onehot([race[i] for i in rows]), onehot([site[i] for i in rows])]
        out[e] = {'n_floor20': int(len(yy) // 20 * 20), 'cases_floor20': int(yy.sum() // 20 * 20),
                  'auroc_retinal_only': round(float(auroc(yy, pr)), 4),
                  'age_sex': contrast(yy, ff, base, np.c_[base, lg], 20261106),
                  'age_sex_race_site': contrast(yy, ff, full, np.c_[full, lg], 20261106)}
    return out


if __name__ == '__main__':
    with open(LOCK, 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with quiet():
            result = main()
    with open(f'{HERE}/RESULT_SEX.json', 'w') as fh:
        fh.write(json.dumps(result, indent=1))
    print(json.dumps(result))
