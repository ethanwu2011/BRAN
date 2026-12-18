"""Synthetic AI-READI-shaped and BRSET-shaped fixtures. No real person is represented.

The arrays have the exact shapes of the R7 inputs (59 clinical slots,
43 eligible continuous inputs, 384 retinal features, typed age) so the real
inference, transform and readout code paths run unchanged. Values are random
draws with a planted sex signal shared by synthetic retina and synthetic CBC.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_multisource_batches_v2 import RetinalPoolV2
from bran_multisource_data_v2 import fit_fold_transform
from bran_research_state_io_v1 import canonical_registry

import ebc_kernel as kernel

ELIGIBLE = tuple(i for i in range(48) if i not in (8, 9, 20, 35, 36))
ENDPOINTS = ('mh_a1c',) + tuple(f'synthetic_condition_{j:02d}' for j in range(25))


def _directions():
    rng = np.random.default_rng(424242)
    d = rng.normal(size=(3, 384))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def make_paired(n=700, seed=11, retina_fraction=0.9):
    rng = np.random.default_rng(seed)
    names, _ = canonical_registry()
    slots = [names.index(f) for f in CBC_FIELDS]
    noncbc = [i for i in ELIGIBLE if i not in slots]
    female = rng.random(n) < 0.6
    age = rng.uniform(40.0, 85.0, n)
    c = np.full((n, 59), np.nan)
    cm = np.zeros((n, 59), dtype=bool)
    c[:, noncbc] = rng.normal(size=(n, len(noncbc)))
    cm[:, noncbc] = rng.random((n, len(noncbc))) < 0.85
    c[:, 48:] = rng.integers(0, 2, size=(n, 11)).astype(float)
    cm[:, 48:] = True
    signal = np.where(cm[:, noncbc[0]], c[:, noncbc[0]], 0.0)
    hb = 14.2 - 1.6 * female - 0.015 * (age - 60.0) + 0.5 * signal + rng.normal(0.0, 0.8, n)
    values = {'hct': 3.0 * hb + rng.normal(0, 1.0, n), 'hemoglobin': hb, 'mch': 30 + rng.normal(0, 1.5, n),
              'mchc': 33 + rng.normal(0, 0.8, n), 'mcv': 90 + rng.normal(0, 4.0, n),
              'plt': 240 + 25 * female + rng.normal(0, 50, n), 'rbc': hb / 3.0 + rng.normal(0, 0.15, n),
              'rdw': 13.5 + rng.normal(0, 0.9, n), 'wbc': 6.5 + rng.normal(0, 1.5, n)}
    for field, slot in zip(CBC_FIELDS, slots):
        c[:, slot] = values[field]
        cm[:, slot] = True
    incomplete = np.flatnonzero(rng.random(n) < 0.05)
    for i in incomplete:
        s = slots[int(rng.integers(9))]
        cm[i, s] = False
        c[i, s] = np.nan
    no_physiology = rng.random(n) < 0.03
    cm[np.ix_(no_physiology, noncbc)] = False
    d = _directions()
    r = (rng.normal(size=(n, 384)) + 1.4 * (female - 0.6)[:, None] * d[0]
         + 0.03 * (age - 60.0)[:, None] * d[1])
    rm = rng.random(n) < retina_fraction
    r[~rm] = np.nan
    folds = rng.permutation(np.arange(n) % 5).astype(np.int64)
    age_kind = np.zeros(n, dtype=np.int64)
    unknown = rng.random(n) < 0.02
    age_value = age.copy()
    age_kind[unknown] = 3
    age_value[unknown] = np.nan
    transforms = tuple(fit_fold_transform(c, cm, r, rm, age_value, age_kind, folds, f, ELIGIBLE) for f in range(5))
    paired = SimpleNamespace(c=c, cm=cm, r=r, rm=rm, age_value=age_value, age_kind=age_kind, folds=folds,
                             names=tuple(names), eligible_indices=ELIGIBLE,
                             labels=rng.integers(0, 2, size=(n, 26)).astype(float),
                             labelmask=np.ones((n, 26), dtype=bool), endpoint_names=ENDPOINTS,
                             transforms=transforms,
                             receipt={'outer_fold_sha256': 'a' * 64, 'inner_fold_sha256': ['b' * 64] * 5})
    return paired, {'female': female, 'slots': tuple(slots)}


def make_brset(people=600, seed=13):
    rng = np.random.default_rng(seed)
    d = _directions()
    female = rng.random(people) < 0.55
    images_per = rng.integers(1, 4, size=people)
    groups = np.repeat(np.arange(people), images_per)
    sex = female[groups]
    features = (rng.normal(size=(len(groups), 384)) + 1.4 * (sex - 0.55)[:, None] * d[0]
                + 0.3 * d[2]).astype(np.float32)
    codes = np.where(sex, '2', '1').astype(object)
    codes[rng.random(len(groups)) < 0.03] = ''
    first = np.flatnonzero(groups == groups[np.flatnonzero(images_per[groups] >= 2)[0]])
    codes[first[0]], codes[first[1]] = '1', '2'
    extra = 50
    total = len(groups) + extra
    csv_rows = rng.permutation(total)
    source_rows = csv_rows[:len(groups)]
    image_ids = [f'synthetic_img_{i:05d}' for i in range(total)]
    rows = [[image_ids[i], f'synthetic_patient_{i % 997:04d}', 'synthetic_camera', '60', '', 'synthetic_eye']
            for i in range(total)]
    for k, row_index in enumerate(source_rows):
        rows[row_index][4] = str(codes[k])
    header = ['image_id', 'patient_id', 'camera', 'patient_age', 'patient_sex', 'exam_eye']
    relative = [image_ids[i] + '.jpg' for i in source_rows]
    pool = RetinalPoolV2('brset', features, groups.astype(np.int64), np.full(len(groups), np.nan),
                         np.full(len(groups), np.nan), np.full(len(groups), np.nan),
                         np.full(len(groups), 3, dtype=np.int64))
    return SimpleNamespace(pool=pool, header=header, rows=rows, source_rows=source_rows.astype(np.int64),
                           relative=relative)


class SyntheticBackend:
    """Implements the RealBackend interface on synthetic arrays and randomly initialized R7 models."""

    name = 'synthetic_selftest'

    def __init__(self, seed=11, sex_header=True, break_contract=None, watch=None):
        self.seed = seed
        self.paired, self.truth = make_paired(seed=seed)
        self.brset = make_brset(seed=seed + 2)
        if not sex_header:
            self.brset.header = [h if h != 'patient_sex' else 'patient_sex_removed' for h in self.brset.header]
        if break_contract == 'cbc_name':
            self.paired.names = tuple('hemoglobin_renamed' if x == 'hemoglobin' else x for x in self.paired.names)
        self.watch = watch
        self.protocol_seen_before_sources = None

    def authenticate(self):
        return {'synthetic_selftest': True, 'fixture_seed': self.seed}

    def sources(self, binding):
        if self.protocol_seen_before_sources is None and self.watch is not None:
            self.protocol_seen_before_sources = (self.watch / 'protocol.json').is_file()
        return SimpleNamespace(paired=self.paired, pools=(self.brset.pool,),
                               receipt=lambda: {'synthetic_selftest': True, 'fixture_seed': self.seed})

    def provider(self, binding):
        from bran_robust_clinical_r7 import BRANRobustClinicalR7
        slots = tuple(self.paired.names.index(f) for f in CBC_FIELDS)

        def load(fold):
            model = BRANRobustClinicalR7('mlp', ELIGIBLE, slots, seed=450 + fold).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            return model, self.paired.transforms[fold]
        return load

    def brset_sex(self, bound):
        header = self.brset.header
        if 'patient_sex' not in header or 'image_id' not in header:
            raise kernel.SexUnavailable('brset_patient_sex_column_absent')
        i, s = header.index('image_id'), header.index('patient_sex')
        rows = [[row[i], row[s]] for row in self.brset.rows]
        female = kernel.bind_brset_sex(['image_id', 'patient_sex'], rows, self.brset.source_rows,
                                       self.brset.relative)
        pool = self.brset.pool
        return np.asarray(pool.features, dtype=np.float64), np.asarray(pool.person_group), female

    def u2_aggregate(self):
        return None
