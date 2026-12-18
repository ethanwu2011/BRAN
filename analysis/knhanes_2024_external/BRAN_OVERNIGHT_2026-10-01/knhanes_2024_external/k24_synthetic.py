"""Fabricated KNHANES-shaped fixtures and providers for --selftest. No real data is touched.

The decode path after the SAS reader is the real one. A pandas frame built from
fabricated columns goes through ``bran_knhanes_phase9_source._frame_columns``,
the phase-9 adapter, the input kernel and the target kernel unchanged.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch

from k24_common import (ADMITTED_CANONICAL_INDICES, CANONICAL_INDEX, CBC_SLOTS, ENDPOINTS_LOCKED_2022_2023, HB_SLOT,
                        PHASE9_MAPPINGS, RAW_SLOTS, canonical, json_sha)
import k24_schema
import k24_source
import bran_knhanes_phase9_source as phase9_source
from bran_multisource_data_v2 import FoldTransformV2, frozen
from bran_multisource_batches_v2 import transform_hash
from bran_robust_clinical_r7 import BRANRobustClinicalR7

COMPANION = {'HE_alt': 'HE_alt_etc', 'HE_hsCRP': 'HE_hsCRP_etc'}
LABELS = {'year': '조사연도', 'age': '나이', 'sex': '성별', 'HE_prg': '임신여부', 'HE_HB': '헤모글로빈',
          'wt_itvex': '건강설문,검진조사 가중치', 'kstrata': '분산추정 층', 'ID': '개인 아이디', 'ID_fam': '가구 아이디',
          'psu': '조사구번호', 'HE_alt_etc': 'ALT(SGPT) 보고범위(하한)', 'HE_hsCRP_etc': '고감도 C반응단백 보고범위(하한)',
          'DI1_dg': '고혈압 의사진단 여부', 'DI2_dg': '이상지질혈증 의사진단 여부', 'DE1_dg': '당뇨병 의사진단 여부',
          'DN1_dg': '콩팥병(신장질환) 의사진단 여부', 'DJ4_dg': '천식 의사진단 여부', 'DL1_dg': '아토피 피부염 의사진단 여부',
          'DJ8_dg': '알레르기비염 의사진단 여부', 'DJ6_dg': '부비동염 의사진단 여부', 'DH4_dg': '중이염 의사진단 여부',
          'BP17_dg': '폐쇄성수면무호흡증 의사진단 여부', 'HE_fst': '공복시간'}
EXTRA_NUMERIC = ('HE_fst',)


def binding():
    """Synthetic phase-9 binding with the real seventeen-field map and fake evidence pins."""
    rows = []
    for source, (target, unit, page) in PHASE9_MAPPINGS.items():
        rows.append({'source_column': source, 'canonical_name': target, 'canonical_index': CANONICAL_INDEX[target],
                     'source_unit': unit, 'target_unit': unit, 'conversion_factor': 1.0, 'guide_pdf_page': page,
                     'companion_column': COMPANION.get(source), 'usable_if_row_rules_pass': True,
                     'provenance': 'synthetic'})
    return {'schema': 'bran-knhanes-phase9-binding-v1', 'source_qualified_for_evaluation': False,
            'guide_sha256': 'a' * 64, 'model_units_sha256': 'b' * 64,
            'sources': [{'year': y, 'member': f'hn{y % 100}_all.sas7bdat', 'mapping_candidates': copy.deepcopy(rows)}
                        for y in (2022, 2023)]}


def _logit(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_columns(year, n=1600, seed=0, shift=0.0):
    rng = np.random.default_rng([seed, year])
    strata, per = 12, 4
    psu_index = rng.integers(0, strata * per, size=n)
    psu_index.sort()
    age = rng.integers(8, 81, size=n).astype(float)
    sex = rng.integers(1, 3, size=n).astype(float)
    z = {k: rng.normal(size=n) for k in ('meta', 'lip', 'kid', 'liv', 'inf', 'bmi', 'bp')}
    male = sex == 1
    bmi = 23.5 + 3.5 * z['bmi'] + shift
    ht = np.where(male, 172.0, 159.0) + 6.0 * rng.normal(size=n)
    c = {
        'year': np.full(n, float(year)), 'age': age, 'sex': sex,
        'HE_glu': 95 + 18 * z['meta'] + 0.3 * (age - 45) + 2 * shift + 6 * rng.normal(size=n),
        'HE_HbA1c': 5.6 + 0.6 * z['meta'] + 0.01 * (age - 45) + 0.2 * rng.normal(size=n),
        'HE_chol': 190 + 35 * z['lip'] + 10 * rng.normal(size=n),
        'HE_HDL_st2': 52 - 8 * z['lip'] + np.where(male, -6.0, 4.0) + 5 * rng.normal(size=n),
        'HE_LDL_drct': 115 + 30 * z['lip'] + 8 * rng.normal(size=n),
        'HE_TG': np.exp(4.8 + 0.4 * z['lip'] + 0.1 * z['bmi'] + 0.2 * rng.normal(size=n)),
        'HE_BUN': 15 + 4 * z['kid'] + 0.05 * (age - 45) + 2 * rng.normal(size=n),
        'HE_crea': 0.8 + 0.15 * z['kid'] + np.where(male, 0.2, 0.0) + 0.05 * rng.normal(size=n),
        'HE_ast': 24 + 6 * z['liv'] + 3 * rng.normal(size=n),
        'HE_alt': 22 + 10 * z['liv'] + 4 * rng.normal(size=n),
        'HE_hsCRP': np.exp(-0.5 + 0.8 * z['inf'] + 0.3 * rng.normal(size=n)),
        'HE_ht': ht, 'HE_wt': bmi * (ht / 100) ** 2, 'HE_wc': 82 + 9 * z['bmi'] + 3 * rng.normal(size=n),
        'HE_BMI': bmi, 'HE_sbp': 118 + 0.4 * (age - 45) + 12 * z['bp'] + 4 * rng.normal(size=n),
        'HE_dbp': 76 + 8 * z['bp'] + 3 * rng.normal(size=n),
        'HE_fst': rng.uniform(8, 14, size=n),
    }
    c = {k: np.clip(v, 0.01, None) if k not in ('year', 'age', 'sex') else v for k, v in c.items()}
    prg = np.where(male, 8.0, 0.0)
    prg[(~male) & (age >= 20) & (age <= 40) & (rng.random(n) < 0.06)] = 1.0
    prg[(~male) & (rng.random(n) < 0.02)] = np.nan
    hb = (np.where(male, 15.1, 13.0) - 0.35 * z['kid'] - 0.25 * z['inf'] + 0.15 * z['bmi']
          - np.where(prg == 1.0, 1.0, 0.0) - 0.01 * np.clip(age - 60, 0, None) + 0.8 * rng.normal(size=n))
    hb[age < 10] = np.nan
    c['HE_prg'] = prg
    c['HE_HB'] = np.round(hb, 1)
    for name, offset in (('HE_HCT', 0.0), ('HE_MCV', 60.0), ('HE_MCH', 15.0), ('HE_MCHC', 20.0)):
        c[name] = np.where(np.isfinite(hb), hb * 3 + offset, np.nan) if name == 'HE_HCT' else np.full(n, 30.0 + offset)
    c['HE_Bplt'] = 250 + 50 * rng.normal(size=n)
    c['HE_RBC'] = 4.6 + 0.4 * rng.normal(size=n)
    c['HE_WBC'] = 6.2 + 1.5 * rng.normal(size=n)
    no_blood = (age < 10) | (rng.random(n) < 0.12)
    for name in list(PHASE9_MAPPINGS):
        miss = rng.random(n) < 0.06
        if name not in ('HE_ht', 'HE_wt', 'HE_wc', 'HE_BMI', 'HE_sbp', 'HE_dbp'):
            miss |= no_blood
        c[name] = np.where(miss, np.nan, np.round(c[name], 2))
    c['HE_HB'] = np.where(no_blood, np.nan, c['HE_HB'])
    effects = {'hypertension': -1.3 + 1.3 * z['bp'] + 0.05 * (age - 50),
               'dyslipidemia': -1.5 + 1.1 * z['lip'] + 0.03 * (age - 50),
               'diabetes': -2.3 + 1.6 * z['meta'] + 0.03 * (age - 50),
               'kidney_disease': -3.0 + 1.4 * z['kid'] + 0.03 * (age - 50),
               'asthma': -2.8 + 0.5 * z['inf'], 'atopic_dermatitis': -2.6 - 0.02 * (age - 40),
               'allergic_rhinitis': -1.6 - 0.02 * (age - 40), 'sinusitis': -2.4 + 0.4 * z['inf'],
               'otitis_media': -2.6 + 0.2 * z['inf'], 'sleep_apnea': -2.6 + 1.2 * z['bmi']}
    # All ten labels are fabricated in every year so the random stream and the
    # 2022 to 2023 reference headers keep their shape. SyntheticSource removes the
    # three absent labels from the 2024 table, as in the real 2024 release.
    for e, spec in ENDPOINTS_LOCKED_2022_2023.items():
        code = (rng.random(n) < _logit(effects[e])).astype(float)
        code[rng.random(n) < 0.02] = 9.0
        code[age < spec[1]] = 8.0
        code[rng.random(n) < 0.01] = np.nan
        c[spec[0]] = code
    weight = np.exp(rng.normal(8.0, 0.4, size=n))
    weight[rng.random(n) < 0.03] = 0.0
    c['wt_itvex'] = weight
    c['kstrata'] = (psu_index // per + 1).astype(float)
    c['psu'] = np.asarray([f'{year % 100}{p:04d}' for p in psu_index])
    house = np.asarray([f'{year % 100}{p:04d}{rng.integers(0, 12):02d}' for p in psu_index])
    c['ID_fam'] = house
    c['ID'] = np.asarray([f'{h}{i:05d}' for i, h in enumerate(house)])
    etc = np.full(n, '', dtype='U8')
    etc[rng.random(n) < 0.01] = '<5'
    c['HE_alt_etc'] = etc
    c['HE_hsCRP_etc'] = np.where(rng.random(n) < 0.02, '<0.15', '').astype('U8')
    return c


def describe(columns, year):
    out = []
    for name, values in columns.items():
        numeric = values.dtype.kind in 'fiu'
        out.append({'name': name, 'label': LABELS.get(name, f'{name} 합성'), 'type': 'numeric' if numeric else 'text',
                    'format': '' if numeric else '$', 'length': 8 if numeric else 20})
    return out


class SyntheticSource:
    """Mirrors RealSource. ``mutate`` edits the 2024 header or columns to exercise failures.

    By default the fabricated 2024 table lacks the three labels that the real 2024
    release lacks. ``drop_reviewed_2024=False``
    keeps all ten labels to exercise the exact-absence rule. ``decoded`` records
    every row decode so tests can prove that Stage 0 failures stop before it.
    """

    def __init__(self, n=1600, seed=11, mutate_header=None, mutate_columns=None, drop_reviewed_2024=True):
        self.binding = binding()
        self.columns = {y: make_columns(y, n, seed, shift=0.3 * (y - 2022)) for y in (2022, 2023, 2024)}
        if mutate_columns is not None:
            mutate_columns(self.columns[2024])
        if drop_reviewed_2024:
            for label in sorted(k24_schema.REVIEWED_ABSENT_ENDPOINT_LABELS_2024):
                del self.columns[2024][label]
        self.describe = {y: describe(self.columns[y], y) for y in (2022, 2023, 2024)}
        if mutate_header is not None:
            mutate_header(self.describe[2024])
        self.columns_2024 = None
        self.decoded = []

    def receipts(self):
        return {'train_2022_2023': {'schema': 'synthetic', 'binding_sha256': json_sha(self.binding)},
                'test_2024': {'schema': 'synthetic', 'archive_sha256': 'c' * 64, 'member': 'hn24_all.sas7bdat'}}

    def reauthenticate(self):
        return self.receipts()

    def contract_files(self):
        return {'synthetic_binding': json_sha(self.binding)}

    def stage0(self):
        basic = {y: [{k: c[k] for k in ('name', 'label', 'type')} for c in self.describe[y]] for y in (2022, 2023)}
        pinned = {'tables': [{'year': y, 'module': 'all', 'columns': basic[y]} for y in (2022, 2023)]}
        k24_schema.check_pinned_basic(basic, pinned)
        self.columns_2024 = [{k: c[k] for k in ('name', 'label', 'type')} for c in self.describe[2024]]
        return k24_schema.compare({y: self.describe[y] for y in (2022, 2023)}, self.describe[2024],
                                  row_count=len(self.columns[2024]['age']), member='hn24_all.sas7bdat')

    def _decode(self, year, mapping_row):
        self.decoded.append(year)
        cols = self.columns[year]
        basic = [{k: c[k] for k in ('name', 'label', 'type')} for c in self.describe[year]]
        headers = phase9_source._header_lookup(basic)
        frame = pd.DataFrame({k: v for k, v in cols.items()})
        columns, required, measurements = k24_source.decode_columns(frame, headers, mapping_row)
        return k24_source.build_table(columns, required, measurements), columns

    def load_train(self):
        tables, cols = {}, {}
        for i, year in enumerate((2022, 2023)):
            tables[year], cols[year] = self._decode(year, self.binding['sources'][i])
        return k24_source.train_cohort(tables, cols, self.binding)

    def load_test(self):
        table, cols = self._decode(2024, self.binding['sources'][1])
        return k24_source.test_cohort(table, cols, self.binding, 2024)


def synthetic_transform(seed=11):
    """A fold-0 transform with medians and spreads of the fabricated 2022 to 2023 inputs."""
    median = np.zeros(59)
    iqr = np.ones(59)
    cols = make_columns(2022, 1600, seed)
    for source, (target, _, _) in PHASE9_MAPPINGS.items():
        x = cols[source][np.isfinite(cols[source])]
        q1, q2, q3 = np.quantile(x, (0.25, 0.5, 0.75))
        median[CANONICAL_INDEX[target]] = q2
        iqr[CANONICAL_INDEX[target]] = max(q3 - q1, 1e-3)
    median[HB_SLOT], iqr[HB_SLOT] = 14.0, 2.0
    eligible = np.zeros(59, dtype=bool)
    eligible[list(ADMITTED_CANONICAL_INDICES)] = True
    return FoldTransformV2(frozen(median), frozen(iqr), frozen(np.zeros(384)), frozen(np.ones(384)), 50.0, 15.0,
                           frozen(eligible), 0, 'a' * 64, 'b' * 64)


class SyntheticModel:
    """A randomly initialized R7-architecture model. It has no trained weights."""

    def __init__(self, seed=3):
        self.seed = seed
        self.transform = synthetic_transform()

    def receipt(self):
        return canonical({'schema': 'synthetic_random_r7_architecture', 'seed': self.seed,
                          'transform_sha256': transform_hash(self.transform)})

    def reauthenticate(self):
        return self.receipt()

    def load(self):
        indices = tuple(sorted(ADMITTED_CANONICAL_INDICES))
        model = BRANRobustClinicalR7('mlp', indices, CBC_SLOTS, seed=self.seed).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, self.transform, transform_hash(self.transform)


SELFTEST_OVERRIDES = {
    'bootstrap.draws': 200, 'bootstrap.minimum_valid': 180,
    'label_efficiency.sizes': [100, 250], 'label_efficiency.repeats': 3,
    'tuning.gbm_grid': [{'learning_rate': 0.1, 'max_leaf_nodes': 7, 'min_samples_leaf': 20, 'l2_regularization': 1.0,
                         'max_iter': 25},
                        {'learning_rate': 0.2, 'max_leaf_nodes': 7, 'min_samples_leaf': 20, 'l2_regularization': 1.0,
                         'max_iter': 25}],
    'gates.train_endpoint_min_positive_negative': 30,
}
