"""Shared constants, parameters and private-container helpers for the KNHANES 2024 test.

No I/O happens at import. Every numeric setting of the prespecified temporal test
lives in PARAMETERS so that protocol.json records it before any computation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bran_clinical_semantics_v1 import CBC_FIELDS  # noqa: E402
from bran_knhanes_input_kernel_v1 import (  # noqa: E402
    ADMITTED_CANONICAL_INDICES, CANONICAL_INDEX, CANONICAL_NAMES)
import bran_knhanes_screening_inputs_v1 as screening_inputs  # noqa: E402
from build_bran_knhanes_phase9_binding_v1 import MAPPINGS as PHASE9_MAPPINGS  # noqa: E402

ERROR = 'knhanes_2024_external_contract_failed'
R7_FOLD0_CHECKPOINT_SHA256 = '82d9cc71794dc116811214b647f396e4a43525f3094c7c0ca04b59e36ce0c08f'
R7_FOLD0_TRANSFORM_SHA256 = 'dcd27e7330c6502464b4cf43a92cb0766820e687499086c5c786c002ed75e340'
ADMISSION_2022_2023 = ROOT / 'BRAN_KNHANES_SOURCE_ADMISSION_2026-09-20.json'
DEFAULT_ARCHIVE_2024 = Path('$BRAN_DATA_HOME/Downloads/KNHANES/archives/2024/HN24_ALL(SAS).zip')
KNHANES_SOURCE_ROOT = Path('$BRAN_DATA_HOME/Downloads/KNHANES')
GUIDE_SHA256 = '921818c62267bd2949dd08e7d0143ef8cd30eb3086722e696481aa162ba42ce3'
SCOPE_2024 = 'bran-r7-knhanes-2024-locked-temporal-external-test'

PATTERNS = ('natural', 'drop25', 'drop50', 'drop75', 'no_labs')
PRIMARY_PATTERNS = ('natural', 'drop50', 'no_labs')
M2_PATTERNS = {'drop25': 'clinical_drop25', 'drop50': 'clinical_drop50', 'drop75': 'clinical_drop75'}
DOMAINS = ('all', 'men', 'women')
# The ten physician diagnoses fixed in the 2022 to 2023 screening study.
ENDPOINTS_LOCKED_2022_2023 = screening_inputs.ENDPOINTS
# Endpoint correction made before any 2024 row was decoded (see
# ATTEMPT2_TECHNICAL_CORRECTION.txt). These label variables are absent from
# hn24_all.sas7bdat, so their endpoints are dropped from the whole 2024 analysis, with
# no fit on 2022 to 2023 and no 2024 score. k24_schema.REVIEWED_ABSENT_ENDPOINT_LABELS_2024
# holds the matching Stage 0 exception, and an import-time check requires it to equal
# this tuple. The KNHANES guide documents the absence. Footnote 1 on the guide_page of
# each of these endpoints (PDF pages 123 to 125) limits the item to 2022 and 2023, and
# section 4-1 (PDF page 18) records the deletion of these items from the 2024 questionnaire.
NOT_MEASURED_2024_LABELS = ('DJ6_dg', 'DH4_dg', 'BP17_dg')
ENDPOINTS_NOT_MEASURED_2024 = {e: s for e, s in ENDPOINTS_LOCKED_2022_2023.items()
                               if s[0] in NOT_MEASURED_2024_LABELS}
NOT_MEASURED_2024_GUIDE_PAGES = tuple(sorted(s[3] for s in ENDPOINTS_NOT_MEASURED_2024.values()))
GUIDE_DELETION_SECTION = {'section': '4-1', 'pdf_page': 18, 'printed_page': 10}
# The analyzed 2024 endpoints keep the original order, so label-efficiency seeds are unchanged.
ENDPOINTS = {e: s for e, s in ENDPOINTS_LOCKED_2022_2023.items() if s[0] not in NOT_MEASURED_2024_LABELS}
NONLABS = screening_inputs.NONLABS
CBC_SLOTS = tuple(CANONICAL_NAMES.index(f) for f in CBC_FIELDS)
HB_POSITION = CBC_FIELDS.index('hemoglobin')
HB_SLOT = CANONICAL_INDEX['hemoglobin']
NATIVE_HBP_INDEX = 4
ADMITTED = np.zeros(59, dtype=bool)
ADMITTED[list(ADMITTED_CANONICAL_INDICES)] = True
# The seventeen KNHANES inputs mapped from the survey guide. Only these slots can be observed.
MAPPED_FIELDS = tuple(v[0] for v in PHASE9_MAPPINGS.values())
RAW_SLOTS = tuple(sorted(CANONICAL_INDEX[f] for f in MAPPED_FIELDS))
NONLAB_SLOTS = tuple(sorted(CANONICAL_INDEX[f] for f in NONLABS))
HB_TASK = 'hemoglobin'
TASK_ERASE = {HB_TASK: (), **{e: tuple(spec[2]) for e, spec in ENDPOINTS.items()}}
ERASE_KEYS = tuple(dict.fromkeys(TASK_ERASE.values()))

HB_ARMS = ('r7_native', 'r7_state_ridge', 'r7_state_gbm', 'raw_ridge', 'raw_gbm', 'training_median')
SCREEN_ARMS = ('bran_state_logistic', 'bran_state_logistic_natural', 'raw_gbm_masktrained',
               'raw_logistic_masktrained', 'raw_logistic_nolab', 'raw_gbm_pattern_specific')
NATIVE_TRANSFER_ARM = 'r7_native_hbp_transfer'
HB_CONTRASTS = (('r7_native', 'raw_gbm'), ('r7_state_ridge', 'raw_ridge'), ('r7_state_ridge', 'raw_gbm'),
                ('r7_state_gbm', 'raw_gbm'), ('r7_native', 'training_median'),
                ('r7_state_ridge', 'training_median'), ('raw_gbm', 'training_median'))
SCREEN_CONTRASTS = (('bran_state_logistic', 'raw_gbm_masktrained'),
                    ('bran_state_logistic', 'raw_logistic_masktrained'),
                    ('bran_state_logistic', 'raw_logistic_nolab'),
                    ('bran_state_logistic', 'raw_gbm_pattern_specific'),
                    ('bran_state_logistic', 'bran_state_logistic_natural'))
LE_ARMS = ('bran_state_logistic', 'raw_logistic')

GBM_GRID = (
    {'learning_rate': 0.1, 'max_leaf_nodes': 15, 'min_samples_leaf': 20, 'l2_regularization': 1.0, 'max_iter': 200},
    {'learning_rate': 0.1, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'l2_regularization': 1.0, 'max_iter': 200},
    {'learning_rate': 0.1, 'max_leaf_nodes': 15, 'min_samples_leaf': 80, 'l2_regularization': 1.0, 'max_iter': 200},
    {'learning_rate': 0.1, 'max_leaf_nodes': 31, 'min_samples_leaf': 80, 'l2_regularization': 1.0, 'max_iter': 200},
)

CALIBRATION_PROBABILITY_CLIP = 1e-6
CALIBRATION_MAX_ITER = 100
CALIBRATION_TOLERANCE = 1e-9

PARAMETERS = {
    'schema': 'bran-knhanes-2024-external-parameters-v2',
    'attempt2_technical_correction': {
        'record': 'ATTEMPT2_TECHNICAL_CORRECTION.txt',
        'fixed_before_any_2024_row_decode': True,
        'trigger': 'attempt 1 stopped at the header-only stage 0 contract with three endpoint labels absent from '
                   'hn24_all.sas7bdat',
        'documented_cause': {
            'guide_sha256': GUIDE_SHA256,
            'item_pages_pdf': list(NOT_MEASURED_2024_GUIDE_PAGES),
            'item_footnote': 'footnote 1 on each item page limits DJ6_dg, DH4_dg and BP17_dg to the first and second '
                             'phase 9 years, 2022 and 2023',
            'questionnaire_change_section': GUIDE_DELETION_SECTION,
            'questionnaire_change': 'the sinusitis, otitis media and obstructive sleep apnoea items were deleted from '
                                    'the 2024 health questionnaire when the 2019 to 2023 joint survey with the Korean '
                                    'otorhinolaryngology society ended, a deletion and not a rotation',
            'locked_spec_cited_pages': 'the guide_page entries of the locked 2022 to 2023 endpoint spec are these '
                                       'same pages, so the absence was documented in a bound source before attempt 1',
            'header_read_role': 'the attempt 1 header read triggered the correction'},
        'key_secondary_label_efficiency_panel': 'k24_metrics.label_efficiency averages over the primary panel, so the '
                                                'label-efficiency key secondary also covers at most seven endpoints '
                                                'instead of ten and is not directly comparable with a ten-endpoint '
                                                'label-efficiency macro',
        'stage0_reviewed_absent_endpoint_labels_2024': sorted(NOT_MEASURED_2024_LABELS),
        'stage0_rule': 'stage 0 passes only if the absent endpoint labels equal the reviewed set exactly, every other '
                       'mismatch fails closed',
        'analysis_rule': 'endpoints of the reviewed labels are dropped from the whole 2024 analysis, with no fit on '
                         '2022 to 2023 and no 2024 score, and are reported as not measured in 2024',
        'added_secondary_metrics': ['screening_calibration', 'hemoglobin_calibration']},
    'analysis': 'knhanes_2024_external',
    'train_years': [2022, 2023],
    'test_year': 2024,
    'model': {'frame': 'R7_attempt1_fold0', 'checkpoint_sha256': R7_FOLD0_CHECKPOINT_SHA256,
              'transform_sha256': R7_FOLD0_TRANSFORM_SHA256, 'route': 'clinical_only',
              'whole_cbc_hidden': True, 'retina': 'absent_all_rows', 'encoder_fitted': False,
              'age_encoding': 'bran_knhanes_phase5_labs_v1._age_components typed age',
              'native_heads': {'hemoglobin_cbc_index': HB_POSITION, 'hypertension_screen_index': NATIVE_HBP_INDEX}},
    'population': {'adult_age_inclusive': [19, 79], 'sleep_apnea_min_age': 40,
                   'positive_weight_rows_kept_in_design': True,
                   'hb_target': 'bran_knhanes_target_v1.prepare_target', 'hb_valid_open_interval_g_dl': [0.8, 26.0],
                   'anaemia': 'WHO men lt 13 g/dL and non-pregnant women lt 12 g/dL, pregnant women excluded'},
    'inputs': {'mapped_sources': sorted(PHASE9_MAPPINGS), 'raw_slots': list(RAW_SLOTS),
               'binding': 'BRAN_KNHANES_PHASE9_BINDING_V1 seventeen fields with companion report-limit rule'},
    'patterns': list(PATTERNS), 'primary_patterns': list(PRIMARY_PATTERNS),
    'masks': {'natural': 'observed admitted non-CBC fields after endpoint-defining erasure',
              'drop25_drop50_drop75': 'bran_missingness_stress_v1.remove_inputs nested seed 93711 applied to natural',
              'no_labs': 'natural restricted to height weight waist BMI SBP DBP', 'm2_seed': 93711},
    'endpoints': {e: {'label': s[0], 'min_age': s[1], 'erased': list(s[2]), 'guide_page': s[3]} for e, s in ENDPOINTS.items()},
    'endpoints_not_measured_2024': {e: {'label': s[0], 'min_age': s[1], 'erased': list(s[2]), 'guide_page': s[3],
                                        'status': 'not_measured_2024', 'fitted_on_2022_2023': False,
                                        'scored_on_2024': False}
                                    for e, s in ENDPOINTS_NOT_MEASURED_2024.items()},
    'hb_arms': list(HB_ARMS), 'screen_arms': list(SCREEN_ARMS), 'native_transfer': NATIVE_TRANSFER_ARM,
    'hb_contrasts': [list(c) for c in HB_CONTRASTS], 'screen_contrasts': [list(c) for c in SCREEN_CONTRASTS],
    'fitting': {'fit_years_only': [2022, 2023], 'sample_weighted_fit': False,
                'augmentation': 'stack all five patterns of 2022 to 2023 people, copies share PSU folds',
                'natural_only_arms': ['bran_state_logistic_natural', 'raw_logistic_nolab'],
                'pattern_specific_arm': 'raw_gbm_pattern_specific trains on each pattern alone with the tuned grid point',
                'state_gbm': 'r7_state_gbm reuses the grid point tuned for raw_gbm and is not tuned separately',
                'raw_gbm_features': 'seventeen mapped slots as values with NaN for unobserved plus mask indicators plus age',
                'raw_linear_features': 'seventeen mapped slots median imputed from natural training rows plus mask indicators plus age, standardized',
                'gbm_fixed': {'early_stopping': False, 'random_state': 98401}},
    'tuning': {'folds': 'bran_knhanes_grouped_folds_v1 outcome-blind PSU folds of 2022 to 2023',
               'validation_folds': [0, 1, 2], 'gbm_grid': list(GBM_GRID), 'logistic_C_grid': [0.01, 0.1, 1.0],
               'ridge_alpha_grid': [0.1, 1.0, 10.0, 100.0],
               'screen_criterion': 'mean unweighted validation AUROC over primary patterns',
               'hb_criterion': 'mean unweighted validation MAE over all five patterns',
               'ties': 'first grid point', 'logistic_max_iter': 2000,
               'min_validation_fold_positives_negatives': 10},
    'fixed_arms': {'bran_state_logistic_natural_C': 1.0, 'raw_logistic_nolab_C': 1.0},
    'label_efficiency': {'pattern': 'natural', 'sizes': [100, 250, 500, 1000], 'include_all': True, 'repeats': 20,
                         'seed': 98411, 'sampling': 'stratified by label, positives max(5, round(n times prevalence))',
                         'logistic_C': 1.0, 'arms': list(LE_ARMS),
                         'design_note': 'fixed logistic probes for both arms, as in the internal L1 curve',
                         'intervals': 'overall only, repeat-mean macro with test-design PSU bootstrap',
                         'by_sex': 'point estimates only'},
    'bootstrap': {'draws': 1000, 'minimum_valid': 900, 'seed': 98421,
                  'method': 'stratified PSU with m minus 1 draws rescaled, percentile 95 percent interval'},
    'survey': {'test_weight': 'wt_itvex 2024 single year', 'strata': 'kstrata', 'cluster': 'psu',
               'variance': 'Taylor linearized with-replacement PSU, bran_knhanes_survey_v1',
               'auroc': 'survey-weighted Mann Whitney with ties counted half'},
    'gates': {'count_floor': 20, 'count_rounding': 'down to a multiple of 10 at or above 20',
              'test_endpoint_min_positive_negative': 20, 'train_endpoint_min_positive_negative': 50,
              'unit_median_ratio_bounds': [0.5, 2.0],
              'stage0': 'exact header contract, fail closed, except that the reviewed endpoint labels not measured in '
                        '2024 must be absent exactly'},
    'primary': {'estimand': 'mean over primary patterns of macro AUROC, bran_state_logistic minus raw_gbm_masktrained',
                'panel': 'endpoints passing count gates only, fixed before scores are read',
                'noninferiority_margin': -0.010, 'decision': 'noninferior if lower 95 percent bound above margin'},
    'key_secondaries': {'family': 'Holm over two one-sided p values',
                        'hb': {'contrast': ['r7_state_ridge', 'raw_gbm'], 'pattern': 'natural',
                               'noninferiority_margin_g_dl': 0.05,
                               'decision': 'noninferior if upper 95 percent bound below margin'},
                        'label_efficiency': {'size': 250, 'contrast': ['bran_state_logistic', 'raw_logistic'],
                                             'decision': 'positive if lower 95 percent bound above zero'}},
    'secondary_metrics': {
        'role': 'secondary and descriptive, no decision rule, not in the Holm family',
        'screening_calibration': {
            'arms': 'every screening arm, plus r7_native_hbp_transfer for hypertension',
            'patterns': list(PATTERNS), 'domains': list(DOMAINS),
            'support': 'the same common support and count gates as the endpoint AUROC cells',
            'intercept': 'calibration intercept, survey-weighted logistic regression of the 2024 label with logit of '
                         'the predicted probability as offset and slope fixed at 1, ideal 0',
            'slope': 'calibration slope, survey-weighted logistic regression of the 2024 label on logit of the '
                     'predicted probability, coefficient of the logit, ideal 1',
            'probability_clip': [CALIBRATION_PROBABILITY_CLIP, 1.0 - CALIBRATION_PROBABILITY_CLIP],
            'fit': f'Newton-Raphson from intercept 0 and slope 1, at most {CALIBRATION_MAX_ITER} iterations, step '
                   f'tolerance {CALIBRATION_TOLERANCE}, a draw without both outcomes or without convergence is invalid',
            'intervals': 'percentile 95 percent from the same stratified PSU bootstrap weight draws as the AUROC, '
                         'with the same minimum of valid draws'},
        'hemoglobin_calibration': {
            'arms': list(HB_ARMS), 'patterns': list(PATTERNS), 'domains': list(DOMAINS),
            'support': 'the same common support and count gates as the haemoglobin error cells',
            'calibration_in_the_large_g_dl': 'survey-weighted mean of measured minus predicted haemoglobin, ideal 0',
            'slope': 'survey-weighted least-squares slope of measured on predicted haemoglobin, ideal 1',
            'constant_prediction': 'slope withheld when predicted haemoglobin has zero weighted variance in the cell, '
                                   'as for training_median',
            'intervals': 'percentile 95 percent from the same stratified PSU bootstrap weight draws as the AUROC, '
                         'with the same minimum of valid draws'}},
    'replay': {'checkpoint_reload_exact': True, 'fitted_object_hash_unchanged_after_scoring': True,
               'point_estimate_replay_exact': True},
    'disclosure': {'outputs': ['protocol.json', 'aggregate.json', 'report.md'],
                   'patient_level_output_emitted': False},
}

FLAGS = {'patient_level_output_emitted': False, 'encoder_fitted': False, 'model_promoted': False,
         'paired_multimodal_external_validation': False, 'retina_available_externally': False,
         'test_year_fitted_on': False, 'knhanes_2022_2023_previously_evaluated': True}


class ContractError(ValueError):
    """Error that carries only a fixed code string, never data values."""

    def __init__(self, code: str = 'contract'):
        super().__init__(code)
        self.code = code


def require(ok, code='contract'):
    if not ok:
        raise ContractError(code)


require(len(ENDPOINTS_NOT_MEASURED_2024) == len(NOT_MEASURED_2024_LABELS) == 3 and len(ENDPOINTS) == 7
        and not set(ENDPOINTS) & set(ENDPOINTS_NOT_MEASURED_2024)
        # The guide pages checked for footnote 1 when the correction was documented.
        and NOT_MEASURED_2024_GUIDE_PAGES == (123, 124, 125), 'endpoint_drop_invalid')


def readonly(value):
    value = np.array(value, copy=True)
    value.setflags(write=False)
    return value


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def floor_count(n) -> object:
    """Small-cell rule. Counts below 20 are suppressed, others round down to a multiple of 10."""
    n = int(n)
    require(n >= 0, 'count_negative')
    return '<20' if n < 20 else int(n // 10 * 10)


def adult(ages, minimum=19):
    return screening_inputs.adult(ages, minimum)


def merged_parameters(overrides=None):
    params = copy.deepcopy(PARAMETERS)
    for path, value in (overrides or {}).items():
        node = params
        keys = path.split('.')
        for key in keys[:-1]:
            node = node[key]
        require(keys[-1] in node, 'unknown_override')
        node[keys[-1]] = value
    return canonical(params)


def finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class Private:
    """Mixin that blocks repr and serialization of private arrays."""

    def __repr__(self):
        return f'<Private{type(self).__name__}>'

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)
