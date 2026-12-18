"""Fixed protocol constants and outcome rules for knhanes_modalities.

This module opens no file and fits no model. Every threshold, population,
endpoint and code map used by the analysis is defined here, so the execute
runner can hash it into protocol.json before any computation.

Guide page numbers are PDF pages of the two locally pinned public KDCA guides
(phase 5 SHA-256 28bdeba4..., phase 9 SHA-256 921818c6...).
"""
from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np

import bran_knhanes_phase5_labs_v1 as labs

SCHEMA = 'bran-knhanes-modalities-protocol-v1'
AGGREGATE_SCHEMA = 'bran-knhanes-modalities-aggregate-v1'
ANALYSIS_ID = 'knhanes_modalities'
ERROR = 'knhanes_modalities_contract_failed'

PHASE5_GUIDE_SHA256 = '28bdeba4014a12229821aa5e9d9970d18fdd1afb3a5d4139fba22c457ef50617'
PHASE9_GUIDE_SHA256 = '921818c62267bd2949dd08e7d0143ef8cd30eb3086722e696481aa162ba42ce3'
METADATA_SHA256 = '21ab3dcb68e69d96a92867e95102c40ce887bf8c9b4ba8f34a7c4abaf002cd22'

# The thirteen guide-verified KNHANES laboratory headers used by the existing
# phase-5 lab reader, in their fixed order. They are the only R7 inputs.
LAB_SOURCES = tuple(source for source, _, _, _ in labs.MAPPINGS)
LAB_FIELDS = tuple(field for _, field, _, _ in labs.MAPPINGS)
LAB_SLOTS = tuple(labs.FIELD_INDEX[field] for field in LAB_FIELDS)
GLUCOSE_FIELD = 'glucose'
ALT_FIELD = 'alt_got'
GLUCOSE_FASTING_MINIMUM_HOURS = 8.0
# Raw-lab comparators use a natural log for right-skewed analytes after a
# floor at 0.01 source units.  The R7 route receives original units.
RAW_LOG_FIELDS = ('alt_got', 'ast_got', 'bun', 'creatinine', 'glucose', 'wbc', 'plt')
RAW_LOG_FLOOR = 0.01

STATE_DIM = 192
SHARED_SLICE = (0, 64)   # shared block of the R7 state (bran_r7_head_blocks_i1)

YEAR_BLOCKS = MappingProxyType({
    'phase5_2010_2012': (2010, 2011, 2012),
    'y2022': (2022,),
    'y2023': (2023,),
})
# Outcome-blind transform fitting frames.  The eye modality uses phase 5 and
# every 2022-discovered modality uses 2022.
TRANSFORM_FRAMES = MappingProxyType({'phase5': 'phase5_2010_2012', 'y2022': 'y2022'})

FIT_FRAME = MappingProxyType({
    'age_exact_years': (40, 79),
    'age_kind_required': 0,
    'sex_codes': (1, 2),
    'pregnant_code_excluded': 1,
    'weight': 'wt_itvex',
    'physiology': 'at_least_one_of_thirteen_labs_observed_and_R7_available',
    'glucose_rule': 'glucose_observed_only_if_HE_fst_at_least_8_hours',
    'alt_rule': 'ALT_masked_when_HE_alt_etc_report_limit_companion_is_nonempty',
})

HEALTHY_REFERENCE = MappingProxyType({
    'diagnosis_headers': ('DI1_dg', 'DI2_dg', 'DE1_dg', 'DN1_dg'),
    # Phase 5 codes 8 as never had the condition (guide p89 p91 p101 p116),
    # phase 9 codes 0 as no and 8 as child (guide p110 p111 p112 p114).  In
    # adults aged 40 to 79 both 0 and 8 therefore mean not diagnosed.  Code 1,
    # 9 and missing exclude a person from the healthy reference only.
    'not_diagnosed_codes': (0, 8),
    'bmi_range': (18.5, 30.0),
    'mean_model': 'per_coordinate_least_squares_on_1_a_a2_female_female_x_a_with_a_equal_age_minus_60_over_10',
    'covariance': 'ledoit_wolf_on_reference_model_residuals_assume_centered',
    'minimum_reference_people': 300,
})

STATE_TRANSFORM = MappingProxyType({
    'standardize': 'healthy_reference_mean_and_sd_per_state_coordinate_drop_sd_below_1e-8',
    'pca': 'healthy_reference_pca_of_standardized_state',
    'pca_variance_target': 0.99,
    'pca_maximum_components': 20,
    'distance_exposure': 'natural_log_of_mahalanobis_distance_to_age_sex_reference_mean',
    'shared_axes': 'covariance_pca_of_state_columns_0_to_63_on_full_fit_frame_top_3',
    'axis_sign': 'largest_absolute_loading_positive',
    'bootstrap_axis_alignment': 'permutation_of_three_refit_axes_maximizing_sum_abs_cosine_then_sign_alignment',
})

EXPOSURES = ('bran_reference_distance', 'bran_shared_pc1', 'bran_shared_pc2', 'bran_shared_pc3')
RAW_EXPOSURES = ('raw_reference_distance', 'raw_lab_pc1', 'raw_lab_pc2', 'raw_lab_pc3')

# Presenting visual acuity code to logMAR (identical code book in phase 5
# guide p215 and phase 9 guide p213).  Codes 13 to 16 (counting fingers, hand
# motion, light perception, no light perception) use conventional low-vision
# substitutions.  Their citation is PLACEHOLDER pending verification.
_DECIMAL = {1: 1.0, 2: 0.8, 3: 0.63, 4: 0.5, 5: 0.4, 6: 0.32, 7: 0.25, 8: 0.2,
            9: 0.16, 10: 0.125, 11: 0.1, 12: 0.025}
VA_LOGMAR = MappingProxyType({**{k: -math.log10(v) for k, v in _DECIMAL.items()},
                              13: 1.85, 14: 2.3, 15: 2.7, 16: 3.0})

AUDIO_FREQUENCIES = ('500', '1000', '2000', '4000')
AUDIO_VALID_RANGE = (-10.0, 110.0)        # phase 9 guide p40 SAS program
AUDIO_NO_RESPONSE_DB = 100.0              # phase 9 guide p208 remark
GRIP_HEADERS = ('GS_mea_r_1', 'GS_mea_r_2', 'GS_mea_l_1', 'GS_mea_l_2')
GRIP_VALID_OPEN_RANGE = (0.0, 100.0)
PHASE_ANGLE_VALID_OPEN_RANGE = (0.0, 20.0)

MODALITIES = MappingProxyType({
    'eye_visual_acuity': MappingProxyType({
        'label': 'Eye examination, better-eye presenting visual acuity',
        'outcome': 'better_eye_presenting_logmar',
        'unit': 'logMAR', 'worse_direction': 1,
        'transform': 'phase5',
        'discovery_blocks': ('phase5_2010_2012',),
        'replication_blocks': ('y2022', 'y2023'),
        'age_range': MappingProxyType({'phase5_2010_2012': (40, 79), 'y2022': (60, 79), 'y2023': (40, 59)}),
        'weight': MappingProxyType({'phase5_2010_2012': 'wt_itvex', 'y2022': 'wt_itvex', 'y2023': 'wt_itvex'}),
        'discovery_year_effects': True, 'replication_year_effects': False,
        'rule': 'E_ex==1, eyes with codes 1 to 16, better eye is the minimum logMAR over valid eyes',
        'guide_pages': 'phase5 p211 p215, phase9 p13 p21 p213',
    }),
    'audiometry_pta': MappingProxyType({
        'label': 'Pure-tone audiometry, better-ear average of 0.5, 1, 2 and 4 kHz',
        'outcome': 'better_ear_pta4_db',
        'unit': 'dB HL', 'worse_direction': 1,
        'transform': 'y2022',
        'discovery_blocks': ('y2022',), 'replication_blocks': ('y2023',),
        'age_range': MappingProxyType({'y2022': (40, 79), 'y2023': (40, 79)}),
        'weight': MappingProxyType({'y2022': 'wt_itvex', 'y2023': 'wt_itvex'}),
        'discovery_year_effects': False, 'replication_year_effects': False,
        'rule': 'T_ex==1, both ears measured, all four booth noise codes 0, thresholds within -10 to 110 dB, '
                'missing threshold in a measured ear is no response set to 100 dB',
        'guide_pages': 'phase9 p13 p40 p208',
    }),
    'handgrip_strength': MappingProxyType({
        'label': 'Handgrip strength, maximum over hands and trials',
        'outcome': 'max_grip_kg',
        'unit': 'kg', 'worse_direction': -1,
        'transform': 'y2022',
        'discovery_blocks': ('y2022',), 'replication_blocks': ('y2023',),
        # 2023 examined only people aged 65 or older (phase 9 guide p13 p22).
        'age_range': MappingProxyType({'y2022': (65, 79), 'y2023': (65, 79)}),
        'weight': MappingProxyType({'y2022': 'wt_itvex', 'y2023': 'wt_itvex'}),
        'discovery_year_effects': False, 'replication_year_effects': False,
        'rule': 'maximum of valid GS_mea_r_1, GS_mea_r_2, GS_mea_l_1, GS_mea_l_2 in the open interval 0 to 100 kg',
        'guide_pages': 'phase9 p13 p22 p200',
    }),
    'bia_phase_angle': MappingProxyType({
        'label': 'Bioimpedance whole-body phase angle at 50 kHz',
        'outcome': 'phase_angle_deg',
        'unit': 'degrees', 'worse_direction': -1,
        'transform': 'y2022',
        'discovery_blocks': ('y2022',), 'replication_blocks': ('y2023',),
        'age_range': MappingProxyType({'y2022': (40, 79), 'y2023': (40, 79)}),
        # 2022 body composition has its own weight (phase 9 guide p34 note 3).
        'weight': MappingProxyType({'y2022': 'wt_bia', 'y2023': 'wt_itvex'}),
        'discovery_year_effects': False, 'replication_year_effects': False,
        'rule': 'BIA_ex==1 and BIA_WBPA50 in the open interval 0 to 20 degrees',
        'guide_pages': 'phase9 p13 p34 p201',
    }),
})

# The 2022 analyzer change (Labospect008AS to Cobas8000) makes raw AST and ALT
# non-comparable with earlier years.  The guide gives researcher formulas for
# 2022 onward data, y = slope * x + intercept (phase 9 guide p189).  The
# primary analysis keeps original observed values, as every earlier BRAN
# KNHANES run did.  The sensitivity re-infers 2022 and 2023 with harmonized
# values and re-evaluates only the cross-phase eye modality.
ASSAY_HARMONIZATION = MappingProxyType({
    'years': (2022, 2023),
    'formulas': MappingProxyType({'HE_ast': (1.057, 1.8490), 'HE_alt': (1.091, -0.6364)}),
    'guide_page': 'phase9 p189',
    'evaluated_modalities': ('eye_visual_acuity',),
    'role': 'prespecified_sensitivity_outside_the_primary_holm_family',
})

OUTCOME_MODEL = MappingProxyType({
    'estimator': 'survey_weighted_least_squares',
    'covariates': ('intercept', 'exposure_z', 'a', 'a_squared', 'female', 'female_x_a'),
    'a_definition': '(age_minus_60)_over_10',
    'year_effects': 'indicators_for_later_years_when_years_share_ages_in_the_block',
    'exposure_standardization': 'weighted_mean_and_sd_in_modality_discovery_analysis_frame_frozen',
    'outcome_standardization': 'weighted_sd_within_each_block_analysis_frame',
    'sensitivity_anthropometric': ('height_z', 'bmi_z'),
    'sensitivity_raw_lab_adjusted': 'thirteen_lab_z_scores_healthy_reference_scaled_missing_set_to_0_plus_glucose_missing_indicator',
})

BOOTSTRAP = MappingProxyType({
    'method': 'rao_wu_rescaled_psu_bootstrap_n_minus_1_psus_per_year_stratum',
    'reuse': 'mirrors bran_community_retinal_c3._draw_weights with plan from bran_community_retinal_c3._survey_plan',
    'draws': 1000, 'minimum_valid': 900, 'seed': 20261001,
    'transform_refit': 'every_draw_refits_state_and_raw_transforms_on_psu_resampled_fit_frame_rows',
    'interval': 'percentile_95',
    'p_value': 'two_sided_wald_from_refit_bootstrap_standard_error',
})

INFERENCE = MappingProxyType({
    'primary_family': 'four_modalities_by_four_bran_exposures_discovery_primary_model',
    'family_size': 16,
    'multiplicity': 'holm_alpha_0.05_unsupported_contrasts_enter_with_p_equal_1',
    'replicated_if': 'discovery_holm_p_below_0.05_and_replication_refit_95_ci_excludes_0_with_same_sign',
    'raw_lab_context': ('raw_reference_distance', 'raw_lab_pcs', 'bran_adjusted_for_thirteen_labs',
                        'outcome_trained_raw_lab_linear_model_incremental_r2', 'single_labs'),
})

SUPPORT = MappingProxyType({
    'minimum_analysis_people_per_block': 200,
    'count_release': 'floor_to_multiple_of_20_and_counts_below_20_suppressed',
})

PRIVACY_FLAGS = MappingProxyType({
    'patient_level_output_emitted': False,
    'identifiers_emitted': False,
    'predictions_emitted': False,
    'embeddings_or_states_emitted': False,
    'bootstrap_draws_emitted': False,
    'small_cells_emitted': False,
    'encoder_fitted': False,
    'untouched_external_validation': False,
    'paired_fusion_validation': False,
})

BLOCKED_PIECES = MappingProxyType({
    'year_2024_replication': (
        'The 2024 ALL table is absent from the authenticated row-free metadata inventory '
        'BRAN_KNHANES_METADATA_V1 and has no source binding or admission. 2024 is also reserved for the '
        'locked temporal test in master outline step 14. Grip (age 40 and over) and body composition '
        '(age 40 and over) are the only selected modalities examined in 2024, while audiometry ended in '
        '2023 and visual acuity was dropped in 2024. Spirometry resumed in 2024, so a phase 5 to 2024 '
        'spirometry study becomes possible only after the same binding. Using 2024 needs the step 0b archive '
        'lock, a metadata-only header audit and an explicit author decision.'),
    'phase6_to_phase8_years': (
        'Handgrip 2014 to 2019, audiometry 2019 to 2021 and the 2017 to 2021 eye module exist locally, but '
        'the phase 6, 7 and 8 user guides are not bound, so their codes, weights and units are unverified.'),
})


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _plain(value):
    if isinstance(value, MappingProxyType) or isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def parameters() -> dict:
    """Return every fixed parameter as plain JSON-compatible data."""
    return _plain({
        'schema': SCHEMA, 'analysis_id': ANALYSIS_ID,
        'metadata_sha256': METADATA_SHA256,
        'guides_sha256': {'phase5': PHASE5_GUIDE_SHA256, 'phase9': PHASE9_GUIDE_SHA256},
        'frame': 'R7_attempt1_fold0', 'route': 'clinical_only_thirteen_routine_labs_plus_typed_age',
        'lab_mappings': [list(m) for m in labs.MAPPINGS],
        'glucose_fasting_minimum_hours': GLUCOSE_FASTING_MINIMUM_HOURS,
        'raw_log_fields': RAW_LOG_FIELDS, 'raw_log_floor': RAW_LOG_FLOOR,
        'state_dim': STATE_DIM, 'shared_slice': SHARED_SLICE,
        'year_blocks': YEAR_BLOCKS, 'transform_frames': TRANSFORM_FRAMES,
        'fit_frame': FIT_FRAME, 'healthy_reference': HEALTHY_REFERENCE,
        'state_transform': STATE_TRANSFORM, 'exposures': EXPOSURES, 'raw_exposures': RAW_EXPOSURES,
        'va_logmar': {str(k): round(v, 6) for k, v in VA_LOGMAR.items()},
        'audio': {'frequencies_hz': AUDIO_FREQUENCIES, 'valid_range_db': AUDIO_VALID_RANGE,
                  'no_response_db': AUDIO_NO_RESPONSE_DB},
        'grip': {'headers': GRIP_HEADERS, 'valid_open_range_kg': GRIP_VALID_OPEN_RANGE},
        'phase_angle_valid_open_range_deg': PHASE_ANGLE_VALID_OPEN_RANGE,
        'modalities': MODALITIES, 'outcome_model': OUTCOME_MODEL, 'bootstrap': BOOTSTRAP,
        'inference': INFERENCE, 'support': SUPPORT, 'privacy': PRIVACY_FLAGS,
        'assay_harmonization_sensitivity': ASSAY_HARMONIZATION,
        'blocked_pieces': BLOCKED_PIECES,
    })


# Outcome and frame rules. Inputs are numeric vectors keyed by the exact
# requested header names.  Outputs are (value, available) pairs.

def _num(columns, name):
    value = np.asarray(columns[name], dtype=np.float64)
    require(value.ndim == 1)
    return value


def _code_in(value, codes):
    return np.isfinite(value) & np.isin(value, np.asarray(codes, dtype=np.float64))


def better_eye_logmar(columns, right='E_Cr_1', left='E_Cl_1', participation='E_ex'):
    part = _code_in(_num(columns, participation), (1,))
    eyes = []
    for name in (right, left):
        raw = _num(columns, name)
        valid = _code_in(raw, tuple(VA_LOGMAR))
        mapped = np.full(raw.shape, np.nan)
        for code, logmar in VA_LOGMAR.items():
            mapped[valid & (raw == code)] = logmar
        eyes.append(mapped)
    stacked = np.column_stack(eyes)
    any_valid = np.isfinite(stacked).any(1)
    value = np.full(stacked.shape[0], np.nan)
    value[any_valid] = np.nanmin(stacked[any_valid], axis=1)
    available = part & any_valid
    value[~available] = np.nan
    return value, available


def better_ear_pta(columns):
    lo, hi = AUDIO_VALID_RANGE
    part = _code_in(_num(columns, 'T_ex'), (1,))
    booth = np.ones(part.shape, dtype=bool)
    for f in AUDIO_FREQUENCIES:
        booth &= _code_in(_num(columns, f'T_HR{f}_pass'), (0,))
    ears = []
    ok = part & booth
    for side, measured_name in (('RT', 'T_HR_EX_R'), ('LT', 'T_HR_EX_L')):
        measured = _code_in(_num(columns, measured_name), (1,))
        values = np.column_stack([_num(columns, f'T_HR{f}_{side}') for f in AUDIO_FREQUENCIES])
        finite = np.isfinite(values)
        in_range = ~finite | ((values >= lo) & (values <= hi))
        substituted = np.where(finite, values, AUDIO_NO_RESPONSE_DB)
        ok &= measured & in_range.all(1)
        ears.append(substituted.mean(1))
    value = np.minimum(ears[0], ears[1])
    value[~ok] = np.nan
    return value, ok


def max_grip(columns):
    lo, hi = GRIP_VALID_OPEN_RANGE
    values = np.column_stack([_num(columns, name) for name in GRIP_HEADERS])
    valid = np.isfinite(values) & (values > lo) & (values < hi)
    masked = np.where(valid, values, -np.inf)
    available = valid.any(1)
    value = np.where(available, masked.max(1), np.nan)
    return value, available


def phase_angle(columns):
    lo, hi = PHASE_ANGLE_VALID_OPEN_RANGE
    part = _code_in(_num(columns, 'BIA_ex'), (1,))
    raw = _num(columns, 'BIA_WBPA50')
    available = part & np.isfinite(raw) & (raw > lo) & (raw < hi)
    return np.where(available, raw, np.nan), available


OUTCOME_RULES = MappingProxyType({
    'better_eye_presenting_logmar': better_eye_logmar,
    'better_ear_pta4_db': better_ear_pta,
    'max_grip_kg': max_grip,
    'phase_angle_deg': phase_angle,
})


def healthy_reference(columns):
    ok = np.ones(np.asarray(columns['age']).shape[0], dtype=bool)
    for name in HEALTHY_REFERENCE['diagnosis_headers']:
        ok &= _code_in(_num(columns, name), HEALTHY_REFERENCE['not_diagnosed_codes'])
    lo, hi = HEALTHY_REFERENCE['bmi_range']
    bmi = _num(columns, 'HE_BMI')
    ok &= np.isfinite(bmi) & (bmi >= lo) & (bmi < hi)
    return ok


__all__ = ['parameters', 'MODALITIES', 'EXPOSURES', 'RAW_EXPOSURES', 'OUTCOME_RULES',
           'healthy_reference', 'better_eye_logmar', 'better_ear_pta', 'max_grip', 'phase_angle']
