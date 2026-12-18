"""Array rules for a KNHANES phase-5 blood pressure and retina question, from public metadata.

This module has no file, network, source-table or row-loading code. It checks
input arrays and raises on any violation. It is used by synthetic tests and by
the local support-only preflight. The variable definitions follow the public
phase-5 guide
``KNHANES_5th_2010-2012_raw_data_user_guide.pdf`` (SHA-256
``28bdeba4014a12229821aa5e9d9970d18fdd1afb3a5d4139fba22c457ef50617``).

The primary eye endpoint is E_AMR_RT and E_AMR_LT (any retinal abnormality),
not a hypertensive retinopathy diagnosis. E_DRP_R and E_DRP_L are kept as a
separate secondary descriptive endpoint (diabetic retinopathy or a similar
finding). No output is a prediction or a performance estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


SOURCE_GUIDE_SHA256 = "28bdeba4014a12229821aa5e9d9970d18fdd1afb3a5d4139fba22c457ef50617"
ERROR = "bran_community_bp_contract_c1_failed"


def _numeric_vector(value: object) -> np.ndarray:
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind not in "fiu":
        raise ValueError(ERROR)
    return value


def _string_vector(value: object) -> np.ndarray:
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind not in "SU":
        raise ValueError(ERROR)
    return value


def _decode_string_value(value: object) -> str | None:
    """Decode a scalar from a NumPy Unicode or bytes vector.

    The public files may be read as fixed-width Unicode or fixed-width byte
    strings. Comparing a byte scalar with ``""`` would let an empty
    identifier through, because ``b"" != ""``. Bytes are decoded first and
    stripped text is used only to test presence. Decode failures count as
    missing.
    """

    if isinstance(value, (bytes, np.bytes_)):
        try:
            text = bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return None
    elif isinstance(value, (str, np.str_)):
        text = str(value)
    else:
        return None
    return text if text.strip() else None


def _decoded_strings(values: np.ndarray) -> tuple[str | None, ...]:
    return tuple(_decode_string_value(value) for value in values)


def _bool_vector(value: object) -> np.ndarray:
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind != "b":
        raise ValueError(ERROR)
    return value


def _same_length(values: Iterable[np.ndarray]) -> int:
    values = tuple(values)
    if not values:
        raise ValueError(ERROR)
    length = values[0].shape[0]
    if any(value.shape[0] != length for value in values[1:]):
        raise ValueError(ERROR)
    return length


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _finite_integer(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values) & (values == np.floor(values))


def _codes(values: np.ndarray, allowed: tuple[int, ...]) -> np.ndarray:
    return np.isfinite(values) & np.isin(values, allowed)


def _positive(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values) & (values > 0)


@dataclass(frozen=True, slots=True, repr=False)
class CommunityBPLinkage:
    """Exact ALL to EYE linkage decisions in EYE-row order.

    ``all_index_for_eye`` is ``-1`` for a failed link. The custom repr does
    not show keys or array contents.
    """

    linked: np.ndarray
    all_index_for_eye: np.ndarray

    def __repr__(self) -> str:
        return "<CommunityBPLinkage>"


def _year_key(value: object) -> object:
    value = float(value)
    return int(value) if np.isfinite(value) and value == np.floor(value) else "<invalid-year>"


def _duplicate_keys(
    year: np.ndarray, identifier: tuple[str | None, ...]
) -> set[tuple[object, str | None]]:
    keys = []
    for index, value in enumerate(year):
        keys.append((_year_key(value), identifier[index]))
    counts: dict[tuple[object, str | None], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count > 1}


def validate_all_eye_linkage(
    *,
    all_id: np.ndarray,
    all_year: np.ndarray,
    all_age: np.ndarray,
    all_sex: np.ndarray,
    all_id_fam: np.ndarray,
    eye_id: np.ndarray,
    eye_year: np.ndarray,
    eye_age: np.ndarray,
    eye_sex: np.ndarray,
    eye_id_fam: np.ndarray,
) -> CommunityBPLinkage:
    """Validate exact within-year ID linkage without using row position.

    Every EYE key must occur exactly once in ALL and in EYE, and the matched
    year, age, sex and household key must agree. Unmatched ALL records may
    stay outside the EYE frame. An unmatched EYE record raises an error.
    """

    string_values = tuple(
        _string_vector(value)
        for value in (all_id, all_id_fam, eye_id, eye_id_fam)
    )
    all_id_text, all_id_fam_text, eye_id_text, eye_id_fam_text = (
        _decoded_strings(value) for value in string_values
    )
    numeric_values = tuple(
        _numeric_vector(value)
        for value in (all_year, all_age, all_sex, eye_year, eye_age, eye_sex)
    )
    _same_length(string_values[:2] + numeric_values[:3])
    _same_length(string_values[2:] + numeric_values[3:])

    all_year_ok = _finite_integer(all_year) & np.isin(all_year, (2010, 2011, 2012))
    eye_year_ok = _finite_integer(eye_year) & np.isin(eye_year, (2010, 2011, 2012))
    all_valid = all_year_ok & _finite_integer(all_age) & np.isin(all_sex, (1, 2))
    eye_valid = eye_year_ok & _finite_integer(eye_age) & np.isin(eye_sex, (1, 2))
    all_valid &= np.asarray(
        [value is not None for value in all_id_text], dtype=bool
    ) & np.asarray([value is not None for value in all_id_fam_text], dtype=bool)
    eye_valid &= np.asarray(
        [value is not None for value in eye_id_text], dtype=bool
    ) & np.asarray([value is not None for value in eye_id_fam_text], dtype=bool)

    duplicate_all = _duplicate_keys(all_year, all_id_text)
    duplicate_eye = _duplicate_keys(eye_year, eye_id_text)
    all_map: dict[tuple[object, str | None], int] = {}
    for index, year in enumerate(all_year):
        key = (_year_key(year), all_id_text[index])
        if key not in duplicate_all and bool(all_valid[index]):
            all_map[key] = index

    linked = np.zeros(eye_year.shape[0], dtype=bool)
    all_index = np.full(eye_year.shape[0], -1, dtype=np.int64)
    for index, year in enumerate(eye_year):
        key = (_year_key(year), eye_id_text[index])
        match = all_map.get(key)
        if (
            not bool(eye_valid[index])
            or key in duplicate_eye
            or match is None
        ):
            continue
        assert match is not None
        if (
            all_age[match] != eye_age[index]
            or all_sex[match] != eye_sex[index]
            or all_id_fam_text[match] != eye_id_fam_text[index]
        ):
            continue
        linked[index] = True
        all_index[index] = match
    return CommunityBPLinkage(_readonly(linked), _readonly(all_index))


@dataclass(frozen=True, slots=True, repr=False)
class CommunityBPInputs:
    """EYE-row inputs already aligned by exact linkage.

    The caller builds this frame only from rows accepted by
    :func:`validate_all_eye_linkage`. Rows are never joined by position.
    Each codebook field has its own attribute so it can be checked against
    the public codebook.
    """

    linked_valid: np.ndarray
    year: np.ndarray
    age: np.ndarray
    sex: np.ndarray
    pregnancy: np.ndarray
    wt_itvex: np.ndarray
    psu: np.ndarray
    kstrata: np.ndarray

    he_sbp1: np.ndarray
    he_dbp1: np.ndarray
    he_sbp2: np.ndarray
    he_dbp2: np.ndarray
    he_sbp3: np.ndarray
    he_dbp3: np.ndarray
    he_sbp: np.ndarray
    he_dbp: np.ndarray
    he_sbp_tr: np.ndarray
    he_dbp_tr: np.ndarray

    di1_lt: np.ndarray
    di1_dg: np.ndarray
    di1_pr: np.ndarray
    di1_pt: np.ndarray
    di1_2: np.ndarray
    he_hp_dg: np.ndarray
    he_hp_dr: np.ndarray

    de1_lt: np.ndarray
    de1_dg: np.ndarray
    de1_pr: np.ndarray
    de1_pt: np.ndarray
    de1_3: np.ndarray
    de1_31: np.ndarray
    de1_32: np.ndarray
    he_dm_dg: np.ndarray
    he_dm_dr: np.ndarray
    he_glu: np.ndarray
    he_fst: np.ndarray

    he_ht: np.ndarray
    he_wt: np.ndarray
    he_bmi: np.ndarray

    e_amr_rt: np.ndarray
    e_amr_lt: np.ndarray
    e_drp_r: np.ndarray
    e_drp_l: np.ndarray
    e_nmfp_rc: np.ndarray
    e_nmfp_lc: np.ndarray

    def __repr__(self) -> str:
        return "<CommunityBPInputs>"


@dataclass(frozen=True, slots=True, repr=False)
class CommunityBPContract:
    """Read-only masks and targets produced by prepare_community_bp_contract."""

    source_year_valid: np.ndarray
    age_valid: np.ndarray
    pregnancy_valid: np.ndarray
    design_valid: np.ndarray
    eligible_adult_frame: np.ndarray
    hypertension_domain: np.ndarray
    bp_valid: np.ndarray
    bp_repeats_complete: np.ndarray
    hypertension_context_valid: np.ndarray
    diabetes_context_valid: np.ndarray
    bmi_valid: np.ndarray
    amr_valid: np.ndarray
    drp_valid: np.ndarray
    amr_target: np.ndarray
    drp_target: np.ndarray
    admission_amr: np.ndarray
    admission_drp: np.ndarray
    selected_sbp: np.ndarray
    selected_dbp: np.ndarray
    pooled_weight: np.ndarray

    def __repr__(self) -> str:
        return "<CommunityBPContract>"


def _validate_input_vectors(inputs: CommunityBPInputs) -> int:
    if not isinstance(inputs, CommunityBPInputs):
        raise ValueError(ERROR)
    numeric = (
        inputs.linked_valid,
        inputs.year,
        inputs.age,
        inputs.sex,
        inputs.pregnancy,
        inputs.wt_itvex,
        inputs.kstrata,
        inputs.he_sbp1,
        inputs.he_dbp1,
        inputs.he_sbp2,
        inputs.he_dbp2,
        inputs.he_sbp3,
        inputs.he_dbp3,
        inputs.he_sbp,
        inputs.he_dbp,
        inputs.he_sbp_tr,
        inputs.he_dbp_tr,
        inputs.di1_lt,
        inputs.di1_dg,
        inputs.di1_pr,
        inputs.di1_pt,
        inputs.di1_2,
        inputs.he_hp_dg,
        inputs.he_hp_dr,
        inputs.de1_lt,
        inputs.de1_dg,
        inputs.de1_pr,
        inputs.de1_pt,
        inputs.de1_3,
        inputs.de1_31,
        inputs.de1_32,
        inputs.he_dm_dg,
        inputs.he_dm_dr,
        inputs.he_glu,
        inputs.he_fst,
        inputs.he_ht,
        inputs.he_wt,
        inputs.he_bmi,
        inputs.e_amr_rt,
        inputs.e_amr_lt,
        inputs.e_drp_r,
        inputs.e_drp_l,
        inputs.e_nmfp_rc,
        inputs.e_nmfp_lc,
    )
    vectors = (_bool_vector(inputs.linked_valid),) + tuple(
        _numeric_vector(value) for value in numeric[1:]
    )
    length = _same_length(vectors)
    if type(inputs.psu) is not np.ndarray or inputs.psu.ndim != 1 or inputs.psu.dtype.kind not in "SU":
        raise ValueError(ERROR)
    if inputs.psu.shape[0] != length:
        raise ValueError(ERROR)
    return length


def prepare_community_bp_contract(inputs: CommunityBPInputs) -> CommunityBPContract:
    """Build the eligibility masks and targets, raising on any invalid input.

    The blood pressure exposure depends on the year. 2010 uses HE_sbp_tr and
    HE_dbp_tr (the released correction), and 2011 to 2012 use HE_sbp and
    HE_dbp. Raw repeats are kept in ``bp_repeats_complete``. The primary
    analysis needs only the selected final pair, so a repeat-level
    sensitivity analysis can be defined separately and a missing repeat is
    never imputed.

    The full eligible-adult frame is kept for support and descriptive
    context. The primary clinical population also requires the fixed exam-day
    hypertension domain ``HE_HPdg == 1 OR HE_HPdr == 1``. A treated and
    controlled participant stays eligible because no BP threshold is used.
    ``admission_amr`` then requires a bilateral E_AMR endpoint with a clear
    reason code, and ``admission_drp`` uses the E_DRP endpoint instead.
    """

    n = _validate_input_vectors(inputs)
    linked_valid = inputs.linked_valid.astype(bool, copy=False)
    source_year_valid = _finite_integer(inputs.year) & np.isin(inputs.year, (2010, 2011, 2012))
    age_valid = _finite_integer(inputs.age) & (inputs.age >= 40) & (inputs.age <= 79)
    sex_valid = _codes(inputs.sex, (1, 2))
    pregnancy_valid = ((inputs.sex == 1) & (inputs.pregnancy == 8)) | (
        (inputs.sex == 2) & (inputs.pregnancy == 0)
    )
    pregnancy_valid &= sex_valid & _codes(inputs.pregnancy, (0, 1, 8))

    psu_text = _decoded_strings(inputs.psu)
    psu_valid = np.asarray([value is not None for value in psu_text], dtype=bool)
    design_valid = (
        _positive(inputs.wt_itvex)
        & _finite_integer(inputs.kstrata)
        & (inputs.kstrata > 0)
        & psu_valid
    )

    use_corrected = inputs.year == 2010
    selected_sbp = np.where(use_corrected, inputs.he_sbp_tr, inputs.he_sbp).astype(np.float64)
    selected_dbp = np.where(use_corrected, inputs.he_dbp_tr, inputs.he_dbp).astype(np.float64)
    bp_valid = source_year_valid & _positive(selected_sbp) & _positive(selected_dbp)
    bp_repeats_complete = np.logical_and.reduce(
        (
            _positive(inputs.he_sbp1),
            _positive(inputs.he_dbp1),
            _positive(inputs.he_sbp2),
            _positive(inputs.he_dbp2),
            _positive(inputs.he_sbp3),
            _positive(inputs.he_dbp3),
        )
    )

    hypertension_context_valid = np.logical_and.reduce(
        (
            _codes(inputs.di1_lt, (0, 1, 8)),
            _codes(inputs.di1_dg, (0, 1, 8)),
            _codes(inputs.di1_pr, (0, 1, 8)),
            _codes(inputs.di1_pt, (0, 1, 8)),
            _codes(inputs.di1_2, (1, 2, 3, 4, 5, 8)),
            _codes(inputs.he_hp_dg, (0, 1)),
            _codes(inputs.he_hp_dr, (0, 1)),
        )
    )

    diabetes_history_valid = np.logical_and.reduce(
        (
            _codes(inputs.de1_lt, (0, 1, 8)),
            _codes(inputs.de1_dg, (0, 1, 8)),
            _codes(inputs.de1_pr, (0, 1, 8)),
            _codes(inputs.de1_pt, (0, 1, 8)),
            _codes(inputs.de1_3, (1, 2, 8)),
            _codes(inputs.de1_31, (0, 1, 8)),
            _codes(inputs.de1_32, (0, 1, 8)),
            _codes(inputs.he_dm_dg, (0, 1)),
            _codes(inputs.he_dm_dr, (0, 1)),
        )
    )
    diabetes_lab_valid = (
        _positive(inputs.he_glu)
        & np.isfinite(inputs.he_fst)
        & (inputs.he_fst >= 8)
    )
    diabetes_context_valid = diabetes_history_valid & diabetes_lab_valid

    bmi_valid = _positive(inputs.he_ht) & _positive(inputs.he_wt) & _positive(inputs.he_bmi)

    eye_reason_clear = np.isnan(inputs.e_nmfp_rc) & np.isnan(inputs.e_nmfp_lc)
    amr_valid = eye_reason_clear & _codes(inputs.e_amr_rt, (0, 1)) & _codes(inputs.e_amr_lt, (0, 1))
    drp_valid = eye_reason_clear & _codes(inputs.e_drp_r, (0, 1)) & _codes(inputs.e_drp_l, (0, 1))

    amr_target = np.full(n, np.nan, dtype=np.float64)
    drp_target = np.full(n, np.nan, dtype=np.float64)
    amr_target[amr_valid] = ((inputs.e_amr_rt[amr_valid] == 1) | (inputs.e_amr_lt[amr_valid] == 1)).astype(float)
    drp_target[drp_valid] = ((inputs.e_drp_r[drp_valid] == 1) | (inputs.e_drp_l[drp_valid] == 1)).astype(float)

    eligible_adult_frame = (
        linked_valid
        & source_year_valid
        & age_valid
        & pregnancy_valid
        & design_valid
        & bp_valid
        & hypertension_context_valid
        & diabetes_context_valid
        & bmi_valid
    )
    hypertension_domain = hypertension_context_valid & (
        (inputs.he_hp_dg == 1) | (inputs.he_hp_dr == 1)
    )
    primary_frame = eligible_adult_frame & hypertension_domain
    admission_amr = primary_frame & amr_valid
    admission_drp = primary_frame & drp_valid
    pooled_weight = inputs.wt_itvex / 3.0

    return CommunityBPContract(
        _readonly(source_year_valid),
        _readonly(age_valid),
        _readonly(pregnancy_valid),
        _readonly(design_valid),
        _readonly(eligible_adult_frame),
        _readonly(hypertension_domain),
        _readonly(bp_valid),
        _readonly(bp_repeats_complete),
        _readonly(hypertension_context_valid),
        _readonly(diabetes_context_valid),
        _readonly(bmi_valid),
        _readonly(amr_valid),
        _readonly(drp_valid),
        _readonly(amr_target),
        _readonly(drp_target),
        _readonly(admission_amr),
        _readonly(admission_drp),
        _readonly(selected_sbp),
        _readonly(selected_dbp),
        _readonly(pooled_weight),
    )


__all__ = [
    "SOURCE_GUIDE_SHA256",
    "ERROR",
    "CommunityBPLinkage",
    "CommunityBPInputs",
    "CommunityBPContract",
    "validate_all_eye_linkage",
    "prepare_community_bp_contract",
]
