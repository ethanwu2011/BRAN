"""Source and support rules for the KNHANES D4 arthritis-function analysis.

This module does no file, network or output I/O. ``prepare`` takes one ALL table
bundle whose headers were already checked and whose years were normalized, and
returns a private read-only array bundle. It does not fit, score or select, and
it releases no patient-level result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import hashlib

import numpy as np

from bran_knhanes_phase5_labs_v1 import (
    FIELDS as LAB_FIELDS,
    FIELD_INDEX as LAB_FIELD_INDEX,
    MAPPINGS as LAB_MAPPINGS,
    prepare as prepare_labs,
)


ERROR = "bran_community_function_d4_failed"
METADATA_SHA256 = "21ab3dcb68e69d96a92867e95102c40ce887bf8c9b4ba8f34a7c4abaf002cd22"
GUIDE_SHA256 = "28bdeba4014a12229821aa5e9d9970d18fdd1afb3a5d4139fba22c457ef50617"
YEARS = (2010, 2011, 2012)
DISEASES = ("oa", "ra")
ENDPOINTS = ("mobility", "usual_activities", "pain_discomfort")
CONTEXT_FIELDS = ("age", "sex", "bmi", "knee_grade", "hip_grade")
LAB_SOURCES = tuple(source for source, _, _, _ in LAB_MAPPINGS)

NUMERIC_COLUMNS = (
    "year",
    "age",
    "sex",
    "HE_BMI",
    "wt_itvex",
    "kstrata",
    "DM2_dg",
    "DM3_dg",
    "OA_K_scale",
    "OA_H_scale",
    "LQ_1EQL",
    "LQ_3EQL",
    "LQ_4EQL",
    "HE_fst",
    *LAB_SOURCES,
)
TEXT_COLUMNS = ("ID", "ID_fam", "psu")
REQUIRED_COLUMNS = (*NUMERIC_COLUMNS, *TEXT_COLUMNS)
_ENDPOINT_SOURCE = ("LQ_1EQL", "LQ_3EQL", "LQ_4EQL")
_GLUCOSE_INDEX = tuple(field for field in LAB_FIELDS).index("glucose")


def _fail() -> None:
    raise ValueError(ERROR)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def _numeric(value: object) -> np.ndarray:
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind not in "fiu":
        _fail()
    return value


def _text(value: object) -> np.ndarray:
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind not in "SU":
        _fail()
    return value


def _decode(value: object) -> str | None:
    if isinstance(value, (bytes, np.bytes_)):
        raw = bytes(value)
        for encoding in ("utf-8", "cp949"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            return None
    elif isinstance(value, (str, np.str_)):
        text = str(value)
    else:
        return None
    text = text.strip()
    return text or None


def _text_values(value: np.ndarray) -> tuple[str | None, ...]:
    return tuple(_decode(item) for item in value)


def _finite_integer(value: np.ndarray) -> np.ndarray:
    return np.isfinite(value) & (value == np.floor(value))


def _copy_required_columns(columns: Mapping[str, object]) -> tuple[dict[str, np.ndarray], int]:
    if not isinstance(columns, Mapping):
        _fail()
    by_case: dict[str, tuple[str, object]] = {}
    for name, value in columns.items():
        if not isinstance(name, str):
            _fail()
        key = name.casefold()
        if key in by_case:
            _fail()
        by_case[key] = (name, value)

    output: dict[str, np.ndarray] = {}
    length: int | None = None
    for name in REQUIRED_COLUMNS:
        item = by_case.get(name.casefold())
        if item is None:
            _fail()
        value = item[1]
        if name in TEXT_COLUMNS:
            array = _text(value)
        else:
            array = _numeric(value)
        if length is None:
            length = int(array.shape[0])
        elif array.shape != (length,):
            _fail()
        output[name] = array
    return output, int(length if length is not None else 0)


def role_for(year: int | float, psu: str) -> int:
    """Return the fixed D4 role for one year-qualified PSU."""

    if not isinstance(year, (int, float, np.integer, np.floating)) or not np.isfinite(float(year)):
        _fail()
    year_value = float(year)
    if year_value != np.floor(year_value) or int(year_value) not in YEARS:
        _fail()
    psu_value = _decode(psu)
    if psu_value is None:
        _fail()
    digest = hashlib.sha256(
        f"BRAN-D4-20260925|{int(year_value)}|{psu_value}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big", signed=False) % 10000
    return 0 if bucket < 6000 else 1 if bucket < 8000 else 2


def _validate_identity(
    year: np.ndarray,
    identifier: tuple[str | None, ...],
    household: tuple[str | None, ...],
    psu: tuple[str | None, ...],
    kstrata: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    year_ok = _finite_integer(year) & np.isin(year, YEARS)
    if not bool(year_ok.all()):
        _fail()
    if any(value is None for value in (*identifier, *household, *psu)):
        _fail()

    year_int = year.astype(np.int64, copy=False)
    person_keys: set[tuple[int, str]] = set()
    household_psu: dict[tuple[int, str], str] = {}
    psu_stratum: dict[tuple[int, str], int] = {}
    for index, year_value in enumerate(year_int):
        person = identifier[index]
        family = household[index]
        psu_value = psu[index]
        assert person is not None and family is not None and psu_value is not None
        person_key = (int(year_value), person)
        if person_key in person_keys:
            _fail()
        person_keys.add(person_key)

        family_key = (int(year_value), family)
        previous_psu = household_psu.get(family_key)
        if previous_psu is not None and previous_psu != psu_value:
            _fail()
        household_psu[family_key] = psu_value

        if (
            np.isfinite(kstrata[index])
            and kstrata[index] == np.floor(kstrata[index])
            and kstrata[index] > 0
        ):
            stratum_value = int(kstrata[index])
            psu_key = (int(year_value), psu_value)
            previous_stratum = psu_stratum.get(psu_key)
            if previous_stratum is not None and previous_stratum != stratum_value:
                _fail()
            psu_stratum[psu_key] = stratum_value

    return (
        year_int,
        np.asarray([value for value in identifier if value is not None], dtype="U"),
        np.asarray([value for value in household if value is not None], dtype="U"),
        tuple(value for value in psu if value is not None),
    )


def _endpoint_targets(columns: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = columns["year"].shape[0]
    target = np.full((n, len(ENDPOINTS)), np.nan, dtype=np.float64)
    available = np.zeros((n, len(ENDPOINTS)), dtype=bool)
    for endpoint_index, source in enumerate(_ENDPOINT_SOURCE):
        raw = columns[source]
        valid = np.isfinite(raw) & np.isin(raw, (1.0, 2.0, 3.0))
        target[valid, endpoint_index] = np.where(raw[valid] == 1.0, 0.0, 1.0)
        available[:, endpoint_index] = valid
    return target, available


@dataclass(frozen=True, slots=True, repr=False)
class CommunityFunctionPrepared:
    """Private read-only D4 arrays. The repr shows no identifiers or values."""

    reference: np.ndarray
    physiology_eligible: np.ndarray
    membership: np.ndarray
    target: np.ndarray
    use: np.ndarray
    role: np.ndarray
    weight: np.ndarray
    strata: np.ndarray
    psu: np.ndarray
    year: np.ndarray
    age: np.ndarray
    sex: np.ndarray
    bmi: np.ndarray
    knee_grade: np.ndarray
    hip_grade: np.ndarray
    context: np.ndarray
    labs: np.ndarray
    lab_observed: np.ndarray
    kstrata: np.ndarray

    def __repr__(self) -> str:
        return "<CommunityFunctionPrepared>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def prepare(columns: Mapping[str, object]) -> CommunityFunctionPrepared:
    """Apply the fixed D4 frame, diagnosis, endpoint, role and lab rules."""

    source, n = _copy_required_columns(columns)
    identifier = _text_values(source["ID"])
    household = _text_values(source["ID_fam"])
    psu_values = _text_values(source["psu"])
    year, _, _, psu_tuple = _validate_identity(
        source["year"], identifier, household, psu_values, source["kstrata"]
    )
    psu = np.asarray(psu_tuple, dtype="U")

    age = source["age"].astype(np.float64, copy=True)
    sex = source["sex"].astype(np.float64, copy=True)
    bmi = source["HE_BMI"].astype(np.float64, copy=True)
    raw_weight = source["wt_itvex"].astype(np.float64, copy=True)
    kstrata = source["kstrata"].astype(np.float64, copy=True)
    knee = source["OA_K_scale"].astype(np.float64, copy=True)
    hip = source["OA_H_scale"].astype(np.float64, copy=True)

    reference = (
        _finite_integer(age)
        & (age >= 50.0)
        & (age <= 79.0)
        & _finite_integer(sex)
        & np.isin(sex, (1.0, 2.0))
        & np.isfinite(bmi)
        & (bmi > 0.0)
        & np.isfinite(raw_weight)
        & (raw_weight > 0.0)
        & _finite_integer(kstrata)
        & (kstrata > 0.0)
    )

    lab_columns: dict[str, np.ndarray] = {"age": age}
    for source_name in LAB_SOURCES:
        lab_columns[source_name] = source[source_name]
    lab_result = prepare_labs(lab_columns)
    lab_values_full = np.asarray(lab_result["values"], dtype=np.float64).copy()
    lab_observed_full = np.asarray(lab_result["observed"], dtype=bool).copy()
    fasting = source["HE_fst"]
    fasting_ok = np.isfinite(fasting) & (fasting >= 8.0)
    glucose_index = LAB_FIELD_INDEX["glucose"]
    lab_observed_full[:, glucose_index] &= fasting_ok
    lab_values_full[~lab_observed_full[:, glucose_index], glucose_index] = np.nan
    mapped_indices = [LAB_FIELD_INDEX[field] for _, field, _, _ in LAB_MAPPINGS]
    labs = lab_values_full[:, mapped_indices]
    lab_observed = lab_observed_full[:, mapped_indices]
    physiology_eligible = reference & lab_observed.any(axis=1)

    oa_grade_valid = (
        _finite_integer(knee) & np.isin(knee, (0.0, 1.0, 2.0, 3.0, 4.0))
        & _finite_integer(hip) & np.isin(hip, (0.0, 1.0, 2.0, 3.0))
    )
    oa_diagnosed = np.isfinite(source["DM2_dg"]) & (source["DM2_dg"] == 1.0)
    ra_diagnosed = np.isfinite(source["DM3_dg"]) & (source["DM3_dg"] == 1.0)
    membership = np.zeros((n, len(DISEASES)), dtype=bool)
    membership[:, 0] = physiology_eligible & oa_diagnosed & oa_grade_valid
    membership[:, 1] = physiology_eligible & ra_diagnosed

    target, endpoint_available = _endpoint_targets(source)
    use = np.zeros((n, len(DISEASES), len(ENDPOINTS)), dtype=bool)
    for disease_index in range(len(DISEASES)):
        use[:, disease_index, :] = membership[:, disease_index, None] & endpoint_available

    strata = np.asarray(
        [
            f"{int(year[index])}:{int(kstrata[index])}"
            if np.isfinite(kstrata[index])
            and kstrata[index] == np.floor(kstrata[index])
            and kstrata[index] > 0
            else ""
            for index in range(n)
        ],
        dtype="U",
    )
    role = np.asarray([role_for(int(year[index]), psu_tuple[index]) for index in range(n)], dtype=np.int8)
    context = np.column_stack((age, sex, bmi, knee, hip)).astype(np.float64, copy=False)
    weight = raw_weight / 3.0

    result = CommunityFunctionPrepared(
        reference=_readonly(reference),
        physiology_eligible=_readonly(physiology_eligible),
        membership=_readonly(membership),
        target=_readonly(target),
        use=_readonly(use),
        role=_readonly(role),
        weight=_readonly(weight),
        strata=_readonly(strata),
        psu=_readonly(psu),
        year=_readonly(year.astype(np.int64, copy=False)),
        age=_readonly(age),
        sex=_readonly(sex),
        bmi=_readonly(bmi),
        knee_grade=_readonly(knee),
        hip_grade=_readonly(hip),
        context=_readonly(context),
        labs=_readonly(labs),
        lab_observed=_readonly(lab_observed),
        kstrata=_readonly(kstrata),
    )
    validate(result)
    return result


def validate(value: object) -> bool:
    """Validate a prepared bundle without exposing its private arrays."""

    if not isinstance(value, CommunityFunctionPrepared):
        _fail()
    n = value.reference.shape[0]
    if set(field.name for field in fields(value)) != {
        "reference", "physiology_eligible", "membership", "target", "use",
        "role", "weight", "strata", "psu", "year", "age", "sex", "bmi",
        "knee_grade", "hip_grade", "context", "labs", "lab_observed", "kstrata",
    }:
        _fail()
    vectors = (
        value.reference, value.physiology_eligible, value.role, value.weight,
        value.strata, value.psu, value.year, value.age, value.sex, value.bmi,
        value.knee_grade, value.hip_grade, value.kstrata,
    )
    if any(type(item) is not np.ndarray or item.ndim != 1 or item.shape[0] != n for item in vectors):
        _fail()
    if value.membership.shape != (n, 2) or value.target.shape != (n, 3) or value.use.shape != (n, 2, 3):
        _fail()
    if value.context.shape != (n, len(CONTEXT_FIELDS)):
        _fail()
    if value.labs.shape != (n, len(LAB_MAPPINGS)) or value.lab_observed.shape != value.labs.shape:
        _fail()
    if value.reference.dtype.kind != "b" or value.physiology_eligible.dtype.kind != "b":
        _fail()
    if value.membership.dtype.kind != "b" or value.use.dtype.kind != "b" or value.lab_observed.dtype.kind != "b":
        _fail()
    if value.role.dtype.kind not in "iu" or not np.isin(value.role, (0, 1, 2)).all():
        _fail()
    if value.strata.dtype.kind not in "SU" or value.psu.dtype.kind not in "SU":
        _fail()
    if not np.isfinite(value.weight[value.reference]).all() or not (value.weight[value.reference] > 0).all():
        _fail()
    if np.any(value.physiology_eligible & ~value.reference) or np.any(value.membership & ~value.physiology_eligible[:, None]):
        _fail()
    finite_target = np.isfinite(value.target)
    if not np.isin(value.target[finite_target], (0.0, 1.0)).all():
        _fail()
    if np.any(value.use & ~value.membership[:, :, None]):
        _fail()
    if np.any(value.use & ~np.isfinite(value.target[:, None, :])):
        _fail()
    if np.any(value.lab_observed & ~np.isfinite(value.labs)):
        _fail()
    if any(array.flags.writeable for array in vectors + (value.membership, value.target, value.use, value.context, value.labs, value.lab_observed)):
        _fail()
    return True


def survey_design_adequacy(value: CommunityFunctionPrepared) -> dict[str, object]:
    """Check the complete reference frame before disease and outcome subsetting."""

    validate(value)
    groups: dict[tuple[int, int], set[str]] = {}
    for index in np.flatnonzero(value.reference):
        key = (int(value.year[index]), int(value.kstrata[index]))
        groups.setdefault(key, set()).add(str(value.psu[index]))
    if not groups:
        return {"adequate": False, "reason": "no_reference_frame"}
    if {year for year, _ in groups} != set(YEARS):
        return {"adequate": False, "reason": "missing_year_in_reference_frame"}
    if any(len(psus) < 2 for psus in groups.values()):
        return {"adequate": False, "reason": "less_than_two_psus_in_year_stratum"}
    return {"adequate": True, "reason": "adequate"}


def _design_boolean(design: Mapping[str, object] | bool) -> bool:
    if type(design) is bool:
        return design
    if (
        not isinstance(design, Mapping)
        or set(design) != {"adequate", "reason"}
        or type(design.get("adequate")) is not bool
    ):
        _fail()
    return bool(design["adequate"])


def support_summary(
    value: CommunityFunctionPrepared,
    survey_design: Mapping[str, object] | bool,
) -> dict[str, dict[str, dict[str, object]]]:
    """Return only cell support flags and rounded totals."""

    validate(value)
    design_ok = _design_boolean(survey_design)
    output: dict[str, dict[str, dict[str, object]]] = {}
    for disease_index, disease in enumerate(DISEASES):
        cells: dict[str, dict[str, object]] = {}
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            selected = value.use[:, disease_index, endpoint_index]
            total = int(np.count_nonzero(selected))
            discovery = int(np.count_nonzero(selected & (value.role == 0)))
            role_ok = True
            for role in (0, 1, 2):
                role_selected = selected & (value.role == role)
                role_ok &= int(np.count_nonzero(role_selected & (value.target[:, endpoint_index] == 1.0))) >= 20
                role_ok &= int(np.count_nonzero(role_selected & (value.target[:, endpoint_index] == 0.0))) >= 20
            qualified = design_ok and total >= 400 and discovery >= 200 and role_ok
            cells[endpoint] = {
                "support": "qualified" if qualified else "insufficient_suppressed",
                "eligible_n_rounded_down_to_20": (total // 20) * 20 if qualified else None,
            }
        output[disease] = cells
    return output


__all__ = [
    "CONTEXT_FIELDS",
    "DISEASES",
    "ENDPOINTS",
    "ERROR",
    "GUIDE_SHA256",
    "LAB_MAPPINGS",
    "LAB_SOURCES",
    "METADATA_SHA256",
    "NUMERIC_COLUMNS",
    "REQUIRED_COLUMNS",
    "TEXT_COLUMNS",
    "YEARS",
    "CommunityFunctionPrepared",
    "prepare",
    "role_for",
    "support_summary",
    "survey_design_adequacy",
    "validate",
]
