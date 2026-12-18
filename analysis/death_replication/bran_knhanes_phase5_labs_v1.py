"""KNHANES phase-5 laboratory preparation on in-memory arrays.

The caller checks source files, release version and units. This module does
no I/O, fitting or logging. It maps the thirteen guide-verified KNHANES headers
onto the existing 21-field ``bran_nhanes_v5_state.infer`` laboratory order.
The other eight fields (including RDW) stay NaN and unobserved. No value is
imputed. :func:`prepare` ignores extra source columns and phenotype or design
fields.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from bran_clinical_chemistry_semantics_v1 import CHEMISTRY_FIELDS
from bran_clinical_semantics_v1 import CBC_FIELDS


_ERROR = "knhanes_phase5_labs_contract_failed"

# Keep the same fixed 21-column order consumed by bran_nhanes_v5_state.infer.
FIELDS = CBC_FIELDS + CHEMISTRY_FIELDS
FIELD_INDEX = {field: index for index, field in enumerate(FIELDS)}

# (exact source header, BRAN/NHANES field, verified source and target unit,
# official guide PDF page). These thirteen entries are the only source columns
# used. RDW and the other eight registry fields are absent.
MAPPINGS = (
    ("HE_HCT", "hct", "%", 174),
    ("HE_HB", "hemoglobin", "g/dL", 174),
    ("HE_MCH", "mch", "pg", 175),
    ("HE_MCHC", "mchc", "g/dL", 175),
    ("HE_MCV", "mcv", "fL", 175),
    ("HE_Bplt", "plt", "10^3/uL", 175),
    ("HE_RBC", "rbc", "10^6/uL", 175),
    ("HE_WBC", "wbc", "10^3/uL", 175),
    ("HE_alt", "alt_got", "IU/L", 174),
    ("HE_ast", "ast_got", "IU/L", 174),
    ("HE_BUN", "bun", "mg/dL", 175),
    ("HE_crea", "creatinine", "mg/dL", 175),
    ("HE_glu", "glucose", "mg/dL", 174),
)

MAPPED_SOURCES = frozenset(source for source, _, _, _ in MAPPINGS)
MAPPED_FIELDS = frozenset(field for _, field, _, _ in MAPPINGS)
NON_MAPPED_FIELDS = frozenset(field for field in FIELDS if field not in MAPPED_FIELDS)
NON_MAPPED_INDICES = np.asarray(
    [index for index, field in enumerate(FIELDS) if field not in MAPPED_FIELDS], dtype=np.int64
)
_CBC_MAPPED_FIELDS = frozenset(field for _, field, _, _ in MAPPINGS if field in CBC_FIELDS)


def _numeric_vector(value: object) -> np.ndarray:
    if type(value) is not np.ndarray or value.ndim != 1 or value.dtype.kind not in "fiu":
        raise ValueError(_ERROR)
    return value


def _validate_columns(columns: object) -> tuple[dict[str, np.ndarray], int]:
    if not isinstance(columns, Mapping):
        raise ValueError(_ERROR)
    required = ("age",) + tuple(source for source, _, _, _ in MAPPINGS)
    for name in required:
        if name not in columns:
            # A missing source header is an error, not an all-missing column.
            raise KeyError(name)
    validated: dict[str, np.ndarray] = {}
    length: int | None = None
    for name in required:
        value = _numeric_vector(columns[name])
        if length is None:
            length = value.shape[0]
        elif value.shape != (length,):
            raise ValueError(_ERROR)
        validated[name] = value
    return validated, int(length if length is not None else 0)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def _age_components(age: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map the phase-5 age coding (guide p81) to V5 age arrays.

    Ages 1 to 79 are exact reported years (kind 0). Code 80 is right-censored
    at 80 (kind 2). Every other value is unknown or invalid (kind 3). Unused
    components are NaN.
    """

    value = np.full(age.shape, np.nan, dtype=np.float64)
    lower = np.full(age.shape, np.nan, dtype=np.float64)
    upper = np.full(age.shape, np.nan, dtype=np.float64)
    kind = np.full(age.shape, 3, dtype=np.int64)
    finite = np.isfinite(age)
    integral = finite & (age == np.floor(age))
    reported = integral & (age >= 1.0) & (age <= 79.0)
    censored = integral & (age == 80.0)
    value[reported] = age[reported].astype(np.float64, copy=False)
    kind[reported] = 0
    lower[censored] = 80.0
    kind[censored] = 2
    return value, lower, upper, kind


def prepare(columns: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Prepare the fixed 21-field laboratory and age arrays.

    ``columns`` must contain exact-case ``age`` plus all thirteen exact-case
    source headers in :data:`MAPPINGS`. Every required value is a one-
    dimensional real numeric ndarray of the same length. Additional columns,
    flags, metadata and phenotype fields are ignored. CBC observations are
    kept only when finite and positive. Chemistry observations are kept when
    finite and non-negative. Invalid cells stay NaN with a false observed mask.
    """

    source, n = _validate_columns(columns)
    values = np.full((n, len(FIELDS)), np.nan, dtype=np.float64)
    observed = np.zeros((n, len(FIELDS)), dtype=bool)
    for source_name, field, _, _ in MAPPINGS:
        raw = source[source_name]
        finite = np.isfinite(raw)
        if field in _CBC_MAPPED_FIELDS:
            valid = finite & (raw > 0.0)
        else:
            valid = finite & (raw >= 0.0)
        index = FIELD_INDEX[field]
        values[valid, index] = raw[valid].astype(np.float64, copy=False)
        observed[valid, index] = True
    age_value, age_lower, age_upper, age_kind = _age_components(source["age"])
    return {
        "values": _readonly(values),
        "observed": _readonly(observed),
        "age_value": _readonly(age_value),
        "age_lower": _readonly(age_lower),
        "age_upper": _readonly(age_upper),
        "age_kind": _readonly(age_kind),
    }


def _clear_numeric_array(value: np.ndarray, *, boolean: bool = False) -> np.ndarray:
    """Copy and clear a column or flag without changing the caller's array."""

    if boolean or value.dtype.kind == "b":
        return np.zeros(value.shape, dtype=bool)
    if value.dtype.kind in "fiu":
        return np.full(value.shape, np.nan, dtype=np.float64)
    return value.copy()


def _copy_metadata(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: _copy_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_metadata(item) for item in value)
    return value


def _restrict_field_mapping(mapping: Mapping[object, object]) -> dict[object, object]:
    result: dict[object, object] = {}
    for key, value in mapping.items():
        if key in MAPPED_SOURCES or key in MAPPED_FIELDS:
            result[key] = _copy_metadata(value)
        elif isinstance(value, np.ndarray):
            if value.dtype.kind == "b":
                result[key] = np.zeros(value.shape, dtype=bool)
            elif value.dtype.kind in "fiu":
                result[key] = np.zeros(value.shape, dtype=value.dtype)
            else:
                result[key] = value.copy()
        else:
            result[key] = _copy_metadata(value)
    return result


def _restrict_flag_matrix(value: np.ndarray) -> np.ndarray:
    if value.dtype.kind == "b":
        result = value.astype(bool, copy=True)
        result[:, NON_MAPPED_INDICES] = False
        return result
    if value.dtype.kind in "fiu":
        result = value.copy()
        result[:, NON_MAPPED_INDICES] = 0
        return result
    raise ValueError(_ERROR)


def restrict_common(arrays: Mapping[str, object]) -> dict[str, object]:
    """Copy an array bundle while retaining metadata and clearing non-13 labs.

    Prepared ``values`` and ``observed`` matrices have every non-mapped
    registry column cleared to NaN or False. Per-field flag mappings (for
    example ``exact_observed`` or ``imputed``) are copied and non-mapped
    entries are cleared. Raw mapped source arrays are kept as copies. Other
    metadata is kept but not interpreted. The input bundle is not modified.
    """

    if not isinstance(arrays, Mapping):
        raise ValueError(_ERROR)
    result: dict[str, object] = {key: _copy_metadata(value) for key, value in arrays.items()}

    if "values" in arrays or "observed" in arrays:
        values = arrays.get("values")
        observed = arrays.get("observed")
        if type(values) is not np.ndarray or values.ndim != 2 or values.shape[1] != len(FIELDS) or values.dtype.kind not in "fiu":
            raise ValueError(_ERROR)
        if type(observed) is not np.ndarray or observed.ndim != 2 or observed.shape != values.shape or observed.dtype.kind != "b":
            raise ValueError(_ERROR)
        restricted_values = values.astype(np.float64, copy=True)
        restricted_observed = observed.astype(bool, copy=True)
        restricted_values[:, NON_MAPPED_INDICES] = np.nan
        restricted_observed[:, NON_MAPPED_INDICES] = False
        result["values"] = _readonly(restricted_values)
        result["observed"] = _readonly(restricted_observed)

    for key, value in arrays.items():
        if key in ("values", "observed"):
            continue
        if key in ("exact_observed", "imputed", "provenance", "calibration_code") and isinstance(value, Mapping):
            result[key] = _restrict_field_mapping(value)
        elif key in ("exact_observed", "imputed", "provenance", "calibration_code") and isinstance(value, np.ndarray):
            if value.ndim != 2 or value.shape[1] != len(FIELDS):
                raise ValueError(_ERROR)
            result[key] = _readonly(_restrict_flag_matrix(value))
        elif key in NON_MAPPED_FIELDS and isinstance(value, np.ndarray):
            result[key] = _clear_numeric_array(value)
    return result


__all__ = [
    "FIELDS",
    "MAPPINGS",
    "MAPPED_FIELDS",
    "MAPPED_SOURCES",
    "prepare",
    "restrict_common",
]
