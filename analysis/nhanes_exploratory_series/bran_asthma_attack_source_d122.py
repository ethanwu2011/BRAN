"""Source projection for the D122 asthma analysis, following its fixed specification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

from bran_nhanes_joint_labs_v1 import FIELDS as CANONICAL21


SCHEMA = "bran-asthma-attack-source-d122-v1"
ERROR = "bran_asthma_attack_source_d122_invalid"

_DEMO = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU", "WTMEC2YR",
)
_CBC_FIELDS = (
    ("LBXHCT", "hct"),
    ("LBXHGB", "hemoglobin"),
    ("LBXMCHSI", "mch"),
    ("LBXMC", "mchc"),
    ("LBXMCVSI", "mcv"),
    ("LBXPLTSI", "plt"),
    ("LBXRBCSI", "rbc"),
    ("LBXRDW", "rdw"),
    ("LBXWBCSI", "wbc"),
)
_CBC = ("SEQN", *(code for code, _name in _CBC_FIELDS), "LBDEONO")
_BMX = ("SEQN", "BMXBMI", "BMXHT")
_SPX = ("SEQN", "SPXNSTAT", "SPXNQFV1", "SPXNQFVC", "SPXNFEV1", "SPXNFVC")
_MCQ = ("SEQN", "MCQ010", "MCQ035", "MCQ040", "MCQ051")
_SMQ = ("SEQN", "SMQ020", "SMQ040")

COLUMNS = MappingProxyType({
    cycle: MappingProxyType({
        f"DEMO_{cycle}": _DEMO,
        f"CBC_{cycle}": _CBC,
        f"BMX_{cycle}": _BMX,
        f"SPX_{cycle}": _SPX,
        f"MCQ_{cycle}": _MCQ,
        f"SMQ_{cycle}": _SMQ,
    })
    for cycle in ("F", "G")
})

if len(CANONICAL21) != 21 or tuple(CANONICAL21[:9]) != tuple(
    name for _code, name in _CBC_FIELDS
):
    raise RuntimeError(ERROR)

_ARRAY_DTYPES = MappingProxyType({
    "values21": np.dtype(np.float64),
    "observed21": np.dtype(np.bool_),
    "age_years": np.dtype(np.float64),
    "female": np.dtype(np.float64),
    "bmi": np.dtype(np.float64),
    "height_m": np.dtype(np.float64),
    "fev1_l": np.dtype(np.float64),
    "fev1_fvc": np.dtype(np.float64),
    "eosinophils": np.dtype(np.float64),
    "current_smoker": np.dtype(np.float64),
    "former_smoker": np.dtype(np.float64),
    "medication": np.dtype(np.float64),
    "attack": np.dtype(np.float64),
    "weight": np.dtype(np.float64),
    "cycle": np.dtype(np.int8),
    "stratum": np.dtype(np.int64),
    "psu": np.dtype(np.int64),
    "eligible": np.dtype(np.bool_),
})
_PROXY_TYPE = type(MappingProxyType({}))


def _fail() -> None:
    raise ValueError(ERROR) from None


def _number(value: object) -> float:
    if value is None:
        return math.nan
    if isinstance(value, str):
        token = value.strip()
        if not token or token == ".":
            return math.nan
        try:
            result = float(token)
        except (TypeError, ValueError, OverflowError):
            _fail()
    elif isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            _fail()
    else:
        _fail()
    if math.isnan(result):
        return math.nan
    if not math.isfinite(result):
        _fail()
    return result


def _integer(value: object, *, required: bool = False) -> int | None:
    number = _number(value)
    if math.isnan(number):
        if required:
            _fail()
        return None
    if not number.is_integer() or number <= 0.0 or number > (2**53 - 1):
        if required:
            _fail()
        return None
    return int(number)


def _source_integer(value: object, low: int, high: int) -> int | None:
    number = _number(value)
    if math.isnan(number):
        return None
    if not number.is_integer() or number < low or number > high:
        _fail()
    return int(number)


def _question_code(value: object, allowed: frozenset[int]) -> int | None:
    code = _source_integer(value, min(allowed), max(allowed))
    if code is not None and code not in allowed:
        _fail()
    return code


def _grade(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            _fail()
        if math.isnan(number):
            return None
        _fail()
    if isinstance(value, bytes):
        try:
            token = value.decode("ascii").strip()
        except UnicodeDecodeError:
            _fail()
    elif isinstance(value, str):
        token = value.strip()
    else:
        _fail()
    if not token:
        return None
    if token not in {"A", "B", "C", "D", "F"}:
        _fail()
    return token


def _positive(value: object) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0.0 else math.nan


def _nonnegative(value: object) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number >= 0.0 else math.nan


def _index_rows(rows: object, columns: tuple[str, ...], roster: set[int]) -> dict[int, Mapping]:
    if type(rows) not in (list, tuple):
        _fail()
    result: dict[int, Mapping] = {}
    expected = set(columns)
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != expected:
            _fail()
        key = _integer(row["SEQN"], required=True)
        if key in result or key not in roster:
            _fail()
        result[key] = row
    return result


def _source_rows(tables: object) -> dict[str, dict[str, object]]:
    if not isinstance(tables, Mapping) or set(tables) != set(COLUMNS):
        _fail()
    indexed: dict[str, dict[str, object]] = {}
    for cycle in ("F", "G"):
        current = tables[cycle]
        if not isinstance(current, Mapping) or set(current) != set(COLUMNS[cycle]):
            _fail()
        demo_name = f"DEMO_{cycle}"
        rows = current[demo_name]
        if type(rows) not in (list, tuple):
            _fail()
        demo: dict[int, Mapping] = {}
        expected = set(COLUMNS[cycle][demo_name])
        expected_cycle = 6 if cycle == "F" else 7
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != expected:
                _fail()
            key = _integer(row["SEQN"], required=True)
            if key in demo or _source_integer(row["SDDSRVYR"], 1, 99) != expected_cycle:
                _fail()
            _integer(row["SDMVSTRA"], required=True)
            _integer(row["SDMVPSU"], required=True)
            demo[key] = row
        if not demo:
            _fail()
        strata: dict[int, set[int]] = {}
        for row in demo.values():
            stratum = _integer(row["SDMVSTRA"], required=True)
            psu = _integer(row["SDMVPSU"], required=True)
            strata.setdefault(stratum, set()).add(psu)
        if any(len(psus) < 2 for psus in strata.values()):
            _fail()
        roster = set(demo)
        component_rows: dict[str, object] = {"DEMO": demo}
        for component in ("CBC", "BMX", "SPX", "MCQ", "SMQ"):
            name = f"{component}_{cycle}"
            component_rows[component] = _index_rows(current[name], COLUMNS[cycle][name], roster)
        indexed[cycle] = component_rows
    return indexed


def _cycle_arrays(cycle: str, source: dict[str, object]) -> dict[str, np.ndarray]:
    demo: dict[int, Mapping] = source["DEMO"]
    roster = sorted(demo)
    n = len(roster)
    values21 = np.full((n, 21), np.nan, dtype=np.float64)
    observed21 = np.zeros((n, 21), dtype=np.bool_)
    field_index = {name: index for index, name in enumerate(CANONICAL21)}
    float_names = (
        "age_years", "female", "bmi", "height_m", "fev1_l", "fev1_fvc",
        "eosinophils", "current_smoker", "former_smoker", "medication", "attack",
    )
    arrays = {name: np.full(n, np.nan, dtype=np.float64) for name in float_names}
    arrays["weight"] = np.zeros(n, dtype=np.float64)
    arrays["cycle"] = np.full(n, 6 if cycle == "F" else 7, dtype=np.int8)
    arrays["stratum"] = np.empty(n, dtype=np.int64)
    arrays["psu"] = np.empty(n, dtype=np.int64)
    arrays["eligible"] = np.zeros(n, dtype=np.bool_)

    for i, key in enumerate(roster):
        row = demo[key]
        age = _number(row["RIDAGEYR"])
        if math.isfinite(age):
            if not age.is_integer() or age < 0.0 or age > 80.0:
                _fail()
            arrays["age_years"][i] = age
        sex = _number(row["RIAGENDR"])
        if sex == 1.0:
            arrays["female"][i] = 0.0
        elif sex == 2.0:
            arrays["female"][i] = 1.0
        arrays["stratum"][i] = _integer(row["SDMVSTRA"], required=True)
        arrays["psu"][i] = _integer(row["SDMVPSU"], required=True)
        weight = _number(row["WTMEC2YR"])
        if math.isfinite(weight) and weight > 0.0:
            arrays["weight"][i] = weight

        cbc = source["CBC"].get(key)
        if cbc is not None:
            for code, name in _CBC_FIELDS:
                value = _number(cbc[code])
                if not math.isfinite(value) or value < 0.0:
                    continue
                if value == 0.0 and name != "plt":
                    continue
                index = field_index[name]
                values21[i, index] = value
                observed21[i, index] = True
            eosinophils = _nonnegative(cbc["LBDEONO"])
            if math.isfinite(eosinophils):
                arrays["eosinophils"][i] = eosinophils

        bmx = source["BMX"].get(key)
        if bmx is not None:
            arrays["bmi"][i] = _positive(bmx["BMXBMI"])
            height_cm = _positive(bmx["BMXHT"])
            if math.isfinite(height_cm):
                arrays["height_m"][i] = height_cm / 100.0

        spx = source["SPX"].get(key)
        spirometry_ok = False
        if spx is not None:
            status = _source_integer(spx["SPXNSTAT"], 1, 4)
            q_fev1 = _grade(spx["SPXNQFV1"])
            q_fvc = _grade(spx["SPXNQFVC"])
            fev1_ml = _positive(spx["SPXNFEV1"])
            fvc_ml = _positive(spx["SPXNFVC"])
            if math.isfinite(fev1_ml):
                arrays["fev1_l"][i] = fev1_ml / 1000.0
            if math.isfinite(fev1_ml) and math.isfinite(fvc_ml):
                ratio = fev1_ml / fvc_ml
                if not math.isfinite(ratio) or ratio <= 0.0:
                    _fail()
                arrays["fev1_fvc"][i] = ratio
            spirometry_ok = (
                status == 1 and q_fev1 in ("A", "B") and q_fvc in ("A", "B")
                and math.isfinite(fev1_ml) and math.isfinite(fvc_ml)
            )

        mcq = source["MCQ"].get(key)
        current_asthma = False
        if mcq is not None:
            diagnosis = _question_code(mcq["MCQ010"], frozenset({1, 2, 7, 9}))
            current = _question_code(mcq["MCQ035"], frozenset({1, 2, 7, 9}))
            episode = _question_code(mcq["MCQ040"], frozenset({1, 2, 7, 9}))
            medication = _question_code(mcq["MCQ051"], frozenset({1, 2, 7, 9}))
            current_asthma = diagnosis == 1 and current == 1
            if current_asthma:
                if episode in (1, 2):
                    arrays["attack"][i] = 1.0 if episode == 1 else 0.0
                if medication in (1, 2):
                    arrays["medication"][i] = 1.0 if medication == 1 else 0.0

        smq = source["SMQ"].get(key)
        if smq is not None:
            smoked_100 = _question_code(smq["SMQ020"], frozenset({1, 2, 7, 9}))
            current_smoking = _question_code(smq["SMQ040"], frozenset({1, 2, 3, 7, 9}))
            if smoked_100 == 2:
                arrays["current_smoker"][i] = 0.0
                arrays["former_smoker"][i] = 0.0
            elif smoked_100 == 1 and current_smoking in (1, 2, 3):
                arrays["current_smoker"][i] = 1.0 if current_smoking in (1, 2) else 0.0
                arrays["former_smoker"][i] = 1.0 if current_smoking == 3 else 0.0

        wbc_index = field_index["wbc"]
        cbc_count = int(observed21[i, :9].sum())
        eligible = (
            math.isfinite(arrays["age_years"][i])
            and 20.0 <= arrays["age_years"][i] <= 79.0
            and math.isfinite(arrays["female"][i])
            and current_asthma
            and math.isfinite(arrays["attack"][i])
            and math.isfinite(arrays["medication"][i])
            and math.isfinite(arrays["current_smoker"][i])
            and math.isfinite(arrays["former_smoker"][i])
            and math.isfinite(arrays["bmi"][i])
            and math.isfinite(arrays["height_m"][i])
            and math.isfinite(arrays["fev1_l"][i])
            and math.isfinite(arrays["fev1_fvc"][i])
            and math.isfinite(arrays["eosinophils"][i])
            and observed21[i, wbc_index]
            and values21[i, wbc_index] > 0.0
            and cbc_count >= 2
            and arrays["weight"][i] > 0.0
            and spirometry_ok
        )
        arrays["eligible"][i] = bool(eligible)

    arrays["values21"] = values21
    arrays["observed21"] = observed21
    return arrays


def _freeze_array(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    contiguous = np.ascontiguousarray(value, dtype=dtype)
    frozen = np.frombuffer(contiguous.tobytes(), dtype=dtype).reshape(contiguous.shape)
    return frozen


def _support(arrays: Mapping[str, np.ndarray]) -> Mapping[str, bool]:
    eligible = arrays["eligible"]
    cycle = arrays["cycle"]
    attack = arrays["attack"]
    supported = True
    for cycle_code in (6, 7):
        domain = eligible & (cycle == cycle_code)
        total = int(np.count_nonzero(domain))
        positive = int(np.count_nonzero(domain & (attack == 1.0)))
        negative = int(np.count_nonzero(domain & (attack == 0.0)))
        supported = supported and total >= 200 and positive >= 50 and negative >= 50
    return MappingProxyType({"primary": bool(supported)})


@dataclass(frozen=True, slots=True, repr=False)
class PrivateSource:
    arrays: Mapping[str, np.ndarray] = field(repr=False)
    support: Mapping[str, bool] = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol: int):
        raise TypeError(ERROR)


def _private(arrays: Mapping[str, np.ndarray]) -> PrivateSource:
    frozen = MappingProxyType({
        name: _freeze_array(arrays[name], dtype) for name, dtype in _ARRAY_DTYPES.items()
    })
    result = PrivateSource(frozen, _support(frozen))
    if not validate_private(result):
        _fail()
    return result


def project(tables: object) -> PrivateSource:
    """Project exact F/G tables into a full-roster, identifier-free carrier."""
    try:
        source = _source_rows(tables)
        f_arrays = _cycle_arrays("F", source["F"])
        g_arrays = _cycle_arrays("G", source["G"])
        arrays = {
            name: np.concatenate((f_arrays[name], g_arrays[name]), axis=0)
            for name in _ARRAY_DTYPES
        }
        return _private(arrays)
    except Exception:
        _fail()


def validate_private(value: object) -> bool:
    try:
        if type(value) is not PrivateSource:
            return False
        arrays = value.arrays
        if type(arrays) is not _PROXY_TYPE or set(arrays) != set(_ARRAY_DTYPES):
            return False
        n = None
        for name, dtype in _ARRAY_DTYPES.items():
            array = arrays[name]
            if type(array) is not np.ndarray or array.dtype != dtype or array.flags.writeable:
                return False
            backing = array
            while isinstance(backing, np.ndarray):
                if backing.base is None:
                    return False
                backing = backing.base
            if type(backing) is not bytes or not array.flags.c_contiguous:
                return False
            if name in ("values21", "observed21"):
                if array.ndim != 2 or array.shape[1] != 21:
                    return False
                current_n = array.shape[0]
            else:
                if array.ndim != 1:
                    return False
                current_n = array.shape[0]
            if n is None:
                n = current_n
            elif n != current_n:
                return False
        if n is None or n == 0:
            return False

        values = arrays["values21"]
        observed = arrays["observed21"]
        if (np.any(observed & ~np.isfinite(values))
                or np.any(~observed & ~np.isnan(values))
                or np.any(observed[:, 9:]) or np.any(~np.isnan(values[:, 9:]))):
            return False
        for index, (_code, name) in enumerate(_CBC_FIELDS):
            selected = values[:, index][observed[:, index]]
            minimum = 0.0 if name == "plt" else np.nextafter(0.0, 1.0)
            if np.any(selected < minimum):
                return False
        wbc_index = CANONICAL21.index("wbc")
        if np.any(observed[:, wbc_index] & (values[:, wbc_index] <= 0.0)):
            return False

        age = arrays["age_years"]
        female = arrays["female"]
        for field_array in (age, female):
            if np.any(~np.isfinite(field_array) & ~np.isnan(field_array)):
                return False
        if np.any(np.isfinite(age) & ((age < 0.0) | (age > 80.0) | (age != np.floor(age)))):
            return False
        if np.any(np.isfinite(female) & ~np.isin(female, (0.0, 1.0))):
            return False

        for name in ("bmi", "height_m", "fev1_l", "fev1_fvc"):
            array = arrays[name]
            if np.any(np.isfinite(array) & (array <= 0.0)) or np.any(~np.isfinite(array) & ~np.isnan(array)):
                return False
        eos = arrays["eosinophils"]
        if np.any(np.isfinite(eos) & (eos < 0.0)) or np.any(~np.isfinite(eos) & ~np.isnan(eos)):
            return False
        weight = arrays["weight"]
        if np.any(~np.isfinite(weight)) or np.any(weight < 0.0):
            return False

        binary = ("current_smoker", "former_smoker", "medication", "attack")
        for name in binary:
            array = arrays[name]
            if np.any(np.isfinite(array) & ~np.isin(array, (0.0, 1.0))) \
                    or np.any(~np.isfinite(array) & ~np.isnan(array)):
                return False
        current = arrays["current_smoker"]
        former = arrays["former_smoker"]
        if np.any(np.isfinite(current) != np.isfinite(former)) \
                or np.any((current == 1.0) & (former == 1.0)):
            return False

        cycle = arrays["cycle"]
        if (np.any(~np.isin(cycle, (6, 7))) or not np.any(cycle == 6)
                or not np.any(cycle == 7) or np.any(np.diff(cycle.astype(np.int16)) < 0)):
            return False
        if np.any(arrays["stratum"] <= 0) or np.any(arrays["psu"] <= 0):
            return False
        for code in (6, 7):
            in_cycle = cycle == code
            for stratum in np.unique(arrays["stratum"][in_cycle]):
                if np.unique(arrays["psu"][in_cycle & (arrays["stratum"] == stratum)]).size < 2:
                    return False

        eligible = arrays["eligible"]
        if np.any(eligible & (~np.isfinite(age) | (age < 20.0) | (age > 79.0))):
            return False
        if np.any(eligible & ~np.isfinite(female)):
            return False
        if np.any(eligible & (weight <= 0.0)):
            return False
        if np.any(eligible & ((observed[:, :9].sum(axis=1) < 2)
                              | ~observed[:, wbc_index])):
            return False
        for name in ("bmi", "height_m", "fev1_l", "fev1_fvc", "eosinophils",
                     "current_smoker", "former_smoker", "medication", "attack"):
            if np.any(eligible & ~np.isfinite(arrays[name])):
                return False

        if type(value.support) is not _PROXY_TYPE or set(value.support) != {"primary"}:
            return False
        if type(value.support["primary"]) is not bool:
            return False
        return dict(value.support) == dict(_support(arrays))
    except Exception:
        return False


def cache_arrays(value: object) -> Mapping[str, np.ndarray]:
    if not validate_private(value):
        _fail()
    return value.arrays


def restore_cache_arrays(value: object) -> PrivateSource:
    try:
        if not isinstance(value, Mapping) or set(value) != set(_ARRAY_DTYPES):
            _fail()
        copied = {}
        for name, dtype in _ARRAY_DTYPES.items():
            array = value[name]
            if type(array) is not np.ndarray or array.dtype != dtype:
                _fail()
            copied[name] = np.array(array, copy=True, order="C")
        return _private(copied)
    except Exception:
        _fail()


def private_equal(left: object, right: object) -> bool:
    if not validate_private(left) or not validate_private(right):
        return False
    if dict(left.support) != dict(right.support):
        return False
    for name, dtype in _ARRAY_DTYPES.items():
        a, b = left.arrays[name], right.arrays[name]
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if dtype.kind == "f":
            if not np.array_equal(a, b, equal_nan=True):
                return False
        elif not np.array_equal(a, b):
            return False
    return True


__all__ = [
    "SCHEMA", "ERROR", "CANONICAL21", "COLUMNS", "PrivateSource", "project",
    "validate_private", "cache_arrays", "restore_cache_arrays", "private_equal",
]
