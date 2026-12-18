"""Fixed-width NHANES III source reader and baseline projection for D102.

The module accepts only the four named NHANES III projected files or synthetic
row iterables.  It performs no model loading, scoring, effect estimation or
output logging.  Source values and identifiers stay in a private
carrier for a later local replay.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

from bran_nhanes_joint_labs_v1 import FIELDS


ERROR = "bran_repeat_ogtt_source_d102_invalid"
SCHEMA = "bran-repeat-ogtt-source-d102-v1"
TABLES = ("lab", "exam", "adult", "labse")
CONTENT_WIDTH = MappingProxyType({
    "lab": 1977,
    "exam": 6233,
    "adult": 3346,
    "labse": 693,
})
LAYOUT_SHA256 = MappingProxyType({
    "lab": "fe804748e3881bb8f2a92c57af816d603bdd02e1587f835547cbfc4f82ab8304",
    "exam": "240d4c917c3f437063240dbb038184d8e34e2834c5d2596a3ca389ef6ccb3fe6",
    "adult": "b8d61f5bc56590d95220d88058bb054995f3beb7aeb400af88868c2679f73d4c",
    "labse": "d733af58ce19836507f1d287135c1a3511dbe36e8145091564d29386cbf8b786",
})
MAX_FILE_BYTES = 512 * 1024 * 1024
MIN_ELIGIBLE = 200
MIN_FAMILIES = 50
_NUMERIC_TOKEN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?\Z"
)


@dataclass(frozen=True, slots=True)
class _FieldSpec:
    start: int
    end: int
    integer: bool = False
    sentinels: tuple[str, ...] = ()

    @property
    def width(self) -> int:
        return self.end - self.start + 1


def _spec(start: int, end: int, *, integer: bool = False,
          sentinels: tuple[str, ...] = ()) -> _FieldSpec:
    return _FieldSpec(start, end, integer, sentinels)


_S88888 = ("88888",)
_S8888 = ("8888",)
_S888 = ("888",)
_S88 = ("88",)

# Positions are one-based inclusive positions from the public file layouts.
FIELD_SPECS = MappingProxyType({
    "lab": MappingProxyType({
        "SEQN": _spec(1, 5, integer=True),
        "HTP": _spec(1330, 1334, sentinels=_S88888),
        "HGP": _spec(1320, 1324, sentinels=_S88888),
        "MCPSI": _spec(1345, 1349, sentinels=_S88888),
        "MHP": _spec(1350, 1354, sentinels=_S88888),
        "MVPSI": _spec(1340, 1344, sentinels=_S88888),
        "RWP": _spec(1360, 1364, sentinels=_S88888),
        "AMP": _spec(1846, 1848, sentinels=_S888),
        "TBP": _spec(1774, 1777, sentinels=_S8888),
        "BUP": _spec(1766, 1768, sentinels=_S888),
        "C3PSI": _spec(1729, 1730, sentinels=_S88),
        "CLPSI": _spec(1724, 1728, sentinels=_S88888),
        "CEP": _spec(1784, 1787, sentinels=_S8888),
        "SKPSI": _spec(1720, 1723, sentinels=_S8888),
        "TPP": _spec(1839, 1842, sentinels=_S8888),
        "NAPSI": _spec(1715, 1719, sentinels=_S88888),
        "G1P": _spec(1866, 1870, sentinels=_S88888),
        "G2P": _spec(1885, 1889, sentinels=_S88888),
        "GHP": _spec(1861, 1864, sentinels=_S8888),
        "GHPMETH": _spec(1865, 1865, integer=True, sentinels=("8",)),
        # Public layout declares fasting hours with decimal display precision.
        # Do not impose an integral-hour restriction on these measurements.
        "PHPFAST": _spec(1263, 1267, sentinels=_S88888),
        "G1PCODE": _spec(1877, 1878, integer=True),
        "G1PTIM1": _spec(1879, 1881, integer=True, sentinels=_S888),
    }),
    "exam": MappingProxyType({
        "SEQN": _spec(1, 5, integer=True),
        "MXPAXTMR": _spec(1236, 1239, integer=True),
        "BMPBMI": _spec(1524, 1527, sentinels=_S8888),
    }),
    "adult": MappingProxyType({
        "SEQN": _spec(1, 5, integer=True),
        "DMPFSEQ": _spec(6, 10, integer=True),
        "HSSEX": _spec(15, 15, integer=True),
        "HAR1": _spec(2281, 2281, integer=True, sentinels=("8",)),
        "HAR3": _spec(2285, 2285, integer=True, sentinels=("8",)),
    }),
    "labse": MappingProxyType({
        "SEQN": _spec(1, 5, integer=True),
        "MXPRDAYS": _spec(9, 10, integer=True, sentinels=("00",)),
        # Public layout declares fasting hours with decimal display precision.
        "PHRFAST": _spec(28, 32, sentinels=_S88888),
        "G1RCODE": _spec(606, 607, integer=True),
        "G2R": _spec(608, 612, sentinels=_S88888),
    }),
})

TABLE_COLUMNS = MappingProxyType({
    kind: tuple(specs) for kind, specs in FIELD_SPECS.items()
})
ALL_KEYS = tuple(TABLES)
COLUMNS = TABLE_COLUMNS
SOURCE_TABLES = TABLES
SOURCE_COLUMNS = COLUMNS
LAB_COLUMNS = TABLE_COLUMNS["lab"]
EXAM_COLUMNS = TABLE_COLUMNS["exam"]
ADULT_COLUMNS = TABLE_COLUMNS["adult"]
LABSE_COLUMNS = TABLE_COLUMNS["labse"]

# Canonical 21-slot order is kept. Six slots have no D102 source mapping
# and stay missing in both profile routes.
EXCLUDED_FIELDS = frozenset(("plt", "rbc", "wbc", "alt_got", "ast_got", "glucose"))
ADMITTED_FIELDS = tuple(field for field in FIELDS if field not in EXCLUDED_FIELDS)
_FIELD_INDEX = {field: index for index, field in enumerate(FIELDS)}
_BASELINE_SOURCE = MappingProxyType({
    "hct": "HTP", "hemoglobin": "HGP", "mch": "MCPSI", "mchc": "MHP",
    "mcv": "MVPSI", "rdw": "RWP", "albumin": "AMP", "bilirubin_total": "TBP",
    "bun": "BUP", "carbon_dioxide_total": "C3PSI", "chloride": "CLPSI",
    "creatinine": "CEP", "potassium": "SKPSI", "protein_total": "TPP",
    "sodium": "NAPSI",
})
_BASELINE_UNIT = MappingProxyType({
    "hct": ("percent", 1.0), "hemoglobin": ("g/dL", 1.0), "mch": ("pg", 1.0),
    "mchc": ("g/dL", 1.0), "mcv": ("fL", 1.0), "rdw": ("percent", 1.0),
    "albumin": ("g/dL", 1.0), "bilirubin_total": ("mg/dL", 1.0),
    "bun": ("mg/dL", 1.0), "carbon_dioxide_total": ("mmol/L", 1.0),
    "chloride": ("mmol/L", 1.0), "creatinine": ("mg/dL", 0.960),
    "potassium": ("mmol/L", 1.0), "protein_total": ("g/dL", 1.0),
    "sodium": ("mmol/L", 1.0),
})
_BINDING_PAYLOAD = {
    "fields": list(FIELDS), "admitted_fields": list(ADMITTED_FIELDS),
    "excluded_fields": sorted(EXCLUDED_FIELDS),
    "source": dict(_BASELINE_SOURCE), "units": {k: list(v) for k, v in _BASELINE_UNIT.items()},
    "positions": {
        kind: {name: [spec.start, spec.end] for name, spec in specs.items()}
        for kind, specs in FIELD_SPECS.items()
    },
}
UNIT_BINDING_SHA256 = hashlib.sha256(
    json.dumps(_BINDING_PAYLOAD, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
).hexdigest()
SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA, "tables": list(TABLES),
    "content_width": dict(CONTENT_WIDTH), "layout_sha256": dict(LAYOUT_SHA256),
    "columns": {kind: list(columns) for kind, columns in TABLE_COLUMNS.items()},
    "fields": list(FIELDS), "admitted_fields": list(ADMITTED_FIELDS),
    "excluded_fields": sorted(EXCLUDED_FIELDS), "unit_binding_sha256": UNIT_BINDING_SHA256,
    "join_anchor": "labse", "family_field": "DMPFSEQ", "support_min_people": MIN_ELIGIBLE,
    "support_min_families": MIN_FAMILIES,
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
).hexdigest()


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _finite(value: object) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: object) -> int | None:
    number = _finite(value)
    return int(number) if number is not None and number.is_integer() else None


def _numeric_token(raw: bytes, spec: _FieldSpec):
    try:
        token = raw.decode("ascii").strip(" ")
    except (UnicodeDecodeError, AttributeError):
        raise ValueError(ERROR) from None
    if token == "" or token in spec.sentinels:
        return None
    _require(_NUMERIC_TOKEN.fullmatch(token) is not None)
    try:
        number = float(token)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    _require(math.isfinite(number))
    if spec.integer:
        _require(number.is_integer())
        return int(number)
    return number


def _strip_record(raw: bytes, width: int) -> bytes:
    _require(isinstance(raw, bytes))
    if raw.endswith(b"\r\n"):
        content = raw[:-2]
    elif raw.endswith(b"\n"):
        content = raw[:-1]
    else:
        content = raw
    _require(len(content) == width)
    _require(b"\r" not in content and b"\n" not in content)
    try:
        content.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(ERROR) from None
    return content


def read_fixed_width(path: str | Path, kind: str) -> tuple[dict, ...]:
    """Read one fixed-width layout without printing rows."""
    try:
        _require(kind in TABLES)
        source_path = Path(path)
        _require(source_path.is_file())
        _require(source_path.stat().st_size <= MAX_FILE_BYTES)
        specs = FIELD_SPECS[kind]
        rows = []
        with source_path.open("rb") as handle:
            for raw in handle:
                content = _strip_record(raw, CONTENT_WIDTH[kind])
                row = {
                    name: _numeric_token(content[spec.start - 1:spec.end], spec)
                    for name, spec in specs.items()
                }
                rows.append(row)
        return tuple(rows)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    if array.ndim:
        array = np.ascontiguousarray(array)
    _require(array.dtype.kind != "O")
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _readonly_scalar(value: object, dtype=bool) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    _require(array.ndim == 0)
    return _readonly(array, dtype)


def _freeze_rows(indexed: Mapping[str, tuple[tuple[str, Mapping], ...]]) -> tuple:
    frozen = []
    for kind in TABLES:
        rows = indexed[kind]
        columns = TABLE_COLUMNS[kind]
        frozen.append((kind, tuple(
            (key, tuple(_freeze_scalar(row[column]) for column in columns))
            for key, row in rows
        )))
    return tuple(frozen)


def _freeze_scalar(value: object):
    if value is None:
        return ("missing",)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, Real):
        number = float(value)
        _require(math.isfinite(number))
        return ("number", number)
    raise ValueError(ERROR) from None


def _index_rows(rows: Iterable[Mapping], kind: str) -> tuple[tuple[str, Mapping], ...]:
    _require(kind in TABLES and not isinstance(rows, (str, bytes, Path)))
    specs = FIELD_SPECS[kind]
    by_key = {}
    ordered = []
    try:
        for row in rows:
            _require(isinstance(row, Mapping) and set(row) == set(specs))
            normalized = {}
            for name, value in row.items():
                if value is None:
                    normalized[name] = None
                    continue
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                    raise ValueError(ERROR) from None
                number = float(value)
                if math.isnan(number):
                    normalized[name] = None
                    continue
                _require(math.isfinite(number))
                if any(number == float(token) for token in specs[name].sentinels):
                    normalized[name] = None
                    continue
                if specs[name].integer:
                    _require(number.is_integer())
                    normalized[name] = int(number)
                else:
                    normalized[name] = number
            key = _integer(normalized["SEQN"])
            _require(key is not None and key > 0)
            key_text = str(key)
            _require(key_text not in by_key)
            by_key[key_text] = normalized
            ordered.append((key_text, normalized))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
    return tuple(ordered)


def _positive(value: object) -> float:
    number = _finite(value)
    return number if number is not None and number > 0 else math.nan


def _assay(value: object, field: str) -> tuple[float, bool]:
    number = _finite(value)
    if number is None or number < 0:
        return math.nan, False
    if field == "creatinine":
        number = 0.960 * number - 0.184
        if not math.isfinite(number) or number <= 0:
            return math.nan, False
    return number, True


def _smoking(adult: Mapping) -> int:
    ever, current = adult.get("HAR1"), adult.get("HAR3")
    if ever == 2 and current is None:
        return 0
    if ever == 1 and current == 1:
        return 2
    if ever == 1 and current == 2:
        return 1
    return -1


def _array_equal(left: object, right: object) -> bool:
    return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
            and left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes(order="C") == right.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateRepeatOgttSourceD102:
    schema: str
    source_schema_sha256: str
    unit_binding_sha256: str
    person_keys: tuple[str, ...]
    source_rows: tuple
    values21: np.ndarray
    observed21: np.ndarray
    age_months: np.ndarray
    age_years: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    age_eligible: np.ndarray
    sex: np.ndarray
    female: np.ndarray
    family: np.ndarray
    family_known: np.ndarray
    smoking: np.ndarray
    method: np.ndarray
    baseline_fasting_hours: np.ndarray
    repeat_fasting_hours: np.ndarray
    g1p: np.ndarray
    g1p_observed: np.ndarray
    g2p: np.ndarray
    g2p_observed: np.ndarray
    ghp: np.ndarray
    ghp_observed: np.ndarray
    bmi: np.ndarray
    bmi_observed: np.ndarray
    g2r: np.ndarray
    g2r_observed: np.ndarray
    days_between_exams: np.ndarray
    baseline_timing_minutes: np.ndarray
    observed_fraction15: np.ndarray
    eligible: np.ndarray
    design_index: np.ndarray
    source_complete: bool
    unresolved: bool
    combined_support: bool

    @property
    def source_supported(self):
        return self.combined_support

    def __repr__(self):
        return "<PrivateD102RepeatOgttSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def private_equal(left: object, right: object) -> bool:
    if type(left) is not PrivateRepeatOgttSourceD102 or type(right) is not PrivateRepeatOgttSourceD102:
        return False
    for item in fields(PrivateRepeatOgttSourceD102):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if isinstance(a, np.ndarray):
            if not _array_equal(a, b):
                return False
        elif a != b:
            return False
    return True


def _report(supported: bool) -> dict:
    return {
        "schema": SCHEMA,
        "status": "supported_source_only" if supported else "unsupported_source",
        "combined_support": bool(supported),
        "source_schema_sha256": SOURCE_SCHEMA_SHA256,
        "unit_binding_sha256": UNIT_BINDING_SHA256,
        "clinical_analysis_performed": False,
        "patient_content_emitted": False,
        "counts_disclosed": False,
        "effects_computed": False,
        "encoder_loaded": False,
        "population_inference_permitted": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def validate_report(report: object) -> None:
    try:
        _require(type(report) is dict and set(report) == set(_REPORT_KEYS))
        _require(report["schema"] == SCHEMA)
        _require(report["source_schema_sha256"] == SOURCE_SCHEMA_SHA256)
        _require(report["unit_binding_sha256"] == UNIT_BINDING_SHA256)
        _require(type(report["combined_support"]) is bool)
        _require(report["status"] == ("supported_source_only" if report["combined_support"]
                                       else "unsupported_source"))
        for key in ("clinical_analysis_performed", "patient_content_emitted", "counts_disclosed",
                    "effects_computed", "encoder_loaded", "population_inference_permitted"):
            _require(type(report[key]) is bool and report[key] is False)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_aggregate = validate_report


def _project(tables: Mapping) -> tuple[dict, PrivateRepeatOgttSourceD102]:
    _require(isinstance(tables, Mapping) and set(tables) == set(TABLES))
    indexed = {kind: _index_rows(tables[kind], kind) for kind in TABLES}
    maps = {kind: {key: row for key, row in indexed[kind]} for kind in TABLES}
    roster_keys = tuple(sorted(maps["labse"], key=int))
    n = len(roster_keys)
    values = np.full((n, len(FIELDS)), np.nan, dtype=np.float64)
    observed = np.zeros((n, len(FIELDS)), dtype=bool)
    age_months = np.full(n, np.nan)
    age_years = np.full(n, np.nan)
    age_value = np.full(n, np.nan)
    age_lower = np.full(n, np.nan)
    age_upper = np.full(n, np.nan)
    age_kind = np.full(n, -1, dtype=np.int8)
    age_eligible = np.zeros(n, dtype=bool)
    sex = np.full(n, -1, dtype=np.int8)
    female = np.full(n, -1, dtype=np.int8)
    family = np.full(n, -1, dtype=np.int64)
    family_known = np.zeros(n, dtype=bool)
    smoking = np.full(n, -1, dtype=np.int8)
    method = np.full(n, -1, dtype=np.int8)
    base_fast = np.full(n, np.nan)
    repeat_fast = np.full(n, np.nan)
    g1p = np.full(n, np.nan)
    g2p = np.full(n, np.nan)
    ghp = np.full(n, np.nan)
    bmi = np.full(n, np.nan)
    g2r = np.full(n, np.nan)
    g1p_obs = np.zeros(n, dtype=bool)
    g2p_obs = np.zeros(n, dtype=bool)
    ghp_obs = np.zeros(n, dtype=bool)
    bmi_obs = np.zeros(n, dtype=bool)
    g2r_obs = np.zeros(n, dtype=bool)
    days = np.full(n, np.nan)
    timing = np.full(n, np.nan)
    eligible = np.zeros(n, dtype=bool)
    for i, key in enumerate(roster_keys):
        lab = maps["lab"].get(key)
        exam = maps["exam"].get(key)
        adult = maps["adult"].get(key)
        repeat = maps["labse"].get(key)
        if lab is None or exam is None or adult is None:
            # The roster row is retained, but an absent person-level join is
            # an unknown typed-age payload rather than an eligible age.
            age_kind[i] = 3
            continue
        fam = _integer(adult.get("DMPFSEQ"))
        if fam is not None and fam > 0:
            family[i] = fam
            family_known[i] = True
        age = _integer(exam.get("MXPAXTMR"))
        if age is None:
            # A present EXAM record with no usable typed age is an observed
            # unknown, as is a missing person-level join.
            age_kind[i] = 3
        elif age == 1080:
            age_months[i] = age
            age_lower[i] = 90.0
            age_kind[i] = 2
        elif 2 <= age <= 1079:
            age_months[i] = age
            age_years[i] = age / 12.0
            age_value[i] = age / 12.0
            age_kind[i] = 0
            age_eligible[i] = 480 <= age < 900
        else:
            age_months[i] = age
            age_kind[i] = 3
        sex_code = _integer(adult.get("HSSEX"))
        if sex_code in (1, 2):
            sex[i] = sex_code
            female[i] = 1 if sex_code == 2 else 0
        smoking[i] = _smoking(adult)
        method_code = _integer(lab.get("GHPMETH"))
        if method_code in (1, 2, 3, 4):
            method[i] = method_code
        for field, source_name in _BASELINE_SOURCE.items():
            value, is_observed = _assay(lab.get(source_name), field)
            j = _FIELD_INDEX[field]
            values[i, j] = value
            observed[i, j] = is_observed
        g1p[i] = _positive(lab.get("G1P"))
        g2p[i] = _positive(lab.get("G2P"))
        ghp[i] = _positive(lab.get("GHP"))
        bmi[i] = _positive(exam.get("BMPBMI"))
        g2r[i] = _positive(repeat.get("G2R"))
        g1p_obs[i] = math.isfinite(g1p[i])
        g2p_obs[i] = math.isfinite(g2p[i])
        ghp_obs[i] = math.isfinite(ghp[i])
        bmi_obs[i] = math.isfinite(bmi[i])
        g2r_obs[i] = math.isfinite(g2r[i])
        base_fast[i] = float(lab["PHPFAST"]) if _finite(lab.get("PHPFAST")) is not None else np.nan
        repeat_fast[i] = float(repeat["PHRFAST"]) if _finite(repeat.get("PHRFAST")) is not None else np.nan
        days[i] = float(repeat["MXPRDAYS"]) if _finite(repeat.get("MXPRDAYS")) is not None else np.nan
        timing[i] = float(lab["G1PTIM1"]) if _finite(lab.get("G1PTIM1")) is not None else np.nan
        base_reason_blank = lab.get("G1PCODE") is None
        repeat_reason_blank = repeat.get("G1RCODE") is None
        baseline_fast_value = _finite(lab.get("PHPFAST"))
        repeat_fast_value = _finite(repeat.get("PHRFAST"))
        baseline_fast_ok = (baseline_fast_value is not None
                            and baseline_fast_value >= 9)
        repeat_fast_ok = (repeat_fast_value is not None
                          and repeat_fast_value >= 9)
        timing_ok = (_integer(lab.get("G1PTIM1")) is not None
                     and 105 <= _integer(lab.get("G1PTIM1")) <= 135)
        days_ok = (_integer(repeat.get("MXPRDAYS")) is not None
                   and 1 <= _integer(repeat.get("MXPRDAYS")) <= 52)
        eligible[i] = bool(
            family_known[i] and age is not None and age_eligible[i]
            and sex_code in (1, 2) and smoking[i] in (0, 1, 2)
            and all((g1p_obs[i], g2p_obs[i], ghp_obs[i], bmi_obs[i], g2r_obs[i]))
            and method_code in (1, 2, 3, 4)
            and base_reason_blank and repeat_reason_blank
            and baseline_fast_ok and repeat_fast_ok and timing_ok and days_ok
            and bool(np.any(observed[i, [_FIELD_INDEX[x] for x in ADMITTED_FIELDS]]))
        )
    fraction = np.mean(observed[:, [_FIELD_INDEX[x] for x in ADMITTED_FIELDS]], axis=1) if n else np.empty(0)
    known_families = {int(value) for value in family[eligible] if int(value) > 0}
    support = bool(np.count_nonzero(eligible) >= MIN_ELIGIBLE and len(known_families) >= MIN_FAMILIES)
    private = PrivateRepeatOgttSourceD102(
        SCHEMA, SOURCE_SCHEMA_SHA256, UNIT_BINDING_SHA256,
        roster_keys, _freeze_rows(indexed),
        _readonly(values, np.float64), _readonly(observed, bool),
        _readonly(age_months, np.float64), _readonly(age_years, np.float64),
        _readonly(age_value, np.float64), _readonly(age_lower, np.float64),
        _readonly(age_upper, np.float64), _readonly(age_kind, np.int8),
        _readonly(age_eligible, bool),
        _readonly(sex, np.int8), _readonly(female, np.int8), _readonly(family, np.int64),
        _readonly(family_known, bool), _readonly(smoking, np.int8), _readonly(method, np.int8),
        _readonly(base_fast, np.float64), _readonly(repeat_fast, np.float64),
        _readonly(g1p, np.float64), _readonly(g1p_obs, bool), _readonly(g2p, np.float64),
        _readonly(g2p_obs, bool), _readonly(ghp, np.float64), _readonly(ghp_obs, bool),
        _readonly(bmi, np.float64), _readonly(bmi_obs, bool), _readonly(g2r, np.float64),
        _readonly(g2r_obs, bool), _readonly(days, np.float64), _readonly(timing, np.float64),
        _readonly(fraction, np.float64), _readonly(eligible, bool),
        _readonly(np.arange(n, dtype=np.int64), np.int64), True, False, support,
    )
    return _report(support), private


def project_sources(tables: Mapping):
    try:
        return _project(tables)
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_sources
build = project_sources
qualify_sources = project_sources


def aggregate_support(value: PrivateRepeatOgttSourceD102 | Mapping) -> dict:
    try:
        result = _report(value.combined_support) if isinstance(value, PrivateRepeatOgttSourceD102) else dict(value)
        validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateRepeatOgttSourceD102) -> Mapping[str, object]:
    _require(type(value) is PrivateRepeatOgttSourceD102)
    return MappingProxyType({
        "person_keys": value.person_keys,
        "values21": value.values21,
        "observed21": value.observed21,
        "age_months": value.age_months,
        "age_years": value.age_years,
        "age_value": value.age_value,
        "age_lower": value.age_lower,
        "age_upper": value.age_upper,
        "age_kind": value.age_kind,
        "age_eligible": value.age_eligible,
        "sex": value.sex,
        "female": value.female,
        "family": value.family,
        "family_known": value.family_known,
        "smoking": value.smoking,
        "method": value.method,
        "baseline_fasting_hours": value.baseline_fasting_hours,
        "repeat_fasting_hours": value.repeat_fasting_hours,
        "g1p": value.g1p, "g1p_observed": value.g1p_observed,
        "g2p": value.g2p, "g2p_observed": value.g2p_observed,
        "ghp": value.ghp, "ghp_observed": value.ghp_observed,
        "bmi": value.bmi, "bmi_observed": value.bmi_observed,
        "g2r": value.g2r, "g2r_observed": value.g2r_observed,
        "days_between_exams": value.days_between_exams,
        "baseline_timing_minutes": value.baseline_timing_minutes,
        "observed_fraction15": value.observed_fraction15,
        "eligible": value.eligible, "design_index": value.design_index,
        "source_supported": _readonly_scalar(value.source_supported, bool),
        "combined_support": value.combined_support,
        "source_complete": value.source_complete,
        "unresolved": value.unresolved,
    })


__all__ = [
    "SCHEMA", "TABLES", "ALL_KEYS", "COLUMNS", "SOURCE_TABLES", "SOURCE_COLUMNS",
    "LAB_COLUMNS", "EXAM_COLUMNS", "ADULT_COLUMNS", "LABSE_COLUMNS",
    "CONTENT_WIDTH", "LAYOUT_SHA256", "FIELD_SPECS", "FIELDS", "ADMITTED_FIELDS",
    "EXCLUDED_FIELDS", "UNIT_BINDING_SHA256", "SOURCE_SCHEMA_SHA256", "SOURCE_SCHEMA_METADATA",
    "read_fixed_width", "project_sources", "project", "build", "qualify_sources",
    "PrivateRepeatOgttSourceD102", "private_equal", "aggregate_support", "validate_report",
    "validate_aggregate", "effect_arrays", "ERROR",
]
