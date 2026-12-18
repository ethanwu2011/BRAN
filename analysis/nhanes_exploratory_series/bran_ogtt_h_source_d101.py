"""NHANES H OGTT source projection for D101.

The caller supplies projected numeric H rows from hash-checked sources. This
module does no file I/O, XPORT reading, model loading or effect estimation. It
keeps every declared row privately for replay and returns only one
source-support Boolean.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sys
from types import MappingProxyType

import numpy as np

from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_ogtt_h_source_d101_invalid"
SCHEMA = "bran-ogtt-h-source-d101-v1"
CYCLES = ("H",)
CYCLE_INDEX = {"H": 2}
CYCLE_RELEASE = {"H": 8}
CYCLE_CODE = CYCLE_INDEX["H"]
CYCLE_LABELS = ("2013-2014",)
MIN_CYCLE_PEOPLE = 200
MAX_CYCLE_FRAME = 25_000
MAX_ROWS_PER_TABLE = MAX_CYCLE_FRAME

DEMO_COLUMNS = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
    "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "RIDEXPRG",
)
CBC_COLUMNS = (
    "SEQN", "LBXHCT", "LBXHGB", "LBXMCHSI", "LBXMC", "LBXMCVSI",
    "LBXPLTSI", "LBXRBCSI", "LBXRDW", "LBXWBCSI",
)
BIOPRO_COLUMNS = (
    "SEQN", "LBXSAL", "LBXSATSI", "LBXSASSI", "LBXSTB", "LBXSBU",
    "LBXSC3SI", "LBXSCLSI", "LBXSCR", "LBXSGL", "LBXSKSI", "LBXSTP",
    "LBXSNASI",
)
SMQ_COLUMNS = ("SEQN", "SMQ020", "SMQ040")
OGTT_COLUMNS = (
    "SEQN", "LBXGLT", "WTSOG2YR", "GTDCODE", "GTXDRANK", "GTDDR2MN",
    "PHAFSTHR", "PHAFSTMN",
)
GLU_COLUMNS = ("SEQN", "LBXGLU")
GHB_COLUMNS = ("SEQN", "LBXGH")
BMX_COLUMNS = ("SEQN", "BMXBMI")

ALL_KEYS = (
    "demo_h", "cbc_h", "biopro_h", "smq_h", "ogtt_h", "glu_h", "ghb_h", "bmx_h",
)
COLUMNS = MappingProxyType({
    "demo_h": DEMO_COLUMNS, "cbc_h": CBC_COLUMNS, "biopro_h": BIOPRO_COLUMNS,
    "smq_h": SMQ_COLUMNS, "ogtt_h": OGTT_COLUMNS, "glu_h": GLU_COLUMNS,
    "ghb_h": GHB_COLUMNS, "bmx_h": BMX_COLUMNS,
})
SOURCE_TABLES = ALL_KEYS
SOURCE_COLUMNS = COLUMNS
TYPE_REGISTRY = MappingProxyType({
    name: MappingProxyType({column: "numeric" for column in columns})
    for name, columns in COLUMNS.items()
})
COLUMN_TYPES = TYPE_REGISTRY

# This is an H-specific source-unit binding.  Factors are field-specific and
# are all one.  The deferred ALT and AST fields are retained but never observed.
H_UNIT_BINDING = MappingProxyType({
    "hct": ("LBXHCT", "percent", "percent", 1.0),
    "hemoglobin": ("LBXHGB", "g/dL", "g/dL", 1.0),
    "mch": ("LBXMCHSI", "pg", "pg", 1.0),
    "mchc": ("LBXMC", "g/dL", "g/dL", 1.0),
    "mcv": ("LBXMCVSI", "fL", "fL", 1.0),
    "plt": ("LBXPLTSI", "1000 cells/uL", "10^3/uL", 1.0),
    "rbc": ("LBXRBCSI", "million cells/uL", "10^6/uL", 1.0),
    "rdw": ("LBXRDW", "percent", "percent", 1.0),
    "wbc": ("LBXWBCSI", "1000 cells/uL", "10^3/uL", 1.0),
    "albumin": ("LBXSAL", "g/dL", "g/dL", 1.0),
    "alt_got": ("LBXSATSI", "U/L", "U/L", 1.0),
    "ast_got": ("LBXSASSI", "U/L", "U/L", 1.0),
    "bilirubin_total": ("LBXSTB", "mg/dL", "mg/dL", 1.0),
    "bun": ("LBXSBU", "mg/dL", "mg/dL", 1.0),
    "carbon_dioxide_total": ("LBXSC3SI", "mmol/L as bicarbonate", "mEq/L", 1.0),
    "chloride": ("LBXSCLSI", "mmol/L", "mEq/L", 1.0),
    "creatinine": ("LBXSCR", "mg/dL", "mg/dL", 1.0),
    "glucose": ("LBXSGL", "mg/dL refrigerated serum", "mg/dL", 1.0),
    "potassium": ("LBXSKSI", "mmol/L", "mEq/L", 1.0),
    "protein_total": ("LBXSTP", "g/dL", "g/dL", 1.0),
    "sodium": ("LBXSNASI", "mmol/L", "mEq/L", 1.0),
})
_BINDING_PAYLOAD = {
    "cycle": "H", "release": 8, "fields": list(FIELDS),
    "units": {name: list(value) for name, value in H_UNIT_BINDING.items()},
    "deferred": ["alt_got", "ast_got"],
}
H_UNIT_BINDING_SHA256 = hashlib.sha256(
    json.dumps(_BINDING_PAYLOAD, sort_keys=True, separators=(",", ":"),
               allow_nan=False).encode("ascii")
).hexdigest()
SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA, "cycle": "H", "release": 8,
    "columns": {name: list(value) for name, value in COLUMNS.items()},
    "units_binding_sha256": H_UNIT_BINDING_SHA256,
    "encoder_fields": list(FIELDS),
    "deferred_fields": ["alt_got", "ast_got"],
    "full_roster_weight": "WTSOG2YR",
    "physiology_builder": "d2r_nhanes.build_cycle_0918",
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":"),
               allow_nan=False).encode("ascii")
).hexdigest()

_FIELD_INDEX = {name: i for i, name in enumerate(FIELDS)}
_RETAINED = np.asarray([name not in ("alt_got", "ast_got") for name in FIELDS], dtype=bool)


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    if array.ndim:
        array = np.ascontiguousarray(array)
    require(array.dtype.kind != "O")
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _readonly_scalar(value: object, dtype=bool) -> np.ndarray:
    scalar = np.asarray(value, dtype=dtype)
    require(scalar.ndim == 0)
    return _readonly(scalar, dtype)


def _number(value: object, *, missing=True) -> float:
    if value is None:
        if missing:
            return math.nan
        raise ValueError(ERROR) from None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(ERROR) from None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    if math.isnan(number) and missing:
        return math.nan
    require(math.isfinite(number))
    return number


def _integer(value: object, *, missing=False) -> int | None:
    number = _number(value, missing=missing)
    if math.isnan(number):
        return None
    require(number.is_integer())
    return int(number)


def _positive(value: object) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0 else math.nan


def _freeze_scalar(value: object):
    if value is None:
        return ("missing",)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, Real):
        number = float(value)
        return ("nan",) if math.isnan(number) else ("number", number)
    return ("text", type(value).__name__, str(value))


def _index_rows(rows: Iterable[Mapping], columns: tuple[str, ...], demo_keys=None) -> dict[str, Mapping]:
    require(not isinstance(rows, (str, bytes)))
    result = {}
    consumed = 0
    try:
        for row in rows:
            consumed += 1
            require(consumed <= MAX_ROWS_PER_TABLE)
            require(isinstance(row, Mapping) and set(row) == set(columns))
            for column in columns:
                _number(row[column])
            key = nhanes_numeric_key(row["SEQN"])
            require(key not in result)
            if demo_keys is not None:
                require(key in demo_keys)
            result[key] = row
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None
    return result


def _load_d2r():
    root = Path(__file__).resolve().parent
    directory = root / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis"
    require(directory.is_dir())
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    try:
        import importlib
        return importlib.import_module("d2r_nhanes")
    except Exception:
        raise ValueError(ERROR) from None


def _assert_builder_binding(d2r) -> None:
    """Bind the reused builder to the fixed H field map before it sees rows."""
    try:
        cbc_map = d2r.NHANES_CBC_CODES
        canonical_units = d2r.CANONICAL_UNITS
        rules = d2r._RULES
    except Exception:
        raise ValueError(ERROR) from None
    aliases = {
        "percent": "%",
        "1000 cells/uL": "10^3/uL",
        "million cells/uL": "10^6/uL",
    }
    for field in FIELDS[:9]:
        source_column, _source_unit, canonical_unit, factor = H_UNIT_BINDING[field]
        require(source_column in cbc_map and cbc_map[source_column] == field)
        require(float(factor) == 1.0)
        expected_unit = aliases.get(canonical_unit, canonical_unit)
        require(canonical_units.get(field) == expected_unit)
    deferred = {"alt_got", "ast_got"}
    for field in FIELDS[9:]:
        source_column, _source_unit, _canonical_unit, factor = H_UNIT_BINDING[field]
        rule = rules.get(field)
        require(rule is not None and rule.column == source_column)
        if field in deferred:
            require(rule.multiplier is None)
        else:
            require(rule.multiplier is not None and float(rule.multiplier) == float(factor))


def _safe_age(d2r, value):
    raw = _integer(value, missing=True)
    if raw is None or raw < 0 or raw > 80:
        return math.nan, math.nan, math.nan, -1, False
    try:
        result = d2r.encode_typed_age(d2r.decode_age_2007_2018(raw))
    except Exception:
        return math.nan, math.nan, math.nan, -1, False
    value, lower, upper, kind, _eligible = result
    eligible = bool(20 <= raw <= 79 and int(kind) == 0)
    return float(value), float(lower), float(upper), int(kind), eligible


def _safe_cov(d2r, demo, smq):
    sex = _integer(demo["RIAGENDR"], missing=True)
    race = _integer(demo["RIDRETH1"], missing=True)
    female = 1 if sex == 2 else 0 if sex == 1 else -1
    race_code = race if race in (1, 2, 3, 4, 5) else -1
    try:
        education = int(d2r.code_education(demo["DMDEDUC2"]))
        pir = int(d2r.code_pir(demo["INDFMPIR"]))
        smoking = int(d2r.code_smoking(
            None if smq is None else smq["SMQ020"],
            None if smq is None else smq["SMQ040"],
        ))
    except Exception:
        education, pir, smoking = 3, 3, 3
    return female, race_code, education, pir, smoking


def _valid_context(demo: Mapping) -> bool:
    return (_integer(demo["RIAGENDR"], missing=True) in (1, 2)
            and _integer(demo["RIDRETH1"], missing=True) in (1, 2, 3, 4, 5))


def _build_phys_d2r(d2r, demos, cbc, biopro, smq):
    candidate = {}
    for key, row in cbc.items():
        demo = demos[key]
        age = _integer(demo["RIDAGEYR"], missing=True)
        if not _valid_context(demo) or age is None or age < 0 or age > 80:
            continue
        try:
            _values, observed = d2r._cbc_values(row)
        except Exception:
            raise ValueError(ERROR) from None
        if int(np.count_nonzero(np.asarray(observed[:9], dtype=bool))) >= 2:
            candidate[key] = row
    if not candidate:
        return None
    builder_keys = list(candidate)
    builder_demos = []
    for key in builder_keys:
        row = dict(demos[key])
        row["WTMEC2YR"] = 0.0
        builder_demos.append(row)
    builder_cbc = [candidate[key] for key in builder_keys]
    builder_bio = [biopro[key] for key in builder_keys if key in biopro]
    builder_smq = [smq[key] for key in builder_keys if key in smq]
    try:
        return d2r.build_cycle_0918(
            "H", builder_demos, builder_cbc, builder_bio, builder_smq,
            n_cycles=len(d2r.CYCLES_0918))
    except Exception:
        raise ValueError(ERROR) from None


def _build_roster(demo: Mapping, ogtt: Mapping):
    keys, seqn, weights, strata, psus = [], [], [], [], []
    for key, row in ogtt.items():
        weight = _positive(row["WTSOG2YR"])
        if not math.isfinite(weight):
            continue
        d = demo[key]
        stratum = _integer(d["SDMVSTRA"], missing=True)
        psu = _integer(d["SDMVPSU"], missing=True)
        require(stratum is not None and stratum > 0 and psu is not None and psu > 0)
        keys.append(f"H:{key}")
        seqn.append(int(key))
        weights.append(weight)
        strata.append(stratum)
        psus.append(psu)
    require(len(keys) <= MAX_CYCLE_FRAME)
    return {
        "keys": tuple(keys), "seqn": np.asarray(seqn, dtype=np.int64),
        "cycle": np.full(len(keys), CYCLE_CODE, dtype=np.int8),
        "weights": np.asarray(weights, dtype=np.float64),
        "stratum": np.asarray(strata, dtype=np.int64),
        "psu": np.asarray(psus, dtype=np.int64),
    }


def _design_valid(roster: Mapping) -> bool:
    strata, psus = roster["stratum"], roster["psu"]
    return bool(all(len(np.unique(psus[strata == value])) >= 2
                    for value in np.unique(strata)))


def _freeze_rows(indexed: Mapping[str, Mapping[str, Mapping]]) -> tuple:
    frozen = []
    for name in ALL_KEYS:
        rows, columns = indexed[name], COLUMNS[name]
        frozen.append((name, tuple(
            (key, tuple(_freeze_scalar(rows[key][column]) for column in columns))
            for key in sorted(rows)
        )))
    return tuple(frozen)


def _array_equal(left, right) -> bool:
    return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
            and left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes(order="C") == right.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateOgttHSourceD101:
    schema: str
    source_schema_sha256: str
    unit_binding_sha256: str
    person_keys: tuple[str, ...]
    source_rows: tuple
    seqn: np.ndarray
    cycle: np.ndarray
    values21: np.ndarray
    observed21: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    age_eligible: np.ndarray
    age_years: np.ndarray
    female: np.ndarray
    race: np.ndarray
    education: np.ndarray
    pir: np.ndarray
    smoking: np.ndarray
    pregnancy: np.ndarray
    ogtt_mg_dl: np.ndarray
    ogtt_observed: np.ndarray
    fasting_glucose_mg_dl: np.ndarray
    fasting_glucose_observed: np.ndarray
    hba1c_percent: np.ndarray
    hba1c_observed: np.ndarray
    bmi_kg_m2: np.ndarray
    bmi_observed: np.ndarray
    weight: np.ndarray
    eligible: np.ndarray
    design_index: np.ndarray
    roster_keys: tuple[str, ...]
    roster_seqn: np.ndarray
    roster_cycle: np.ndarray
    roster_weight: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    design_valid: bool
    source_complete: bool
    unresolved: bool
    combined_support: bool

    @property
    def weights(self):
        return self.weight

    @property
    def source_supported(self):
        return self.combined_support

    def __repr__(self):
        return "<PrivateD101OgttHSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def private_equal(left, right) -> bool:
    if type(left) is not PrivateOgttHSourceD101 or type(right) is not PrivateOgttHSourceD101:
        return False
    for item in fields(PrivateOgttHSourceD101):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if isinstance(a, np.ndarray):
            if not _array_equal(a, b):
                return False
        elif a != b:
            return False
    return True


def _report(supported: bool) -> dict:
    return {
        "schema": SCHEMA, "status": "supported_source_only" if supported else "unsupported_source",
        "combined_support": bool(supported), "source_schema_sha256": SOURCE_SCHEMA_SHA256,
        "unit_binding_sha256": H_UNIT_BINDING_SHA256,
        "clinical_analysis_performed": False, "patient_content_emitted": False,
        "encoder_fields_added": False, "mec_weights_used": False,
        "fasting_only_weights_used": False, "roster_counts_disclosed": False,
        "population_inference_permitted": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def _validate_report(report: object) -> None:
    require(type(report) is dict and set(report) == set(_REPORT_KEYS))
    require(report["schema"] == SCHEMA
            and report["source_schema_sha256"] == SOURCE_SCHEMA_SHA256
            and report["unit_binding_sha256"] == H_UNIT_BINDING_SHA256)
    require(type(report["combined_support"]) is bool)
    require(report["status"] == ("supported_source_only" if report["combined_support"]
                                  else "unsupported_source"))
    for key in (
        "clinical_analysis_performed", "patient_content_emitted", "encoder_fields_added",
        "mec_weights_used", "fasting_only_weights_used", "roster_counts_disclosed",
        "population_inference_permitted",
    ):
        require(type(report[key]) is bool and report[key] is False)


def validate_report(report: object) -> None:
    try:
        _validate_report(report)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_aggregate = validate_report


def _analysis_rows(d2r, build, demos, smq, ogtt, glu, ghb, bmx, roster):
    phys = {} if build is None else {str(int(key)): i for i, key in enumerate(build.seqn)}
    out = []
    for key, ri in ((str(int(k)), i) for i, k in enumerate(roster["seqn"] )):
        demo = demos[key]
        if key in phys:
            i = phys[key]
            age = tuple(np.asarray(part)[i].item() for part in build.age)
            raw_age = _integer(demo["RIDAGEYR"], missing=True)
            age = (*age[:4], bool(raw_age is not None and 20 <= raw_age <= 79 and age[3] == 0))
            cov = {name: int(np.asarray(values)[i]) for name, values in build.covariates.items()}
            values = np.asarray(build.values21[i], dtype=np.float64)
            observed = np.asarray(build.observed21[i], dtype=bool)
        else:
            age = _safe_age(d2r, demo["RIDAGEYR"])
            cov = dict(zip(("female", "race", "education", "pir", "smoking"),
                           _safe_cov(d2r, demo, smq.get(key))))
            values = np.full(len(FIELDS), np.nan, dtype=np.float64)
            observed = np.zeros(len(FIELDS), dtype=bool)
        ogtt_value = _positive(ogtt[key]["LBXGLT"])
        glu_value = _positive(glu[key]["LBXGLU"]) if key in glu else math.nan
        ghb_value = _positive(ghb[key]["LBXGH"]) if key in ghb else math.nan
        bmi_value = _positive(bmx[key]["BMXBMI"]) if key in bmx else math.nan
        raw_age = _integer(demo["RIDAGEYR"], missing=True)
        raw_sex = _integer(demo["RIAGENDR"], missing=True)
        raw_race = _integer(demo["RIDRETH1"], missing=True)
        gtd = _integer(ogtt[key]["GTDCODE"], missing=True)
        rank = _integer(ogtt[key]["GTXDRANK"], missing=True)
        draw = _number(ogtt[key]["GTDDR2MN"])
        fasting_h = _integer(ogtt[key]["PHAFSTHR"], missing=True)
        fasting_m = _integer(ogtt[key]["PHAFSTMN"], missing=True)
        pregnancy = _number(demo["RIDEXPRG"])
        fast_ok = (fasting_h is not None and fasting_m is not None and fasting_h >= 0
                   and 0 <= fasting_m < 60 and 60 * fasting_h + fasting_m >= 540)
        eligible = bool(
            raw_age is not None and 20 <= raw_age <= 79 and age[3] == 0 and age[4]
            and raw_sex in (1, 2) and raw_race in (1, 2, 3, 4, 5)
            and int(np.count_nonzero(observed[:9])) >= 2
            and math.isfinite(ogtt_value) and math.isfinite(glu_value)
            and math.isfinite(ghb_value) and math.isfinite(bmi_value)
            and math.isfinite(roster["weights"][ri]) and roster["weights"][ri] > 0
            and gtd == 0 and rank == 1 and math.isfinite(draw) and 105 <= draw <= 135
            and fast_ok and pregnancy != 1
        )
        out.append({
            "key": f"H:{key}", "seqn": int(key), "cycle": CYCLE_CODE,
            "values": values, "observed": observed, "age": age, "cov": cov,
            "pregnancy": pregnancy, "ogtt": ogtt_value, "ogtt_observed": math.isfinite(ogtt_value),
            "glu": glu_value, "glu_observed": math.isfinite(glu_value),
            "ghb": ghb_value, "ghb_observed": math.isfinite(ghb_value),
            "bmi": bmi_value, "bmi_observed": math.isfinite(bmi_value),
            "eligible": eligible,
        })
    return out


def _project(tables: Mapping) -> tuple[dict, PrivateOgttHSourceD101]:
    require(isinstance(tables, Mapping) and set(tables) == set(ALL_KEYS))
    d2r = _load_d2r()
    _assert_builder_binding(d2r)
    indexed = {}
    demo = _index_rows(tables["demo_h"], DEMO_COLUMNS)
    require(len(demo) <= MAX_CYCLE_FRAME)
    for row in demo.values():
        require(_integer(row["SDDSRVYR"], missing=True) == CYCLE_RELEASE["H"])
    demo_keys = set(demo)
    for name in ("cbc_h", "biopro_h", "smq_h", "ogtt_h", "glu_h", "ghb_h", "bmx_h"):
        indexed[name] = _index_rows(tables[name], COLUMNS[name], demo_keys)
        require(len(indexed[name]) <= MAX_CYCLE_FRAME)
    indexed["demo_h"] = demo
    roster = _build_roster(demo, indexed["ogtt_h"])
    build = _build_phys_d2r(d2r, demo, indexed["cbc_h"], indexed["biopro_h"], indexed["smq_h"])
    rows = _analysis_rows(d2r, build, demo, indexed["smq_h"], indexed["ogtt_h"],
                          indexed["glu_h"], indexed["ghb_h"], indexed["bmx_h"], roster)
    require(tuple(item["key"] for item in rows) == tuple(roster["keys"]))
    n = len(rows)
    values = np.stack([item["values"] for item in rows]) if n else np.empty((0, len(FIELDS)))
    observed = np.stack([item["observed"] for item in rows]) if n else np.empty((0, len(FIELDS)), bool)
    age = [item["age"] for item in rows]
    age_value = np.asarray([x[0] for x in age], dtype=np.float64)
    age_lower = np.asarray([x[1] for x in age], dtype=np.float64)
    age_upper = np.asarray([x[2] for x in age], dtype=np.float64)
    age_kind = np.asarray([x[3] for x in age], dtype=np.int8)
    age_eligible = np.asarray([x[4] for x in age], dtype=bool)
    age_years = np.where(age_kind == 0, age_value, np.nan)
    cycle = np.full(n, CYCLE_CODE, dtype=np.int8)
    seqn = np.asarray([item["seqn"] for item in rows], dtype=np.int64)
    cov = {name: np.asarray([item["cov"][name] for item in rows], dtype=np.int8)
           for name in ("female", "race", "education", "pir", "smoking")}
    pregnancy = np.asarray([item["pregnancy"] for item in rows], dtype=np.float64)
    ogtt = np.asarray([item["ogtt"] for item in rows], dtype=np.float64)
    ogtt_observed = np.asarray([item["ogtt_observed"] for item in rows], dtype=bool)
    glu = np.asarray([item["glu"] for item in rows], dtype=np.float64)
    glu_observed = np.asarray([item["glu_observed"] for item in rows], dtype=bool)
    ghb = np.asarray([item["ghb"] for item in rows], dtype=np.float64)
    ghb_observed = np.asarray([item["ghb_observed"] for item in rows], dtype=bool)
    bmi = np.asarray([item["bmi"] for item in rows], dtype=np.float64)
    bmi_observed = np.asarray([item["bmi_observed"] for item in rows], dtype=bool)
    eligible = np.asarray([item["eligible"] for item in rows], dtype=bool)
    roster_keys = tuple(roster["keys"])
    design_index = np.arange(n, dtype=np.int64)
    design_valid = _design_valid(roster)
    support = bool(design_valid and int(np.count_nonzero(eligible)) >= MIN_CYCLE_PEOPLE)
    private = PrivateOgttHSourceD101(
        SCHEMA, SOURCE_SCHEMA_SHA256, H_UNIT_BINDING_SHA256,
        tuple(roster_keys), _freeze_rows(indexed), _readonly(seqn, np.int64),
        _readonly(cycle, np.int8), _readonly(values, np.float64), _readonly(observed, bool),
        _readonly(age_value, np.float64), _readonly(age_lower, np.float64),
        _readonly(age_upper, np.float64), _readonly(age_kind, np.int8),
        _readonly(age_eligible, bool), _readonly(age_years, np.float64),
        _readonly(cov["female"], np.int8), _readonly(cov["race"], np.int8),
        _readonly(cov["education"], np.int8), _readonly(cov["pir"], np.int8),
        _readonly(cov["smoking"], np.int8), _readonly(pregnancy, np.float64),
        _readonly(ogtt, np.float64), _readonly(ogtt_observed, bool),
        _readonly(glu, np.float64), _readonly(glu_observed, bool),
        _readonly(ghb, np.float64), _readonly(ghb_observed, bool),
        _readonly(bmi, np.float64), _readonly(bmi_observed, bool),
        _readonly(roster["weights"], np.float64), _readonly(eligible, bool),
        _readonly(design_index, np.int64), roster_keys,
        _readonly(roster["seqn"], np.int64), _readonly(roster["cycle"], np.int8),
        _readonly(roster["weights"], np.float64), _readonly(roster["stratum"], np.int64),
        _readonly(roster["psu"], np.int64), bool(design_valid), True, False, support)
    return _report(support), private


def project_tables(tables: Mapping):
    try:
        return _project(tables)
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_tables
build = project_tables
qualify_sources = project_tables


def aggregate_support(value: PrivateOgttHSourceD101 | Mapping) -> dict:
    try:
        result = _report(value.combined_support) if isinstance(value, PrivateOgttHSourceD101) else dict(value)
        validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateOgttHSourceD101) -> Mapping[str, object]:
    require(type(value) is PrivateOgttHSourceD101)
    fraction = (np.mean(value.observed21[:, _RETAINED], axis=1)
                if len(value.observed21) else np.empty(0, dtype=np.float64))
    return MappingProxyType({
        "seqn": value.seqn, "cycle": value.cycle, "cycle_index": value.cycle,
        "eligible": value.eligible, "ogtt_mg_dl": value.ogtt_mg_dl,
        "ogtt": value.ogtt_mg_dl, "ogtt_observed": value.ogtt_observed,
        "fasting_glucose_mg_dl": value.fasting_glucose_mg_dl,
        "fasting_glucose": value.fasting_glucose_mg_dl,
        "fasting_glucose_observed": value.fasting_glucose_observed,
        "hba1c_percent": value.hba1c_percent, "hba1c": value.hba1c_percent,
        "hba1c_observed": value.hba1c_observed, "bmi_kg_m2": value.bmi_kg_m2,
        "bmi": value.bmi_kg_m2, "bmi_observed": value.bmi_observed,
        "age_value": value.age_value, "age_lower": value.age_lower,
        "age_upper": value.age_upper, "age_kind": value.age_kind,
        "age_eligible": value.age_eligible, "age_years": value.age_years,
        "female": value.female, "race": value.race, "education": value.education,
        "pir": value.pir, "smoking": value.smoking, "pregnancy": value.pregnancy,
        "pregnancy_code": value.pregnancy, "values21": value.values21,
        "observed21": value.observed21, "observed_fraction19": _readonly(fraction, np.float64),
        "weight": value.weight, "weights": value.weight, "source_weight": value.weight,
        "design_index": value.design_index, "roster_keys": value.roster_keys,
        "roster_seqn": value.roster_seqn, "roster_cycle": value.roster_cycle,
        "roster_weight": value.roster_weight, "roster_weights": value.roster_weight,
        "roster_stratum": value.roster_stratum, "roster_psu": value.roster_psu,
        "source_supported": _readonly_scalar(value.source_supported, bool),
        "combined_support": value.combined_support, "source_complete": value.source_complete,
        "unresolved": value.unresolved,
    })


DEMO_H_COLUMNS = DEMO_COLUMNS
CBC_H_COLUMNS = CBC_COLUMNS
BIOPRO_H_COLUMNS = BIOPRO_COLUMNS
SMQ_H_COLUMNS = SMQ_COLUMNS
OGTT_H_COLUMNS = OGTT_COLUMNS
GLU_H_COLUMNS = GLU_COLUMNS
GHB_H_COLUMNS = GHB_COLUMNS
BMX_H_COLUMNS = BMX_COLUMNS
