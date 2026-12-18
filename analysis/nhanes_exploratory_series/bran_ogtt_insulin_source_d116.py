"""NHANES G and H insulin and OGTT source projection for D116.

Callers provide already projected numeric rows.  This module performs no
file access, model loading, state inference, or clinical estimation.  It
reuses only the unchanged D96 G and D101 H per-cycle physiology helpers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import hashlib
import json
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

import bran_ogtt_h_source_d101 as h_source
import bran_ogtt_source_d96 as g_source
from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_ogtt_insulin_source_d116_invalid"
SCHEMA = "bran-ogtt-insulin-source-d116-v1"
CYCLES = ("G", "H")
CYCLE_INDEX = {"G": 1, "H": 2}
CYCLE_RELEASE = {"G": 7, "H": 8}
MIN_CYCLE_PEOPLE = 200
MAX_CYCLE_FRAME = 25_000
MAX_ROWS_PER_TABLE = MAX_CYCLE_FRAME
MIN_INSULIN_UU_ML = 1.0

DEMO_COLUMNS = g_source.DEMO_COLUMNS
CBC_COLUMNS = g_source.CBC_COLUMNS
BIOPRO_COLUMNS = g_source.BIOPRO_COLUMNS
SMQ_COLUMNS = g_source.SMQ_COLUMNS
OGTT_COLUMNS = g_source.OGTT_COLUMNS
GLU_G_COLUMNS = ("SEQN", "LBXGLU", "LBXIN")
GLU_H_COLUMNS = h_source.GLU_COLUMNS
INS_H_COLUMNS = ("SEQN", "LBXIN")
GHB_COLUMNS = g_source.GHB_COLUMNS
BMX_COLUMNS = g_source.BMX_COLUMNS
FASTQX_COLUMNS = ("SEQN", "PHDSESN")

ALL_KEYS = (
    "demo_g", "cbc_g", "biopro_g", "smq_g", "ogtt_g", "glu_g", "ghb_g", "bmx_g", "fastqx_g",
    "demo_h", "cbc_h", "biopro_h", "smq_h", "ogtt_h", "glu_h", "ghb_h", "bmx_h", "ins_h",
    "fastqx_h",
)
COLUMNS = MappingProxyType({
    "demo_g": DEMO_COLUMNS, "cbc_g": CBC_COLUMNS, "biopro_g": BIOPRO_COLUMNS,
    "smq_g": SMQ_COLUMNS, "ogtt_g": OGTT_COLUMNS, "glu_g": GLU_G_COLUMNS,
    "ghb_g": GHB_COLUMNS, "bmx_g": BMX_COLUMNS, "fastqx_g": FASTQX_COLUMNS,
    "demo_h": DEMO_COLUMNS, "cbc_h": CBC_COLUMNS, "biopro_h": BIOPRO_COLUMNS,
    "smq_h": SMQ_COLUMNS, "ogtt_h": OGTT_COLUMNS, "glu_h": GLU_H_COLUMNS,
    "ghb_h": GHB_COLUMNS, "bmx_h": BMX_COLUMNS, "ins_h": INS_H_COLUMNS,
    "fastqx_h": FASTQX_COLUMNS,
})
TYPE_REGISTRY = MappingProxyType({
    key: MappingProxyType({column: "numeric" for column in columns})
    for key, columns in COLUMNS.items()
})

SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA,
    "cycles": list(CYCLES),
    "cycle_releases": dict(CYCLE_RELEASE),
    "cycle_codes": dict(CYCLE_INDEX),
    "columns": {key: list(value) for key, value in COLUMNS.items()},
    "inherited_g_source_schema_sha256": g_source.SOURCE_SCHEMA_SHA256,
    "inherited_h_source_schema_sha256": h_source.SOURCE_SCHEMA_SHA256,
    "h_unit_binding_sha256": h_source.H_UNIT_BINDING_SHA256,
    "encoder_fields": list(FIELDS),
    "deferred_fields": ["alt_got", "ast_got"],
    "insulin_reporting_domain_uU_ml": MIN_INSULIN_UU_ML,
    "fasting_session_code": 0,
    "full_roster_weight": "WTSOG2YR",
    "physiology_builders": {
        "G": "bran_ogtt_source_d96._build_phys_d2r",
        "H": "bran_ogtt_h_source_d101._build_phys_d2r",
    },
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":"),
               allow_nan=False).encode("ascii")
).hexdigest()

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


def _freeze_rows(indexed: Mapping[str, Mapping[str, Mapping]]) -> tuple:
    frozen = []
    for name in ALL_KEYS:
        rows = indexed[name]
        columns = COLUMNS[name]
        frozen.append((name, tuple(
            (key, tuple(_freeze_scalar(rows[key][column]) for column in columns))
            for key in sorted(rows)
        )))
    return tuple(frozen)


def _per_cycle_design_valid(roster: Mapping) -> bool:
    strata = np.asarray(roster["stratum"])
    psus = np.asarray(roster["psu"])
    return bool(all(len(np.unique(psus[strata == value])) >= 2 for value in np.unique(strata)))


def _array_equal(left: object, right: object) -> bool:
    return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
            and left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes(order="C") == right.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateSource:
    schema: str
    source_schema_sha256: str
    g_source_schema_sha256: str
    h_source_schema_sha256: str
    h_unit_binding_sha256: str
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
    agepayloads: Mapping[str, np.ndarray]
    age_years: np.ndarray
    female: np.ndarray
    race: np.ndarray
    education: np.ndarray
    pir: np.ndarray
    smoking: np.ndarray
    pregnancy: np.ndarray
    fasting_glucose_mg_dl: np.ndarray
    hba1c_percent: np.ndarray
    bmi_kg_m2: np.ndarray
    ogtt_mg_dl: np.ndarray
    fasting_insulin_uU_ml: np.ndarray
    fasting_session: np.ndarray
    food_fast_minutes: np.ndarray
    challenge_draw_minutes: np.ndarray
    weights: np.ndarray
    eligible: np.ndarray
    roster_index: np.ndarray
    roster_keys: tuple[str, ...]
    roster_seqn: np.ndarray
    roster_cycle: np.ndarray
    roster_weights: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    design_valid: bool
    source_complete: bool
    unresolved: bool
    combined_support: bool

    def __repr__(self):
        return "<PrivateD116OgttInsulinSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def private_equal(left: object, right: object) -> bool:
    if type(left) is not PrivateSource or type(right) is not PrivateSource:
        return False
    for item in fields(PrivateSource):
        a, b = getattr(left, item.name), getattr(right, item.name)
        if isinstance(a, np.ndarray):
            if not _array_equal(a, b):
                return False
        elif isinstance(a, Mapping):
            if set(a) != set(b) or any(not _array_equal(a[k], b[k]) for k in a):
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
        "inherited_g_source_schema_sha256": g_source.SOURCE_SCHEMA_SHA256,
        "inherited_h_source_schema_sha256": h_source.SOURCE_SCHEMA_SHA256,
        "h_unit_binding_sha256": h_source.H_UNIT_BINDING_SHA256,
        "clinical_analysis_performed": False,
        "patient_content_emitted": False,
        "encoder_fields_added": False,
        "mec_weights_used": False,
        "fasting_only_weights_used": False,
        "roster_counts_disclosed": False,
        "population_inference_permitted": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def validate_report(report: object) -> None:
    try:
        require(type(report) is dict and set(report) == set(_REPORT_KEYS))
        require(report["schema"] == SCHEMA
                and report["source_schema_sha256"] == SOURCE_SCHEMA_SHA256
                and report["inherited_g_source_schema_sha256"] == g_source.SOURCE_SCHEMA_SHA256
                and report["inherited_h_source_schema_sha256"] == h_source.SOURCE_SCHEMA_SHA256
                and report["h_unit_binding_sha256"] == h_source.H_UNIT_BINDING_SHA256)
        require(type(report["combined_support"]) is bool)
        require(report["status"] == ("supported_source_only" if report["combined_support"]
                                      else "unsupported_source"))
        for key in (
            "clinical_analysis_performed", "patient_content_emitted", "encoder_fields_added",
            "mec_weights_used", "fasting_only_weights_used", "roster_counts_disclosed",
            "population_inference_permitted",
        ):
            require(type(report[key]) is bool and report[key] is False)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _analysis_rows(d2r, cycle: str, helper, build, demos, smq, ogtt, glu, ghb, bmx,
                   fasting_session, insulin, roster):
    old_rows = helper._analysis_rows(
        d2r, cycle, build, demos, smq, ogtt, glu, ghb, bmx, roster
    ) if cycle == "G" else helper._analysis_rows(
        d2r, build, demos, smq, ogtt, glu, ghb, bmx, roster
    )
    out = []
    for item in old_rows:
        key = str(int(item["seqn"]))
        session_value = math.nan
        session_code = None
        if key in fasting_session:
            session_value = _number(fasting_session[key]["PHDSESN"])
            session_code = _integer(session_value, missing=True)
        insulin_value = math.nan
        if key in insulin:
            insulin_value = _number(insulin[key]["LBXIN"])
        ogtt_row = ogtt[key]
        fast_hours = _integer(ogtt_row["PHAFSTHR"], missing=True)
        fast_minutes = _integer(ogtt_row["PHAFSTMN"], missing=True)
        food_fast_minutes = math.nan
        if (fast_hours is not None and fast_minutes is not None and fast_hours >= 0
                and 0 <= fast_minutes < 60):
            food_fast_minutes = float(60 * fast_hours + fast_minutes)
        draw = _number(ogtt_row["GTDDR2MN"])
        eligible = bool(
            item["eligible"] and math.isfinite(insulin_value)
            and insulin_value >= MIN_INSULIN_UU_ML and session_code == 0
        )
        out.append({
            **item,
            "cycle": CYCLE_INDEX[cycle],
            "insulin": insulin_value,
            "fasting_session": -1 if session_code is None else session_code,
            "food_fast_minutes": food_fast_minutes,
            "challenge_draw_minutes": draw,
            "eligible": eligible,
        })
    return out


def _private_from_tables(tables: Mapping) -> tuple[dict, PrivateSource]:
    require(isinstance(tables, Mapping) and set(tables) == set(ALL_KEYS))
    d2r = g_source._load_d2r()
    h_source._assert_builder_binding(d2r)
    indexed = {}
    demos = {}
    rosters = {}
    builds = {}
    cycles_rows = {}

    for cycle in CYCLES:
        suffix = cycle.lower()
        helper = g_source if cycle == "G" else h_source
        demo = _index_rows(tables[f"demo_{suffix}"], DEMO_COLUMNS)
        require(len(demo) <= MAX_CYCLE_FRAME)
        for row in demo.values():
            require(_integer(row["SDDSRVYR"], missing=True) == CYCLE_RELEASE[cycle])
        demos[cycle] = demo
        demo_keys = set(demo)

        for kind, columns in (
            ("cbc", CBC_COLUMNS), ("biopro", BIOPRO_COLUMNS), ("smq", SMQ_COLUMNS),
            ("ogtt", OGTT_COLUMNS), ("ghb", GHB_COLUMNS), ("bmx", BMX_COLUMNS),
        ):
            name = f"{kind}_{suffix}"
            indexed[name] = _index_rows(tables[name], columns, demo_keys)
            require(len(indexed[name]) <= MAX_CYCLE_FRAME)
        glu_columns = GLU_G_COLUMNS if cycle == "G" else GLU_H_COLUMNS
        indexed[f"glu_{suffix}"] = _index_rows(tables[f"glu_{suffix}"], glu_columns, demo_keys)
        indexed[f"fastqx_{suffix}"] = _index_rows(tables[f"fastqx_{suffix}"], FASTQX_COLUMNS, demo_keys)
        require(len(indexed[f"glu_{suffix}"]) <= MAX_CYCLE_FRAME)
        require(len(indexed[f"fastqx_{suffix}"]) <= MAX_CYCLE_FRAME)
        if cycle == "H":
            indexed["ins_h"] = _index_rows(tables["ins_h"], INS_H_COLUMNS, demo_keys)
            require(len(indexed["ins_h"]) <= MAX_CYCLE_FRAME)
        indexed[f"demo_{suffix}"] = demo

        ogtt = indexed[f"ogtt_{suffix}"]
        if cycle == "G":
            roster = g_source._build_roster("G", demo, ogtt)
            build = g_source._build_phys_d2r(
                d2r, "G", demo, indexed["cbc_g"], indexed["biopro_g"], indexed["smq_g"]
            )
            analysis = _analysis_rows(
                d2r, "G", g_source, build, demo, indexed["smq_g"], ogtt,
                indexed["glu_g"], indexed["ghb_g"], indexed["bmx_g"],
                indexed["fastqx_g"], indexed["glu_g"], roster,
            )
        else:
            roster = h_source._build_roster(demo, ogtt)
            build = h_source._build_phys_d2r(
                d2r, demo, indexed["cbc_h"], indexed["biopro_h"], indexed["smq_h"]
            )
            analysis = _analysis_rows(
                d2r, "H", h_source, build, demo, indexed["smq_h"], ogtt,
                indexed["glu_h"], indexed["ghb_h"], indexed["bmx_h"],
                indexed["fastqx_h"], indexed["ins_h"], roster,
            )
        require(tuple(item["key"] for item in analysis) == tuple(roster["keys"]))
        rosters[cycle] = roster
        builds[cycle] = build
        cycles_rows[cycle] = analysis

    rows = [item for cycle in CYCLES for item in cycles_rows[cycle]]
    roster_keys = tuple(key for cycle in CYCLES for key in rosters[cycle]["keys"])
    require(tuple(item["key"] for item in rows) == roster_keys)
    n = len(rows)
    values = np.stack([item["values"] for item in rows]) if n else np.empty((0, len(FIELDS)))
    observed = np.stack([item["observed"] for item in rows]) if n else np.empty((0, len(FIELDS)), bool)
    age_rows = [item["age"] for item in rows]
    age_value = np.asarray([row[0] for row in age_rows], dtype=np.float64)
    age_lower = np.asarray([row[1] for row in age_rows], dtype=np.float64)
    age_upper = np.asarray([row[2] for row in age_rows], dtype=np.float64)
    age_kind = np.asarray([row[3] for row in age_rows], dtype=np.int8)
    age_eligible = np.asarray([row[4] for row in age_rows], dtype=bool)
    age_years = np.where(age_kind == 0, age_value, np.nan)
    agepayloads = MappingProxyType({
        "value": _readonly(age_value, np.float64),
        "lower": _readonly(age_lower, np.float64),
        "upper": _readonly(age_upper, np.float64),
        "kind": _readonly(age_kind, np.int8),
        "eligible": _readonly(age_eligible, bool),
    })
    cov = {name: np.asarray([item["cov"][name] for item in rows], dtype=np.int8)
           for name in ("female", "race", "education", "pir", "smoking")}
    values21 = _readonly(values, np.float64)
    observed21 = _readonly(observed, bool)
    cycle = np.asarray([item["cycle"] for item in rows], dtype=np.int8)
    seqn = np.asarray([item["seqn"] for item in rows], dtype=np.int64)
    pregnancy = np.asarray([item["pregnancy"] for item in rows], dtype=np.float64)
    fasting_glucose = np.asarray([item["glu"] for item in rows], dtype=np.float64)
    hba1c = np.asarray([item["ghb"] for item in rows], dtype=np.float64)
    bmi = np.asarray([item["bmi"] for item in rows], dtype=np.float64)
    ogtt = np.asarray([item["ogtt"] for item in rows], dtype=np.float64)
    insulin = np.asarray([item["insulin"] for item in rows], dtype=np.float64)
    fasting_session = np.asarray([item["fasting_session"] for item in rows], dtype=np.int8)
    food_fast = np.asarray([item["food_fast_minutes"] for item in rows], dtype=np.float64)
    draw = np.asarray([item["challenge_draw_minutes"] for item in rows], dtype=np.float64)
    eligible = np.asarray([item["eligible"] for item in rows], dtype=bool)
    weights = np.concatenate([rosters[cycle]["weights"] for cycle in CYCLES])
    roster_seqn = np.concatenate([rosters[cycle]["seqn"] for cycle in CYCLES])
    roster_cycle = np.concatenate([rosters[cycle]["cycle"] for cycle in CYCLES])
    roster_weights = np.concatenate([rosters[cycle]["weights"] for cycle in CYCLES])
    roster_stratum = np.concatenate([rosters[cycle]["stratum"] for cycle in CYCLES])
    roster_psu = np.concatenate([rosters[cycle]["psu"] for cycle in CYCLES])
    require(len(weights) == n and np.array_equal(weights, roster_weights))
    roster_index = np.arange(n, dtype=np.int64)
    design_valid = all(_per_cycle_design_valid(rosters[cycle]) for cycle in CYCLES)
    support = bool(
        design_valid and all(
            int(np.count_nonzero(eligible & (cycle == CYCLE_INDEX[name]))) >= MIN_CYCLE_PEOPLE
            for name in CYCLES
        )
    )
    private = PrivateSource(
        SCHEMA, SOURCE_SCHEMA_SHA256, g_source.SOURCE_SCHEMA_SHA256,
        h_source.SOURCE_SCHEMA_SHA256, h_source.H_UNIT_BINDING_SHA256,
        tuple(roster_keys), _freeze_rows(indexed), _readonly(seqn, np.int64),
        _readonly(cycle, np.int8), values21, observed21,
        _readonly(age_value, np.float64), _readonly(age_lower, np.float64),
        _readonly(age_upper, np.float64), _readonly(age_kind, np.int8),
        _readonly(age_eligible, bool), agepayloads,
        _readonly(age_years, np.float64), _readonly(cov["female"], np.int8),
        _readonly(cov["race"], np.int8), _readonly(cov["education"], np.int8),
        _readonly(cov["pir"], np.int8), _readonly(cov["smoking"], np.int8),
        _readonly(pregnancy, np.float64), _readonly(fasting_glucose, np.float64),
        _readonly(hba1c, np.float64), _readonly(bmi, np.float64), _readonly(ogtt, np.float64),
        _readonly(insulin, np.float64), _readonly(fasting_session, np.int8),
        _readonly(food_fast, np.float64), _readonly(draw, np.float64),
        _readonly(weights, np.float64), _readonly(eligible, bool),
        _readonly(roster_index, np.int64), roster_keys, _readonly(roster_seqn, np.int64),
        _readonly(roster_cycle, np.int8), _readonly(roster_weights, np.float64),
        _readonly(roster_stratum, np.int64), _readonly(roster_psu, np.int64),
        bool(design_valid), True, False, support,
    )
    validate_private(private)
    return _report(support), private


def project_tables(tables: Mapping):
    """Project supplied normalized G/H rows without opening source files."""
    try:
        return _private_from_tables(tables)
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _validate_vector(value: object, n: int, kind: str) -> bool:
    return (isinstance(value, np.ndarray) and value.ndim == 1 and len(value) == n
            and value.dtype.kind == kind and not value.flags.writeable)


def validate_private(value: object) -> None:
    try:
        require(type(value) is PrivateSource)
        require(value.schema == SCHEMA and value.source_schema_sha256 == SOURCE_SCHEMA_SHA256
                and value.g_source_schema_sha256 == g_source.SOURCE_SCHEMA_SHA256
                and value.h_source_schema_sha256 == h_source.SOURCE_SCHEMA_SHA256
                and value.h_unit_binding_sha256 == h_source.H_UNIT_BINDING_SHA256)
        n = len(value.person_keys)
        r = len(value.roster_keys)
        require(value.values21.shape == (n, len(FIELDS)) and value.values21.dtype == np.dtype("float64")
                and not value.values21.flags.writeable)
        require(value.observed21.shape == (n, len(FIELDS)) and value.observed21.dtype == np.dtype("bool")
                and not value.observed21.flags.writeable)
        vector_dtypes = {
            "seqn": np.int64, "cycle": np.int8, "age_value": np.float64,
            "age_lower": np.float64, "age_upper": np.float64, "age_kind": np.int8,
            "age_eligible": np.bool_, "age_years": np.float64, "female": np.int8,
            "race": np.int8, "education": np.int8, "pir": np.int8, "smoking": np.int8,
            "pregnancy": np.float64, "fasting_glucose_mg_dl": np.float64,
            "hba1c_percent": np.float64, "bmi_kg_m2": np.float64, "ogtt_mg_dl": np.float64,
            "fasting_insulin_uU_ml": np.float64, "fasting_session": np.int8,
            "food_fast_minutes": np.float64, "challenge_draw_minutes": np.float64,
            "weights": np.float64, "eligible": np.bool_, "roster_index": np.int64,
        }
        for name, dtype in vector_dtypes.items():
            array = getattr(value, name)
            require(_validate_vector(array, n, np.dtype(dtype).kind)
                    and array.dtype == np.dtype(dtype))
            if array.dtype.kind == "f":
                require(not np.isinf(array).any())
        roster_dtypes = {
            "roster_seqn": np.int64, "roster_cycle": np.int8,
            "roster_weights": np.float64, "roster_stratum": np.int64,
            "roster_psu": np.int64,
        }
        for name, dtype in roster_dtypes.items():
            array = getattr(value, name)
            require(_validate_vector(array, r, np.dtype(dtype).kind)
                    and array.dtype == np.dtype(dtype))
            if array.dtype.kind == "f":
                require(not np.isinf(array).any())
        require(type(value.agepayloads) is mappingproxy_type)
        require(set(value.agepayloads) == {"value", "lower", "upper", "kind", "eligible"})
        age_dtypes = {"value": np.float64, "lower": np.float64, "upper": np.float64,
                      "kind": np.int8, "eligible": np.bool_}
        require(all(_validate_vector(value.agepayloads[key], n, np.dtype(dtype).kind)
                    and value.agepayloads[key].dtype == np.dtype(dtype)
                    for key, dtype in age_dtypes.items()))
        require(n == r and np.array_equal(value.roster_index, np.arange(n, dtype=np.int64)))
        require(value.person_keys == value.roster_keys)
        require(np.array_equal(value.weights, value.roster_weights))
        require(np.array_equal(value.seqn, value.roster_seqn)
                and np.array_equal(value.cycle, value.roster_cycle))
        require(np.all(np.isfinite(value.weights)) and np.all(value.weights > 0))
        require(np.all(np.isin(value.cycle, (1, 2))) and np.all(np.isin(value.roster_cycle, (1, 2))))
        computed_design = all(_per_cycle_design_valid({
            "stratum": value.roster_stratum[value.roster_cycle == CYCLE_INDEX[cycle]],
            "psu": value.roster_psu[value.roster_cycle == CYCLE_INDEX[cycle]],
        }) for cycle in CYCLES)
        require(value.design_valid is computed_design)
        require(type(value.design_valid) is bool and type(value.source_complete) is bool
                and type(value.unresolved) is bool and type(value.combined_support) is bool)
        require(value.source_complete is True and value.unresolved is False)
        require(value.combined_support == bool(value.design_valid and all(
            int(np.count_nonzero(value.eligible & (value.cycle == CYCLE_INDEX[c]))) >= MIN_CYCLE_PEOPLE
            for c in CYCLES
        )))
        require(len(value.source_rows) == len(ALL_KEYS)
                and tuple(item[0] for item in value.source_rows) == ALL_KEYS)
        for name, rows in value.source_rows:
            require(len(rows) <= MAX_ROWS_PER_TABLE)
            keys = [row[0] for row in rows]
            require(len(keys) == len(set(keys)))
            for key, cells in rows:
                require(isinstance(key, str) and len(cells) == len(COLUMNS[name]))
                require(all(isinstance(cell, tuple) and cell[0] in ("missing", "nan", "number")
                            for cell in cells))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


mappingproxy_type = type(MappingProxyType({}))


def effect_arrays(value: PrivateSource) -> Mapping[str, object]:
    """Expose validated read-only arrays without SEQN or key strings."""
    validate_private(value)
    return MappingProxyType({
        "values21": value.values21,
        "observed21": value.observed21,
        "agepayloads": value.agepayloads,
        "age_value": value.age_value,
        "age_lower": value.age_lower,
        "age_upper": value.age_upper,
        "age_kind": value.age_kind,
        "age_years": value.age_years,
        "female": value.female,
        "race": value.race,
        "education": value.education,
        "pir": value.pir,
        "smoking": value.smoking,
        "fasting_glucose_mg_dl": value.fasting_glucose_mg_dl,
        "hba1c_percent": value.hba1c_percent,
        "bmi_kg_m2": value.bmi_kg_m2,
        "ogtt_mg_dl": value.ogtt_mg_dl,
        "fasting_insulin_uU_ml": value.fasting_insulin_uU_ml,
        "food_fast_minutes": value.food_fast_minutes,
        "challenge_draw_minutes": value.challenge_draw_minutes,
        "cycle": value.cycle,
        "eligible": value.eligible,
        "weights": value.weights,
        "roster_index": value.roster_index,
        "roster_cycle": value.roster_cycle,
        "roster_weight": value.roster_weights,
        "roster_stratum": value.roster_stratum,
        "roster_psu": value.roster_psu,
    })


def _cache_keyset() -> set[str]:
    keys = {"meta__schema", "meta__source_schema_sha256", "meta__g_schema_sha256",
            "meta__h_schema_sha256", "meta__h_unit_binding_sha256",
            "meta__person_keys", "meta__roster_keys", "meta__design_valid",
            "meta__source_complete", "meta__unresolved", "meta__combined_support"}
    for item in fields(PrivateSource):
        if item.name in {
            "schema", "source_schema_sha256", "g_source_schema_sha256", "h_source_schema_sha256",
            "h_unit_binding_sha256", "person_keys", "roster_keys", "source_rows",
            "design_valid", "source_complete", "unresolved", "combined_support", "agepayloads",
        }:
            continue
        keys.add(f"array__{item.name}")
    for name in ALL_KEYS:
        keys.add(f"source__{name}")
        keys.add(f"source_none__{name}")
    return keys


def cache_arrays(value: PrivateSource) -> Mapping[str, np.ndarray]:
    """Return allow_pickle=False-compatible arrays without performing I/O."""
    validate_private(value)
    result = {
        "meta__schema": _readonly(np.asarray(SCHEMA, dtype="U")),
        "meta__source_schema_sha256": _readonly(np.asarray(value.source_schema_sha256, dtype="U")),
        "meta__g_schema_sha256": _readonly(np.asarray(value.g_source_schema_sha256, dtype="U")),
        "meta__h_schema_sha256": _readonly(np.asarray(value.h_source_schema_sha256, dtype="U")),
        "meta__h_unit_binding_sha256": _readonly(np.asarray(value.h_unit_binding_sha256, dtype="U")),
        "meta__person_keys": _readonly(np.asarray(value.person_keys, dtype="U")),
        "meta__roster_keys": _readonly(np.asarray(value.roster_keys, dtype="U")),
        "meta__design_valid": _readonly_scalar(value.design_valid, bool),
        "meta__source_complete": _readonly_scalar(value.source_complete, bool),
        "meta__unresolved": _readonly_scalar(value.unresolved, bool),
        "meta__combined_support": _readonly_scalar(value.combined_support, bool),
    }
    for item in fields(PrivateSource):
        name = item.name
        if name in {
            "schema", "source_schema_sha256", "g_source_schema_sha256", "h_source_schema_sha256",
            "h_unit_binding_sha256", "person_keys", "roster_keys", "source_rows",
            "design_valid", "source_complete", "unresolved", "combined_support", "agepayloads",
        }:
            continue
        result[f"array__{name}"] = _readonly(getattr(value, name))
    row_lookup = {name: rows for name, rows in value.source_rows}
    for name in ALL_KEYS:
        columns = COLUMNS[name]
        frozen_rows = row_lookup[name]
        matrix = np.empty((len(frozen_rows), len(columns)), dtype=np.float64)
        none = np.zeros(matrix.shape, dtype=bool)
        for i, (_key, frozen_values) in enumerate(frozen_rows):
            for j, cell in enumerate(frozen_values):
                if cell == ("missing",):
                    matrix[i, j] = np.nan
                    none[i, j] = True
                elif cell == ("nan",):
                    matrix[i, j] = np.nan
                else:
                    require(cell[0] in ("number", "bool"))
                    matrix[i, j] = float(cell[1])
        result[f"source__{name}"] = _readonly(matrix, np.float64)
        result[f"source_none__{name}"] = _readonly(none, bool)
    require(set(result) == _cache_keyset())
    return MappingProxyType(result)


def restore_cache_arrays(arrays: Mapping[str, np.ndarray]) -> PrivateSource:
    """Restore a private carrier from numeric and Unicode arrays only."""
    try:
        require(isinstance(arrays, Mapping) and set(arrays) == _cache_keyset())
        for array in arrays.values():
            require(isinstance(array, np.ndarray) and array.dtype.kind in "biufUS")
        require(arrays["meta__schema"].shape == ()
                and arrays["meta__schema"].dtype.kind == "U"
                and arrays["meta__schema"].item() == SCHEMA)
        require(arrays["meta__source_schema_sha256"].item() == SOURCE_SCHEMA_SHA256
                and arrays["meta__g_schema_sha256"].item() == g_source.SOURCE_SCHEMA_SHA256
                and arrays["meta__h_schema_sha256"].item() == h_source.SOURCE_SCHEMA_SHA256
                and arrays["meta__h_unit_binding_sha256"].item() == h_source.H_UNIT_BINDING_SHA256)
        require(arrays["meta__person_keys"].ndim == 1
                and arrays["meta__person_keys"].dtype.kind == "U"
                and arrays["meta__roster_keys"].ndim == 1
                and arrays["meta__roster_keys"].dtype.kind == "U")
        for name in ("design_valid", "source_complete", "unresolved", "combined_support"):
            array = arrays[f"meta__{name}"]
            require(array.shape == () and array.dtype == np.dtype("bool"))
        for name in ("source_schema_sha256", "g_schema_sha256", "h_schema_sha256",
                     "h_unit_binding_sha256"):
            array = arrays[f"meta__{name}"]
            require(array.shape == () and array.dtype.kind == "U")
        indexed_frozen = []
        for name in ALL_KEYS:
            matrix = arrays[f"source__{name}"]
            none = arrays[f"source_none__{name}"]
            require(matrix.dtype.kind == "f" and matrix.ndim == 2
                    and matrix.shape[1] == len(COLUMNS[name]))
            require(none.dtype.kind == "b" and none.shape == matrix.shape)
            rows = []
            seen = set()
            for i in range(matrix.shape[0]):
                vals = []
                for j in range(matrix.shape[1]):
                    number = _number(matrix[i, j])
                    require(not bool(none[i, j]) or math.isnan(number))
                    vals.append(("missing",) if none[i, j] else _freeze_scalar(number))
                key = nhanes_numeric_key(matrix[i, 0])
                require(key not in seen)
                seen.add(key)
                rows.append((key, tuple(vals)))
            rows.sort(key=lambda item: item[0])
            indexed_frozen.append((name, tuple(rows)))
        agepayloads = MappingProxyType({
            "value": _readonly(arrays["array__age_value"], np.float64),
            "lower": _readonly(arrays["array__age_lower"], np.float64),
            "upper": _readonly(arrays["array__age_upper"], np.float64),
            "kind": _readonly(arrays["array__age_kind"], np.int8),
            "eligible": _readonly(arrays["array__age_eligible"], bool),
        })
        value = PrivateSource(
            SCHEMA, SOURCE_SCHEMA_SHA256, g_source.SOURCE_SCHEMA_SHA256,
            h_source.SOURCE_SCHEMA_SHA256, h_source.H_UNIT_BINDING_SHA256,
            tuple(str(x) for x in arrays["meta__person_keys"].tolist()), tuple(indexed_frozen),
            *[_readonly(arrays[f"array__{name}"]) for name in (
                "seqn", "cycle", "values21", "observed21", "age_value", "age_lower", "age_upper",
                "age_kind", "age_eligible",
            )],
            agepayloads,
            *[_readonly(arrays[f"array__{name}"]) for name in (
                "age_years", "female", "race", "education", "pir", "smoking", "pregnancy",
                "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2", "ogtt_mg_dl",
                "fasting_insulin_uU_ml", "fasting_session", "food_fast_minutes",
                "challenge_draw_minutes", "weights", "eligible", "roster_index",
            )],
            tuple(str(x) for x in arrays["meta__roster_keys"].tolist()),
            *[_readonly(arrays[f"array__{name}"]) for name in (
                "roster_seqn", "roster_cycle", "roster_weights", "roster_stratum", "roster_psu",
            )],
            arrays["meta__design_valid"].item(),
            arrays["meta__source_complete"].item(),
            arrays["meta__unresolved"].item(),
            arrays["meta__combined_support"].item(),
        )
        validate_private(value)
        return value
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_tables
