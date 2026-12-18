"""Source checks for paired NHANES F urine samples (D97).

The caller supplies projected numeric rows from hash-checked files. This module
does no file I/O, source checking, model inference or effect estimation. It
reuses only the original D2R F physiology builder. Urine, HbA1c, BMI and
systolic pressure stay outside the encoder input. The private result keeps
canonical copies of every projected row for the replay check.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import hashlib
import importlib
import json
import math
from numbers import Real
from pathlib import Path
import sys
from types import MappingProxyType

import numpy as np

from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


ERROR = "bran_first_morning_source_d97_invalid"
SCHEMA = "bran-first-morning-source-d97-v1"
CYCLES = ("F",)
CYCLE_INDEX = {"F": 0}
CYCLE_RELEASE = {"F": 6}
CYCLE_LABELS = ("2009-2010",)
MIN_ELIGIBLE = 200
MIN_CYCLE_PEOPLE = MIN_ELIGIBLE
MAX_CYCLE_FRAME = 25_000
MAX_ROWS_PER_TABLE = MAX_CYCLE_FRAME
ALBUMIN_FLOOR_UG_ML = 0.5
CREATININE_FLOOR_MG_DL = 1.0
UACR_FACTOR_MG_G = 100.0


# These are the exact original D2R F projections plus the versioned DEMO
# pregnancy field required by D96 and D97.
DEMO_COLUMNS = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
    "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "RIDEXPRG",
)
D2R_DEMO_COLUMNS = DEMO_COLUMNS[:-1]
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
GHB_COLUMNS = ("SEQN", "LBXGH")
BMX_COLUMNS = ("SEQN", "BMXBMI")
ALB_CR_COLUMNS = ("SEQN", "URXUMA", "URXUCR", "URXUMA2", "URXUCR2")
BPX_COLUMNS = ("SEQN", "BPXSY1", "BPXSY2", "BPXSY3")

OLD_KEYS = tuple(f"{kind}_f" for kind in ("demo", "cbc", "biopro", "smq"))
NEW_KEYS = tuple(f"{kind}_f" for kind in ("ghb", "bmx", "alb_cr", "bpx"))
ALL_KEYS = OLD_KEYS + NEW_KEYS
COLUMNS = MappingProxyType({
    "demo_f": DEMO_COLUMNS,
    "cbc_f": CBC_COLUMNS,
    "biopro_f": BIOPRO_COLUMNS,
    "smq_f": SMQ_COLUMNS,
    "ghb_f": GHB_COLUMNS,
    "bmx_f": BMX_COLUMNS,
    "alb_cr_f": ALB_CR_COLUMNS,
    "bpx_f": BPX_COLUMNS,
})
TYPE_REGISTRY = MappingProxyType({
    key: MappingProxyType({column: "numeric" for column in columns})
    for key, columns in COLUMNS.items()
})
COLUMN_TYPES = TYPE_REGISTRY
SOURCE_TABLES = ALL_KEYS
SOURCE_COLUMNS = COLUMNS
SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA,
    "cycles": list(CYCLES),
    "cycle_releases": dict(CYCLE_RELEASE),
    "columns": {name: list(value) for name, value in COLUMNS.items()},
    "units": {
        "LBXGH": "percent",
        "BMXBMI": "kg/m2",
        "URXUMA": "ug/mL",
        "URXUCR": "mg/dL",
        "URXUMA2": "ug/mL",
        "URXUCR2": "mg/dL",
        "BPXSY1": "mmHg",
        "BPXSY2": "mmHg",
        "BPXSY3": "mmHg",
        "WTMEC2YR": "survey_weight",
    },
    "uacr_formula": "100 * albumin_ug_per_mL / urine_creatinine_mg_per_dL",
    "albumin_floor_ug_per_mL": ALBUMIN_FLOOR_UG_ML,
    "urine_creatinine_floor_mg_per_dL": CREATININE_FLOOR_MG_DL,
    "encoder_fields": list(FIELDS),
    "new_fields_excluded_from_encoder": [
        "URXUMA", "URXUCR", "URXUMA2", "URXUCR2", "LBXGH", "BMXBMI",
        "BPXSY1", "BPXSY2", "BPXSY3", "RIDEXPRG",
    ],
    "full_roster_weight": "WTMEC2YR",
    "physiology_builder": "d2r_nhanes.build_cycle_0918",
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

_FIELD_INDEX = {name: i for i, name in enumerate(FIELDS)}
_RETAINED = np.asarray([name not in ("alt_got", "ast_got") for name in FIELDS], dtype=bool)


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _readonly(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _readonly_scalar(value, dtype=bool) -> np.ndarray:
    scalar = np.asarray(value, dtype=dtype)
    require(scalar.ndim == 0)
    result = np.frombuffer(scalar.tobytes(), dtype=scalar.dtype).reshape(())
    result.setflags(write=False)
    return result


def _number(value, *, missing=True) -> float:
    if value is None:
        if missing:
            return math.nan
        raise ValueError(ERROR)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(ERROR)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    if math.isnan(number) and missing:
        return math.nan
    require(math.isfinite(number))
    return number


def _integer(value, *, missing=False) -> int | None:
    number = _number(value, missing=missing)
    if math.isnan(number):
        return None
    require(number.is_integer())
    return int(number)


def _positive(value) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0 else math.nan


def _strict_floor(value, floor: float) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > floor else math.nan


def _freeze_scalar(value):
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
        return importlib.import_module("d2r_nhanes")
    except Exception:
        raise ValueError(ERROR) from None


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


def _valid_context(demo: Mapping) -> bool:
    return (
        _integer(demo["RIAGENDR"], missing=True) in (1, 2)
        and _integer(demo["RIDRETH1"], missing=True) in (1, 2, 3, 4, 5)
    )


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


def _build_phys_d2r(d2r, demos, cbc, biopro, smq):
    """Build valid-context physiological rows without the old age or roster filters."""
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
        # D2R's internal design only recognizes its historical PSU coding and
        # adult flag. D97 supplies the full native MEC roster and its own
        # age domain separately, so neutralize that legacy design side path.
        row["WTMEC2YR"] = 0.0
        builder_demos.append(row)
    builder_cbc = [candidate[key] for key in builder_keys]
    builder_bio = [biopro[key] for key in builder_keys if key in biopro]
    builder_smq = [smq[key] for key in builder_keys if key in smq]
    try:
        return d2r.build_cycle_0918(
            "F", builder_demos, builder_cbc, builder_bio, builder_smq,
            n_cycles=len(d2r.CYCLES_0918))
    except Exception:
        raise ValueError(ERROR) from None


def _build_roster(demos: Mapping[str, Mapping]) -> dict:
    keys, seqn, weights, strata, psus = [], [], [], [], []
    for key, row in demos.items():
        weight = _positive(row["WTMEC2YR"])
        if not math.isfinite(weight):
            continue
        stratum = _integer(row["SDMVSTRA"], missing=True)
        psu = _integer(row["SDMVPSU"], missing=True)
        require(stratum is not None and stratum > 0 and psu is not None and psu > 0)
        keys.append(f"F:{key}")
        seqn.append(int(key))
        weights.append(weight)
        strata.append(stratum)
        psus.append(psu)
    require(len(keys) <= MAX_CYCLE_FRAME)
    return {
        "keys": tuple(keys),
        "seqn": np.asarray(seqn, dtype=np.int64),
        "cycle": np.zeros(len(keys), dtype=np.int8),
        "weights": np.asarray(weights, dtype=np.float64),
        "stratum": np.asarray(strata, dtype=np.int64),
        "psu": np.asarray(psus, dtype=np.int64),
    }


def _design_valid(roster: Mapping) -> bool:
    strata = roster["stratum"]
    psus = roster["psu"]
    if len(strata) == 0:
        return False
    return bool(all(len(np.unique(psus[strata == group])) >= 2 for group in np.unique(strata)))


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


def _array_equal(left, right) -> bool:
    return (
        isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
        and left.shape == right.shape and left.dtype == right.dtype
        and left.tobytes(order="C") == right.tobytes(order="C")
    )


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFirstMorningSourceD97:
    """In-memory D97 source handoff that cannot be serialized."""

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
    serum_creatinine_mg_dl: np.ndarray
    serum_creatinine_observed: np.ndarray
    clinic_uacr_mg_g: np.ndarray
    clinic_uacr_observed: np.ndarray
    first_morning_uacr_mg_g: np.ndarray
    first_morning_uacr_observed: np.ndarray
    morning_uacr_mg_g: np.ndarray
    morning_uacr_observed: np.ndarray
    hba1c_percent: np.ndarray
    hba1c_observed: np.ndarray
    bmi_kg_m2: np.ndarray
    bmi_observed: np.ndarray
    systolic_mmhg: np.ndarray
    systolic_observed: np.ndarray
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
        return "<PrivateD97FirstMorningSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right) -> bool:
    if type(left) is not PrivateFirstMorningSourceD97 or type(right) is not PrivateFirstMorningSourceD97:
        return False
    for item in fields(PrivateFirstMorningSourceD97):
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
        "clinical_analysis_performed": False,
        "patient_content_emitted": False,
        "encoder_fields_added": False,
        "mec_weights_used": True,
        "first_morning_endpoint_read": True,
        "roster_counts_disclosed": False,
        "population_inference_permitted": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def _validate_report(report: object) -> None:
    require(type(report) is dict and set(report) == set(_REPORT_KEYS))
    require(report["schema"] == SCHEMA)
    require(type(report["combined_support"]) is bool)
    require(report["status"] == (
        "supported_source_only" if report["combined_support"] else "unsupported_source"))
    for key in (
        "clinical_analysis_performed", "patient_content_emitted", "encoder_fields_added",
        "roster_counts_disclosed", "population_inference_permitted",
    ):
        require(type(report[key]) is bool and report[key] is False)
    require(type(report["first_morning_endpoint_read"]) is bool
            and report["first_morning_endpoint_read"] is True)
    require(type(report["mec_weights_used"]) is bool and report["mec_weights_used"] is True)


def validate_aggregate(report: object) -> None:
    try:
        _validate_report(report)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_report = validate_aggregate


def _uacr(albumin, creatinine) -> tuple[float, bool]:
    albumin = _strict_floor(albumin, ALBUMIN_FLOOR_UG_ML)
    creatinine = _strict_floor(creatinine, CREATININE_FLOOR_MG_DL)
    if not (math.isfinite(albumin) and math.isfinite(creatinine)):
        return math.nan, False
    value = UACR_FACTOR_MG_G * albumin / creatinine
    require(math.isfinite(value) and value > 0)
    return value, True


def _pressure(row: Mapping) -> tuple[float, bool]:
    values = [_number(row[name]) for name in ("BPXSY1", "BPXSY2", "BPXSY3")]
    values = [value for value in values if math.isfinite(value) and value > 0]
    if not values:
        return math.nan, False
    result = float(np.mean(np.asarray(values, dtype=np.float64)))
    require(math.isfinite(result) and result > 0)
    return result, True


def _analysis_rows(d2r, build, demos, smq, ghb, bmx, alb_cr, bpx, roster):
    phys = {} if build is None else {str(int(key)): i for i, key in enumerate(build.seqn)}
    rows = []
    for key, ri in ((str(int(k)), i) for i, k in enumerate(roster["seqn"])):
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

        urine = alb_cr.get(key)
        if urine is None:
            clinic, clinic_ok = math.nan, False
            morning, morning_ok = math.nan, False
        else:
            clinic, clinic_ok = _uacr(urine["URXUMA"], urine["URXUCR"])
            morning, morning_ok = _uacr(urine["URXUMA2"], urine["URXUCR2"])
        ghb_row = ghb.get(key)
        bmi_row = bmx.get(key)
        bpx_row = bpx.get(key)
        hba1c = math.nan if ghb_row is None else _positive(ghb_row["LBXGH"])
        bmi = math.nan if bmi_row is None else _positive(bmi_row["BMXBMI"])
        systolic, systolic_ok = (math.nan, False) if bpx_row is None else _pressure(bpx_row)
        pregnancy = _number(demo["RIDEXPRG"])
        raw_age = _integer(demo["RIDAGEYR"], missing=True)
        raw_sex = _integer(demo["RIAGENDR"], missing=True)
        raw_race = _integer(demo["RIDRETH1"], missing=True)
        cbc_observed = int(np.count_nonzero(observed[:9])) >= 2
        creatinine_index = _FIELD_INDEX["creatinine"]
        serum_creatinine_ok = bool(
            observed[creatinine_index] and math.isfinite(values[creatinine_index])
            and values[creatinine_index] > 0
        )
        serum_creatinine = values[creatinine_index] if serum_creatinine_ok else math.nan
        eligible = bool(
            raw_age is not None and 20 <= raw_age <= 79 and age[3] == 0
            and raw_sex in (1, 2) and raw_race in (1, 2, 3, 4, 5)
            and cbc_observed and clinic_ok and morning_ok
            and math.isfinite(hba1c) and math.isfinite(bmi) and systolic_ok
            and serum_creatinine_ok and pregnancy != 1
            and math.isfinite(roster["weights"][ri]) and roster["weights"][ri] > 0
        )
        rows.append({
            "key": f"F:{key}", "seqn": int(key), "cycle": 0,
            "values": values, "observed": observed, "age": age, "cov": cov,
            "pregnancy": pregnancy, "clinic": clinic, "clinic_observed": clinic_ok,
            "morning": morning, "morning_observed": morning_ok,
            "serum_creatinine": serum_creatinine,
            "serum_creatinine_observed": serum_creatinine_ok,
            "hba1c": hba1c, "hba1c_observed": math.isfinite(hba1c),
            "bmi": bmi, "bmi_observed": math.isfinite(bmi),
            "systolic": systolic, "systolic_observed": systolic_ok,
            "eligible": eligible,
        })
    return rows


def _private_from_tables(tables: Mapping) -> tuple[dict, PrivateFirstMorningSourceD97]:
    require(isinstance(tables, Mapping) and set(tables) == set(ALL_KEYS))
    d2r = _load_d2r()
    indexed = {}
    demos = _index_rows(tables["demo_f"], DEMO_COLUMNS)
    indexed["demo_f"] = demos
    for name in ("cbc_f", "biopro_f", "smq_f", "ghb_f", "bmx_f", "alb_cr_f", "bpx_f"):
        indexed[name] = _index_rows(tables[name], COLUMNS[name], demos)
    for row in demos.values():
        require(_integer(row["SDDSRVYR"], missing=False) == CYCLE_RELEASE["F"])
    rosters = _build_roster(demos)
    build = _build_phys_d2r(
        d2r, demos, indexed["cbc_f"], indexed["biopro_f"], indexed["smq_f"])
    rows = _analysis_rows(
        d2r, build, demos, indexed["smq_f"], indexed["ghb_f"], indexed["bmx_f"],
        indexed["alb_cr_f"], indexed["bpx_f"], rosters)
    roster_keys = tuple(rosters["keys"])
    require(tuple(item["key"] for item in rows) == roster_keys)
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
    cycle = np.zeros(n, dtype=np.int8)
    seqn = np.asarray([item["seqn"] for item in rows], dtype=np.int64)
    cov = {name: np.asarray([item["cov"][name] for item in rows], dtype=np.int8)
           for name in ("female", "race", "education", "pir", "smoking")}
    pregnancy = np.asarray([item["pregnancy"] for item in rows], dtype=np.float64)
    serum_creatinine = np.asarray([item["serum_creatinine"] for item in rows], dtype=np.float64)
    serum_creatinine_observed = np.asarray(
        [item["serum_creatinine_observed"] for item in rows], dtype=bool)
    clinic = np.asarray([item["clinic"] for item in rows], dtype=np.float64)
    clinic_observed = np.asarray([item["clinic_observed"] for item in rows], dtype=bool)
    morning = np.asarray([item["morning"] for item in rows], dtype=np.float64)
    morning_observed = np.asarray([item["morning_observed"] for item in rows], dtype=bool)
    hba1c = np.asarray([item["hba1c"] for item in rows], dtype=np.float64)
    hba1c_observed = np.asarray([item["hba1c_observed"] for item in rows], dtype=bool)
    bmi = np.asarray([item["bmi"] for item in rows], dtype=np.float64)
    bmi_observed = np.asarray([item["bmi_observed"] for item in rows], dtype=bool)
    systolic = np.asarray([item["systolic"] for item in rows], dtype=np.float64)
    systolic_observed = np.asarray([item["systolic_observed"] for item in rows], dtype=bool)
    eligible = np.asarray([item["eligible"] for item in rows], dtype=bool)
    design_index = np.arange(n, dtype=np.int64)
    design_valid = _design_valid(rosters)
    support = bool(design_valid and int(np.count_nonzero(eligible)) >= MIN_ELIGIBLE)
    private = PrivateFirstMorningSourceD97(
        roster_keys, _freeze_rows(indexed), _readonly(seqn, np.int64), _readonly(cycle, np.int8),
        _readonly(values, np.float64), _readonly(observed, bool),
        _readonly(age_value, np.float64), _readonly(age_lower, np.float64), _readonly(age_upper, np.float64),
        _readonly(age_kind, np.int8), _readonly(age_eligible, bool), _readonly(age_years, np.float64),
        _readonly(cov["female"], np.int8), _readonly(cov["race"], np.int8),
        _readonly(cov["education"], np.int8), _readonly(cov["pir"], np.int8), _readonly(cov["smoking"], np.int8),
        _readonly(pregnancy, np.float64), _readonly(serum_creatinine, np.float64),
        _readonly(serum_creatinine_observed, bool), _readonly(clinic, np.float64),
        _readonly(clinic_observed, bool),
        _readonly(morning, np.float64), _readonly(morning_observed, bool),
        _readonly(morning, np.float64), _readonly(morning_observed, bool),
        _readonly(hba1c, np.float64), _readonly(hba1c_observed, bool),
        _readonly(bmi, np.float64), _readonly(bmi_observed, bool),
        _readonly(systolic, np.float64), _readonly(systolic_observed, bool),
        _readonly(rosters["weights"], np.float64), _readonly(eligible, bool), _readonly(design_index, np.int64),
        roster_keys, _readonly(rosters["seqn"], np.int64), _readonly(rosters["cycle"], np.int8),
        _readonly(rosters["weights"], np.float64), _readonly(rosters["stratum"], np.int64),
        _readonly(rosters["psu"], np.int64), bool(design_valid), True, False, support)
    return _report(support), private


def project_tables(tables: Mapping):
    """Project caller-owned F rows without opening a source file."""
    try:
        return _private_from_tables(tables)
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_tables
build = project_tables
qualify_sources = project_tables


def aggregate_support(value: PrivateFirstMorningSourceD97 | Mapping) -> dict:
    try:
        result = _report(value.combined_support) if isinstance(value, PrivateFirstMorningSourceD97) else dict(value)
        _validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateFirstMorningSourceD97) -> Mapping[str, object]:
    """Expose read-only arrays for the later state and effect bridge."""
    require(type(value) is PrivateFirstMorningSourceD97)
    fraction = (
        np.mean(value.observed21[:, _RETAINED], axis=1)
        if len(value.observed21) else np.empty(0, dtype=np.float64)
    )
    return MappingProxyType({
        "seqn": value.seqn,
        "cycle": value.cycle,
        "cycle_index": value.cycle,
        "eligible": value.eligible,
        "clinic_uacr_mg_g": value.clinic_uacr_mg_g,
        "clinic_uacr": value.clinic_uacr_mg_g,
        "clinic_uacr_observed": value.clinic_uacr_observed,
        "first_morning_uacr_mg_g": value.first_morning_uacr_mg_g,
        "first_morning_uacr": value.first_morning_uacr_mg_g,
        "first_morning_uacr_observed": value.first_morning_uacr_observed,
        "morning_uacr_mg_g": value.morning_uacr_mg_g,
        "morning_uacr": value.morning_uacr_mg_g,
        "morning_uacr_observed": value.morning_uacr_observed,
        "hba1c_percent": value.hba1c_percent,
        "hba1c": value.hba1c_percent,
        "hba1c_observed": value.hba1c_observed,
        "bmi_kg_m2": value.bmi_kg_m2,
        "bmi": value.bmi_kg_m2,
        "bmi_observed": value.bmi_observed,
        "serum_creatinine_mg_dl": value.serum_creatinine_mg_dl,
        "creatinine_mg_dl": value.serum_creatinine_mg_dl,
        "creatinine": value.serum_creatinine_mg_dl,
        "serum_creatinine_observed": value.serum_creatinine_observed,
        "creatinine_observed": value.serum_creatinine_observed,
        "systolic_mmhg": value.systolic_mmhg,
        "systolic_bp_mmhg": value.systolic_mmhg,
        "mean_sbp_mm_hg": value.systolic_mmhg,
        "mean_sbp_mmhg": value.systolic_mmhg,
        "systolic_observed": value.systolic_observed,
        "age_value": value.age_value,
        "age_lower": value.age_lower,
        "age_upper": value.age_upper,
        "age_kind": value.age_kind,
        "age_eligible": value.age_eligible,
        "age_years": value.age_years,
        "female": value.female,
        "race": value.race,
        "education": value.education,
        "pir": value.pir,
        "smoking": value.smoking,
        "pregnancy": value.pregnancy,
        "pregnancy_code": value.pregnancy,
        "values21": value.values21,
        "observed21": value.observed21,
        "observed_fraction19": _readonly(fraction, np.float64),
        "weight": value.weight,
        "weights": value.weight,
        "source_weight": value.weight,
        "design_index": value.design_index,
        "roster_keys": value.roster_keys,
        "roster_seqn": value.roster_seqn,
        "roster_cycle": value.roster_cycle,
        "roster_weight": value.roster_weight,
        "roster_weights": value.roster_weight,
        "roster_stratum": value.roster_stratum,
        "roster_psu": value.roster_psu,
        "source_supported": _readonly_scalar(value.source_supported, bool),
        "combined_support": value.combined_support,
        "source_complete": value.source_complete,
        "unresolved": value.unresolved,
    })


# Aliases used by the runners.
DEMO_F_COLUMNS = DEMO_COLUMNS
CBC_F_COLUMNS = CBC_COLUMNS
BIOPRO_F_COLUMNS = BIOPRO_COLUMNS
SMQ_F_COLUMNS = SMQ_COLUMNS
GHB_F_COLUMNS = GHB_COLUMNS
BMX_F_COLUMNS = BMX_COLUMNS
ALB_CR_F_COLUMNS = ALB_CR_COLUMNS
BPX_F_COLUMNS = BPX_COLUMNS
