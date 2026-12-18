"""D95 cystatin C source projection.

The caller supplies fully projected NHANES rows.  This module performs no file
I/O, model inference, axis reconstruction or effect calculation.  It keeps the
complete positive cystatin-weight roster separate from the eligible analysis
domain, and its report holds only a single source-support Boolean.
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


ERROR = "bran_cystatin_source_d95_invalid"
SCHEMA = "bran-cystatin-source-d95-v1"
CYCLES = ("A", "B")
CYCLE_INDEX = {"A": 0, "B": 1}
CYCLE_RELEASE = {"A": 1, "B": 2}
CYCLE_LABELS = ("1999-2000", "2001-2002")
MIN_CYCLE_PEOPLE = 200
MAX_ROWS_PER_TABLE = 2_000_000
MAX_CYCLE_FRAME = 25_000

DEMO_COLUMNS = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
    "INDFMPIR", "WTMEC2YR", "WTMEC4YR", "SDMVPSU", "SDMVSTRA", "RIDEXPRG",
)
CBC_CODES = (
    "LBXHCT", "LBXHGB", "LBXMCHSI", "LBXMC", "LBXMCVSI", "LBXPLTSI",
    "LBXRBCSI", "LBXRDW", "LBXWBCSI",
)
CBC_COLUMNS = ("SEQN",) + CBC_CODES
BIO_COLUMNS = {
    "A": ("SEQN", "LBXSAL", "LBXSTB", "LBXSBU", "LBXSC3SI", "LBXSCLSI",
          "LBXSCR", "LBXSGL", "LBXSKSI", "LBXSTP", "LBXSNASI"),
    "B": ("SEQN", "LBXSAL", "LBDSTB", "LBXSBU", "LBXSC3SI", "LBXSCLSI",
          "LBDSCR", "LBXSGL", "LBXSKSI", "LBXSTP", "LBXSNASI"),
}
SMQ_COLUMNS = ("SEQN", "SMQ020", "SMQ040")
CYSTATIN_COLUMNS = ("SEQN", "SSCYPC", "WTSCY4YR")
BMI_COLUMNS = ("SEQN", "BMXBMI")
CYSTATIN_FIELDS = ("SSCYPC", "WTSCY4YR")
BMI_FIELDS = ("BMXBMI",)

OLD_KEYS = tuple(
    f"{kind}_{cycle.lower()}"
    for cycle in CYCLES
    for kind in ("demo", "cbc", "biopro", "smq")
)
NEW_KEYS = tuple(
    f"{kind}_{cycle.lower()}"
    for cycle in CYCLES
    for kind in ("sscyst", "bmx")
)
ALL_KEYS = OLD_KEYS + NEW_KEYS
SOURCE_TABLES = ALL_KEYS
COLUMNS = MappingProxyType({
    **{f"demo_{cycle.lower()}": DEMO_COLUMNS for cycle in CYCLES},
    **{f"cbc_{cycle.lower()}": CBC_COLUMNS for cycle in CYCLES},
    **{f"biopro_{cycle.lower()}": BIO_COLUMNS[cycle] for cycle in CYCLES},
    **{f"smq_{cycle.lower()}": SMQ_COLUMNS for cycle in CYCLES},
    **{f"sscyst_{cycle.lower()}": CYSTATIN_COLUMNS for cycle in CYCLES},
    **{f"bmx_{cycle.lower()}": BMI_COLUMNS for cycle in CYCLES},
})
SOURCE_COLUMNS = COLUMNS
SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA,
    "cycles": list(CYCLES),
    "columns": {name: list(columns) for name, columns in COLUMNS.items()},
    "cystatin_units": "mg/L",
    "bmi_units": "kg/m2",
    "weight": "WTSCY4YR",
    "encoder_fields": list(FIELDS),
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

_FIELD_INDEX = {name: i for i, name in enumerate(FIELDS)}
_CBC_FIELD_NAMES = (
    "hematocrit", "hemoglobin", "mch", "mchc", "mcv", "platelets",
    "rbc", "rdw", "wbc",
)
_CBC_COUNT = len(_CBC_FIELD_NAMES)


def require(condition: bool, code: str = ERROR) -> None:
    if not condition:
        raise ValueError(code) from None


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


def _index_rows(rows: Iterable[Mapping], columns: tuple[str, ...], demo_keys=None) -> dict[str, Mapping]:
    require(not isinstance(rows, (str, bytes)))
    result = {}
    consumed = 0
    try:
        for row in rows:
            consumed += 1
            require(consumed <= MAX_ROWS_PER_TABLE)
            require(isinstance(row, Mapping) and set(row) == set(columns))
            key = nhanes_numeric_key(row["SEQN"])
            for column in columns[1:]:
                _number(row[column])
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


def _load_dr99():
    root = Path(__file__).resolve().parent
    directory = root / "BRAN_NATMED_PHASE2_2026-10-05" / "death_replication_9904"
    require(directory.is_dir())
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    try:
        import dr99_nhanes
    except Exception:
        raise ValueError(ERROR) from None
    return dr99_nhanes


def _age_context(dr99, demo: Mapping, smq: Mapping | None):
    age = dr99.N.encode_typed_age(dr99.decode_age_1999_2006(demo["RIDAGEYR"]))
    try:
        female = dr99.N.code_sex(demo["RIAGENDR"])
    except Exception:
        female = -1
    try:
        race = dr99.N.code_race(demo["RIDRETH1"])
    except Exception:
        race = -1
    covariates = {
        "female": female,
        "race": race,
        "education": dr99.N.code_education(demo["DMDEDUC2"]),
        "pir": dr99.N.code_pir(demo["INDFMPIR"]),
        "smoking": dr99.N.code_smoking(
            None if smq is None else smq["SMQ020"],
            None if smq is None else smq["SMQ040"],
        ),
    }
    return age, covariates


def _age_arrays(age):
    value, lower, upper, kind, eligible = age
    return float(value), float(lower), float(upper), int(kind), bool(eligible)


def _freeze_scalar(value):
    if value is None:
        return ("missing",)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, Real):
        number = float(value)
        return ("nan",) if math.isnan(number) else ("number", number)
    return ("text", type(value).__name__, str(value))


def _freeze_rows(indexed: Mapping[str, Mapping[str, Mapping]]) -> tuple:
    frozen = []
    for name in ALL_KEYS:
        columns = COLUMNS[name]
        rows = indexed[name]
        frozen.append((name, tuple(
            (key, tuple(_freeze_scalar(row[column]) for column in columns))
            for key, row in rows.items()
        )))
    return tuple(frozen)


def _row_value(row: Mapping, column: str, *, positive=False, nonnegative=False) -> float:
    value = _number(row[column])
    if not math.isfinite(value):
        return math.nan
    if positive and value <= 0:
        return math.nan
    if nonnegative and value < 0:
        return math.nan
    return value


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCystatinSourceD95:
    """Private source arrays for D95.

    The object cannot be serialized. Its fields are used only in the local
    handoff from the source code to the state code.
    """

    person_keys: tuple[str, ...]
    source_rows: tuple
    seqn: np.ndarray
    cycle: np.ndarray
    values21: np.ndarray
    observed21: np.ndarray
    calibration: np.ndarray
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
    bmi_kg_m2: np.ndarray
    bmi_observed: np.ndarray
    cystatin_mg_l: np.ndarray
    cystatin_observed: np.ndarray
    weight: np.ndarray
    eligible: np.ndarray
    design_index: np.ndarray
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

    @property
    def weights(self):
        return self.weight

    @property
    def source_supported(self):
        return self.combined_support

    def __repr__(self):
        return "<PrivateD95CystatinSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _array_equal(left, right) -> bool:
    if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
        return False
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes(order="C") == right.tobytes(order="C")


def private_equal(left, right) -> bool:
    if type(left) is not PrivateCystatinSourceD95 or type(right) is not PrivateCystatinSourceD95:
        return False
    for item in fields(PrivateCystatinSourceD95):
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
        "six_year_weights_used": False,
        "cycle_specific_weights_used": False,
        "roster_counts_disclosed": False,
        "population_inference_permitted": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def _validate_report(report: object) -> None:
    require(type(report) is dict and set(report) == set(_REPORT_KEYS))
    require(report["schema"] == SCHEMA)
    require(type(report["combined_support"]) is bool)
    require(report["status"] == ("supported_source_only" if report["combined_support"] else "unsupported_source"))
    for key in (
        "clinical_analysis_performed", "patient_content_emitted", "encoder_fields_added",
        "six_year_weights_used", "cycle_specific_weights_used", "roster_counts_disclosed",
        "population_inference_permitted",
    ):
        require(type(report[key]) is bool and report[key] is False)


def validate_aggregate(report: object) -> None:
    try:
        _validate_report(report)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _build_roster(dr99, cycle: str, demo, cystatin):
    keys, seqn, weights, strata, psus, cystatin_values = [], [], [], [], [], []
    for key, row in cystatin.items():
        weight = _row_value(row, "WTSCY4YR", positive=True)
        if not math.isfinite(weight):
            continue
        demo_row = demo[key]
        stratum = _integer(demo_row["SDMVSTRA"])
        psu = _integer(demo_row["SDMVPSU"])
        require(stratum is not None and stratum > 0 and psu is not None and psu > 0)
        cyst_value = _row_value(row, "SSCYPC")
        keys.append(f"{cycle}:{key}")
        seqn.append(int(key))
        weights.append(weight)
        strata.append(stratum)
        psus.append(psu)
        cystatin_values.append(cyst_value)
    require(len(set(keys)) == len(keys))
    require(len(keys) <= MAX_CYCLE_FRAME)
    return {
        "keys": tuple(keys),
        "seqn": np.asarray(seqn, dtype=np.int64),
        "cycle": np.full(len(keys), CYCLE_INDEX[cycle], dtype=np.int8),
        "weights": np.asarray(weights, dtype=np.float64),
        "stratum": np.asarray(strata, dtype=np.int64),
        "psu": np.asarray(psus, dtype=np.int64),
        "cystatin": np.asarray(cystatin_values, dtype=np.float64),
    }


def _design_valid(cycles):
    cycle_sets = []
    valid = True
    for cycle in CYCLES:
        item = cycles[cycle]
        strata = item["stratum"]
        psu = item["psu"]
        cycle_sets.append(set(int(x) for x in np.unique(strata)))
        for stratum in np.unique(strata):
            valid &= len(np.unique(psu[strata == stratum])) >= 2
    valid &= cycle_sets[0].isdisjoint(cycle_sets[1])
    return bool(valid)


def _analysis_rows(dr99, cycle: str, build, demo, smq, bmi, cystatin):
    phys = {} if build is None else {str(int(key)): i for i, key in enumerate(build.seqn)}
    roster = {str(int(key)): i for i, key in enumerate(cystatin["seqn"])}
    out = []
    for key, ri in roster.items():
        d = demo[key]
        if key in phys:
            i = phys[key]
            age = tuple(np.asarray(part)[i].item() for part in build.age)
            cov = {name: int(np.asarray(values)[i]) for name, values in build.covariates.items()}
            values = np.asarray(build.values21[i], dtype=np.float64)
            observed = np.asarray(build.observed21[i], dtype=bool)
        else:
            age, cov = _age_context(dr99, d, smq.get(key))
            age = _age_arrays(age)
            values = np.full(len(FIELDS), np.nan, dtype=np.float64)
            observed = np.zeros(len(FIELDS), dtype=bool)
        bmi_value = _row_value(bmi[key], "BMXBMI", positive=True) if key in bmi else math.nan
        cyst_value = float(cystatin["cystatin"][ri])
        # The cystatin file is the authoritative source for this row.  A value
        # is observed only when it is finite and positive.
        cyst_observed = bool(math.isfinite(cyst_value) and cyst_value > 0)
        cr = _FIELD_INDEX["creatinine"]
        albumin = _FIELD_INDEX["albumin"]
        wbc = _FIELD_INDEX["wbc"]
        cbc_observed = int(np.count_nonzero(observed[:_CBC_COUNT])) >= 2
        age_value, age_lower, age_upper, age_kind, age_type_ok = age
        raw_age = _integer(d["RIDAGEYR"], missing=True)
        raw_sex = _integer(d["RIAGENDR"], missing=True)
        raw_race = _integer(d["RIDRETH1"], missing=True)
        raw_context_valid = raw_sex in (1, 2) and raw_race in (1, 2, 3, 4, 5)
        domain = bool(
            raw_age is not None and age_type_ok and age_kind == 0 and math.isfinite(age_value) and
            60 <= age_value <= 79 and
            raw_context_valid and cov["female"] in (0, 1) and cov["race"] in (1, 2, 3, 4, 5) and
            cbc_observed and cystatin["weights"][ri] > 0 and cyst_observed and
            observed[cr] and math.isfinite(values[cr]) and values[cr] > 0 and
            observed[albumin] and math.isfinite(values[albumin]) and values[albumin] > 0 and
            observed[wbc] and math.isfinite(values[wbc]) and values[wbc] >= 0 and
            math.isfinite(bmi_value) and bmi_value > 0
        )
        calibration = np.zeros(len(FIELDS), dtype=np.uint8)
        if cycle == "A" and observed[cr]:
            calibration[cr] = 1
        out.append({
            "key": f"{cycle}:{key}", "seqn": int(key), "cycle": CYCLE_INDEX[cycle],
            "values": values, "observed": observed, "calibration": calibration,
            "age": age, "cov": cov, "bmi": bmi_value, "cystatin": cyst_value,
            "cystatin_observed": cyst_observed, "eligible": domain,
        })
    return out


def _private_from_tables(tables: Mapping) -> tuple[dict, PrivateCystatinSourceD95]:
    require(type(tables) is Mapping or isinstance(tables, Mapping))
    require(set(tables) == set(ALL_KEYS))
    dr99 = _load_dr99()
    indexed = {}
    demos = {}
    for cycle in CYCLES:
        suffix = cycle.lower()
        demo = _index_rows(tables[f"demo_{suffix}"], DEMO_COLUMNS)
        require(len(demo) <= MAX_CYCLE_FRAME)
        expected_release = CYCLE_RELEASE[cycle]
        for row in demo.values():
            require(_integer(row["SDDSRVYR"], missing=True) == expected_release,
                    "d95_cycle_release_mismatch")
        demos[cycle] = demo
        demo_keys = set(demo)
        indexed[f"cbc_{suffix}"] = _index_rows(tables[f"cbc_{suffix}"], CBC_COLUMNS, demo_keys)
        indexed[f"biopro_{suffix}"] = _index_rows(tables[f"biopro_{suffix}"], BIO_COLUMNS[cycle], demo_keys)
        indexed[f"smq_{suffix}"] = _index_rows(tables[f"smq_{suffix}"], SMQ_COLUMNS, demo_keys)
        indexed[f"sscyst_{suffix}"] = _index_rows(tables[f"sscyst_{suffix}"], CYSTATIN_COLUMNS, demo_keys)
        indexed[f"bmx_{suffix}"] = _index_rows(tables[f"bmx_{suffix}"], BMI_COLUMNS, demo_keys)
        for name in (f"cbc_{suffix}", f"biopro_{suffix}", f"smq_{suffix}", f"sscyst_{suffix}", f"bmx_{suffix}"):
            require(len(indexed[name]) <= MAX_CYCLE_FRAME)
        indexed[f"demo_{suffix}"] = demos[cycle]

    rosters = {}
    for cycle in CYCLES:
        suffix = cycle.lower()
        rosters[cycle] = _build_roster(dr99, cycle, demos[cycle], indexed[f"sscyst_{suffix}"])

    builds = {}
    for cycle in CYCLES:
        suffix = cycle.lower()
        valid_keys = {
            key for key, row in demos[cycle].items()
            if _integer(row["RIAGENDR"], missing=True) in (1, 2)
            and _integer(row["RIDRETH1"], missing=True) in (1, 2, 3, 4, 5)
        }
        valid_cbc = []
        for key, row in indexed[f"cbc_{suffix}"].items():
            if key not in valid_keys:
                continue
            _values, observed = dr99.N._cbc_values(row)
            if int(observed[:_CBC_COUNT].sum()) >= 2:
                valid_cbc.append(row)
        if valid_cbc:
            builds[cycle] = dr99.build_cycle_9904(
                cycle, demos[cycle].values(), valid_cbc,
                indexed[f"biopro_{suffix}"].values(), indexed[f"smq_{suffix}"].values())
        else:
            builds[cycle] = None
    rows = []
    for cycle in CYCLES:
        suffix = cycle.lower()
        rows.extend(_analysis_rows(
            dr99, cycle, builds[cycle], demos[cycle], indexed[f"smq_{suffix}"],
            indexed[f"bmx_{suffix}"], rosters[cycle]))
    require(rows or all(len(rosters[c]["keys"]) == 0 for c in CYCLES))
    design_valid = _design_valid(rosters)
    # The analysis rows are already in roster order.  Build all arrays from
    # that order and use a direct roster index for survey variance insertion.
    all_roster_keys = tuple(k for c in CYCLES for k in rosters[c]["keys"])
    require(tuple(item["key"] for item in rows) == all_roster_keys)
    n = len(rows)
    values = np.stack([item["values"] for item in rows]) if n else np.empty((0, len(FIELDS)))
    observed = np.stack([item["observed"] for item in rows]) if n else np.empty((0, len(FIELDS)), bool)
    calibration = np.stack([item["calibration"] for item in rows]) if n else np.empty((0, len(FIELDS)), np.uint8)
    age = [item["age"] for item in rows]
    age_value = np.asarray([x[0] for x in age], dtype=np.float64)
    age_lower = np.asarray([x[1] for x in age], dtype=np.float64)
    age_upper = np.asarray([x[2] for x in age], dtype=np.float64)
    age_kind = np.asarray([x[3] for x in age], dtype=np.int8)
    age_eligible = np.asarray([x[4] for x in age], dtype=bool)
    age_years = np.where(age_kind == 0, age_value, np.nan)
    cycle = np.asarray([item["cycle"] for item in rows], dtype=np.int8)
    seqn = np.asarray([item["seqn"] for item in rows], dtype=np.int64)
    cov = {name: np.asarray([item["cov"][name] for item in rows], dtype=np.int8)
           for name in ("female", "race", "education", "pir", "smoking")}
    bmi = np.asarray([item["bmi"] for item in rows], dtype=np.float64)
    cystatin = np.asarray([item["cystatin"] for item in rows], dtype=np.float64)
    cyst_observed = np.asarray([item["cystatin_observed"] for item in rows], dtype=bool)
    eligible = np.asarray([item["eligible"] for item in rows], dtype=bool)
    roster_seqn = np.concatenate([rosters[c]["seqn"] for c in CYCLES])
    roster_cycle = np.concatenate([rosters[c]["cycle"] for c in CYCLES])
    roster_weights = np.concatenate([rosters[c]["weights"] for c in CYCLES])
    roster_stratum = np.concatenate([rosters[c]["stratum"] for c in CYCLES])
    roster_psu = np.concatenate([rosters[c]["psu"] for c in CYCLES])
    design_index = np.arange(n, dtype=np.int64)
    support = bool(
        design_valid and all(int(np.count_nonzero(eligible & (cycle == CYCLE_INDEX[c]))) >= MIN_CYCLE_PEOPLE
                             for c in CYCLES)
    )
    private = PrivateCystatinSourceD95(
        tuple(all_roster_keys), _freeze_rows(indexed), _readonly(seqn, np.int64), _readonly(cycle, np.int8),
        _readonly(values, np.float64), _readonly(observed, bool), _readonly(calibration, np.uint8),
        _readonly(age_value, np.float64), _readonly(age_lower, np.float64),
        _readonly(age_upper, np.float64), _readonly(age_kind, np.int8), _readonly(age_eligible, bool),
        _readonly(age_years, np.float64), _readonly(cov["female"], np.int8), _readonly(cov["race"], np.int8),
        _readonly(cov["education"], np.int8), _readonly(cov["pir"], np.int8), _readonly(cov["smoking"], np.int8),
        _readonly(bmi, np.float64), _readonly(np.isfinite(bmi), bool),
        _readonly(cystatin, np.float64), _readonly(cyst_observed, bool),
        _readonly(roster_weights, np.float64), _readonly(eligible, bool), _readonly(design_index, np.int64),
        all_roster_keys, _readonly(roster_seqn, np.int64), _readonly(roster_cycle, np.int8),
        _readonly(roster_weights, np.float64), _readonly(roster_stratum, np.int64), _readonly(roster_psu, np.int64),
        bool(design_valid), True, False, support)
    return _report(support), private


def project_tables(tables: Mapping):
    """Project exact synthetic or caller-owned rows without opening sources."""
    try:
        return _private_from_tables(tables)
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_tables
_project_tables = project_tables


def aggregate_support(value: PrivateCystatinSourceD95 | Mapping) -> dict:
    try:
        if isinstance(value, PrivateCystatinSourceD95):
            result = _report(value.combined_support)
        else:
            result = dict(value)
        _validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_report = validate_aggregate


def effect_arrays(value: PrivateCystatinSourceD95) -> Mapping[str, object]:
    """Return a private field mapping for the downstream state and effect code."""
    require(type(value) is PrivateCystatinSourceD95)
    retained = np.asarray([name not in ("alt_got", "ast_got") for name in FIELDS], dtype=bool)
    fraction_values = (
        np.mean(value.observed21[:, retained], axis=1)
        if len(value.observed21) else np.empty(0, dtype=np.float64)
    )
    fraction = _readonly(fraction_values, np.float64)
    cr = _readonly(value.values21[:, _FIELD_INDEX["creatinine"]], np.float64)
    albumin = _readonly(value.values21[:, _FIELD_INDEX["albumin"]], np.float64)
    wbc = _readonly(value.values21[:, _FIELD_INDEX["wbc"]], np.float64)
    return MappingProxyType({
        "seqn": value.seqn,
        "cycle": value.cycle,
        "eligible": value.eligible,
        "cystatin_mg_l": value.cystatin_mg_l,
        "cystatin": value.cystatin_mg_l,
        "cystatin_observed": value.cystatin_observed,
        "age_years": value.age_years,
        "age_value": value.age_value,
        "age_lower": value.age_lower,
        "age_upper": value.age_upper,
        "age_kind": value.age_kind,
        "age_eligible": value.age_eligible,
        "female": value.female,
        "race": value.race,
        "education": value.education,
        "pir": value.pir,
        "smoking": value.smoking,
        "bmi_kg_m2": value.bmi_kg_m2,
        "bmi": value.bmi_kg_m2,
        "bmi_observed": value.bmi_observed,
        "values21": value.values21,
        "observed21": value.observed21,
        "creatinine_mg_dl": cr,
        "albumin_g_dl": albumin,
        "wbc_1000_ul": wbc,
        "observed_fraction19": fraction,
        "weight": value.weight,
        "weights": value.weight,
        "design_index": value.design_index,
        "roster_keys": value.roster_keys,
        "roster_seqn": value.roster_seqn,
        "roster_cycle": value.roster_cycle,
        "roster_weight": value.roster_weights,
        "roster_weights": value.roster_weights,
        "roster_stratum": value.roster_stratum,
        "roster_psu": value.roster_psu,
        "source_supported": _readonly_scalar(value.source_supported, bool),
        "combined_support": value.combined_support,
        "source_complete": value.source_complete,
        "unresolved": value.unresolved,
    })
