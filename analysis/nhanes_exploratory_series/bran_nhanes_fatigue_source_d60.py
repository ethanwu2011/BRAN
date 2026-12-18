"""NHANES F (2009 to 2010) fatigue source projection for D60.

The caller holds the source lock. This module never fits or scores a model. The
hashes of five official local files are checked before any participant row is
projected.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np

from bran_clinical_semantics_v1 import (
    CANONICAL_UNITS as CBC_UNITS, NHANES_CBC_CODES, canonicalize_cbc,
)
from bran_clinical_chemistry_semantics_v1 import (
    CANONICAL_UNITS as CHEMISTRY_UNITS, CHEMISTRY_FIELDS,
)
from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
import bran_nhanes_fatigue_source_d50 as prior
import bran_nhanes_fatigue_source_d50_v2 as corrected


ERROR = "bran_nhanes_fatigue_source_d60_invalid"
SCHEMA = "bran-nhanes-fatigue-source-d60-v1"
CYCLE = "F"
RELEASE_CODE = 6
KINDS = ("demo", "cbc", "biopro", "dpq", "bmx")
ALL_KEYS = tuple(kind + "_f" for kind in KINDS)
DPQ_ITEMS = prior.DPQ_ITEMS
TARGET = prior.TARGET
COMPANION = prior.COMPANION
HEMOGLOBIN_INDEX = FIELDS.index("hemoglobin")
MAX_ROWS = prior.MAX_ROWS
F_BIOPRO_CODEBOOK_URL = (
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BIOPRO_F.htm"
)
F_CBC_SOURCE_UNITS = MappingProxyType({
    "LBXHCT": "percent", "LBXHGB": "g/dL", "LBXMCHSI": "pg",
    "LBXMC": "g/dL", "LBXMCVSI": "fL", "LBXPLTSI": "1000 cells/uL",
    "LBXRBCSI": "million cells/uL", "LBXRDW": "percent",
    "LBXWBCSI": "1000 cells/uL",
})
F_BIOPRO_RULES = MappingProxyType({
    "albumin": ("LBXSAL", "g/dL", 1.0),
    "alt_got": ("LBXSATSI", "U/L", None),
    "ast_got": ("LBXSASSI", "U/L", None),
    "bilirubin_total": ("LBXSTB", "mg/dL", 1.0),
    "bun": ("LBXSBU", "mg/dL", 1.0),
    "carbon_dioxide_total": ("LBXSC3SI", "mmol/L", 1.0),
    "chloride": ("LBXSCLSI", "mmol/L", 1.0),
    "creatinine": ("LBXSCR", "mg/dL", 1.0),
    "glucose": ("LBXSGL", "mg/dL", 1.0),
    "potassium": ("LBXSKSI", "mmol/L", 1.0),
    "protein_total": ("LBXSTP", "g/dL", 1.0),
    "sodium": ("LBXSNASI", "mmol/L", 1.0),
})
assert tuple(F_BIOPRO_RULES) == tuple(CHEMISTRY_FIELDS)
assert tuple(F_CBC_SOURCE_UNITS) == tuple(NHANES_CBC_CODES)
assert len(FIELDS) == len(NHANES_CBC_CODES) + len(F_BIOPRO_RULES)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    require(isinstance(path, Path) and path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _columns(kind: str) -> tuple[str, ...]:
    require(kind in KINDS)
    if kind == "demo":
        return ("SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "WTMEC2YR",
                "SDMVSTRA", "SDMVPSU")
    if kind == "cbc":
        return ("SEQN", *NHANES_CBC_CODES)
    if kind == "biopro":
        return ("SEQN", *(rule[0] for rule in F_BIOPRO_RULES.values()))
    if kind == "dpq":
        return ("SEQN", *DPQ_ITEMS)
    return ("SEQN", "BMXBMI")


def _header_columns(path: Path) -> tuple[str, ...]:
    try:
        with HeaderOnlyXportReader(path) as reader:
            columns = tuple(reader.columns)
        require(columns and len(set(columns)) == len(columns)
                and all(type(name) is str for name in columns))
        return columns
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class SourceMetadata:
    paths: dict[str, Path]
    sha256: dict[str, str]
    required_columns: dict[str, tuple[str, ...]]
    parser_binding: dict[str, str]

    def __repr__(self):
        return "<D60SourceMetadata withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def source_metadata(paths: dict[str, Path | str]) -> SourceMetadata:
    """Bind five F files, their allowed headers and the exact-zero decoder."""
    try:
        require(type(paths) is dict and set(paths) == set(ALL_KEYS))
        parser = corrected.parser_binding()
        bound_paths = {}
        pins = {}
        columns = {}
        for kind in KINDS:
            name = kind + "_f"
            path = Path(paths[name])
            require(path.name == kind.upper() + "_F.XPT")
            pins[name] = _sha(path)
            required = _columns(kind)
            require(set(required).issubset(_header_columns(path)))
            bound_paths[name] = path
            columns[name] = required
        return SourceMetadata(bound_paths, pins, columns, parser)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def metadata_binding(metadata: SourceMetadata) -> dict:
    require(type(metadata) is SourceMetadata
            and set(metadata.paths) == set(metadata.sha256) ==
                set(metadata.required_columns) == set(ALL_KEYS)
            and all(prior._hex(value) for value in metadata.sha256.values())
            and all(metadata.required_columns[kind + "_f"] == _columns(kind)
                    for kind in KINDS)
            and metadata.parser_binding == corrected.parser_binding())
    return {
        "schema": SCHEMA + "-binding",
        "cycle": CYCLE,
        "survey_years": "2009-2010",
        "release_code": RELEASE_CODE,
        "source_sha256": dict(metadata.sha256),
        "required_columns": {name: list(value) for name, value in
                             metadata.required_columns.items()},
        "parser_binding": dict(metadata.parser_binding),
        "biopro_codebook_url": F_BIOPRO_CODEBOOK_URL,
        "cbc_source_rules": {code: {"field": field,
                                    "source_unit": F_CBC_SOURCE_UNITS[code],
                                    "canonical_unit": CBC_UNITS[field]}
                             for code, field in NHANES_CBC_CODES.items()},
        "chemistry_source_rules": {field: {"column": rule[0],
                                            "source_unit": rule[1],
                                            "canonical_unit": CHEMISTRY_UNITS[field],
                                            "multiplier": rule[2]}
                                   for field, rule in F_BIOPRO_RULES.items()},
        "alt_ast_deferred": True,
        "creatinine_rule": "released_LBXSCR_mg_per_dL_no_additional_correction",
        "age_topcode": 80,
        "weight": "WTMEC2YR",
        "design_variables": ["SDMVSTRA", "SDMVPSU"],
        "patient_rows_read": False,
        "model_or_effect_fitted": False,
    }


def _authenticate_metadata(metadata: SourceMetadata) -> None:
    metadata_binding(metadata)
    for kind in KINDS:
        name = kind + "_f"
        require(metadata.paths[name].name == kind.upper() + "_F.XPT"
                and _sha(metadata.paths[name]) == metadata.sha256[name]
                and set(_columns(kind)).issubset(
                    _header_columns(metadata.paths[name])))


def _number(value: object) -> float:
    return prior._number(value)


def _age(value: object) -> tuple[float, float, float, int]:
    number = _number(value)
    if not math.isfinite(number) or not number.is_integer() or not 0 <= number <= 80:
        return math.nan, math.nan, math.nan, 3
    if number == 80:
        return math.nan, 80.0, math.inf, 2
    return number, number, number + 1.0, 0


def _chemistry(field: str, value: object) -> tuple[float, bool]:
    require(field in F_BIOPRO_RULES)
    _, _, multiplier = F_BIOPRO_RULES[field]
    if multiplier is None:
        return math.nan, False
    number = _number(value)
    converted = number * multiplier
    if not math.isfinite(number) or number < 0 or not math.isfinite(converted):
        return math.nan, False
    return converted, True


def _readonly(value, dtype=None) -> np.ndarray:
    return prior._readonly(value, dtype)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFatigueSourceF:
    person_keys: tuple[str, ...]
    field_names: tuple[str, ...]
    cycle_label: str
    source_release_code: int
    values: np.ndarray
    observed: np.ndarray
    calibration: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    target: np.ndarray
    companion: np.ndarray
    hemoglobin: np.ndarray
    bmi: np.ndarray
    age_bound: np.ndarray
    age_censored: np.ndarray
    sex: np.ndarray
    weights: np.ndarray
    source_observed_fraction: np.ndarray
    domain: np.ndarray
    design_index: np.ndarray
    roster_keys: tuple[str, ...]
    roster_weights: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    design_f_valid: bool

    def __repr__(self):
        return "<PrivateD60FatigueSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _component(rows, demo_keys: set[str], required: tuple[str, ...]) -> dict:
    return prior._component(rows, demo_keys, required)


def _project_tables(tables: dict[str, list[dict]]) -> PrivateFatigueSourceF:
    """F-only CBC-anchored join with the original D50 eligibility rule."""
    try:
        require(type(tables) is dict and set(tables) == set(ALL_KEYS))
        require(all(type(tables[name]) is list for name in ALL_KEYS))
        demo_map = {}
        roster = []
        roster_map = {}
        psus_by_stratum = {}
        all_design_valid = True
        for row in tables["demo_f"]:
            require(type(row) is dict and set(row) == set(_columns("demo")))
            key = nhanes_numeric_key(row["SEQN"])
            require(key not in demo_map
                    and nhanes_numeric_key(row["SDDSRVYR"]) == str(RELEASE_CODE))
            demo_map[key] = row
            weight = prior._positive(row["WTMEC2YR"])
            if math.isfinite(weight):
                stratum = prior._code(row["SDMVSTRA"])
                psu = prior._code(row["SDMVPSU"])
                if not stratum or not psu:
                    all_design_valid = False
                else:
                    psus_by_stratum.setdefault(stratum, set()).add(psu)
                roster_map[key] = len(roster)
                roster.append(("F:" + key, weight, stratum, psu))
        design_valid = (all_design_valid and bool(psus_by_stratum)
                        and all(len(psus) >= 2 for psus in
                                psus_by_stratum.values()))
        cbc_map = _component(tables["cbc_f"], set(demo_map), _columns("cbc"))
        chem_map = _component(tables["biopro_f"], set(demo_map), _columns("biopro"))
        dpq_map = _component(tables["dpq_f"], set(demo_map), _columns("dpq"))
        bmx_map = _component(tables["bmx_f"], set(demo_map), _columns("bmx"))
        records = []
        for key, cbc in cbc_map.items():
            values = np.full(len(FIELDS), np.nan, np.float64)
            observed = np.zeros(len(FIELDS), bool)
            calibration = np.zeros(len(FIELDS), np.uint8)
            for code, field in NHANES_CBC_CODES.items():
                item = canonicalize_cbc(field, cbc[code], F_CBC_SOURCE_UNITS[code],
                                        provenance=1)
                if item.observed and item.value > 0:
                    j = FIELDS.index(field)
                    values[j], observed[j] = item.value, True
            if observed[:len(NHANES_CBC_CODES)].sum() < 2:
                continue
            if key in chem_map:
                chemistry = chem_map[key]
                for field, (column, _unit, _factor) in F_BIOPRO_RULES.items():
                    value, accepted = _chemistry(field, chemistry[column])
                    if accepted:
                        j = FIELDS.index(field)
                        values[j], observed[j] = value, True
            demo = demo_map[key]
            age_value, age_lower, age_upper, age_kind = _age(demo["RIDAGEYR"])
            sex = prior._code(demo["RIAGENDR"])
            weight = prior._positive(demo["WTMEC2YR"])
            stratum = prior._code(demo["SDMVSTRA"])
            psu = prior._code(demo["SDMVPSU"])
            bmi = (prior._positive(bmx_map[key]["BMXBMI"])
                   if key in bmx_map else math.nan)
            answers = (tuple(prior._dpq_score(dpq_map[key][item]) for item in
                             DPQ_ITEMS) if key in dpq_map else ())
            complete = bool(answers) and all(math.isfinite(value) for value in answers)
            hb = float(values[HEMOGLOBIN_INDEX]) if observed[HEMOGLOBIN_INDEX] else math.nan
            eligible = (math.isfinite(age_lower) and age_lower >= 18
                        and complete and math.isfinite(hb) and hb > 0
                        and math.isfinite(bmi) and sex in (1, 2)
                        and math.isfinite(weight) and stratum > 0 and psu > 0)
            target = answers[3] if eligible else math.nan
            companion = (sum(answers[j] for j in (0, 1, 2, 4, 5, 6, 7, 8))
                         if eligible else math.nan)
            records.append((key, values, observed, calibration, age_value,
                            age_lower, age_upper, age_kind, target, companion,
                            hb, bmi, sex, weight, eligible,
                            roster_map[key] if eligible else -1))
        require(records)
        keys = tuple("F:" + row[0] for row in records)
        require(len(keys) == len(set(keys)))
        values = np.stack([row[1] for row in records])
        observed = np.stack([row[2] for row in records])
        calibration = np.stack([row[3] for row in records])
        require(values.shape == observed.shape == calibration.shape
                and values.shape[1] == len(FIELDS)
                and np.all(observed.sum(axis=1) >= 2)
                and np.all(observed[:, :len(NHANES_CBC_CODES)].sum(axis=1) >= 2)
                and np.all(np.isfinite(values[observed]))
                and np.all(np.isnan(values[~observed])))
        age_value = np.asarray([row[4] for row in records], np.float64)
        age_lower = np.asarray([row[5] for row in records], np.float64)
        age_upper = np.asarray([row[6] for row in records], np.float64)
        age_kind = np.asarray([row[7] for row in records], np.uint8)
        target = np.asarray([row[8] for row in records], np.float64)
        companion = np.asarray([row[9] for row in records], np.float64)
        hemoglobin = np.asarray([row[10] for row in records], np.float64)
        bmi = np.asarray([row[11] for row in records], np.float64)
        sex = np.asarray([row[12] for row in records], np.int8)
        weights = np.asarray([row[13] for row in records], np.float64)
        domain = np.asarray([row[14] for row in records], bool)
        design_index = np.asarray([row[15] for row in records], np.int64)
        require(np.isnan(target[~domain]).all()
                and np.isnan(companion[~domain]).all()
                and np.all((target[domain] >= 0) & (target[domain] <= 3))
                and np.all((companion[domain] >= 0) & (companion[domain] <= 24))
                and np.all(design_index[~domain] == -1))
        roster_keys = tuple(row[0] for row in roster)
        require(all(roster_keys[int(index)] == key for index, key in
                    zip(design_index[domain], np.asarray(keys, object)[domain])))
        return PrivateFatigueSourceF(
            keys, tuple(FIELDS), CYCLE, RELEASE_CODE,
            _readonly(values), _readonly(observed), _readonly(calibration),
            _readonly(age_value), _readonly(age_lower), _readonly(age_upper),
            _readonly(age_kind), _readonly(target), _readonly(companion),
            _readonly(hemoglobin), _readonly(bmi), _readonly(age_lower),
            _readonly(age_kind == 2), _readonly(sex), _readonly(weights),
            _readonly(observed.mean(axis=1), np.float64), _readonly(domain),
            _readonly(design_index), roster_keys,
            _readonly([row[1] for row in roster], np.float64),
            _readonly([row[2] for row in roster], np.int64),
            _readonly([row[3] for row in roster], np.int64), bool(design_valid))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def project(metadata: SourceMetadata, positional: bool = False) -> PrivateFatigueSourceF:
    """Project F only through the previously validated exact-zero reader."""
    try:
        require(type(positional) is bool)
        _authenticate_metadata(metadata)
        tables = {}
        for kind in KINDS:
            name = kind + "_f"
            tables[name] = corrected._read_corrected_table(
                metadata.paths[name], _columns(kind), positional)
        result = _project_tables(tables)
        _authenticate_metadata(metadata)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left: PrivateFatigueSourceF,
                  right: PrivateFatigueSourceF) -> bool:
    try:
        require(type(left) is type(right) is PrivateFatigueSourceF)
        for field in fields(PrivateFatigueSourceF):
            a, b = getattr(left, field.name), getattr(right, field.name)
            if type(a) is np.ndarray:
                require(type(b) is np.ndarray and a.shape == b.shape
                        and a.dtype == b.dtype
                        and np.array_equal(a, b, equal_nan=True))
            else:
                require(type(a) is type(b) and a == b)
        return True
    except Exception:
        return False


def aggregate_support(value: PrivateFatigueSourceF) -> dict:
    """Release only F source support and coarse twenty-person lower bounds."""
    require(type(value) is PrivateFatigueSourceF)
    eligible = int(np.count_nonzero(value.domain))
    roster = len(value.roster_keys)
    result = {
        "schema": SCHEMA,
        "cycle": CYCLE,
        "status": ("supported_source_only" if eligible >= 200 and
                   value.design_f_valid else "unsupported_source_support"),
        "eligible_F_floor20": prior._floor20(eligible),
        "complete_positive_MEC_F_roster_floor20": prior._floor20(roster),
        "F_at_least_200": eligible >= 200,
        "F_every_stratum_at_least_two_PSUs": value.design_f_valid,
        "source_rows_or_identifiers_emitted": False,
        "symptom_level_small_cells_emitted": False,
        "models_or_states_fitted": False,
        "population_inference_permitted": False,
    }
    validate_aggregate(result)
    return result


def validate_aggregate(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "cycle", "status", "eligible_F_floor20",
        "complete_positive_MEC_F_roster_floor20", "F_at_least_200",
        "F_every_stratum_at_least_two_PSUs", "source_rows_or_identifiers_emitted",
        "symptom_level_small_cells_emitted", "models_or_states_fitted",
        "population_inference_permitted"}
        and value["schema"] == SCHEMA and value["cycle"] == CYCLE
        and value["status"] in {"supported_source_only", "unsupported_source_support"}
        and type(value["F_at_least_200"]) is bool
        and type(value["F_every_stratum_at_least_two_PSUs"]) is bool
        and all(value[name] is False for name in (
            "source_rows_or_identifiers_emitted", "symptom_level_small_cells_emitted",
            "models_or_states_fitted", "population_inference_permitted")))
    for name in ("eligible_F_floor20", "complete_positive_MEC_F_roster_floor20"):
        count = value[name]
        require(count is None or (type(count) is int and count >= 20
                                  and count % 20 == 0))
    require(value["F_at_least_200"] ==
            (value["eligible_F_floor20"] is not None and
             value["eligible_F_floor20"] >= 200)
            and (value["status"] == "supported_source_only") ==
                (value["F_at_least_200"] and
                 value["F_every_stratum_at_least_two_PSUs"]))


__all__ = ["SCHEMA", "CYCLE", "RELEASE_CODE", "ALL_KEYS", "DPQ_ITEMS",
           "TARGET", "COMPANION", "F_BIOPRO_RULES", "F_CBC_SOURCE_UNITS", "SourceMetadata",
           "PrivateFatigueSourceF", "source_metadata", "metadata_binding",
           "project", "private_equal", "aggregate_support", "validate_aggregate",
           "FIELDS"]
