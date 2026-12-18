"""NHANES cycle D and E fatigue source projection for the fixed D50 design.

Real XPORT reads must happen inside a runner that holds the lock and silences
library output. This module does not fit states, readouts or effects and
writes no participant data.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from bran_clinical_semantics_v1 import NHANES_CBC_CODES
from bran_nhanes_chemistry_binding_v1 import NHANES_BIOPRO_RULES
from bran_nhanes_joint_labs_v1 import FIELDS, joint_cycle_records
from bran_nhanes_source_reader_v1 import iter_xport_projection, nhanes_numeric_key


ERROR = "bran_nhanes_fatigue_source_d50_invalid"
CYCLES = ("D", "E")
OLD_KEYS = tuple(f"{kind}_{cycle.lower()}" for cycle in CYCLES
                 for kind in ("demo", "cbc", "biopro"))
NEW_KEYS = tuple(f"{kind}_{cycle.lower()}" for cycle in CYCLES
                 for kind in ("dpq", "bmx"))
ALL_KEYS = OLD_KEYS + NEW_KEYS
DPQ_ITEMS = tuple(f"DPQ{i:03d}" for i in range(10, 100, 10))
TARGET = "DPQ040"
COMPANION = tuple(name for name in DPQ_ITEMS if name != TARGET)
HEMOGLOBIN_INDEX = FIELDS.index("hemoglobin")
MAX_ROWS = 2_000_000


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


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value)


def _read_protocol(path: Path) -> dict:
    require(path.name == "BRAN_NHANES_JOINT_LABS_PROTOCOL_V1.json"
            and path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1 and path.stat().st_size < 1_000_000)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict
            and value.get("schema") == "bran-nhanes-joint-labs-protocol-v1"
            and type(value.get("source_files")) is dict
            and set(value["source_files"]) == set(OLD_KEYS)
            and value.get("policy", {}).get("max_rows_per_table") == MAX_ROWS
            and value["policy"].get("minimum_observed_CBC_fields") == 2)
    return value


@dataclass(frozen=True, slots=True, repr=False)
class SourceMetadata:
    protocol_path: Path
    protocol_sha256: str
    paths: dict[str, Path]
    sha256: dict[str, str]

    def __repr__(self):
        return "<D50SourceMetadata withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def source_metadata(old_protocol_path: Path | str,
                    new_paths: dict[str, Path | str]) -> SourceMetadata:
    """Check the hashes of the six earlier files and pin the four new files before any value is read."""
    try:
        protocol_path = Path(old_protocol_path)
        frozen = _read_protocol(protocol_path)
        require(type(new_paths) is dict and set(new_paths) == set(NEW_KEYS))
        paths = {}
        pins = {}
        for name in OLD_KEYS:
            spec = frozen["source_files"][name]
            require(type(spec) is dict and set(spec) == {"path", "sha256"}
                    and type(spec["path"]) is str and _hex(spec["sha256"]))
            path = Path(spec["path"])
            require(path.name == name.upper() + ".xpt")
            digest = _sha(path)
            require(digest == spec["sha256"])
            paths[name], pins[name] = path, digest
        for name in NEW_KEYS:
            path = Path(new_paths[name])
            require(path.name == name.upper() + ".xpt")
            paths[name], pins[name] = path, _sha(path)
        return SourceMetadata(protocol_path, _sha(protocol_path), paths, pins)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def metadata_binding(metadata: SourceMetadata) -> dict:
    require(type(metadata) is SourceMetadata
            and set(metadata.paths) == set(ALL_KEYS)
            and set(metadata.sha256) == set(ALL_KEYS)
            and _hex(metadata.protocol_sha256)
            and all(_hex(value) for value in metadata.sha256.values()))
    return {"old_protocol_sha256": metadata.protocol_sha256,
            "source_sha256": dict(metadata.sha256)}


def _authenticate_metadata(metadata: SourceMetadata) -> None:
    metadata_binding(metadata)
    require(_sha(metadata.protocol_path) == metadata.protocol_sha256)
    frozen = _read_protocol(metadata.protocol_path)
    for name in OLD_KEYS:
        spec = frozen["source_files"][name]
        require(Path(spec["path"]) == metadata.paths[name]
                and spec["sha256"] == metadata.sha256[name])
    require(all(_sha(metadata.paths[name]) == metadata.sha256[name]
                for name in ALL_KEYS))


def _columns(name: str, cycle: str) -> tuple[str, ...]:
    kind = name.split("_")[0]
    if kind == "demo":
        return ("SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "WTMEC2YR",
                "SDMVSTRA", "SDMVPSU")
    if kind == "cbc":
        return ("SEQN", *NHANES_CBC_CODES)
    if kind == "biopro":
        return ("SEQN", *(rule.column for rule in
                          NHANES_BIOPRO_RULES[cycle].values()))
    if kind == "dpq":
        return ("SEQN", *DPQ_ITEMS)
    require(kind == "bmx")
    return ("SEQN", "BMXBMI")


def _read_table(path: Path, columns: tuple[str, ...], positional: bool):
    rows = []
    for row in iter_xport_projection(path, columns, max_rows=MAX_ROWS):
        require(type(row) is dict and tuple(row) == columns)
        if positional:
            row = dict(zip(columns, tuple(row.values())))
        rows.append(row)
    return rows


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _positive(value: object) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0 else math.nan


def _code(value: object) -> int:
    number = _number(value)
    return int(number) if math.isfinite(number) and number.is_integer() and \
        0 < number <= 2**53 - 1 else 0


def _dpq_score(value: object) -> float:
    number = _number(value)
    if math.isnan(number) or number in (7, 9):
        return math.nan
    require(number in (0, 1, 2, 3))
    return number


def _component(rows, demo_keys: set[str], required: tuple[str, ...]) -> dict:
    result = {}
    for row in rows:
        require(type(row) is dict and set(row) == set(required))
        key = nhanes_numeric_key(row["SEQN"])
        require(key in demo_keys and key not in result)
        result[key] = row
    return result


def _readonly(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(
        array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFatigueSource:
    person_keys: tuple[str, ...]
    field_names: tuple[str, ...]
    cycle: np.ndarray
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
    discovery_target: np.ndarray
    cycle_e_target: np.ndarray
    design_index: np.ndarray
    roster_keys: tuple[str, ...]
    roster_cycle: np.ndarray
    roster_weights: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    design_d_valid: bool
    design_e_valid: bool

    def __repr__(self):
        return "<PrivateD50FatigueSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _project_tables(tables: dict[str, list[dict]]) -> PrivateFatigueSource:
    """Join used by both hash-checked passes and by the synthetic tests."""
    try:
        require(type(tables) is dict and set(tables) == set(ALL_KEYS))
        records = []
        roster_e = []
        design_valid = {}
        for cycle in CYCLES:
            suffix = cycle.lower()
            demo = tables["demo_" + suffix]
            cbc = tables["cbc_" + suffix]
            biopro = tables["biopro_" + suffix]
            dpq = tables["dpq_" + suffix]
            bmx = tables["bmx_" + suffix]
            require(all(type(group) is list for group in
                        (demo, cbc, biopro, dpq, bmx)))
            demo_map = {}
            roster_map = {}
            psus_by_stratum = {}
            all_design_valid = True
            for row in demo:
                require(type(row) is dict and set(row) == set(_columns(
                    "demo_" + suffix, cycle)))
                key = nhanes_numeric_key(row["SEQN"])
                require(key not in demo_map
                        and nhanes_numeric_key(row["SDDSRVYR"]) ==
                            ("4" if cycle == "D" else "5"))
                demo_map[key] = row
                weight = _positive(row["WTMEC2YR"])
                if math.isfinite(weight):
                    stratum = _code(row["SDMVSTRA"])
                    psu = _code(row["SDMVPSU"])
                    if not stratum or not psu:
                        all_design_valid = False
                    else:
                        psus_by_stratum.setdefault(stratum, set()).add(psu)
                    if cycle == "E":
                        roster_map[key] = len(roster_e)
                        roster_e.append(("E:" + key, weight, stratum, psu))
            design_valid[cycle] = (all_design_valid and bool(psus_by_stratum)
                                   and all(len(psus) >= 2 for psus in
                                           psus_by_stratum.values()))
            dpq_map = _component(dpq, set(demo_map), ("SEQN", *DPQ_ITEMS))
            bmx_map = _component(bmx, set(demo_map), ("SEQN", "BMXBMI"))
            labs = tuple(joint_cycle_records(cycle, demo, cbc, biopro))
            seen_lab = set()
            for lab in labs:
                key = lab.person
                require(key in demo_map and key not in seen_lab
                        and lab.cycle == cycle and lab.values.shape == (len(FIELDS),)
                        and lab.observed.shape == (len(FIELDS),)
                        and lab.calibration.shape == (len(FIELDS),))
                seen_lab.add(key)
                row = demo_map[key]
                age = lab.age
                age_bound = _number(age.lower_years)
                age_censored = age.kind == "topcoded"
                age_value = math.nan if age_censored else _number(age.reported_years)
                age_kind = 2 if age_censored else 0 if age.kind == "reported_year" else 3
                sex = _code(row["RIAGENDR"])
                weight = _positive(row["WTMEC2YR"])
                stratum = _code(row["SDMVSTRA"])
                psu = _code(row["SDMVPSU"])
                bmi = _positive(bmx_map[key]["BMXBMI"]) if key in bmx_map else math.nan
                answers = (tuple(_dpq_score(dpq_map[key][item]) for item in
                                 DPQ_ITEMS) if key in dpq_map else ())
                complete = bool(answers) and all(math.isfinite(value) for value in answers)
                hb = (float(lab.values[HEMOGLOBIN_INDEX])
                      if bool(lab.observed[HEMOGLOBIN_INDEX]) else math.nan)
                eligible = (math.isfinite(age_bound) and age_bound >= 18
                            and complete and math.isfinite(hb) and hb > 0
                            and math.isfinite(bmi) and sex in (1, 2)
                            and math.isfinite(weight) and stratum > 0 and psu > 0)
                target = answers[3] if eligible else math.nan
                companion = sum(answers[index] for index in
                                (0, 1, 2, 4, 5, 6, 7, 8)) if eligible else math.nan
                records.append((cycle, key, lab, age_value, age_bound,
                                float(age.upper_years), age_kind, target,
                                companion, hb, bmi, age_censored, sex,
                                weight, eligible,
                                roster_map[key] if cycle == "E" and eligible else -1))
        require(records)
        keys = tuple(cycle + ":" + key for cycle, key, *_ in records)
        require(len(keys) == len(set(keys)))
        cycles = np.asarray([CYCLES.index(row[0]) for row in records], np.int8)
        values = np.stack([row[2].values for row in records]).astype(np.float64)
        observed = np.stack([row[2].observed for row in records]).astype(bool)
        calibration = np.stack([row[2].calibration for row in records]).astype(np.uint8)
        require(values.shape == observed.shape == calibration.shape
                and values.shape[1] == len(FIELDS)
                and np.all(observed.sum(axis=1) >= 2)
                and np.all(observed[:, :9].sum(axis=1) >= 2)
                and np.all(np.isfinite(values[observed]))
                and np.all(np.isnan(values[~observed])))
        age_value = np.asarray([row[3] for row in records], np.float64)
        age_lower = np.asarray([row[4] for row in records], np.float64)
        age_upper = np.asarray([row[5] for row in records], np.float64)
        age_kind = np.asarray([row[6] for row in records], np.uint8)
        target = np.asarray([row[7] for row in records], np.float64)
        companion = np.asarray([row[8] for row in records], np.float64)
        hemoglobin = np.asarray([row[9] for row in records], np.float64)
        bmi = np.asarray([row[10] for row in records], np.float64)
        age_censored = np.asarray([row[11] for row in records], bool)
        sex = np.asarray([row[12] for row in records], np.int8)
        weights = np.asarray([row[13] for row in records], np.float64)
        domain = np.asarray([row[14] for row in records], bool)
        design_index = np.asarray([row[15] for row in records], np.int64)
        require(np.isnan(target[~domain]).all()
                and np.isnan(companion[~domain]).all()
                and np.all((target[domain] >= 0) & (target[domain] <= 3))
                and np.all((companion[domain] >= 0) & (companion[domain] <= 24))
                and np.all(design_index[(cycles == 0) | ~domain] == -1))
        d_target = np.where(domain & (cycles == 0), target, np.nan)
        e_target = np.where(domain & (cycles == 1), target, np.nan)
        roster_keys = tuple(row[0] for row in roster_e)
        roster_cycle = np.ones(len(roster_e), np.int8)
        roster_weights = np.asarray([row[1] for row in roster_e], np.float64)
        roster_stratum = np.asarray([row[2] for row in roster_e], np.int64)
        roster_psu = np.asarray([row[3] for row in roster_e], np.int64)
        require(all(roster_keys[int(index)] == key for index, key in
                    zip(design_index[domain & (cycles == 1)],
                        np.asarray(keys, object)[domain & (cycles == 1)])))
        return PrivateFatigueSource(
            keys, tuple(FIELDS), _readonly(cycles), _readonly(values),
            _readonly(observed), _readonly(calibration), _readonly(age_value),
            _readonly(age_lower), _readonly(age_upper), _readonly(age_kind),
            _readonly(target), _readonly(companion), _readonly(hemoglobin),
            _readonly(bmi), _readonly(age_lower), _readonly(age_censored),
            _readonly(sex), _readonly(weights),
            _readonly(observed.mean(axis=1), np.float64), _readonly(domain),
            _readonly(d_target), _readonly(e_target), _readonly(design_index),
            roster_keys, _readonly(roster_cycle), _readonly(roster_weights),
            _readonly(roster_stratum), _readonly(roster_psu),
            bool(design_valid["D"]), bool(design_valid["E"]))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def project(metadata: SourceMetadata, positional: bool = False) -> PrivateFatigueSource:
    """Read the ten local source files only after all their hashes match."""
    try:
        require(type(positional) is bool)
        _authenticate_metadata(metadata)
        tables = {}
        for cycle in CYCLES:
            for kind in ("demo", "cbc", "biopro", "dpq", "bmx"):
                name = kind + "_" + cycle.lower()
                tables[name] = _read_table(metadata.paths[name],
                                           _columns(name, cycle), positional)
        result = _project_tables(tables)
        _authenticate_metadata(metadata)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left: PrivateFatigueSource,
                  right: PrivateFatigueSource) -> bool:
    try:
        require(type(left) is PrivateFatigueSource and
                type(right) is PrivateFatigueSource)
        for field in fields(PrivateFatigueSource):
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


def _floor20(count: int) -> int | None:
    require(type(count) is int and count >= 0)
    return count // 20 * 20 if count >= 20 else None


def aggregate_support(value: PrivateFatigueSource) -> dict:
    """Report only the fixed support checks and counts floored to 20 people."""
    require(type(value) is PrivateFatigueSource)
    d = int(np.count_nonzero(value.domain & (value.cycle == 0)))
    e = int(np.count_nonzero(value.domain & (value.cycle == 1)))
    roster = len(value.roster_keys)
    result = {
        "schema": "bran-nhanes-fatigue-source-d50-v1",
        "status": "supported_source_only" if d >= 200 and e >= 200 and
                  value.design_d_valid and value.design_e_valid else
                  "unsupported_source_support",
        "eligible_D_floor20": _floor20(d),
        "eligible_E_floor20": _floor20(e),
        "complete_positive_MEC_E_roster_floor20": _floor20(roster),
        "D_at_least_200": d >= 200,
        "E_at_least_200": e >= 200,
        "D_every_stratum_at_least_two_PSUs": value.design_d_valid,
        "E_every_stratum_at_least_two_PSUs": value.design_e_valid,
        "source_rows_or_identifiers_emitted": False,
        "symptom_level_small_cells_emitted": False,
        "models_or_states_fitted": False,
        "population_inference_permitted": False,
    }
    validate_aggregate(result)
    return result


def validate_aggregate(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "eligible_D_floor20", "eligible_E_floor20",
        "complete_positive_MEC_E_roster_floor20", "D_at_least_200",
        "E_at_least_200", "D_every_stratum_at_least_two_PSUs",
        "E_every_stratum_at_least_two_PSUs", "source_rows_or_identifiers_emitted",
        "symptom_level_small_cells_emitted", "models_or_states_fitted",
        "population_inference_permitted"}
        and value["schema"] == "bran-nhanes-fatigue-source-d50-v1"
        and value["status"] in {"supported_source_only",
                                "unsupported_source_support"}
        and all(type(value[key]) is bool for key in (
            "D_at_least_200", "E_at_least_200",
            "D_every_stratum_at_least_two_PSUs",
            "E_every_stratum_at_least_two_PSUs"))
        and all(value[key] is False for key in (
            "source_rows_or_identifiers_emitted",
            "symptom_level_small_cells_emitted", "models_or_states_fitted",
            "population_inference_permitted")))
    for key in ("eligible_D_floor20", "eligible_E_floor20",
                "complete_positive_MEC_E_roster_floor20"):
        count = value[key]
        require(count is None or
                (type(count) is int and count >= 20 and count % 20 == 0))
    require(value["D_at_least_200"] ==
            (value["eligible_D_floor20"] is not None and
             value["eligible_D_floor20"] >= 200)
            and value["E_at_least_200"] ==
                (value["eligible_E_floor20"] is not None and
                 value["eligible_E_floor20"] >= 200)
            and (value["status"] == "supported_source_only") == all(
                value[key] for key in (
                    "D_at_least_200", "E_at_least_200",
                    "D_every_stratum_at_least_two_PSUs",
                    "E_every_stratum_at_least_two_PSUs")))


__all__ = [
    "ERROR", "CYCLES", "OLD_KEYS", "NEW_KEYS", "ALL_KEYS", "DPQ_ITEMS",
    "TARGET", "COMPANION", "HEMOGLOBIN_INDEX", "SourceMetadata",
    "PrivateFatigueSource", "source_metadata", "metadata_binding", "project",
    "private_equal", "aggregate_support", "validate_aggregate", "FIELDS",
]
