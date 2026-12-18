"""Bronchodilator source projection for NHANES F and G (D93).

Inputs are row iterables from hash-checked files. This module opens no files,
loads no model, and its report holds no participant-level values.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import MappingProxyType
import math
import sys

import numpy as np

_D2R_DIR = Path(__file__).resolve().parent / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis"
if str(_D2R_DIR) not in sys.path:
    sys.path.insert(0, str(_D2R_DIR))
import d2r_nhanes as d2r
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
from bran_nhanes_joint_labs_v1 import FIELDS


SCHEMA = "bran-bronchodilator-source-d93-v1"
CYCLES = ("F", "G")
SOURCES = ("DEMO", "CBC", "BIOPRO", "SMQ", "BMX", "MCQ", "SPX")
COLUMNS = MappingProxyType({
    "DEMO": d2r.DEMO_COLUMNS,
    "CBC": d2r.CBC_COLUMNS + ("LBDEONO",),
    "BIOPRO": d2r.BIOPRO_COLUMNS,
    "SMQ": d2r.SMQ_COLUMNS + ("SMD641", "SMD650"),
    "BMX": ("SEQN", "BMXHT", "BMXBMI"),
    "MCQ": ("SEQN", "MCQ010", "MCQ035", "MCQ040", "MCQ051"),
    "SPX": ("SEQN", "SPDBRONC", "SPXNSTAT", "SPXBSTAT", "SPXNQFV1", "SPXNQFVC",
            "SPXBQFV1", "SPXBQFVC", "SPXNFEV1", "SPXNFVC", "SPXBFEV1", "SPXBFVC", "ENQ100"),
})
GRADE_FIELDS = ("SPXNQFV1", "SPXNQFVC", "SPXBQFV1", "SPXBQFVC")
COLUMN_TYPES = MappingProxyType({source: MappingProxyType({column: ("char" if column in GRADE_FIELDS else "numeric")
                                                         for column in columns})
                                 for source, columns in COLUMNS.items()})
SAFE_KEYS = frozenset(("schema", "status", "combined_support", "clinical_analysis_performed",
                       "patient_content_emitted", "source_counts_emitted", "encoder_refit"))

# Recent-use source status.  An absent source row is kept separately in the
# private raw projection and mapped to unexplained missing for the effect fit.
RECENT_OBSERVED = 0
RECENT_STRUCTURAL = 1
RECENT_REFUSAL_UNKNOWN = 2
RECENT_UNEXPLAINED = 3

# Respiratory item status with an observed no as the reference.
RESP_NO = 0
RESP_YES = 1
RESP_STRUCTURAL = 2
RESP_REFUSAL_UNKNOWN = 3
RESP_UNEXPLAINED = 4

_EFFECT_KEYS = (
    "seqn", "cycle", "eligible", "fev1_change_ml", "age_years", "female", "race", "education", "pir",
    "height_cm", "bmi", "baseline_fev1_ml", "baseline_ratio", "eos_absolute", "quality_b4",
    "observed_fraction19", "smoking_category", "smoking_days", "smoking_days_status",
    "cigarettes_per_day", "cigarettes_status", "smd650_lower_censor", "smd650_upper_censor",
    "respiratory_categories5", "weights", "design_index", "roster_seqn", "roster_weight",
    "roster_cycle", "roster_stratum", "roster_psu", "source_supported",
)
ARRAY_KEYS = frozenset(_EFFECT_KEYS + (
    "values21", "observed21", "age_value", "age_lower", "age_upper", "age_kind", "age_eligible",
))


class D93SourceError(ValueError):
    pass


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise D93SourceError(code)


def _number(value) -> float:
    if value is None:
        return math.nan
    if isinstance(value, str) and (value == "." or len(value) == 2 and value[0] == "." and value[1].isalpha()):
        return math.nan
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real), "d93_numeric_type")
    number = float(value)
    _require(not math.isinf(number), "d93_numeric_infinite")
    return number


def _code(value, allowed: frozenset[int]) -> int | None:
    number = _number(value)
    if math.isnan(number):
        return None
    _require(number.is_integer() and int(number) in allowed, "d93_code_invalid")
    return int(number)


def _grade(value) -> str:
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError:
            raise D93SourceError("d93_grade_invalid") from None
    if value is None or isinstance(value, Real) and math.isnan(float(value)):
        return ""
    _require(isinstance(value, str), "d93_grade_invalid")
    value = value.strip()
    _require(value in ("", "A", "B", "C", "D", "F"), "d93_grade_invalid")
    return value


def _frozen(values) -> np.ndarray:
    array = np.array(values, copy=True, order="C")
    if array.dtype.kind == "O":
        raise D93SourceError("d93_object_array")
    if array.dtype.kind == "f":
        array = array.copy()
        array[np.isnan(array)] = np.nan
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _freeze_map(values: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
    return MappingProxyType({key: _frozen(value) for key, value in values.items()})


@dataclass(frozen=True, repr=False)
class PrivateBronchodilatorD93:
    arrays: Mapping[str, np.ndarray]
    source_rows: Mapping[tuple[str, str], Mapping[str, np.ndarray]]
    safe_report: Mapping[str, object]

    def __repr__(self) -> str:
        return "<PrivateBronchodilatorD93>"

    def __reduce__(self):
        raise TypeError("d93_private_projection_not_serializable")

    def effect_arrays(self) -> Mapping[str, np.ndarray]:
        return MappingProxyType({key: self.arrays[key] for key in _EFFECT_KEYS})


def _project_rows(rows, source: str) -> tuple[dict[str, dict], Mapping[str, np.ndarray]]:
    columns = COLUMNS[source]
    columns_set = set(columns)
    by_key: dict[str, dict] = {}
    projected = {column: [] for column in columns}
    for row in rows:
        _require(isinstance(row, Mapping) and set(row) == columns_set, "d93_row_schema")
        key = nhanes_numeric_key(row["SEQN"])
        _require(key not in by_key, "d93_duplicate_person")
        clean = {}
        for column in columns:
            clean[column] = _grade(row[column]) if COLUMN_TYPES[source][column] == "char" else _number(row[column])
            projected[column].append(clean[column])
        by_key[key] = clean
    arrays = {column: _frozen(np.asarray(values, dtype="U1" if COLUMN_TYPES[source][column] == "char" else np.float64))
              for column, values in projected.items()}
    return by_key, MappingProxyType(arrays)


def _questionnaire(value, *, structural: bool = False) -> int:
    code = _code(value, frozenset((1, 2, 7, 9)))
    if code == 1:
        return RESP_YES
    if code == 2:
        return RESP_NO
    if code in (7, 9):
        return RESP_REFUSAL_UNKNOWN
    return RESP_STRUCTURAL if structural else RESP_UNEXPLAINED


def _recent(value, *, structural: bool, upstream_unknown: bool, valid: frozenset[int],
            refused: frozenset[int]) -> tuple[float, int]:
    code = _code(value, valid | refused)
    if code in valid:
        return float(code), RECENT_OBSERVED
    if code in refused:
        return math.nan, RECENT_REFUSAL_UNKNOWN
    return math.nan, (RECENT_STRUCTURAL if structural else RECENT_REFUSAL_UNKNOWN if upstream_unknown
                      else RECENT_UNEXPLAINED)


def validate_report(report) -> None:
    _require(type(report) is dict and set(report) == SAFE_KEYS, "d93_report_schema")
    _require(report["schema"] == SCHEMA and type(report["combined_support"]) is bool, "d93_report_value")
    _require(report["status"] == ("supported_source_only" if report["combined_support"] else "unsupported_source"),
             "d93_report_status")
    for key in ("clinical_analysis_performed", "patient_content_emitted", "source_counts_emitted", "encoder_refit"):
        _require(report[key] is False, "d93_report_privacy")


def _same_array(left: np.ndarray, right: np.ndarray) -> bool:
    return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and left.shape == right.shape
            and left.dtype == right.dtype and left.tobytes() == right.tobytes())


def private_equal(left, right) -> bool:
    if type(left) is not PrivateBronchodilatorD93 or type(right) is not PrivateBronchodilatorD93:
        return False
    try:
        validate_report(dict(left.safe_report))
        validate_report(dict(right.safe_report))
    except (TypeError, ValueError):
        return False
    if (dict(left.safe_report) != dict(right.safe_report) or set(left.arrays) != ARRAY_KEYS
            or set(right.arrays) != ARRAY_KEYS):
        return False
    if set(left.source_rows) != {(cycle, source) for cycle in CYCLES for source in SOURCES}:
        return False
    if set(right.source_rows) != set(left.source_rows):
        return False
    if not all(_same_array(left.arrays[k], right.arrays[k]) for k in left.arrays):
        return False
    return all(set(left.source_rows[k]) == set(right.source_rows[k]) == set(COLUMNS[k[1]]) and
               all(_same_array(left.source_rows[k][field], right.source_rows[k][field])
                   for field in left.source_rows[k]) for k in left.source_rows)


def build(demo_by_cycle, cbc_by_cycle, biopro_by_cycle, smq_by_cycle, bmx_by_cycle, mcq_by_cycle,
          spx_by_cycle) -> tuple[dict, PrivateBronchodilatorD93]:
    inputs = {"DEMO": demo_by_cycle, "CBC": cbc_by_cycle, "BIOPRO": biopro_by_cycle,
              "SMQ": smq_by_cycle, "BMX": bmx_by_cycle, "MCQ": mcq_by_cycle, "SPX": spx_by_cycle}
    _require(all(isinstance(value, Mapping) and set(value) == set(CYCLES) for value in inputs.values()),
             "d93_cycle_inputs")
    raw: dict[tuple[str, str], Mapping[str, np.ndarray]] = {}
    indexed: dict[tuple[str, str], dict[str, dict]] = {}
    for cycle in CYCLES:
        for source in SOURCES:
            indexed[(cycle, source)], raw[(cycle, source)] = _project_rows(inputs[source][cycle], source)
        demos = indexed[(cycle, "DEMO")]
        release = d2r.CYCLES_0918[cycle][1]
        for key, row in demos.items():
            _require(nhanes_numeric_key(row["SDDSRVYR"]) == str(release), "d93_release_mismatch")
        for source in SOURCES[1:]:
            _require(set(indexed[(cycle, source)]).issubset(demos), "d93_orphan_person")
        for row in indexed[(cycle, "SMQ")].values():
            _code(row["SMQ020"], frozenset((1, 2, 7, 9)))
            _code(row["SMQ040"], frozenset((1, 2, 3, 7, 9)))
            _code(row["SMD641"], frozenset((*range(31), 77, 99)))
            _code(row["SMD650"], frozenset((*range(1, 96), 777, 999)))
        for row in indexed[(cycle, "MCQ")].values():
            for field in COLUMNS["MCQ"][1:]:
                _code(row[field], frozenset((1, 2, 7, 9)))
        for row in indexed[(cycle, "SPX")].values():
            _code(row["SPDBRONC"], frozenset((1, 2)))
            for field in ("SPXNSTAT", "SPXBSTAT"):
                _code(row[field], frozenset((1, 2, 3, 4)))
            _code(row["ENQ100"], frozenset((1, 2, 7, 9)))

    builds = []
    rosters = []
    for cycle in CYCLES:
        demos = indexed[(cycle, "DEMO")]
        cbc = indexed[(cycle, "CBC")]
        # The unchanged D2R builder rejects an invalid sex or race
        # before eligibility is formed. Preserve such CBC rows in raw replay,
        # but keep them out of its frame, as the D93 source specification requires.
        valid_cbc = [row for key, row in cbc.items()
                     if d2r._code(demos[key]["RIAGENDR"]) in (1, 2)
                     and d2r._code(demos[key]["RIDRETH1"]) in (1, 2, 3, 4, 5)]
        _require(bool(valid_cbc), "d93_physiology_frame_empty")
        builds.append(d2r.build_cycle_0918(
            cycle, list(demos.values()), valid_cbc, list(indexed[(cycle, "BIOPRO")].values()),
            list(indexed[(cycle, "SMQ")].values()), 2))
        keys, weights, strata, psus = [], [], [], []
        for key, row in demos.items():
            weight = d2r._finite(row["WTMEC2YR"])
            if weight is None or weight <= 0:
                continue
            stratum = d2r._code(row["SDMVSTRA"])
            psu = d2r._code(row["SDMVPSU"])
            _require(stratum is not None and stratum > 0 and psu is not None and 0 < psu < 10,
                     "d93_roster_design")
            keys.append(int(key))
            weights.append(weight / 2)
            strata.append(stratum)
            psus.append(stratum * 10 + psu)
        _require(len(keys) == len(builds[-1].design_weight), "d93_roster_shape")
        _require(np.array_equal(np.asarray(weights), builds[-1].design_weight)
                 and np.array_equal(np.asarray(strata), builds[-1].design_stratum)
                 and np.array_equal(np.asarray(psus), builds[-1].design_psu), "d93_roster_mismatch")
        rosters.append((np.asarray(keys, np.int64), np.asarray(weights, np.float64),
                        np.asarray(strata, np.int64), np.asarray(psus, np.int64)))

    parts: dict[str, list[np.ndarray]] = {}
    def add(name: str, value) -> None:
        parts.setdefault(name, []).append(np.asarray(value))

    roster_offset = 0
    support_per_cycle = []
    for cycle_i, (cycle, built, roster) in enumerate(zip(CYCLES, builds, rosters), 1):
        keys, weights, strata, psus = roster
        lookup = {int(key): i for i, key in enumerate(keys)}
        n = len(built.seqn)
        _require(np.array_equal(built.design_row, np.asarray([lookup.get(int(k), -1) for k in built.seqn])),
                 "d93_frame_roster_identity")
        for i, key in enumerate(built.seqn):
            pos = int(built.design_row[i])
            _require(pos < 0 or (int(keys[pos]) == int(key) and built.weight[i] == weights[pos]),
                     "d93_frame_roster_weight")
        add("seqn", built.seqn)
        add("cycle", np.full(n, cycle_i, np.int8))
        add("values21", built.values21)
        add("observed21", built.observed21)
        for field, arr in zip(("age_value", "age_lower", "age_upper", "age_kind", "age_eligible"), built.age):
            add(field, arr)
        age_years = np.where(built.age[3] == 0, built.age[0], np.nan)
        add("age_years", age_years)
        for field in ("female", "race", "education", "pir", "smoking"):
            add(field if field != "smoking" else "smoking_category", built.covariates[field])
        add("weights", built.weight)
        add("design_index", np.where(built.design_row >= 0, built.design_row + roster_offset, -1))
        add("roster_seqn", keys)
        add("roster_weight", weights)
        add("roster_cycle", np.full(len(keys), cycle_i, np.int8))
        add("roster_stratum", strata)
        add("roster_psu", psus)
        roster_offset += len(keys)

        target = np.full(n, np.nan)
        pre = np.full(n, np.nan)
        ratio = np.full(n, np.nan)
        height = np.full(n, np.nan)
        bmi = np.full(n, np.nan)
        eos = np.full(n, np.nan)
        quality_b = np.zeros((n, 4), bool)
        days = np.full(n, np.nan)
        cigs = np.full(n, np.nan)
        days_status = np.full(n, RECENT_UNEXPLAINED, np.int8)
        cigs_status = np.full(n, RECENT_UNEXPLAINED, np.int8)
        lower_censor = np.zeros(n, bool)
        upper_censor = np.zeros(n, bool)
        respiratory = np.full((n, 5), RESP_UNEXPLAINED, np.int8)
        eligible = np.zeros(n, bool)
        for i, key_num in enumerate(built.seqn):
            key = str(int(key_num))
            spx = indexed[(cycle, "SPX")].get(key)
            bmx = indexed[(cycle, "BMX")].get(key)
            cbc = indexed[(cycle, "CBC")].get(key)
            smq = indexed[(cycle, "SMQ")].get(key)
            mcq = indexed[(cycle, "MCQ")].get(key)
            if cbc is not None:
                eos[i] = cbc["LBDEONO"]
            if bmx is not None:
                height[i], bmi[i] = bmx["BMXHT"], bmx["BMXBMI"]
            if smq is not None:
                ever = d2r._code(smq["SMQ020"])
                now = d2r._code(smq["SMQ040"])
                structural = ever == 2 or ever == 1 and now == 3
                unknown = ever in (7, 9) or ever == 1 and now in (7, 9)
                days_code = d2r._code(smq["SMD641"])
                days[i], days_status[i] = _recent(smq["SMD641"], structural=structural,
                                                   upstream_unknown=unknown,
                                                   valid=frozenset(range(31)), refused=frozenset((77, 99)))
                cigs[i], cigs_status[i] = _recent(smq["SMD650"],
                                                   structural=structural or days_code in (0, 77, 99),
                                                   upstream_unknown=unknown,
                                                   valid=frozenset(range(1, 96)), refused=frozenset((777, 999)))
                lower_censor[i] = cigs_status[i] == RECENT_OBSERVED and cigs[i] == 1
                upper_censor[i] = cigs_status[i] == RECENT_OBSERVED and cigs[i] == 95
            if mcq is not None:
                first = d2r._code(mcq["MCQ010"])
                second = d2r._code(mcq["MCQ035"])
                respiratory[i, 0] = _questionnaire(mcq["MCQ010"])
                respiratory[i, 1] = _questionnaire(mcq["MCQ035"], structural=first in (2, 7, 9))
                for j, field in ((2, "MCQ040"), (3, "MCQ051")):
                    respiratory[i, j] = _questionnaire(mcq[field], structural=first in (2, 7, 9)
                                                       or second in (2, 7, 9))
            if spx is not None:
                respiratory[i, 4] = _questionnaire(spx["ENQ100"])
                pre[i] = spx["SPXNFEV1"]
                target[i] = spx["SPXBFEV1"] - pre[i]
                ratio[i] = pre[i] / spx["SPXNFVC"] if math.isfinite(spx["SPXNFVC"]) and spx["SPXNFVC"] > 0 else math.nan
                quality_b[i] = np.asarray([spx[name] == "B" for name in GRADE_FIELDS])
            age = age_years[i]
            eligible[i] = bool(
                built.design_row[i] >= 0 and math.isfinite(age) and 40 <= age <= 79
                and spx is not None and d2r._code(spx["SPDBRONC"]) == 1
                and d2r._code(spx["SPXNSTAT"]) == d2r._code(spx["SPXBSTAT"]) == 1
                and all(spx[name] in ("A", "B") for name in GRADE_FIELDS)
                and all(math.isfinite(spx[name]) and spx[name] > 0 for name in
                        ("SPXNFEV1", "SPXNFVC", "SPXBFEV1", "SPXBFVC"))
                and math.isfinite(height[i]) and height[i] > 0 and math.isfinite(bmi[i]) and bmi[i] > 0
                and math.isfinite(eos[i]) and eos[i] >= 0)
        add("fev1_change_ml", target)
        add("baseline_fev1_ml", pre)
        add("baseline_ratio", ratio)
        add("height_cm", height)
        add("bmi", bmi)
        add("eos_absolute", eos)
        add("quality_b4", quality_b)
        field19 = [i for i, field in enumerate(FIELDS) if field not in ("alt_got", "ast_got")]
        _require(len(field19) == 19, "d93_encoder_field_count")
        add("observed_fraction19", built.observed21[:, field19].mean(axis=1))
        add("smoking_days", days)
        add("smoking_days_status", days_status)
        add("cigarettes_per_day", cigs)
        add("cigarettes_status", cigs_status)
        add("smd650_lower_censor", lower_censor)
        add("smd650_upper_censor", upper_censor)
        add("respiratory_categories5", respiratory)
        add("eligible", eligible)
        design_ok = all(len(set(psus[strata == stratum])) >= 2 for stratum in set(strata))
        support_per_cycle.append(bool(int(eligible.sum()) >= 200 and design_ok))

    arrays = {key: _frozen(np.concatenate(value)) for key, value in parts.items()}
    support = bool(all(support_per_cycle))
    arrays["source_supported"] = _frozen(np.asarray(support, bool))
    report = {"schema": SCHEMA, "status": "supported_source_only" if support else "unsupported_source",
              "combined_support": support, "clinical_analysis_performed": False,
              "patient_content_emitted": False, "source_counts_emitted": False, "encoder_refit": False}
    validate_report(report)
    private = PrivateBronchodilatorD93(_freeze_map(arrays), MappingProxyType(raw), MappingProxyType(report))
    return report, private
