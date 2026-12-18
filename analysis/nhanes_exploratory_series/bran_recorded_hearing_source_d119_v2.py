"""Build D119 arrays for recorded hearing thresholds in NHANES 2011 to 2012 (cycle G).

The caller passes in rows already read from the DEMO, CBC, BIOPRO, SMQ, GHB, BMX, BPX,
AUX and AUQ tables. This module reads no files and fits no model. Blood inputs come from
the D2R cycle G builder, so they match that analysis exactly. The outcome is the mean
threshold at 3, 4 and 6 kHz minus the mean at 0.5, 1 and 2 kHz, averaged over both
ears, in dB HL.

Unlike bran_recorded_hearing_source_d119.py, this version treats a non-integer age
(RIDAGEYR) as unknown instead of raising an error.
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


ERROR = "bran_recorded_hearing_source_d119_v2_invalid"
SCHEMA = "bran-recorded-hearing-source-d119-v2"
CONTRACT_SHA256 = "5cb0872810582d49438ed77cd49ef0a3ebc71b81a8b048cf97d1c9bf5eed6ea1"
HEARING_FIELDS_NOTE_SHA256 = "5825abd4d6c185b02702b4b2879d6f8a2cbeb7ac3b91875cd0e877a6a1d14f90"
PRESSURE_FIELDS_NOTE_SHA256 = "d6ff344fac2135d09aa37ba9d3ef758e3ecacb923d7a10cbd4ab01d974d75f33"
CYCLES = ("G",)
CYCLE_INDEX = {"G": 1}
CYCLE_RELEASE = {"G": 7}
CYCLE_LABELS = ("2011-2012",)
MIN_ELIGIBLE = 200
MAX_ROWS_PER_TABLE = 25_000


DEMO_COLUMNS = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
    "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA",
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
GHB_COLUMNS = ("SEQN", "LBXGH")
BMX_COLUMNS = ("SEQN", "BMXBMI")
BPX_COLUMNS = ("SEQN", "BPXSY1", "BPXSY2", "BPXSY3")

AUXU_INITIAL_FIELDS = (
    "AUXU500R", "AUXU500L", "AUXU1K1R", "AUXU1K1L", "AUXU1K2R", "AUXU1K2L",
    "AUXU2KR", "AUXU2KL", "AUXU3KR", "AUXU3KL", "AUXU4KR", "AUXU4KL",
    "AUXU6KR", "AUXU6KL",
)
AUXR_RETEST_FIELDS = (
    "AUXR5CR", "AUXR5CL", "AUXR1K1R", "AUXR1K1L", "AUXR1K2R", "AUXR1K2L",
    "AUXR2KR", "AUXR2KL", "AUXR3KR", "AUXR3KL", "AUXR4KR", "AUXR4KL",
    "AUXR6KR", "AUXR6KL", "AUXR8KR", "AUXR8KL",
)
AUX_COLUMNS = ("SEQN", "AUAEXSTS", *AUXU_INITIAL_FIELDS, *AUXR_RETEST_FIELDS, "AUQ030")
AUQ_COLUMNS = ("SEQN", "AUQ300", "AUQ330", "AUQ370")

TABLE_KEYS = (
    "demo_g", "cbc_g", "biopro_g", "smq_g", "ghb_g", "bmx_g", "bpx_g",
    "aux_g", "auq_g",
)
COLUMNS = MappingProxyType({
    "demo_g": DEMO_COLUMNS,
    "cbc_g": CBC_COLUMNS,
    "biopro_g": BIOPRO_COLUMNS,
    "smq_g": SMQ_COLUMNS,
    "ghb_g": GHB_COLUMNS,
    "bmx_g": BMX_COLUMNS,
    "bpx_g": BPX_COLUMNS,
    "aux_g": AUX_COLUMNS,
    "auq_g": AUQ_COLUMNS,
})
SOURCE_TABLES = TABLE_KEYS
SOURCE_COLUMNS = COLUMNS

SPEECH_FIELDS = (
    ("AUXU500R", "AUXU1K1R", "AUXU2KR"),
    ("AUXU500L", "AUXU1K1L", "AUXU2KL"),
)
HIGHER_FIELDS = (
    ("AUXU3KR", "AUXU4KR", "AUXU6KR"),
    ("AUXU3KL", "AUXU4KL", "AUXU6KL"),
)
SPEECH_BAND_FIELDS = tuple(field for ear in SPEECH_FIELDS for field in ear)
HIGHER_BAND_FIELDS = tuple(field for ear in HIGHER_FIELDS for field in ear)
OUTCOME_FIELDS = SPEECH_BAND_FIELDS + HIGHER_BAND_FIELDS
_AUXU_INDEX = {name: i for i, name in enumerate(AUXU_INITIAL_FIELDS)}
_AUXU_SPANS = MappingProxyType({
    "AUXU500R": (-10, 90), "AUXU500L": (-10, 100),
    "AUXU1K1R": (-10, 100), "AUXU1K1L": (-10, 100),
    "AUXU1K2R": (-10, 100), "AUXU1K2L": (-10, 100),
    "AUXU2KR": (-10, 120), "AUXU2KL": (-10, 120),
    "AUXU3KR": (-10, 120), "AUXU3KL": (-10, 120),
    "AUXU4KR": (-10, 120), "AUXU4KL": (-10, 120),
    "AUXU6KR": (-10, 120), "AUXU6KL": (-10, 120),
})
_NOISE_FIELDS = ("AUQ030", "AUQ300", "AUQ330", "AUQ370")
_NOISE_ALLOWED = ((1, 2, 7, 9), (1, 2, 7, 9), (1, 2, 3, 7, 9), (1, 2, 7, 9))
_RETAINED = np.asarray([name not in ("alt_got", "ast_got") for name in FIELDS], dtype=bool)
_FIELD_INDEX = {name: i for i, name in enumerate(FIELDS)}

SOURCE_SCHEMA_METADATA = {
    "schema": SCHEMA,
    "contract_sha256": CONTRACT_SHA256,
    "cycle": "G",
    "cycle_release": CYCLE_RELEASE["G"],
    "columns": {name: list(value) for name, value in COLUMNS.items()},
    "hearing_threshold_units": "dB HL",
    "pressure_units": "mm Hg",
    "minimum_source_eligible": MIN_ELIGIBLE,
    "cycle_weight": "WTMEC2YR",
    "cycle_index": CYCLE_INDEX["G"],
    "physiology_builder": "d2r_nhanes.build_cycle_0918",
    "noninteger_ridageyr": "unavailable_without_roster_exclusion",
    "noise_category_order": list(_NOISE_FIELDS),
    "outcome": "bilateral_higher_minus_speech_band_mean_dbhl",
}
SOURCE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SOURCE_SCHEMA_METADATA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _readonly(value, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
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


def _whole_age(value) -> int | None:
    """Return the age as an int, or None when it is missing or not a whole number."""
    number = _number(value, missing=True)
    if math.isnan(number) or not number.is_integer():
        return None
    return int(number)


def _positive(value) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0 else math.nan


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


def _load_d2r_module(name: str):
    directory = (Path(__file__).resolve().parent / "BRAN_OVERNIGHT_2026-10-01"
                 / "discovery_retina_taught_axis")
    require(directory.is_dir() and name in ("d2r_nhanes", "d2r_kernel"))
    inserted = str(directory) not in sys.path
    if inserted:
        sys.path.insert(0, str(directory))
    try:
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == (directory / f"{name}.py").resolve())
        return module
    except Exception:
        raise ValueError(ERROR) from None
    finally:
        if inserted:
            try:
                sys.path.remove(str(directory))
            except ValueError:
                pass


def _load_d2r():
    return _load_d2r_module("d2r_nhanes")


def _load_d2r_kernel():
    return _load_d2r_module("d2r_kernel")


def _safe_age(d2r, raw_value):
    raw = _whole_age(raw_value)
    if raw is None or raw < 0 or raw > 80:
        return math.nan, math.nan, math.nan, -1, False
    try:
        value, lower, upper, kind, eligible = d2r.encode_typed_age(d2r.decode_age_2007_2018(raw))
    except Exception:
        return math.nan, math.nan, math.nan, -1, False
    return float(value), float(lower), float(upper), int(kind), bool(eligible)


def _safe_covariates(d2r, demo: Mapping, smq: Mapping | None):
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
    return (
        _integer(demo["RIAGENDR"], missing=True) in (1, 2)
        and _integer(demo["RIDRETH1"], missing=True) in (1, 2, 3, 4, 5)
    )


def _build_phys_d2r(d2r, demos, cbc, biopro, smq):
    candidate = {}
    for key, row in cbc.items():
        demo = demos[key]
        age = _whole_age(demo["RIDAGEYR"])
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
    builder_demos = []
    for key in candidate:
        item = dict(demos[key])
        # The survey roster is built separately in _build_roster. A zero weight makes the
        # D2R builder skip its own survey design step, and its cycle G blood and covariate
        # mapping is used unchanged.
        item["WTMEC2YR"] = 0.0
        builder_demos.append(item)
    try:
        return d2r.build_cycle_0918(
            "G", builder_demos, [candidate[key] for key in candidate],
            [biopro[key] for key in candidate if key in biopro],
            [smq[key] for key in candidate if key in smq], n_cycles=1,
        )
    except Exception:
        raise ValueError(ERROR) from None


def _build_roster(demos: Mapping[str, Mapping]) -> dict:
    keys, seqn, weights, strata, psus = [], [], [], [], []
    for key, row in demos.items():
        weight = _number(row["WTMEC2YR"])
        if not math.isfinite(weight) or weight <= 0:
            require(not math.isfinite(weight) or weight >= 0)
            continue
        stratum = _integer(row["SDMVSTRA"], missing=True)
        psu = _integer(row["SDMVPSU"], missing=True)
        require(stratum is not None and stratum > 0 and psu is not None and 0 < psu < 10)
        keys.append(f"G:{key}")
        seqn.append(int(key))
        weights.append(weight)
        strata.append(stratum)
        psus.append(psu)
    require(len(keys) <= MAX_ROWS_PER_TABLE)
    return {
        "keys": tuple(keys),
        "seqn": np.asarray(seqn, dtype=np.int64),
        "cycle": np.full(len(keys), CYCLE_INDEX["G"], dtype=np.int8),
        "weight": np.asarray(weights, dtype=np.float64),
        "stratum": np.asarray(strata, dtype=np.int64),
        "psu": np.asarray(psus, dtype=np.int64),
    }


def _design_valid(roster: Mapping) -> bool:
    strata = np.asarray(roster["stratum"])
    psus = np.asarray(roster["psu"])
    if len(strata) == 0:
        return False
    groups = np.unique(strata)
    if len(groups) < 2:
        return False
    df = sum(len(np.unique(psus[strata == group])) - 1 for group in groups)
    return bool(df > 0 and all(len(np.unique(psus[strata == group])) >= 2 for group in groups))


def _freeze_rows(indexed: Mapping[str, Mapping[str, Mapping]]) -> tuple:
    frozen = []
    for name in TABLE_KEYS:
        rows = indexed[name]
        columns = COLUMNS[name]
        frozen.append((name, tuple(
            (key, tuple(_freeze_scalar(rows[key][column]) for column in columns))
            for key in sorted(rows)
        )))
    return tuple(frozen)


def _validate_threshold(value, span):
    number = _number(value)
    if math.isnan(number):
        return number
    require(number.is_integer())
    code = int(number)
    if code in (666, 888):
        return number
    require(span is not None and span[0] <= code <= span[1])
    return number


def _recorded_retest(value):
    """Read a retest threshold. Retest values only flag that a retest was recorded."""
    return _number(value)


def _thresholds(aux: Mapping | None):
    initial = np.full(len(AUXU_INITIAL_FIELDS), np.nan, dtype=np.float64)
    retest = np.full(len(AUXR_RETEST_FIELDS), np.nan, dtype=np.float64)
    status = math.nan
    if aux is None:
        return initial, retest, status
    for i, name in enumerate(AUXU_INITIAL_FIELDS):
        initial[i] = _validate_threshold(aux[name], _AUXU_SPANS[name])
    for i, name in enumerate(AUXR_RETEST_FIELDS):
        retest[i] = _recorded_retest(aux[name])
    status_code = _integer(aux["AUAEXSTS"], missing=True)
    require(status_code is None or status_code in (1, 2, 3))
    status = math.nan if status_code is None else float(status_code)
    return initial, retest, status


def _noise(aux: Mapping | None, auq: Mapping | None):
    rows = (aux, auq, auq, auq)
    fields = _NOISE_FIELDS
    codes = np.full(4, -1, dtype=np.int8)
    row_present = np.zeros(4, dtype=bool)
    for i, (row, name, allowed) in enumerate(zip(rows, fields, _NOISE_ALLOWED)):
        if row is None:
            continue
        row_present[i] = True
        code = _integer(row[name], missing=True)
        if code is not None:
            require(code in allowed)
            codes[i] = code
    missing = codes == -1
    return codes, missing, row_present


def _pressure(row: Mapping | None) -> tuple[float, bool]:
    if row is None:
        return math.nan, False
    vals = []
    for name, high in (("BPXSY1", 238), ("BPXSY2", 234), ("BPXSY3", 232)):
        value = _number(row[name])
        if math.isnan(value):
            continue
        require(value.is_integer() and 74 <= value <= high and int(value) % 2 == 0)
        vals.append(value)
    if not vals:
        return math.nan, False
    result = float(np.mean(np.asarray(vals, dtype=np.float64)))
    require(math.isfinite(result) and result > 0)
    return result, True


def _numeric_threshold(value):
    return math.isfinite(float(value)) and int(value) not in (666, 888)


def _hearing_summary(initial, retest, status):
    if status != 1.0:
        return math.nan, math.nan, math.nan, False
    # Exclude anyone with a recorded retest, since retests can mark asymmetric or
    # hard-to-measure hearing. Retest values never enter the outcome.
    if np.isfinite(retest).any():
        return math.nan, math.nan, math.nan, False
    first = {}
    for name, index in _AUXU_INDEX.items():
        first[name] = float(initial[index])
    required = tuple(dict.fromkeys((*SPEECH_BAND_FIELDS, *HIGHER_BAND_FIELDS,
                                   "AUXU1K2R", "AUXU1K2L")))
    if not all(_numeric_threshold(first[name]) for name in required):
        return math.nan, math.nan, math.nan, False
    if abs(first["AUXU1K1R"] - first["AUXU1K2R"]) > 10:
        return math.nan, math.nan, math.nan, False
    if abs(first["AUXU1K1L"] - first["AUXU1K2L"]) > 10:
        return math.nan, math.nan, math.nan, False
    speech_right = float(np.mean([first[name] for name in SPEECH_FIELDS[0]]))
    speech_left = float(np.mean([first[name] for name in SPEECH_FIELDS[1]]))
    higher_right = float(np.mean([first[name] for name in HIGHER_FIELDS[0]]))
    higher_left = float(np.mean([first[name] for name in HIGHER_FIELDS[1]]))
    speech = float((speech_right + speech_left) / 2.0)
    higher = float((higher_right + higher_left) / 2.0)
    contrast = higher - speech
    require(all(math.isfinite(x) for x in (speech, higher, contrast)))
    return speech, higher, contrast, True


@dataclass(frozen=True, slots=True, repr=False)
class PrivateRecordedHearingD119:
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
    age_spline4: np.ndarray
    female: np.ndarray
    race: np.ndarray
    education: np.ndarray
    pir: np.ndarray
    smoking: np.ndarray
    observed_fraction19: np.ndarray
    hba1c_percent: np.ndarray
    hba1c_observed: np.ndarray
    bmi_kg_m2: np.ndarray
    bmi_observed: np.ndarray
    mean_systolic_mmhg: np.ndarray
    systolic_observed: np.ndarray
    auxu_initial: np.ndarray
    auxr_retest: np.ndarray
    auaexsts: np.ndarray
    noise_categories: np.ndarray
    noise_missing: np.ndarray
    noise_row_present: np.ndarray
    speech_band_mean_dbhl: np.ndarray
    higher_band_mean_dbhl: np.ndarray
    higher_minus_speech_dbhl: np.ndarray
    hearing_domain: np.ndarray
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

    def __repr__(self):
        return "<PrivateRecordedHearingD119 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _array_equal(left, right) -> bool:
    return (
        isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
        and left.shape == right.shape and left.dtype == right.dtype
        and left.tobytes(order="C") == right.tobytes(order="C")
    )


def private_equal(left, right) -> bool:
    if type(left) is not PrivateRecordedHearingD119 or type(right) is not PrivateRecordedHearingD119:
        return False
    for item in fields(PrivateRecordedHearingD119):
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
        "state_or_profile_inference_performed": False,
        "clinical_effects_performed": False,
        "patient_content_emitted": False,
        "counts_disclosed": False,
        "encoder_fields_added": False,
        "mec_weights_used": True,
        "recorded_initial_thresholds_only": True,
        "retest_thresholds_used_as_outcomes": False,
        "final_audiogram_claimed": False,
        "hearing_loss_classification_created": False,
    }


_REPORT_KEYS = frozenset(_report(False))


def validate_report(report: object) -> None:
    try:
        require(type(report) is dict and set(report) == set(_REPORT_KEYS))
        require(report["schema"] == SCHEMA)
        require(type(report["combined_support"]) is bool)
        require(report["status"] == (
            "supported_source_only" if report["combined_support"] else "unsupported_source"))
        for key in (
            "clinical_analysis_performed", "state_or_profile_inference_performed",
            "clinical_effects_performed", "patient_content_emitted", "counts_disclosed",
            "encoder_fields_added", "retest_thresholds_used_as_outcomes",
            "final_audiogram_claimed", "hearing_loss_classification_created",
        ):
            require(type(report[key]) is bool and report[key] is False)
        for key in ("mec_weights_used", "recorded_initial_thresholds_only"):
            require(type(report[key]) is bool and report[key] is True)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


validate_aggregate = validate_report


def _private_from_tables(tables: Mapping) -> tuple[dict, PrivateRecordedHearingD119]:
    require(isinstance(tables, Mapping) and set(tables) == set(TABLE_KEYS))
    d2r = _load_d2r()
    kernel = _load_d2r_kernel()
    indexed = {}
    demos = _index_rows(tables["demo_g"], DEMO_COLUMNS)
    indexed["demo_g"] = demos
    require(bool(demos))
    for name in TABLE_KEYS[1:]:
        indexed[name] = _index_rows(tables[name], COLUMNS[name], demos)
    for row in demos.values():
        require(_integer(row["SDDSRVYR"], missing=False) == CYCLE_RELEASE["G"])

    roster = _build_roster(demos)
    phys = _build_phys_d2r(
        d2r, demos, indexed["cbc_g"], indexed["biopro_g"], indexed["smq_g"])
    roster_keys = roster["keys"]
    seqn = roster["seqn"]
    n = len(seqn)
    seqn_lookup = {str(int(value)): i for i, value in enumerate(seqn)}
    require(len(seqn_lookup) == n)
    phys_lookup = {} if phys is None else {str(int(value)): i for i, value in enumerate(phys.seqn)}
    require(len(phys_lookup) == (0 if phys is None else len(phys.seqn)))

    values = np.full((n, len(FIELDS)), np.nan, dtype=np.float64)
    observed = np.zeros((n, len(FIELDS)), dtype=bool)
    age_value = np.full(n, np.nan, dtype=np.float64)
    age_lower = np.full(n, np.nan, dtype=np.float64)
    age_upper = np.full(n, np.nan, dtype=np.float64)
    age_kind = np.full(n, -1, dtype=np.int8)
    age_eligible = np.zeros(n, dtype=bool)
    age_years = np.full(n, np.nan, dtype=np.float64)
    cov = {name: np.full(n, -1, dtype=np.int8)
           for name in ("female", "race", "education", "pir", "smoking")}
    hba1c = np.full(n, np.nan, dtype=np.float64)
    bmi = np.full(n, np.nan, dtype=np.float64)
    systolic = np.full(n, np.nan, dtype=np.float64)
    auxu = np.full((n, len(AUXU_INITIAL_FIELDS)), np.nan, dtype=np.float64)
    auxr = np.full((n, len(AUXR_RETEST_FIELDS)), np.nan, dtype=np.float64)
    status = np.full(n, np.nan, dtype=np.float64)
    noise = np.full((n, len(_NOISE_FIELDS)), -1, dtype=np.int8)
    noise_missing = np.ones((n, len(_NOISE_FIELDS)), dtype=bool)
    noise_row_present = np.zeros((n, len(_NOISE_FIELDS)), dtype=bool)
    speech = np.full(n, np.nan, dtype=np.float64)
    higher = np.full(n, np.nan, dtype=np.float64)
    contrast = np.full(n, np.nan, dtype=np.float64)
    hearing_domain = np.zeros(n, dtype=bool)
    eligible = np.zeros(n, dtype=bool)

    phys_values = None if phys is None else np.asarray(phys.values21, dtype=np.float64)
    phys_observed = None if phys is None else np.asarray(phys.observed21, dtype=bool)
    if phys is not None:
        require(phys_values.shape == phys_observed.shape == (len(phys.seqn), len(FIELDS)))
        require(np.isnan(phys_values[~phys_observed]).all()
                and np.isfinite(phys_values[phys_observed]).all())
        require(not np.asarray(phys_observed)[:, [_FIELD_INDEX["alt_got"], _FIELD_INDEX["ast_got"]]].any())

    for i, key in enumerate(seqn_lookup):
        demo = demos[key]
        raw_age = _whole_age(demo["RIDAGEYR"])
        age = _safe_age(d2r, demo["RIDAGEYR"])
        age_value[i], age_lower[i], age_upper[i], age_kind[i], age_eligible[i] = age
        age_years[i] = age_value[i] if age_kind[i] == 0 else (
            age_lower[i] if age_kind[i] == 2 else math.nan)
        smq_row = indexed["smq_g"].get(key)
        row_cov = _safe_covariates(d2r, demo, smq_row)
        for name, value in zip(cov, row_cov):
            cov[name][i] = value
        pidx = phys_lookup.get(key)
        if pidx is not None:
            values[i] = phys_values[pidx]
            observed[i] = phys_observed[pidx]
            # For rows the D2R builder accepted, take age and covariate coding from its
            # output so that the two frames agree exactly.
            for target, source in ((age_value, phys.age[0]), (age_lower, phys.age[1]),
                                   (age_upper, phys.age[2]), (age_kind, phys.age[3]),
                                   (age_eligible, phys.age[4])):
                target[i] = np.asarray(source)[pidx]
            age_years[i] = age_value[i] if age_kind[i] == 0 else (
                age_lower[i] if age_kind[i] == 2 else math.nan)
            for name in cov:
                cov[name][i] = np.asarray(phys.covariates[name])[pidx]

        ghb_row = indexed["ghb_g"].get(key)
        bmx_row = indexed["bmx_g"].get(key)
        bpx_row = indexed["bpx_g"].get(key)
        aux_row = indexed["aux_g"].get(key)
        auq_row = indexed["auq_g"].get(key)
        hba1c[i] = math.nan if ghb_row is None else _positive(ghb_row["LBXGH"])
        bmi[i] = math.nan if bmx_row is None else _positive(bmx_row["BMXBMI"])
        systolic[i], _systolic_observed = _pressure(bpx_row)
        auxu[i], auxr[i], status[i] = _thresholds(aux_row)
        noise[i], noise_missing[i], noise_row_present[i] = _noise(aux_row, auq_row)
        speech[i], higher[i], contrast[i], hearing_domain[i] = _hearing_summary(
            auxu[i], auxr[i], status[i])
        age_ok = raw_age is not None and 40 <= raw_age <= 69 and age_kind[i] == 0
        sex_ok = _integer(demo["RIAGENDR"], missing=True) in (1, 2)
        race_ok = _integer(demo["RIDRETH1"], missing=True) in (1, 2, 3, 4, 5)
        blood_ok = bool(observed[i, _RETAINED].any())
        context_ok = (
            age_ok and sex_ok and race_ok and blood_ok and hearing_domain[i]
            and math.isfinite(hba1c[i]) and hba1c[i] > 0
            and math.isfinite(bmi[i]) and bmi[i] > 0
            and math.isfinite(systolic[i]) and systolic[i] > 0
            and roster["weight"][i] > 0
        )
        eligible[i] = bool(context_ok)

    require(np.array_equal(seqn, roster["seqn"]))
    design_valid = _design_valid(roster)
    combined_support = bool(int(np.count_nonzero(eligible)) >= MIN_ELIGIBLE and design_valid)
    age_spline4 = np.full((n, 4), np.nan, dtype=np.float64)
    finite_age = np.isfinite(age_years)
    if finite_age.any():
        age_spline4[finite_age] = kernel.natural_spline_basis(age_years[finite_age])
    observed_fraction19 = (
        np.mean(observed[:, _RETAINED], axis=1, dtype=np.float64)
        if n else np.empty(0, dtype=np.float64)
    )
    require(all(array.shape == (n,) for array in (
        hba1c, bmi, systolic, status, speech, higher, contrast, eligible, hearing_domain,
        age_value, age_lower, age_upper, age_kind, age_eligible, age_years,
    )))
    require(values.shape == observed.shape == (n, len(FIELDS)))
    require(auxu.shape == (n, len(AUXU_INITIAL_FIELDS))
            and auxr.shape == (n, len(AUXR_RETEST_FIELDS)))
    require(noise.shape == noise_missing.shape == noise_row_present.shape == (n, 4))
    require(np.isfinite(speech[eligible]).all() and np.isfinite(higher[eligible]).all()
            and np.isfinite(contrast[eligible]).all())
    require(np.allclose(contrast[eligible], higher[eligible] - speech[eligible],
                        rtol=0, atol=1e-12))

    private = PrivateRecordedHearingD119(
        roster_keys, _freeze_rows(indexed), _readonly(seqn, np.int64),
        _readonly(roster["cycle"], np.int8), _readonly(values, np.float64),
        _readonly(observed, bool), _readonly(age_value, np.float64),
        _readonly(age_lower, np.float64), _readonly(age_upper, np.float64),
        _readonly(age_kind, np.int8), _readonly(age_eligible, bool),
        _readonly(age_years, np.float64), _readonly(age_spline4, np.float64),
        _readonly(cov["female"], np.int8), _readonly(cov["race"], np.int8),
        _readonly(cov["education"], np.int8), _readonly(cov["pir"], np.int8),
        _readonly(cov["smoking"], np.int8), _readonly(observed_fraction19, np.float64),
        _readonly(hba1c, np.float64), _readonly(np.isfinite(hba1c), bool),
        _readonly(bmi, np.float64), _readonly(np.isfinite(bmi), bool),
        _readonly(systolic, np.float64), _readonly(np.isfinite(systolic), bool),
        _readonly(auxu, np.float64), _readonly(auxr, np.float64),
        _readonly(status, np.float64), _readonly(noise, np.int8),
        _readonly(noise_missing, bool), _readonly(noise_row_present, bool),
        _readonly(speech, np.float64), _readonly(higher, np.float64),
        _readonly(contrast, np.float64), _readonly(hearing_domain, bool),
        _readonly(roster["weight"], np.float64), _readonly(eligible, bool),
        _readonly(np.arange(n, dtype=np.int64), np.int64), roster_keys,
        _readonly(roster["seqn"], np.int64), _readonly(roster["cycle"], np.int8),
        _readonly(roster["weight"], np.float64), _readonly(roster["stratum"], np.int64),
        _readonly(roster["psu"], np.int64), bool(design_valid), True, False,
        combined_support,
    )
    return _report(combined_support), private


def project_tables(tables: Mapping):
    """Build the support report and private arrays from cycle G rows passed in."""
    try:
        report, private = _private_from_tables(tables)
        validate_report(report)
        validate_private(private)
        return report, private
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


project = project_tables
build = project_tables
qualify_sources = project_tables


def validate_private(value):
    try:
        require(type(value) is PrivateRecordedHearingD119)
        require(type(value.design_valid) is bool)
        require(type(value.source_complete) is bool and value.source_complete is True
                and type(value.unresolved) is bool and value.unresolved is False
                and type(value.combined_support) is bool)
        for item in fields(PrivateRecordedHearingD119):
            value_item = getattr(value, item.name)
            if isinstance(value_item, np.ndarray):
                require(value_item.flags.writeable is False)
        n = len(value.seqn)
        require(value.seqn.shape == value.cycle.shape == value.weight.shape
                == value.eligible.shape == value.design_index.shape == (n,))
        require(value.values21.shape == value.observed21.shape == (n, len(FIELDS)))
        require(value.age_spline4.shape == (n, 4))
        require(value.auxu_initial.shape == (n, len(AUXU_INITIAL_FIELDS))
                and value.auxr_retest.shape == (n, len(AUXR_RETEST_FIELDS)))
        require(value.noise_categories.shape == value.noise_missing.shape
                == value.noise_row_present.shape == (n, 4))
        require(value.roster_seqn.shape == value.roster_cycle.shape
                == value.roster_weight.shape == value.roster_stratum.shape
                == value.roster_psu.shape == (n,))
        require(np.array_equal(value.seqn, value.roster_seqn)
                and np.array_equal(value.cycle, value.roster_cycle)
                and np.array_equal(value.weight, value.roster_weight)
                and np.array_equal(value.design_index, np.arange(n, dtype=np.int64)))
        require(np.isin(value.cycle, (CYCLE_INDEX["G"],)).all())
        require(np.isfinite(value.weight).all() and np.all(value.weight > 0))
        require(np.all(value.values21[~value.observed21] != value.values21[~value.observed21]))
        require(np.isfinite(value.values21[value.observed21]).all())
        require(np.isfinite(value.observed_fraction19).all()
                and np.all((value.observed_fraction19 >= 0) & (value.observed_fraction19 <= 1)))
        require(np.all(value.noise_missing == (value.noise_categories == -1)))
        require(np.all(value.noise_missing[~value.noise_row_present]))
        require(np.isin(value.noise_categories[:, 0], (-1, 1, 2, 7, 9)).all())
        require(np.isin(value.noise_categories[:, 1], (-1, 1, 2, 7, 9)).all())
        require(np.isin(value.noise_categories[:, 2], (-1, 1, 2, 3, 7, 9)).all())
        require(np.isin(value.noise_categories[:, 3], (-1, 1, 2, 7, 9)).all())
        require(value.combined_support == bool(
            int(np.count_nonzero(value.eligible)) >= MIN_ELIGIBLE and value.design_valid))
        require(np.isfinite(value.speech_band_mean_dbhl[value.hearing_domain]).all()
                and np.isfinite(value.higher_band_mean_dbhl[value.hearing_domain]).all()
                and np.isfinite(value.higher_minus_speech_dbhl[value.hearing_domain]).all())
        require(np.isnan(value.speech_band_mean_dbhl[~value.hearing_domain]).all()
                and np.isnan(value.higher_band_mean_dbhl[~value.hearing_domain]).all()
                and np.isnan(value.higher_minus_speech_dbhl[~value.hearing_domain]).all())
        require(np.all(value.eligible <= value.hearing_domain))
        require(np.all(value.eligible <= value.hba1c_observed)
                and np.all(value.eligible <= value.bmi_observed)
                and np.all(value.eligible <= value.systolic_observed))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateRecordedHearingD119) -> Mapping[str, object]:
    """Return the read-only arrays used by the D119 effect step."""
    validate_private(value)
    return MappingProxyType({
        "seqn": value.seqn,
        "cycle": value.cycle,
        "values21": value.values21,
        "observed21": value.observed21,
        "age_value": value.age_value,
        "age_lower": value.age_lower,
        "age_upper": value.age_upper,
        "age_kind": value.age_kind,
        "age_eligible": value.age_eligible,
        "age_years": value.age_years,
        "age_spline4": value.age_spline4,
        "female": value.female,
        "race": value.race,
        "education": value.education,
        "pir": value.pir,
        "smoking": value.smoking,
        "observed_fraction19": value.observed_fraction19,
        "hba1c_percent": value.hba1c_percent,
        "hba1c_observed": value.hba1c_observed,
        "bmi_kg_m2": value.bmi_kg_m2,
        "bmi_observed": value.bmi_observed,
        "mean_systolic_mmhg": value.mean_systolic_mmhg,
        "systolic_observed": value.systolic_observed,
        "noise_categories": value.noise_categories,
        "noise_missing": value.noise_missing,
        "noise_row_present": value.noise_row_present,
        "speech_band_mean_dbhl": value.speech_band_mean_dbhl,
        "higher_band_mean_dbhl": value.higher_band_mean_dbhl,
        "higher_minus_speech_dbhl": value.higher_minus_speech_dbhl,
        "hearing_domain": value.hearing_domain,
        "eligible": value.eligible,
        "weight": value.weight,
        "design_index": value.design_index,
        "roster_seqn": value.roster_seqn,
        "roster_cycle": value.roster_cycle,
        "roster_weight": value.roster_weight,
        "roster_stratum": value.roster_stratum,
        "roster_psu": value.roster_psu,
        "combined_support": _readonly(value.combined_support, bool),
    })

