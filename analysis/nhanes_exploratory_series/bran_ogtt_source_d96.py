"""Source checks for the NHANES F and G oral glucose challenge (D96).

The caller supplies projected numeric rows from hash-checked NHANES files. This
module does no file I/O, source checking, model inference or effect estimation.
It reuses only the original D2R F/G physiology builder. The challenge, fasting
glucose, HbA1c and BMI fields stay outside the encoder input. The private result
keeps a canonical copy of every projected row for a later replay check.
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


ERROR = "bran_ogtt_source_d96_invalid"
SCHEMA = "bran-ogtt-source-d96-v1"
CYCLES = ("F", "G")
CYCLE_INDEX = {"F": 0, "G": 1}
CYCLE_RELEASE = {"F": 6, "G": 7}
CYCLE_LABELS = ("2009-2010", "2011-2012")
MIN_CYCLE_PEOPLE = 200
MAX_CYCLE_FRAME = 25_000
MAX_ROWS_PER_TABLE = MAX_CYCLE_FRAME

# These are the exact D2R 0918 projected columns.  RIDEXPRG is the one
# versioned DEMO addition required by the D96 source specification.
DEMO_COLUMNS = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
    "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "RIDEXPRG",
)
D2R_DEMO_COLUMNS = DEMO_COLUMNS[:-1]
OLD_DEMO_COLUMNS = D2R_DEMO_COLUMNS
CBC_COLUMNS = (
    "SEQN", "LBXHCT", "LBXHGB", "LBXMCHSI", "LBXMC", "LBXMCVSI",
    "LBXPLTSI", "LBXRBCSI", "LBXRDW", "LBXWBCSI",
)
BIOPRO_COLUMNS = (
    "SEQN", "LBXSAL", "LBXSATSI", "LBXSASSI", "LBXSTB", "LBXSBU",
    "LBXSC3SI", "LBXSCLSI", "LBXSCR", "LBXSGL", "LBXSKSI", "LBXSTP",
    "LBXSNASI",
)
OLD_BIOPRO_COLUMNS = BIOPRO_COLUMNS
SMQ_COLUMNS = ("SEQN", "SMQ020", "SMQ040")
OGTT_COLUMNS = (
    "SEQN", "LBXGLT", "WTSOG2YR", "GTDCODE", "GTXDRANK", "GTDDR2MN",
    "PHAFSTHR", "PHAFSTMN",
)
GLU_COLUMNS = ("SEQN", "LBXGLU")
GHB_COLUMNS = ("SEQN", "LBXGH")
BMX_COLUMNS = ("SEQN", "BMXBMI")

OLD_KEYS = tuple(
    f"{kind}_{cycle.lower()}"
    for cycle in CYCLES
    for kind in ("demo", "cbc", "biopro", "smq")
)
NEW_KEYS = tuple(
    f"{kind}_{cycle.lower()}"
    for cycle in CYCLES
    for kind in ("ogtt", "glu", "ghb", "bmx")
)
ALL_KEYS = OLD_KEYS + NEW_KEYS
COLUMNS = MappingProxyType({
    **{f"demo_{cycle.lower()}": DEMO_COLUMNS for cycle in CYCLES},
    **{f"cbc_{cycle.lower()}": CBC_COLUMNS for cycle in CYCLES},
    **{f"biopro_{cycle.lower()}": BIOPRO_COLUMNS for cycle in CYCLES},
    **{f"smq_{cycle.lower()}": SMQ_COLUMNS for cycle in CYCLES},
    **{f"ogtt_{cycle.lower()}": OGTT_COLUMNS for cycle in CYCLES},
    **{f"glu_{cycle.lower()}": GLU_COLUMNS for cycle in CYCLES},
    **{f"ghb_{cycle.lower()}": GHB_COLUMNS for cycle in CYCLES},
    **{f"bmx_{cycle.lower()}": BMX_COLUMNS for cycle in CYCLES},
})
TYPE_REGISTRY = MappingProxyType({
    name: MappingProxyType({column: "numeric" for column in columns})
    for name, columns in COLUMNS.items()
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
        "LBXGLT": "mg/dL", "LBXGLU": "mg/dL", "LBXGH": "percent",
        "BMXBMI": "kg/m2", "WTSOG2YR": "survey_weight",
    },
    "encoder_fields": list(FIELDS),
    "new_fields_excluded_from_encoder": [
        "LBXGLT", "LBXGLU", "LBXGH", "BMXBMI", "WTSOG2YR", "GTDCODE",
        "GTXDRANK", "GTDDR2MN", "PHAFSTHR", "PHAFSTMN", "RIDEXPRG",
    ],
    "full_roster_weight": "WTSOG2YR",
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
            # All projected fields are numeric.  The person key is checked
            # separately because it must be a positive integer-valued double.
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
    # D2R's historical typed-age eligibility reflects its older adult domain.
    # D96 fixes a broader reported-age domain, 20 through 79, while retaining
    # the same value, censoring bounds and kind representation.
    eligible = bool(raw >= 20 and raw <= 79 and int(kind) == 0)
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
    return (
        _integer(demo["RIAGENDR"], missing=True) in (1, 2)
        and _integer(demo["RIDRETH1"], missing=True) in (1, 2, 3, 4, 5)
    )


def _build_phys_d2r(d2r, cycle, demos, cbc, biopro, smq):
    """Build only valid-context rows and return None when no CBC anchor exists."""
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
    # D96 uses only the OGTT design. The old builder's MEC weight is
    # therefore neutralized in its private call so a legacy MEC PSU rule
    # cannot drop otherwise valid D96 physiology. Original DEMO rows and
    # values stay unchanged in source_rows.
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
            cycle, builder_demos, builder_cbc, builder_bio, builder_smq,
            n_cycles=len(d2r.CYCLES_0918))
    except Exception:
        raise ValueError(ERROR) from None


def _build_roster(cycle: str, demo: Mapping, ogtt: Mapping):
    keys, seqn, weights, strata, psus = [], [], [], [], []
    for key, row in ogtt.items():
        weight = _positive(row["WTSOG2YR"])
        if not math.isfinite(weight):
            continue
        d = demo[key]
        stratum = _integer(d["SDMVSTRA"], missing=True)
        psu = _integer(d["SDMVPSU"], missing=True)
        require(stratum is not None and stratum > 0 and psu is not None and psu > 0)
        keys.append(f"{cycle}:{key}")
        seqn.append(int(key))
        weights.append(weight)
        strata.append(stratum)
        psus.append(psu)
    require(len(keys) <= MAX_CYCLE_FRAME)
    return {
        "keys": tuple(keys),
        "seqn": np.asarray(seqn, dtype=np.int64),
        "cycle": np.full(len(keys), CYCLE_INDEX[cycle], dtype=np.int8),
        "weights": np.asarray(weights, dtype=np.float64),
        "stratum": np.asarray(strata, dtype=np.int64),
        "psu": np.asarray(psus, dtype=np.int64),
    }


def _design_valid(rosters: Mapping[str, Mapping]) -> bool:
    sets = []
    valid = True
    for cycle in CYCLES:
        strata = rosters[cycle]["stratum"]
        psus = rosters[cycle]["psu"]
        sets.append(set(int(x) for x in np.unique(strata)))
        for stratum in np.unique(strata):
            valid = valid and len(np.unique(psus[strata == stratum])) >= 2
    return bool(valid and sets[0].isdisjoint(sets[1]))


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
class PrivateOgttSourceD96:
    """In-memory D96 source handoff.

    The carrier cannot be serialized because it holds source projection
    values and survey design information.
    """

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
        return "<PrivateD96OgttSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right) -> bool:
    if type(left) is not PrivateOgttSourceD96 or type(right) is not PrivateOgttSourceD96:
        return False
    for item in fields(PrivateOgttSourceD96):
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
        "mec_weights_used": False,
        "fasting_only_weights_used": False,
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
        "mec_weights_used", "fasting_only_weights_used", "roster_counts_disclosed",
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


validate_report = validate_aggregate


def _analysis_rows(d2r, cycle: str, build, demos, smq, ogtt, glu, ghb, bmx, roster):
    phys = {} if build is None else {str(int(key)): i for i, key in enumerate(build.seqn)}
    out = []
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
        ogtt_value = _positive(ogtt[key]["LBXGLT"])
        glu_value = _positive(glu[key]["LBXGLU"]) if key in glu else math.nan
        ghb_value = _positive(ghb[key]["LBXGH"]) if key in ghb else math.nan
        bmi_value = _positive(bmx[key]["BMXBMI"]) if key in bmx else math.nan
        ogtt_observed = math.isfinite(ogtt_value)
        glu_observed = math.isfinite(glu_value)
        ghb_observed = math.isfinite(ghb_value)
        bmi_observed = math.isfinite(bmi_value)
        raw_age = _integer(demo["RIDAGEYR"], missing=True)
        raw_sex = _integer(demo["RIAGENDR"], missing=True)
        raw_race = _integer(demo["RIDRETH1"], missing=True)
        gtd = _integer(ogtt[key]["GTDCODE"], missing=True)
        rank = _integer(ogtt[key]["GTXDRANK"], missing=True)
        # The documented draw-time field is numeric minutes.  Unlike the
        # fasting hour and minute components, it is not required to be an
        # integer-valued measurement.
        draw = _number(ogtt[key]["GTDDR2MN"])
        fasting_h = _integer(ogtt[key]["PHAFSTHR"], missing=True)
        fasting_m = _integer(ogtt[key]["PHAFSTMN"], missing=True)
        pregnancy = _number(demo["RIDEXPRG"])
        cbc_observed = int(np.count_nonzero(observed[:9])) >= 2
        fast_ok = (
            fasting_h is not None and fasting_m is not None and fasting_h >= 0
            and 0 <= fasting_m < 60 and 60 * fasting_h + fasting_m >= 540
        )
        eligible = bool(
            raw_age is not None and 20 <= raw_age <= 79 and age[3] == 0 and age[4]
            and raw_sex in (1, 2) and raw_race in (1, 2, 3, 4, 5)
            and cbc_observed and ogtt_observed and glu_observed and ghb_observed and bmi_observed
            and math.isfinite(roster["weights"][ri]) and roster["weights"][ri] > 0
            and gtd == 0 and rank == 1 and math.isfinite(draw) and 105 <= draw <= 135
            and fast_ok and pregnancy != 1
        )
        out.append({
            "key": f"{cycle}:{key}", "seqn": int(key), "cycle": CYCLE_INDEX[cycle],
            "values": values, "observed": observed, "age": age, "cov": cov,
            "pregnancy": pregnancy, "ogtt": ogtt_value, "ogtt_observed": ogtt_observed,
            "glu": glu_value, "glu_observed": glu_observed, "ghb": ghb_value,
            "ghb_observed": ghb_observed, "bmi": bmi_value, "bmi_observed": bmi_observed,
            "eligible": eligible,
        })
    return out


def _private_from_tables(tables: Mapping) -> tuple[dict, PrivateOgttSourceD96]:
    require(isinstance(tables, Mapping) and set(tables) == set(ALL_KEYS))
    d2r = _load_d2r()
    indexed = {}
    demos = {}
    for cycle in CYCLES:
        suffix = cycle.lower()
        demo = _index_rows(tables[f"demo_{suffix}"], DEMO_COLUMNS)
        require(len(demo) <= MAX_CYCLE_FRAME)
        release = CYCLE_RELEASE[cycle]
        for row in demo.values():
            require(_integer(row["SDDSRVYR"], missing=True) == release)
        demos[cycle] = demo
        demo_keys = set(demo)
        indexed[f"cbc_{suffix}"] = _index_rows(tables[f"cbc_{suffix}"], CBC_COLUMNS, demo_keys)
        indexed[f"biopro_{suffix}"] = _index_rows(tables[f"biopro_{suffix}"], BIOPRO_COLUMNS, demo_keys)
        indexed[f"smq_{suffix}"] = _index_rows(tables[f"smq_{suffix}"], SMQ_COLUMNS, demo_keys)
        indexed[f"ogtt_{suffix}"] = _index_rows(tables[f"ogtt_{suffix}"], OGTT_COLUMNS, demo_keys)
        indexed[f"glu_{suffix}"] = _index_rows(tables[f"glu_{suffix}"], GLU_COLUMNS, demo_keys)
        indexed[f"ghb_{suffix}"] = _index_rows(tables[f"ghb_{suffix}"], GHB_COLUMNS, demo_keys)
        indexed[f"bmx_{suffix}"] = _index_rows(tables[f"bmx_{suffix}"], BMX_COLUMNS, demo_keys)
        for name in (f"cbc_{suffix}", f"biopro_{suffix}", f"smq_{suffix}", f"ogtt_{suffix}",
                     f"glu_{suffix}", f"ghb_{suffix}", f"bmx_{suffix}"):
            require(len(indexed[name]) <= MAX_CYCLE_FRAME)
        indexed[f"demo_{suffix}"] = demo

    rosters = {cycle: _build_roster(cycle, demos[cycle], indexed[f"ogtt_{cycle.lower()}"])
               for cycle in CYCLES}
    builds = {}
    for cycle in CYCLES:
        suffix = cycle.lower()
        builds[cycle] = _build_phys_d2r(
            d2r, cycle, demos[cycle], indexed[f"cbc_{suffix}"], indexed[f"biopro_{suffix}"],
            indexed[f"smq_{suffix}"])

    rows = []
    for cycle in CYCLES:
        suffix = cycle.lower()
        rows.extend(_analysis_rows(
            d2r, cycle, builds[cycle], demos[cycle], indexed[f"smq_{suffix}"],
            indexed[f"ogtt_{suffix}"], indexed[f"glu_{suffix}"], indexed[f"ghb_{suffix}"],
            indexed[f"bmx_{suffix}"], rosters[cycle]))
    roster_keys = tuple(key for cycle in CYCLES for key in rosters[cycle]["keys"])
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
    cycle = np.asarray([item["cycle"] for item in rows], dtype=np.int8)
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
    roster_seqn = np.concatenate([rosters[c]["seqn"] for c in CYCLES]) if n else np.empty(0, np.int64)
    roster_cycle = np.concatenate([rosters[c]["cycle"] for c in CYCLES]) if n else np.empty(0, np.int8)
    roster_weight = np.concatenate([rosters[c]["weights"] for c in CYCLES]) if n else np.empty(0, np.float64)
    roster_stratum = np.concatenate([rosters[c]["stratum"] for c in CYCLES]) if n else np.empty(0, np.int64)
    roster_psu = np.concatenate([rosters[c]["psu"] for c in CYCLES]) if n else np.empty(0, np.int64)
    design_index = np.arange(n, dtype=np.int64)
    design_valid = _design_valid(rosters)
    support = bool(
        design_valid and all(int(np.count_nonzero(eligible & (cycle == CYCLE_INDEX[c]))) >= MIN_CYCLE_PEOPLE
                             for c in CYCLES)
    )
    private = PrivateOgttSourceD96(
        tuple(roster_keys), _freeze_rows(indexed), _readonly(seqn, np.int64), _readonly(cycle, np.int8),
        _readonly(values, np.float64), _readonly(observed, bool),
        _readonly(age_value, np.float64), _readonly(age_lower, np.float64), _readonly(age_upper, np.float64),
        _readonly(age_kind, np.int8), _readonly(age_eligible, bool), _readonly(age_years, np.float64),
        _readonly(cov["female"], np.int8), _readonly(cov["race"], np.int8),
        _readonly(cov["education"], np.int8), _readonly(cov["pir"], np.int8), _readonly(cov["smoking"], np.int8),
        _readonly(pregnancy, np.float64), _readonly(ogtt, np.float64), _readonly(ogtt_observed, bool),
        _readonly(glu, np.float64), _readonly(glu_observed, bool), _readonly(ghb, np.float64),
        _readonly(ghb_observed, bool), _readonly(bmi, np.float64), _readonly(bmi_observed, bool),
        _readonly(roster_weight, np.float64), _readonly(eligible, bool), _readonly(design_index, np.int64),
        roster_keys, _readonly(roster_seqn, np.int64), _readonly(roster_cycle, np.int8),
        _readonly(roster_weight, np.float64), _readonly(roster_stratum, np.int64), _readonly(roster_psu, np.int64),
        bool(design_valid), True, False, support)
    return _report(support), private


def project_tables(tables: Mapping):
    """Project caller-owned F/G rows without opening a source file."""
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
build = project_tables
qualify_sources = project_tables


def aggregate_support(value: PrivateOgttSourceD96 | Mapping) -> dict:
    try:
        if isinstance(value, PrivateOgttSourceD96):
            result = _report(value.combined_support)
        else:
            result = dict(value)
        _validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def effect_arrays(value: PrivateOgttSourceD96) -> Mapping[str, object]:
    """Expose a read-only private mapping for the later state/effect bridge."""
    require(type(value) is PrivateOgttSourceD96)
    fraction = (
        np.mean(value.observed21[:, _RETAINED], axis=1)
        if len(value.observed21) else np.empty(0, dtype=np.float64)
    )
    return MappingProxyType({
        "seqn": value.seqn,
        "cycle": value.cycle,
        "cycle_index": value.cycle,
        "eligible": value.eligible,
        "ogtt_mg_dl": value.ogtt_mg_dl,
        "ogtt": value.ogtt_mg_dl,
        "ogtt_observed": value.ogtt_observed,
        "fasting_glucose_mg_dl": value.fasting_glucose_mg_dl,
        "fasting_glucose": value.fasting_glucose_mg_dl,
        "fasting_glucose_observed": value.fasting_glucose_observed,
        "hba1c_percent": value.hba1c_percent,
        "hba1c": value.hba1c_percent,
        "hba1c_observed": value.hba1c_observed,
        "bmi_kg_m2": value.bmi_kg_m2,
        "bmi": value.bmi_kg_m2,
        "bmi_observed": value.bmi_observed,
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
OGTT_F_COLUMNS = OGTT_COLUMNS
OGTT_G_COLUMNS = OGTT_COLUMNS
GLU_F_COLUMNS = GLU_COLUMNS
GLU_G_COLUMNS = GLU_COLUMNS
GHB_F_COLUMNS = GHB_COLUMNS
GHB_G_COLUMNS = GHB_COLUMNS
BMX_F_COLUMNS = BMX_COLUMNS
BMX_G_COLUMNS = BMX_COLUMNS
DEMO_F_COLUMNS = DEMO_COLUMNS
DEMO_G_COLUMNS = DEMO_COLUMNS
CBC_F_COLUMNS = CBC_COLUMNS
CBC_G_COLUMNS = CBC_COLUMNS
BIOPRO_F_COLUMNS = BIOPRO_COLUMNS
BIOPRO_G_COLUMNS = BIOPRO_COLUMNS
SMQ_F_COLUMNS = SMQ_COLUMNS
SMQ_G_COLUMNS = SMQ_COLUMNS
