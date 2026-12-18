"""NHANES cohort construction for D2R Stage B. Takes row iterables and returns in-memory arrays.

The only file opened here is read by ``parse_mortality_file``, one NCHS
public-use linked mortality fixed-width file passed in by the backend. XPORT
bytes are parsed only by the existing project reader
``bran_nhanes_source_reader_v1.iter_xport_projection`` inside the backend.

Two cohorts are built.
* 2005 to 2008 (cycles D and E) reuses the hash-checked private cache
  ``linked.npz`` produced by ``run_bran_nhanes_v5_subtype_admission`` with its
  typed age, CBC anchors, chemistry calibration and survey design. Covariates
  and mortality are joined through the cache's own salted person token, which
  is recomputed from DEMO SEQN with the bridge's ``_token`` function.
* 2009 to 2018 (cycles F to J) is new and encoder-unseen. It mirrors the
  existing D and E construction rules (two-observed-CBC anchor, codebook unit
  rules, typed age with the 80-year top code, positive-weight full design).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import math
from numbers import Real
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bran_clinical_semantics_v1 import CANONICAL_UNITS, CBC_FIELDS, NHANES_CBC_CODES, canonicalize_cbc, decode_age
from bran_clinical_chemistry_semantics_v1 import CHEMISTRY_FIELDS
from bran_nhanes_chemistry_binding_v1 import NHANES_BIOPRO_RULES
from bran_nhanes_joint_labs_v1 import FIELDS
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
from bran_nhanes_v5_subtype_bridge_v1 import _age_arrays, _token

ERROR = "d2r_nhanes_contract_failed"

CYCLES_0918 = {"F": ("2009-2010", 6), "G": ("2011-2012", 7), "H": ("2013-2014", 8),
               "I": ("2015-2016", 9), "J": ("2017-2018", 10)}
CYCLES_0508 = {"D": ("2005-2006", 4), "E": ("2007-2008", 5)}
DEMO_COLUMNS = ("SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR",
                "WTMEC2YR", "SDMVPSU", "SDMVSTRA")
COVARIATE_DEMO_COLUMNS = ("SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR")
SMQ_COLUMNS = ("SEQN", "SMQ020", "SMQ040")
CBC_COLUMNS = ("SEQN",) + tuple(NHANES_CBC_CODES)
_RULES = NHANES_BIOPRO_RULES["E"]
BIOPRO_COLUMNS = ("SEQN",) + tuple(rule.column for rule in _RULES.values())
MORTALITY_FILE = "NHANES_{label}_MORT_2019_PUBLIC.dat"
# NCHS 2019 public-use linked mortality layout (1-based inclusive columns).
# SEQN 1-6, ELIGSTAT 15, MORTSTAT 16, UCOD_LEADING 17-19, PERMTH_INT 43-45,
# PERMTH_EXM 46-48.
MORTALITY_LAYOUT = {"SEQN": (0, 6), "ELIGSTAT": (14, 15), "MORTSTAT": (15, 16),
                    "UCOD_LEADING": (16, 19), "PERMTH_INT": (42, 45), "PERMTH_EXM": (45, 48)}

EDUCATION_LEVELS = ("less_than_high_school", "high_school_or_ged", "more_than_high_school", "missing")
PIR_LEVELS = ("below_1_3", "1_3_to_below_3_5", "3_5_or_more", "missing")
SMOKING_LEVELS = ("never", "former", "current", "missing")
RACE_LEVELS = (1, 2, 3, 4, 5)  # RIDRETH1 codes. 3 is the reference (non-Hispanic White).


class NHANESContractError(ValueError):
    pass


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise NHANESContractError(code)


def _finite(value) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _code(value) -> int | None:
    number = _finite(value)
    return int(number) if number is not None and number.is_integer() else None


# Covariate coding (prespecified)
def code_sex(value) -> int:
    code = _code(value)
    require(code in (1, 2), "d2r_sex_code_invalid")
    return 1 if code == 2 else 0  # female indicator


def code_race(value) -> int:
    code = _code(value)
    require(code in RACE_LEVELS, "d2r_race_code_invalid")
    return code


def code_education(value) -> int:
    code = _code(value)
    if code in (1, 2):
        return 0
    if code == 3:
        return 1
    if code in (4, 5):
        return 2
    return 3


def code_pir(value) -> int:
    number = _finite(value)
    if number is None or number < 0:
        return 3
    if number < 1.3:
        return 0
    if number < 3.5:
        return 1
    return 2


def code_smoking(smq020, smq040) -> int:
    ever = _code(smq020)
    now = _code(smq040)
    if ever == 2:
        return 0
    if ever == 1 and now == 3:
        return 1
    if ever == 1 and now in (1, 2):
        return 2
    return 3


def decode_age_2007_2018(value):
    """2007 to 2018 RIDAGEYR share one rule, 0 to 79 reported and 80 meaning 80+.

    The canonical decoder implements that rule for cycle E. The DEMO_F to
    DEMO_J codebooks document the same 80-year top code, so this wrapper
    calls the canonical decoder with the cycle E rule rather than
    re-implementing typed age.
    """
    return decode_age("nhanes", value, cycle="E")


def encode_typed_age(age_observation) -> tuple[float, float, float, int, bool]:
    return _age_arrays(SimpleNamespace(age=age_observation))


# In-memory cohort frame
@dataclass(frozen=True, repr=False)
class CohortFrame:
    name: str
    cycle_labels: tuple
    values21: np.ndarray
    observed21: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    age_eligible: np.ndarray
    age_years: np.ndarray
    age_topcoded: np.ndarray
    female: np.ndarray
    race: np.ndarray
    education: np.ndarray
    pir: np.ndarray
    smoking: np.ndarray
    cycle_index: np.ndarray
    weight: np.ndarray
    design_index: np.ndarray
    design_stratum: np.ndarray
    design_psu: np.ndarray
    seqn: np.ndarray
    retinal_grade: np.ndarray
    split: np.ndarray
    encoder_exposed: bool

    def __post_init__(self):
        n = len(self.values21)
        require(self.values21.shape == self.observed21.shape == (n, len(FIELDS)), "d2r_frame_lab_shape")
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray) and f.name not in ("values21", "observed21", "design_stratum",
                                                            "design_psu"):
                require(v.shape == (n,), "d2r_frame_vector_shape_" + f.name)
            if isinstance(v, np.ndarray):
                c = v.copy()
                c.setflags(write=False)
                object.__setattr__(self, f.name, c)
        require(self.design_stratum.shape == self.design_psu.shape, "d2r_frame_design_shape")
        require(np.all(self.observed21[:, [FIELDS.index(f) for f in ("alt_got", "ast_got")]] == False),
                "d2r_frame_deferred_fields_observed")
        require(np.all(np.isnan(self.values21[~self.observed21])), "d2r_frame_missing_not_nan")

    @property
    def n(self) -> int:
        return len(self.values21)

    def __repr__(self):
        return "<PrivateD2RCohortFrame>"

    def __reduce__(self):
        raise TypeError("d2r_private_frame_not_serialisable")


@dataclass(frozen=True, repr=False)
class MortalityFrame:
    eligible: np.ndarray
    dead: np.ndarray
    ucod: np.ndarray
    months: np.ndarray

    def __repr__(self):
        return "<PrivateD2RMortalityFrame>"

    def __reduce__(self):
        raise TypeError("d2r_private_mortality_not_serialisable")


# 2009 to 2018 cycle builder
def _index_rows(rows: Iterable[Mapping], required: tuple, demos: Mapping | None) -> dict:
    out = {}
    for row in rows:
        require(isinstance(row, Mapping) and set(required).issubset(row), "d2r_row_schema")
        key = nhanes_numeric_key(row["SEQN"])
        require(key not in out, "d2r_duplicate_seqn")
        if demos is not None:
            require(key in demos, "d2r_orphan_row")
        out[key] = row
    return out


def _cbc_values(row) -> tuple[np.ndarray, np.ndarray]:
    values = np.full(len(FIELDS), np.nan)
    observed = np.zeros(len(FIELDS), bool)
    for code, field in NHANES_CBC_CODES.items():
        item = canonicalize_cbc(field, row[code], CANONICAL_UNITS[field], provenance=1)
        if item.observed and item.value > 0:
            j = FIELDS.index(field)
            values[j], observed[j] = item.value, True
    return values, observed


def _chemistry(row, values, observed) -> None:
    for field, rule in _RULES.items():
        if rule.multiplier is None:
            continue  # ALT and AST stay deferred, matching the D and E rules
        number = _finite(row[rule.column])
        if number is None or number < 0:
            continue
        converted = number * rule.multiplier
        if not math.isfinite(converted):
            continue
        j = FIELDS.index(field)
        values[j], observed[j] = converted, True


@dataclass(frozen=True, repr=False)
class CycleBuild:
    cycle: str
    seqn: np.ndarray
    values21: np.ndarray
    observed21: np.ndarray
    age: tuple
    covariates: dict
    weight: np.ndarray
    design_row: np.ndarray
    design_weight: np.ndarray
    design_stratum: np.ndarray
    design_psu: np.ndarray

    def __repr__(self):
        return "<PrivateD2RCycleBuild>"

    def __reduce__(self):
        raise TypeError("d2r_private_cycle_not_serialisable")


def build_cycle_0918(cycle, demo_rows, cbc_rows, biopro_rows, smq_rows, n_cycles: int) -> CycleBuild:
    require(cycle in CYCLES_0918, "d2r_cycle_unsupported")
    release = CYCLES_0918[cycle][1]
    demos = _index_rows(demo_rows, DEMO_COLUMNS, None)
    for row in demos.values():
        require(nhanes_numeric_key(row["SDDSRVYR"]) == str(release), "d2r_cycle_release_mismatch")
    cbc = _index_rows(cbc_rows, CBC_COLUMNS, demos)
    chem = _index_rows(biopro_rows, BIOPRO_COLUMNS, demos)
    smq = _index_rows(smq_rows, SMQ_COLUMNS, demos)
    # Full positive-weight design, independent of laboratory availability.
    design_keys = []
    design_weight = []
    design_stratum = []
    design_psu = []
    for key, row in demos.items():
        weight = _finite(row["WTMEC2YR"])
        if weight is None or weight <= 0:
            continue
        stratum = _code(row["SDMVSTRA"])
        psu = _code(row["SDMVPSU"])
        require(stratum is not None and psu is not None and stratum > 0 and 0 < psu < 10, "d2r_design_code")
        design_keys.append(key)
        design_weight.append(weight / n_cycles)
        design_stratum.append(stratum)
        design_psu.append(stratum * 10 + psu)
    design_lookup = {key: i for i, key in enumerate(design_keys)}
    seqn, values, observed, ages, covs, weights, rows = [], [], [], [], [], [], []
    for key, row in cbc.items():
        v, o = _cbc_values(row)
        if o[: len(CBC_FIELDS)].sum() < 2:
            continue
        if key in chem:
            _chemistry(chem[key], v, o)
        demo = demos[key]
        age = encode_typed_age(decode_age_2007_2018(demo["RIDAGEYR"]))
        s = smq.get(key)
        covs.append((code_sex(demo["RIAGENDR"]), code_race(demo["RIDRETH1"]), code_education(demo["DMDEDUC2"]),
                     code_pir(demo["INDFMPIR"]),
                     code_smoking(None if s is None else s["SMQ020"], None if s is None else s["SMQ040"])))
        weight = _finite(demo["WTMEC2YR"])
        weights.append(weight / n_cycles if weight is not None and weight > 0 else 0.0)
        rows.append(design_lookup.get(key, -1))
        seqn.append(int(key))
        values.append(v)
        observed.append(o)
        ages.append(age)
    require(len(seqn) > 0, "d2r_cycle_empty")
    a = np.asarray([x[:4] for x in ages], dtype=np.float64)
    c = np.asarray(covs, dtype=np.int64)
    return CycleBuild(
        cycle, np.asarray(seqn, np.int64), np.stack(values), np.stack(observed),
        (a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(np.int64), np.asarray([x[4] for x in ages], bool)),
        {"female": c[:, 0], "race": c[:, 1], "education": c[:, 2], "pir": c[:, 3], "smoking": c[:, 4]},
        np.asarray(weights), np.asarray(rows, np.int64), np.asarray(design_weight),
        np.asarray(design_stratum, np.int64), np.asarray(design_psu, np.int64))


def _age_years(value, lower, kind):
    years = np.where(kind == 0, value, np.where(kind == 2, lower, np.nan))
    return years, kind == 2


def pack_cohort_0918(builds) -> CohortFrame:
    builds = tuple(builds)
    require(tuple(b.cycle for b in builds) == tuple(CYCLES_0918), "d2r_cycles_incomplete")
    offset = 0
    parts = {k: [] for k in ("seqn", "values", "observed", "av", "al", "au", "ak", "ae", "female", "race",
                             "education", "pir", "smoking", "cycle", "weight", "drow", "dstr", "dpsu")}
    for i, b in enumerate(builds):
        parts["seqn"].append(b.seqn)
        parts["values"].append(b.values21)
        parts["observed"].append(b.observed21)
        for key, arr in zip(("av", "al", "au", "ak", "ae"), b.age):
            parts[key].append(arr)
        for key in ("female", "race", "education", "pir", "smoking"):
            parts[key].append(b.covariates[key])
        parts["cycle"].append(np.full(len(b.seqn), i, np.int64))
        parts["weight"].append(b.weight)
        parts["drow"].append(np.where(b.design_row >= 0, b.design_row + offset, -1))
        parts["dstr"].append(b.design_stratum)
        parts["dpsu"].append(b.design_psu)
        offset += len(b.design_stratum)
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    require(len(np.unique(cat["seqn"])) == len(cat["seqn"]), "d2r_seqn_duplicate_across_cycles")
    years, top = _age_years(cat["av"], cat["al"], cat["ak"])
    n = len(cat["seqn"])
    return CohortFrame(
        "nhanes_2009_2018", tuple(CYCLES_0918[c][0] for c in CYCLES_0918), cat["values"], cat["observed"],
        cat["av"], cat["al"], cat["au"], cat["ak"], cat["ae"], years, top,
        cat["female"].astype(np.int8), cat["race"].astype(np.int8), cat["education"].astype(np.int8),
        cat["pir"].astype(np.int8), cat["smoking"].astype(np.int8), cat["cycle"].astype(np.int8),
        cat["weight"], cat["drow"], cat["dstr"], cat["dpsu"], cat["seqn"], np.full(n, np.nan),
        np.full(n, -1, np.int8), False)


# 2005 to 2008 frame from the hash-checked cache plus covariates
CACHE_KEYS = ("values", "observed", "calibration_code", "age_value", "age_lower", "age_upper", "age_kind",
              "age_eligible", "weights", "diabetes", "membership_known", "retinal_grade", "bmi", "split",
              "person_token", "cycle", "design_index", "design_weights", "design_psu", "design_stratum",
              "design_cycle")


def _token_codes(tokens: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(tokens, return_inverse=True)
    return inverse.astype(np.int64)


def build_frame_0508(arrays: Mapping, demo_rows: Mapping, smq_rows: Mapping, salt: bytes) -> CohortFrame:
    """Join DEMO and SMQ covariates to the cache through its salted person token."""
    require(set(arrays) == set(CACHE_KEYS), "d2r_cache_schema_changed")
    require(isinstance(salt, bytes) and len(salt) == 32, "d2r_salt_invalid")
    n = len(arrays["values"])
    tokens = np.asarray(arrays["person_token"])
    cycles = np.asarray(arrays["cycle"])
    require(tokens.shape == cycles.shape == (n,) and len(np.unique(tokens)) == n, "d2r_cache_tokens")
    lookup = {}
    for cycle_code, cycle in enumerate(("D", "E")):
        release = CYCLES_0508[cycle][1]
        demos = _index_rows(demo_rows[cycle], COVARIATE_DEMO_COLUMNS, None)
        smq = _index_rows(smq_rows[cycle], SMQ_COLUMNS, demos)
        for key, row in demos.items():
            require(nhanes_numeric_key(row["SDDSRVYR"]) == str(release), "d2r_cycle_release_mismatch")
            token = _token(salt, cycle, "person", key)
            require(token not in lookup, "d2r_token_collision")
            lookup[token] = (cycle_code, key, row, smq.get(key))
    seqn = np.empty(n, np.int64)
    cov = np.empty((n, 5), np.int64)
    for i in range(n):
        item = lookup.get(str(tokens[i]))
        require(item is not None, "d2r_cache_token_not_in_demo")
        cycle_code, key, row, s = item
        require(cycle_code == int(cycles[i]), "d2r_cache_cycle_mismatch")
        cycle = ("D", "E")[cycle_code]
        # Typed-age replay through the canonical decoder must reproduce the cache.
        av, al, au, ak, ae = encode_typed_age(decode_age("nhanes", row["RIDAGEYR"], cycle=cycle))
        same = (np.array_equal(np.asarray([av, al, au]), np.asarray([arrays["age_value"][i], arrays["age_lower"][i],
                                                                     arrays["age_upper"][i]]), equal_nan=True)
                and ak == int(arrays["age_kind"][i]) and ae == bool(arrays["age_eligible"][i]))
        require(same, "d2r_cache_typed_age_replay_mismatch")
        seqn[i] = int(key)
        cov[i] = (code_sex(row["RIAGENDR"]), code_race(row["RIDRETH1"]), code_education(row["DMDEDUC2"]),
                  code_pir(row["INDFMPIR"]),
                  code_smoking(None if s is None else s["SMQ020"], None if s is None else s["SMQ040"]))
    values = np.asarray(arrays["values"], dtype=np.float64)
    observed = np.asarray(arrays["observed"], dtype=bool)
    values = np.where(observed, values, np.nan)
    years, top = _age_years(np.asarray(arrays["age_value"]), np.asarray(arrays["age_lower"]),
                            np.asarray(arrays["age_kind"]))
    design_stratum = _token_codes(np.asarray(arrays["design_stratum"]))
    design_psu = _token_codes(np.asarray(arrays["design_psu"]))
    return CohortFrame(
        "nhanes_2005_2008", tuple(CYCLES_0508[c][0] for c in CYCLES_0508), values, observed,
        np.asarray(arrays["age_value"], np.float64), np.asarray(arrays["age_lower"], np.float64),
        np.asarray(arrays["age_upper"], np.float64), np.asarray(arrays["age_kind"], np.int64),
        np.asarray(arrays["age_eligible"], bool), years, top,
        cov[:, 0].astype(np.int8), cov[:, 1].astype(np.int8), cov[:, 2].astype(np.int8),
        cov[:, 3].astype(np.int8), cov[:, 4].astype(np.int8), cycles.astype(np.int8),
        np.asarray(arrays["weights"], np.float64), np.asarray(arrays["design_index"], np.int64),
        design_stratum, design_psu, seqn, np.asarray(arrays["retinal_grade"], np.float64),
        np.asarray(arrays["split"], np.int8), True)


# Linked mortality
def parse_mortality_lines(lines: Iterable[str]) -> dict:
    """Parse NCHS 2019 public-use LMF lines into a mapping from SEQN to a tuple."""
    out = {}
    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        # NCHS public-use files left-justify the last fields and trim trailing blanks, so valid
        # records end at column 46, 47 or 48. Pad to the documented 48-column layout before slicing.
        require(len(line) >= 16, "d2r_mortality_line_short")
        line = line.ljust(48)

        def field(name):
            a, b = MORTALITY_LAYOUT[name]
            text = line[a:b].strip()
            return None if text in ("", ".") else text

        seqn_text = field("SEQN")
        require(seqn_text is not None and seqn_text.isdigit(), "d2r_mortality_seqn")
        seqn = int(seqn_text)
        require(seqn not in out, "d2r_mortality_duplicate_seqn")
        elig = field("ELIGSTAT")
        require(elig in ("1", "2", "3"), "d2r_mortality_eligstat")
        mort = field("MORTSTAT")
        ucod = field("UCOD_LEADING")
        months = field("PERMTH_EXM")
        if elig == "1":
            require(mort in ("0", "1"), "d2r_mortality_mortstat")
            # PERMTH_EXM is blank for eligible people who were interviewed but never examined at the MEC.
            # They cannot enter the analytic cohort, which needs MEC laboratory values. A non-blank value
            # must still be a whole number of months. The pipeline stops with an error if an examined
            # person in the analytic cohort lacks it.
            require(months is None or months.isdigit(), "d2r_mortality_followup")
            require(mort == "0" or (ucod is None or (ucod.isdigit() and 1 <= int(ucod) <= 10)),
                    "d2r_mortality_ucod")
        out[seqn] = (elig == "1", mort == "1", int(ucod) if (ucod is not None and ucod.isdigit()) else -1,
                     float(months) if (months is not None and months.isdigit()) else math.nan)
    require(len(out) > 0, "d2r_mortality_empty")
    return out


def parse_mortality_file(path: Path) -> dict:
    with open(path, "r", encoding="ascii") as handle:
        return parse_mortality_lines(handle)


def link_mortality(frame: CohortFrame, mortality_by_cycle: Mapping[int, dict]) -> MortalityFrame:
    n = frame.n
    eligible = np.zeros(n, bool)
    dead = np.zeros(n, bool)
    ucod = np.full(n, -1, np.int64)
    months = np.full(n, np.nan)
    for i in range(n):
        table = mortality_by_cycle[int(frame.cycle_index[i])]
        item = table.get(int(frame.seqn[i]))
        if item is None:
            continue
        e, d, u, m = item
        if e and np.isfinite(m):
            eligible[i], dead[i], ucod[i], months[i] = True, d, u, m
    return MortalityFrame(eligible, dead, ucod, months)
