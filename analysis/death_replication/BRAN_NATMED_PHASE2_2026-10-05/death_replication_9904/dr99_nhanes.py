"""NHANES 1999 to 2004 cohort construction for DR99. Takes row iterables and returns in-memory arrays.

No file is opened here. The backend reads XPORT columns through the existing
project reader and passes the rows in. The construction follows the D2R 2009
to 2018 builder (two-observed-CBC anchor, canonical CBC units, typed age,
positive-weight full design, D2R covariate codes) and handles the following
differences of the early cycles.

* Cycle B biochemistry names creatinine LBDSCR and total bilirubin LBDSTB.
* Cycle A creatinine is standardized once as 1.013 x + 0.147 mg/dL.
* RIDAGEYR codes 85 for 85 or older, the canonical cycle D rule.
* The six-year MEC weight is 2/3 WTMEC4YR in cycles A and B and 1/3 WTMEC2YR
  in cycle C, the NCHS rule for combining 1999 to 2004.
* Masked variance strata must be disjoint across the three cycles.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import math

import numpy as np

import dr99_paths  # noqa: F401
import d2r_kernel as K
import d2r_nhanes as N
import d2r_survey as S
import f6x_kernel as FK
from d2r_nhanes import CohortFrame, FIELDS, MortalityFrame
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
import dr99_protocol as DP

ERROR = "dr99_nhanes_contract_failed"
CBC_COUNT = 9


class ReaderError(ValueError):
    pass


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise ReaderError(code)


_finite = N._finite
_code = N._code


def decode_age_1999_2006(value):
    """RIDAGEYR in DEMO, DEMO_B and DEMO_C reports 0 to 84 and codes 85 for 85 or older.

    The canonical decoder implements that rule for cycle D (2005 to 2006). The
    DEMO codebooks of 1999 to 2004 document the same 85-year top code, so this
    wrapper calls the canonical decoder with the cycle D rule rather than
    re-implementing typed age.
    """
    return N.decode_age("nhanes", value, cycle=DP.AGE_TOPCODE_RULE_CYCLE)


def chemistry_9904(cycle: str, row: Mapping, values: np.ndarray, observed: np.ndarray) -> float:
    """Fill the 10 chemistry fields used by DR99 in place. Returns the uncalibrated creatinine (NaN if absent)."""
    require(cycle in DP.BIO_COLUMN_MAP, "dr99_cycle_unsupported")
    raw_creatinine = math.nan
    for field, column in DP.BIO_COLUMN_MAP[cycle].items():
        number = _finite(row[column])
        if number is None or number < 0:
            continue
        if field == "creatinine":
            raw_creatinine = number
            calibration = DP.CREATININE_CALIBRATION[cycle]
            if calibration is not None:
                number = calibration[0] * number + calibration[1]
        if not math.isfinite(number) or number < 0:
            continue
        j = FIELDS.index(field)
        values[j], observed[j] = number, True
    return raw_creatinine


@dataclass(frozen=True, repr=False)
class CycleBuild9904:
    cycle: str
    seqn: np.ndarray
    values21: np.ndarray
    observed21: np.ndarray
    age: tuple
    covariates: dict
    weight6: np.ndarray
    weight2: np.ndarray
    pregnant: np.ndarray
    creatinine_raw: np.ndarray
    design_row: np.ndarray
    design_stratum: np.ndarray
    design_psu: np.ndarray

    def __repr__(self):
        return "<PrivateDR99CycleBuild>"

    def __reduce__(self):
        raise TypeError("dr99_private_cycle_not_serialisable")


def _weight6(cycle: str, row: Mapping) -> float:
    column, multiplier = DP.WEIGHT6_RULE[cycle]
    w = _finite(row[column])
    return w * multiplier if (w is not None and w > 0) else 0.0


def build_cycle_9904(cycle, demo_rows, cbc_rows, bio_rows, smq_rows) -> CycleBuild9904:
    require(cycle in DP.CYCLES_9904, "dr99_cycle_unsupported")
    release = DP.CYCLES_9904[cycle][2]
    demos = N._index_rows(demo_rows, DP.file_columns("demo", cycle), None)
    for row in demos.values():
        require(nhanes_numeric_key(row["SDDSRVYR"]) == str(release), "dr99_cycle_release_mismatch")
    cbc = N._index_rows(cbc_rows, DP.file_columns("cbc", cycle), demos)
    chem = N._index_rows(bio_rows, DP.file_columns("bio", cycle), demos)
    smq = N._index_rows(smq_rows, DP.SMQ_COLUMNS, demos)
    design_keys, design_stratum, design_psu = [], [], []
    for key, row in demos.items():
        if _weight6(cycle, row) <= 0:
            continue
        stratum = _code(row["SDMVSTRA"])
        psu = _code(row["SDMVPSU"])
        require(stratum is not None and psu is not None and stratum > 0 and 0 < psu < 10, "dr99_design_code")
        design_keys.append(key)
        design_stratum.append(stratum)
        design_psu.append(stratum * 10 + psu)
    lookup = {key: i for i, key in enumerate(design_keys)}
    seqn, values, observed, ages, covs, w6, w2, prg, cr_raw, rows = [], [], [], [], [], [], [], [], [], []
    for key, row in cbc.items():
        v, o = N._cbc_values(row)
        if o[:CBC_COUNT].sum() < 2:
            continue
        raw = math.nan
        if key in chem:
            raw = chemistry_9904(cycle, chem[key], v, o)
        demo = demos[key]
        age = N.encode_typed_age(decode_age_1999_2006(demo["RIDAGEYR"]))
        s = smq.get(key)
        covs.append((N.code_sex(demo["RIAGENDR"]), N.code_race(demo["RIDRETH1"]), N.code_education(demo["DMDEDUC2"]),
                     N.code_pir(demo["INDFMPIR"]),
                     N.code_smoking(None if s is None else s["SMQ020"], None if s is None else s["SMQ040"])))
        w6.append(_weight6(cycle, demo))
        weight2 = _finite(demo["WTMEC2YR"])
        w2.append(weight2 if weight2 is not None and weight2 > 0 else 0.0)
        prg.append(1.0 if _finite(demo["RIDEXPRG"]) == 1.0 else 0.0)
        cr_raw.append(raw)
        rows.append(lookup.get(key, -1))
        seqn.append(int(key))
        values.append(v)
        observed.append(o)
        ages.append(age)
    require(len(seqn) > 0, "dr99_cycle_empty")
    a = np.asarray([x[:4] for x in ages], dtype=np.float64)
    c = np.asarray(covs, dtype=np.int64)
    return CycleBuild9904(
        cycle, np.asarray(seqn, np.int64), np.stack(values), np.stack(observed),
        (a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(np.int64), np.asarray([x[4] for x in ages], bool)),
        {"female": c[:, 0], "race": c[:, 1], "education": c[:, 2], "pir": c[:, 3], "smoking": c[:, 4]},
        np.asarray(w6), np.asarray(w2), np.asarray(prg), np.asarray(cr_raw, np.float64),
        np.asarray(rows, np.int64), np.asarray(design_stratum, np.int64), np.asarray(design_psu, np.int64))


@dataclass(frozen=True, repr=False)
class Cohort9904:
    """The D2R cohort frame plus the extra fields DR99 needs."""
    frame: CohortFrame
    pregnant: np.ndarray
    weight2: np.ndarray
    creatinine_raw: np.ndarray
    design_cycle: np.ndarray

    def __repr__(self):
        return "<PrivateDR99Cohort>"

    def __reduce__(self):
        raise TypeError("dr99_private_cohort_not_serialisable")


def pack_cohort_9904(builds) -> Cohort9904:
    builds = tuple(builds)
    require(tuple(b.cycle for b in builds) == tuple(DP.CYCLES_9904), "dr99_cycles_incomplete")
    seen = set()
    for b in builds:
        strata = set(int(s) for s in np.unique(b.design_stratum))
        require(not (strata & seen), "dr99_design_strata_shared_across_cycles")
        seen |= strata
    offset = 0
    parts = {k: [] for k in ("seqn", "values", "observed", "av", "al", "au", "ak", "ae", "female", "race",
                             "education", "pir", "smoking", "cycle", "weight", "w2", "prg", "cr", "drow", "dstr",
                             "dpsu", "dcyc")}
    for i, b in enumerate(builds):
        parts["seqn"].append(b.seqn)
        parts["values"].append(b.values21)
        parts["observed"].append(b.observed21)
        for key, arr in zip(("av", "al", "au", "ak", "ae"), b.age):
            parts[key].append(arr)
        for key in ("female", "race", "education", "pir", "smoking"):
            parts[key].append(b.covariates[key])
        parts["cycle"].append(np.full(len(b.seqn), i, np.int64))
        parts["weight"].append(b.weight6)
        parts["w2"].append(b.weight2)
        parts["prg"].append(b.pregnant)
        parts["cr"].append(b.creatinine_raw)
        parts["drow"].append(np.where(b.design_row >= 0, b.design_row + offset, -1))
        parts["dstr"].append(b.design_stratum)
        parts["dpsu"].append(b.design_psu)
        parts["dcyc"].append(np.full(len(b.design_stratum), i, np.int64))
        offset += len(b.design_stratum)
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    require(len(np.unique(cat["seqn"])) == len(cat["seqn"]), "dr99_seqn_duplicate_across_cycles")
    years, top = N._age_years(cat["av"], cat["al"], cat["ak"])
    n = len(cat["seqn"])
    frame = CohortFrame(
        DP.COHORT, tuple(v[0] for v in DP.CYCLES_9904.values()), cat["values"], cat["observed"],
        cat["av"], cat["al"], cat["au"], cat["ak"], cat["ae"], years, top,
        cat["female"].astype(np.int8), cat["race"].astype(np.int8), cat["education"].astype(np.int8),
        cat["pir"].astype(np.int8), cat["smoking"].astype(np.int8), cat["cycle"].astype(np.int8),
        cat["weight"], cat["drow"], cat["dstr"], cat["dpsu"], cat["seqn"], np.full(n, np.nan),
        np.full(n, -1, np.int8), False)
    return Cohort9904(frame, cat["prg"], cat["w2"], cat["cr"], cat["dcyc"])


# Gate U1, unit concordance across cycles
def unit_concordance(cohort: Cohort9904) -> dict:
    """Weighted medians of every 19-field analyte in cycles A and B over cycle C. Aggregate ratios only."""
    f = cohort.frame
    lo, hi = DP.UNIT_RATIO_RANGE
    base = f.age_eligible & (f.weight > 0)
    ratios, ok = {}, True

    def median(values, keep):
        if keep.sum() < 20:
            return None
        return FK.weighted_quantile(values[keep], f.weight[keep], 0.5)

    for field in K.BLOOD_FIELDS:
        j = FIELDS.index(field)
        med = {c: median(f.values21[:, j], base & (f.cycle_index == c) & f.observed21[:, j]) for c in (0, 1, 2)}
        item = {}
        for c, label in ((0, "a_over_c"), (1, "b_over_c")):
            r = (med[c] / med[2]) if (med[c] is not None and med[2] is not None and med[2] > 0) else None
            item[label] = None if r is None else round(float(r), 3)
            ok = ok and r is not None and lo <= r <= hi
        ratios[field] = item
    cr = FIELDS.index("creatinine")
    raw_a = median(cohort.creatinine_raw, base & (f.cycle_index == 0) & np.isfinite(cohort.creatinine_raw))
    med_c = median(f.values21[:, cr], base & (f.cycle_index == 2) & f.observed21[:, cr])
    return {"ratio_range": [round(lo, 4), round(hi, 4)], "ratios": ratios, "passed": bool(ok),
            "creatinine_a_uncalibrated_over_c": (round(float(raw_a / med_c), 3)
                                                 if raw_a is not None and med_c else None)}


# Domains, views and mortality
def k13_domain_9904(cohort: Cohort9904) -> np.ndarray:
    """Outcome-free route K13 domain, the F6X rule without the 2009 to 2018 cycle restriction."""
    f = cohort.frame
    exact = (f.age_kind == 0) & np.isfinite(f.age_value)
    return (exact & (f.age_value >= 40) & (f.age_value <= 79) & (f.weight > 0) & (f.design_index >= 0)
            & (cohort.pregnant != 1.0))


def cycles_bc_view(cohort: Cohort9904) -> tuple[CohortFrame, S.Design]:
    """Frame and design restricted to cycles B and C with half of WTMEC2YR as weight (NCHS four-year rule)."""
    f = cohort.frame
    codes = np.asarray((1, 2), np.int64)
    dkeep = np.isin(cohort.design_cycle, codes)
    remap = np.full(len(dkeep), -1, np.int64)
    remap[dkeep] = np.arange(int(dkeep.sum()))
    old = f.design_index
    in_cycles = np.isin(f.cycle_index, codes)
    new = np.where(in_cycles & (old >= 0), remap[np.maximum(old, 0)], -1)
    require(np.all(~in_cycles | (old < 0) | (new >= 0)), "dr99_bc_design_row_dropped")
    weight = np.where(in_cycles & (cohort.weight2 > 0), cohort.weight2 / 2.0, 0.0)
    view = replace(f, name=DP.COHORT + "_cycles_b_c", weight=weight, design_index=new,
                   design_stratum=f.design_stratum[dkeep], design_psu=f.design_psu[dkeep])
    return view, S.make_design(view.design_stratum, view.design_psu)


def examined_followup_missing(frame: CohortFrame, tables: Mapping[str, dict]) -> np.ndarray:
    """Mask of frame rows whose LMF record has ELIGSTAT 1 and a blank PERMTH_EXM.

    Every frame member has MEC blood counts and so was examined. The unchanged D2R
    linker marks such a record ineligible, and the unchanged F6X analytic_rows check
    then never fires, so the person would leave an analytic cohort without an error.
    DR99 therefore reads the parsed tables directly, before linkage.
    """
    letters = tuple(DP.CYCLES_9904)
    out = np.zeros(frame.n, bool)
    for i in range(frame.n):
        item = tables[letters[int(frame.cycle_index[i])]].get(int(frame.seqn[i]))
        if item is not None and item[0] and not math.isfinite(item[3]):
            out[i] = True
    return out


def link_mortality_9904(frame: CohortFrame, tables: Mapping[str, dict], scope: np.ndarray) -> MortalityFrame:
    """Link the three parsed LMF tables (keyed by cycle letter) through (cycle, SEQN).

    ``scope`` is the union of the outcome-free analytic domains of the parts that run. The run stops if a
    mortality-eligible person in it lacks exam follow-up (REPLICATION_PROTOCOL.md section 4.2 item 12). A person
    with no LMF record, or with ELIGSTAT other than 1, is linked as ineligible and counted, as before.
    """
    require(set(tables) == set(DP.CYCLES_9904), "dr99_mortality_tables_incomplete")
    scope = np.asarray(scope)
    require(scope.dtype == bool and scope.shape == (frame.n,), "dr99_mortality_scope_invalid")
    if np.any(scope & examined_followup_missing(frame, tables)):
        raise K.ContractError("dr99_mortality_examined_followup_missing")
    return N.link_mortality(frame, {i: tables[c] for i, c in enumerate(DP.CYCLES_9904)})


def truncate_followup(mort: MortalityFrame, months_max: float) -> MortalityFrame:
    """Administrative censoring at ``months_max``. Deaths after it become censored at it."""
    m = mort.months
    finite = np.isfinite(m)
    dead = mort.dead & finite & (m <= months_max)
    months = np.where(finite, np.minimum(m, months_max), m)
    return MortalityFrame(mort.eligible.copy(), dead, np.where(dead, mort.ucod, -1), months)


def endpoint_events(mort: MortalityFrame, rows: np.ndarray) -> dict:
    """Event vectors over analytic rows for every protocol endpoint."""
    out = {}
    for name, codes in DP.ENDPOINTS.items():
        dead = mort.dead[rows]
        out[name] = dead if codes is None else dead & np.isin(mort.ucod[rows], codes)
    return out


def parse_ph_rows(rows: Iterable[Mapping], demo_keys) -> dict:
    """PH, PH_B and PH_C hold PHAFSTHR and PHAFSTMN under the FASTQX names, so the F6X parser applies unchanged."""
    import f6x_sources as SRC
    return SRC.parse_fastqx_rows(rows, demo_keys)
