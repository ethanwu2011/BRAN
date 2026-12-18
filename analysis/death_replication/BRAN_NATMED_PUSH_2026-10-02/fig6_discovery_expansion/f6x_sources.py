"""Row parsers, cycle restriction and the KNHANES-matched route (K13) for F6X.

Takes row iterables and returns in-memory arrays. No file is opened here. The
backend reads XPORT columns through the existing project reader and passes the
rows in. Every parsed table is keyed by SEQN within a cycle and aligned to
frame rows through (cycle code, SEQN), never by position.

Codebooks checked on 2 October 2026.
  MGX_G, MGX_H   MGDEXSTS grip test status (1 both hands, 2 one hand, 3 not done),
                 MGDCGSZ combined grip strength (kg, sum of the largest reading of each hand),
                 MGXH1T1 to MGXH2T3 single readings (kg)
  FASTQX_F to J  PHAFSTHR and PHAFSTMN total length of food fast (hours, minutes)
  BMX_G, BMX_H   BMXHT standing height (cm), BMXBMI body mass index (kg/m2)
  DEMO           RIDEXPRG pregnancy status at exam (1 pregnant), RIDRETH3 (6 non-Hispanic Asian, 2011 on)
  BIOPRO         LBXSATSI ALT (U/L), LBXSASSI AST (U/L)
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

import f6x_paths  # noqa: F401
import d2r_kernel as K
import d2r_nhanes as N
import d2r_survey as S
from d2r_nhanes import CohortFrame
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
import knm_protocol as KP
import f6x_protocol as FP


class SourceError(ValueError):
    pass


def require(ok: bool, code: str) -> None:
    if not ok:
        raise SourceError(code)


def _finite(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _keyed(rows: Iterable[Mapping], columns, demo_keys, code: str) -> dict:
    out = {}
    for row in rows:
        require(isinstance(row, Mapping) and set(columns).issubset(row), code + "_row_schema")
        key = nhanes_numeric_key(row["SEQN"])
        require(key not in out, code + "_duplicate_seqn")
        if demo_keys is not None:
            require(key in demo_keys, code + "_orphan_row")
        out[key] = row
    return out


# Row parsers. Each returns SEQN (int) to a tuple of floats with NaN missing.
def parse_mgx_rows(rows, demo_keys=None) -> dict:
    """SEQN to (combined grip kg, maximum single reading kg, test status)."""
    lo, hi = KP.GRIP_VALID_OPEN_RANGE
    out = {}
    for key, row in _keyed(rows, FP.MGX_COLUMNS, demo_keys, "f6x_mgx").items():
        status = _finite(row["MGDEXSTS"])
        status = int(status) if status is not None and float(status).is_integer() else -1
        combined = _finite(row["MGDCGSZ"])
        combined = combined if (status == 1 and combined is not None and combined > 0) else math.nan
        readings = [_finite(row[c]) for c in FP.MGX_READINGS]
        valid = [v for v in readings if v is not None and lo < v < hi]
        maximum = max(valid) if (status in (1, 2) and valid) else math.nan
        out[int(key)] = (combined, maximum, float(status))
    return out


def parse_fastqx_rows(rows, demo_keys=None) -> dict:
    """SEQN to (total food fast in hours,). Minutes missing with hours present counts the hours only."""
    out = {}
    for key, row in _keyed(rows, FP.FASTQX_COLUMNS, demo_keys, "f6x_fastqx").items():
        hours = _finite(row["PHAFSTHR"])
        minutes = _finite(row["PHAFSTMN"])
        if hours is None or hours < 0:
            value = math.nan
        else:
            value = hours + (minutes / 60.0 if minutes is not None and 0 <= minutes < 60 else 0.0)
        out[int(key)] = (value,)
    return out


def parse_bmx_rows(rows, demo_keys=None) -> dict:
    out = {}
    for key, row in _keyed(rows, FP.BMX_COLUMNS, demo_keys, "f6x_bmx").items():
        height = _finite(row["BMXHT"])
        bmi = _finite(row["BMXBMI"])
        out[int(key)] = (height if height is not None and height > 0 else math.nan,
                         bmi if bmi is not None and bmi > 0 else math.nan)
    return out


def parse_demo_extra_rows(rows, columns) -> dict:
    """SEQN to (pregnant flag 1.0 or 0.0, RIDRETH3 code or NaN)."""
    out = {}
    for key, row in _keyed(rows, columns, None, "f6x_demo_extra").items():
        prg = _finite(row["RIDEXPRG"])
        eth = _finite(row["RIDRETH3"]) if "RIDRETH3" in columns else None
        out[int(key)] = (1.0 if prg == 1.0 else 0.0, eth if eth is not None else math.nan)
    return out


def parse_alt_ast_rows(rows, demo_keys=None) -> dict:
    out = {}
    for key, row in _keyed(rows, FP.ALT_AST_COLUMNS, demo_keys, "f6x_alt_ast").items():
        alt = _finite(row["LBXSATSI"])
        ast = _finite(row["LBXSASSI"])
        out[int(key)] = (alt if alt is not None and alt >= 0 else math.nan,
                         ast if ast is not None and ast >= 0 else math.nan)
    return out


def align(frame: CohortFrame, tables: Mapping[int, Mapping[int, tuple]], width: int) -> np.ndarray:
    """Frame-aligned (n, width) array through (cycle code, SEQN). Missing rows give NaN."""
    out = np.full((frame.n, width), np.nan)
    for i in range(frame.n):
        table = tables.get(int(frame.cycle_index[i]))
        if table is None:
            continue
        item = table.get(int(frame.seqn[i]))
        if item is not None:
            require(len(item) == width, "f6x_align_width")
            out[i] = item
    return out


def cycle_codes(letters) -> np.ndarray:
    order = tuple(N.CYCLES_0918)
    require(all(c in order for c in letters) and len(set(letters)) == len(letters), "f6x_cycle_letters_invalid")
    return np.asarray(sorted(order.index(c) for c in letters), np.int64)


# Survey design restricted to some 2009 to 2018 cycles
def design_cycle_from_frame(frame: CohortFrame) -> np.ndarray:
    """Cycle code of every design row, read from the people whose design row sits in each stratum.

    NHANES numbers masked variance strata uniquely across cycles. A stratum
    holding people from two cycles, or holding nobody in the frame, raises an error.
    """
    has = frame.design_index >= 0
    strata_of_people = frame.design_stratum[frame.design_index[has]]
    cycles_of_people = frame.cycle_index[has].astype(np.int64)
    out = np.full(len(frame.design_stratum), -1, np.int64)
    for s in np.unique(frame.design_stratum):
        cyc = np.unique(cycles_of_people[strata_of_people == s])
        require(len(cyc) == 1, "f6x_design_stratum_cycle_ambiguous" if len(cyc) > 1
                else "f6x_design_stratum_without_people")
        out[frame.design_stratum == s] = int(cyc[0])
    require(np.all(out >= 0), "f6x_design_cycle_unassigned")
    return out


def cycle_design(frame: CohortFrame, letters) -> tuple[S.Design, np.ndarray]:
    """Design of the named cycles only, and the frame-aligned remapped design index."""
    require(frame.name == "nhanes_2009_2018", "f6x_cycle_design_wrong_cohort")
    codes = cycle_codes(letters)
    design_cycle = design_cycle_from_frame(frame)
    dkeep = np.isin(design_cycle, codes)
    remap = np.full(len(dkeep), -1, np.int64)
    remap[dkeep] = np.arange(int(dkeep.sum()))
    old = frame.design_index
    new = np.where(old >= 0, remap[np.maximum(old, 0)], -1)
    in_cycles = np.isin(frame.cycle_index, codes)
    require(np.all(~in_cycles | (old < 0) | (new >= 0)), "f6x_design_row_dropped_for_kept_person")
    new = np.where(in_cycles, new, -1)
    return S.make_design(frame.design_stratum[dkeep], frame.design_psu[dkeep]), new


# Route K13
FIELD_INDEX = {f: N.FIELDS.index(f) for f in N.FIELDS}
K13_SLOTS = np.asarray([FIELD_INDEX[f] for f in FP.K13_FIELDS], np.int64)
GLUCOSE_SLOT = FIELD_INDEX[KP.GLUCOSE_FIELD]
ALT_AST_SLOTS = np.asarray([FIELD_INDEX[f] for f in FP.NHANES_DEFERRED], np.int64)


def k13_domain(frame: CohortFrame, letters, pregnant: np.ndarray) -> np.ndarray:
    """Outcome-free route K13 domain over frame rows."""
    lo, hi = 40, 79
    exact = (frame.age_kind == 0) & np.isfinite(frame.age_value)
    return (np.isin(frame.cycle_index, cycle_codes(letters)) & exact & (frame.age_value >= lo)
            & (frame.age_value <= hi) & (frame.weight > 0) & (frame.design_index >= 0) & (pregnant != 1.0))


def k13_physiology(frame: CohortFrame, rows: np.ndarray, fasting_hours: np.ndarray,
                   alt_ast: np.ndarray | None = None) -> dict:
    """Physiology dict for the C3 encoder call, with only the KNHANES fields visible.

    ``alt_ast`` (frame-aligned ALT and AST in U/L) is given only for the
    override sensitivity. Without it ALT and AST stay masked, the project rule.
    """
    require(rows.dtype == bool and rows.shape == (frame.n,), "f6x_k13_rows")
    n = int(rows.sum())
    src_v = frame.values21[rows]
    src_o = frame.observed21[rows]
    values = np.full((n, len(N.FIELDS)), np.nan)
    observed = np.zeros((n, len(N.FIELDS)), bool)
    for slot in K13_SLOTS:
        if slot in ALT_AST_SLOTS:
            continue
        values[:, slot] = np.where(src_o[:, slot], src_v[:, slot], np.nan)
        observed[:, slot] = src_o[:, slot]
    fast = np.asarray(fasting_hours, np.float64)[rows]
    fasted = np.isfinite(fast) & (fast >= KP.GLUCOSE_FASTING_MINIMUM_HOURS)
    observed[:, GLUCOSE_SLOT] &= fasted
    values[~observed[:, GLUCOSE_SLOT], GLUCOSE_SLOT] = np.nan
    if alt_ast is not None:
        aa = np.asarray(alt_ast, np.float64)[rows]
        for j, slot in enumerate(ALT_AST_SLOTS):
            ok = np.isfinite(aa[:, j]) & (aa[:, j] >= 0)
            values[ok, slot] = aa[ok, j]
            observed[:, slot] = ok
    require(np.all(np.isnan(values[~observed])), "f6x_k13_missing_not_nan")
    return {"values": values, "observed": observed,
            "age_value": np.asarray(frame.age_value[rows], np.float64),
            "age_lower": np.asarray(frame.age_lower[rows], np.float64),
            "age_upper": np.asarray(frame.age_upper[rows], np.float64),
            "age_kind": np.asarray(frame.age_kind[rows], np.int64)}


def labs13_from_physiology(phys: dict) -> np.ndarray:
    """KNHANES-ordered 13-lab matrix with NaN where the route shows nothing."""
    v = phys["values"][:, K13_SLOTS]
    o = phys["observed"][:, K13_SLOTS]
    return np.where(o, v, np.nan)


def mask_alt_ast(phys: dict) -> dict:
    """Copy of a physiology dict with ALT and AST masked (transport check T1)."""
    out = {k: np.array(v, copy=True) for k, v in phys.items()}
    out["values"][:, ALT_AST_SLOTS] = np.nan
    out["observed"][:, ALT_AST_SLOTS] = False
    return out


@dataclass(frozen=True, repr=False)
class Extras:
    """Frame-aligned outcome-free extras for the 2009 to 2018 frame."""
    fasting_hours: np.ndarray
    pregnant: np.ndarray
    ridreth3: np.ndarray
    height: np.ndarray
    bmi: np.ndarray
    alt_ast: np.ndarray | None

    def __repr__(self):
        return "<PrivateF6XExtras>"

    def __reduce__(self):
        raise TypeError("f6x_private_extras_not_serialisable")
