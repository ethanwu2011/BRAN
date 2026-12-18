"""D107 source projection from eight projected NHANES tables.

No file, checkpoint, survey result, or clinical fit is opened here. DR99 is
used only for its established outcome-free CBC and chemistry frame mapping.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
from pathlib import Path
import struct
import sys

import numpy as np

import bran_lower_extremity_semantics_d107 as semantics


DR99_DIR = Path(__file__).resolve().parent / "BRAN_NATMED_PHASE2_2026-10-05" / "death_replication_9904"
if str(DR99_DIR) not in sys.path:
    sys.path.insert(0, str(DR99_DIR))
import dr99_nhanes as dr99  # noqa: E402
import dr99_protocol as protocol  # noqa: E402
from d2r_nhanes import FIELDS, CohortFrame  # noqa: E402
from bran_nhanes_source_reader_v1 import nhanes_numeric_key  # noqa: E402


ERROR = "invalid D107 source projection"
SCHEMA = "bran-lower-extremity-source-d107-v1"
CYCLES = ("A", "B", "C")
KINDS = ("demo", "cbc", "bio", "smq", "pn", "abi", "ghb", "bmx")
NEW_COLUMNS = {
    "pn": ("SEQN", "LEALPN", "LEARPN", "LEALAMP", "LEARAMP"),
    "abi": ("SEQN", "LEXLABPI", "LEXRABPI"),
    "ghb": ("SEQN", "LBXGH"),
    "bmx": ("SEQN", "BMXBMI"),
}
MAX_ROWS_PER_TABLE = 25_000
MIN_ELIGIBLE = 200
MIN_ZERO = 40
MIN_POSITIVE = 40
MIN_DESIGN_DF = 20
CREATININE_SLOT = FIELDS.index("creatinine")


def _fail() -> None:
    raise ValueError(ERROR) from None


def _freeze(value, dtype) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _numeric(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        _fail()
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        _fail()
    if math.isnan(number):
        return None
    if not math.isfinite(number):
        _fail()
    return number


def _columns(kind: str, cycle: str) -> tuple[str, ...]:
    return protocol.file_columns(kind, cycle) if kind not in NEW_COLUMNS else NEW_COLUMNS[kind]


def _table(rows: Iterable[Mapping], kind: str, cycle: str) -> list[dict]:
    required = set(_columns(kind, cycle))
    output = []
    try:
        for row in rows:
            if (len(output) >= MAX_ROWS_PER_TABLE or not isinstance(row, Mapping)
                    or set(row) != required):
                _fail()
            converted = {}
            for name in required:
                converted[name] = _numeric(row[name])
            key = converted["SEQN"]
            if key is None or key <= 0 or not key.is_integer():
                _fail()
            output.append(converted)
    except Exception:
        _fail()
    if not output and kind == "demo":
        _fail()
    return output


def _indexed(rows: list[dict], demos: set[str]) -> dict[str, dict]:
    output = {}
    for row in rows:
        key = nhanes_numeric_key(row["SEQN"])
        if key not in demos or key in output:
            _fail()
        output[key] = row
    return output


def _field(table: dict[str, dict], key: str, name: str):
    item = table.get(key)
    return None if item is None else item[name]


def _roster_digest(seqn: np.ndarray, cycle: np.ndarray, weight: np.ndarray,
                   stratum: np.ndarray, psu: np.ndarray) -> str:
    digest = hashlib.sha256(b"d107-positive-mec-roster-v1\0")
    digest.update(struct.pack("<q", len(seqn)))
    for row in zip(seqn, cycle, weight, stratum, psu, strict=True):
        digest.update(struct.pack("<qqdqq", *(int(x) if i != 2 else float(x)
                                             for i, x in enumerate(row))))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD107Cycle:
    cycle: str
    original: dr99.CycleBuild9904
    pn: dict[str, dict]
    abi: dict[str, dict]
    ghb: dict[str, dict]
    bmx: dict[str, dict]
    roster_seqn: np.ndarray
    roster_weight: np.ndarray

    def __repr__(self) -> str:
        return "<PrivateD107Cycle redacted>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def build_cycle(cycle: str, demo_rows, cbc_rows, bio_rows, smq_rows,
                pn_rows, abi_rows, ghb_rows, bmx_rows) -> PrivateD107Cycle:
    """Validate eight numeric projections and retain a DR99-mapped cycle."""
    if cycle not in CYCLES:
        _fail()
    try:
        tables = {kind: _table(rows, kind, cycle) for kind, rows in zip(
            KINDS, (demo_rows, cbc_rows, bio_rows, smq_rows,
                    pn_rows, abi_rows, ghb_rows, bmx_rows), strict=True)}
        demos = {}
        for row in tables["demo"]:
            key = nhanes_numeric_key(row["SEQN"])
            if key in demos:
                _fail()
            demos[key] = row
        indexed = {kind: _indexed(tables[kind], set(demos)) for kind in KINDS[1:]}
        for key in indexed["pn"].keys() | indexed["abi"].keys():
            semantics.parse_record(
                {name: _field(indexed["pn"], key, name) for name in semantics.PN_FIELDS},
                {name: _field(indexed["abi"], key, name) for name in semantics.ABI_FIELDS})
        original = dr99.build_cycle_9904(
            cycle, *(tables[kind] for kind in ("demo", "cbc", "bio", "smq")))
        roster_rows = [(int(key), dr99._weight6(cycle, row))
                       for key, row in demos.items() if dr99._weight6(cycle, row) > 0]
        roster_seqn = _freeze([item[0] for item in roster_rows], np.int64)
        roster_weight = _freeze([item[1] for item in roster_rows], np.float64)
        if (len(roster_seqn) != len(original.design_stratum)
                or len(roster_seqn) != len(original.design_psu)):
            _fail()
        return PrivateD107Cycle(cycle, original, indexed["pn"], indexed["abi"],
                                indexed["ghb"], indexed["bmx"],
                                roster_seqn, roster_weight)
    except Exception:
        _fail()


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD107Source:
    schema: str
    frame: CohortFrame
    pregnant: np.ndarray
    foot_records: tuple[semantics.PrivateLowerExtremityRecord, ...]
    hba1c_percent: np.ndarray
    bmi_kg_m2: np.ndarray
    eligible: np.ndarray
    roster_seqn: np.ndarray
    roster_weight: np.ndarray
    roster_cycle: np.ndarray
    roster_binding_sha256: str
    combined_support: bool

    def __repr__(self) -> str:
        return "<PrivateD107Source redacted>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _support(value: PrivateD107Source) -> bool:
    good = value.eligible
    totals = np.array([item.bilateral_insensate_total
                       if item.bilateral_insensate_total is not None else -1
                       for item in value.foot_records], np.int64)
    strata = value.frame.design_stratum
    psu = value.frame.design_psu
    design_df = len(set(zip(strata.tolist(), psu.tolist()))) - len(set(strata.tolist()))
    return bool(good.sum() >= MIN_ELIGIBLE
                and (good & (totals == 0)).sum() >= MIN_ZERO
                and (good & (totals > 0)).sum() >= MIN_POSITIVE
                and design_df >= MIN_DESIGN_DF)


def build_pooled(builds: Sequence[PrivateD107Cycle]) -> PrivateD107Source:
    """Pool A, B, C in original CBC order and preserve the full MEC roster."""
    try:
        if (not isinstance(builds, Sequence) or len(builds) != 3
                or tuple(type(item) for item in builds) != (PrivateD107Cycle,) * 3
                or tuple(item.cycle for item in builds) != CYCLES):
            _fail()
        original = dr99.pack_cohort_9904(tuple(item.original for item in builds))
        frame = original.frame
        records = []
        ghb = []
        bmx = []
        for cycle, seqn in zip(frame.cycle_index, frame.seqn, strict=True):
            build = builds[int(cycle)]
            key = str(int(seqn))
            records.append(semantics.parse_record(
                {name: _field(build.pn, key, name) for name in semantics.PN_FIELDS},
                {name: _field(build.abi, key, name) for name in semantics.ABI_FIELDS}))
            ghb_value = _field(build.ghb, key, "LBXGH")
            bmx_value = _field(build.bmx, key, "BMXBMI")
            ghb.append(math.nan if ghb_value is None else ghb_value)
            bmx.append(math.nan if bmx_value is None else bmx_value)
        ghb = _freeze(ghb, np.float64)
        bmx = _freeze(bmx, np.float64)
        age_ok = ((frame.age_kind == 0) & np.isfinite(frame.age_value)
                  & (frame.age_value >= 40) & (frame.age_value <= 79))
        cr = frame.values21[:, CREATININE_SLOT]
        eligible = _freeze(
            age_ok & np.isin(frame.female, (0, 1))
            & (original.pregnant != 1.0) & (frame.weight > 0)
            & (frame.design_index >= 0)
            & (frame.observed21[:, :9].sum(axis=1) >= 2)
            & np.array([item.endpoint_eligible for item in records], bool)
            & np.isfinite(ghb) & (ghb > 0)
            & np.isfinite(bmx) & (bmx > 0)
            & frame.observed21[:, CREATININE_SLOT]
            & np.isfinite(cr) & (cr > 0), bool)
        roster_seqn = _freeze(np.concatenate([item.roster_seqn for item in builds]), np.int64)
        roster_weight = _freeze(np.concatenate([item.roster_weight for item in builds]), np.float64)
        roster_cycle = _freeze(np.concatenate([
            np.full(len(item.roster_seqn), i, np.int8) for i, item in enumerate(builds)]), np.int8)
        binding = _roster_digest(roster_seqn, roster_cycle, roster_weight,
                                 frame.design_stratum, frame.design_psu)
        result = PrivateD107Source(
            SCHEMA, frame, _freeze(original.pregnant, np.float64), tuple(records),
            ghb, bmx, eligible, roster_seqn, roster_weight, roster_cycle,
            binding, False)
        result = PrivateD107Source(
            result.schema, result.frame, result.pregnant, result.foot_records,
            result.hba1c_percent, result.bmi_kg_m2, result.eligible,
            result.roster_seqn, result.roster_weight, result.roster_cycle,
            result.roster_binding_sha256, _support(result))
        validate_source(result)
        return result
    except Exception:
        _fail()


def build_source(by_cycle: Mapping[str, Mapping[str, Iterable[Mapping]]]) -> PrivateD107Source:
    """Build from three exact per-cycle maps with all eight projected row kinds."""
    try:
        if not isinstance(by_cycle, Mapping) or set(by_cycle) != set(CYCLES):
            _fail()
        builds = []
        for cycle in CYCLES:
            tables = by_cycle[cycle]
            if not isinstance(tables, Mapping) or set(tables) != set(KINDS):
                _fail()
            builds.append(build_cycle(cycle, *(tables[kind] for kind in KINDS)))
        return build_pooled(tuple(builds))
    except Exception:
        _fail()


def validate_source(value: object) -> None:
    if type(value) is not PrivateD107Source or value.schema != SCHEMA:
        _fail()
    frame = value.frame
    if type(frame) is not CohortFrame or type(value.combined_support) is not bool:
        _fail()
    n = frame.n
    if (type(value.foot_records) is not tuple or len(value.foot_records) != n
            or any(type(item) is not semantics.PrivateLowerExtremityRecord
                   for item in value.foot_records)):
        _fail()
    for item in value.foot_records:
        semantics.validate_record(item)
    for array, shape, dtype in (
        (value.pregnant, (n,), np.float64),
        (value.hba1c_percent, (n,), np.float64),
        (value.bmi_kg_m2, (n,), np.float64),
        (value.eligible, (n,), np.bool_),
        (value.roster_seqn, (len(frame.design_stratum),), np.int64),
        (value.roster_weight, (len(frame.design_stratum),), np.float64),
        (value.roster_cycle, (len(frame.design_stratum),), np.int8),
    ):
        if (type(array) is not np.ndarray or array.shape != shape
                or array.dtype != np.dtype(dtype) or array.flags.writeable):
            _fail()
    size = len(value.roster_seqn)
    if (np.any(frame.design_index < -1) or np.any(frame.design_index >= size)
            or not np.all(np.isfinite(value.roster_weight))
            or not np.all(value.roster_weight > 0)
            or not np.all(np.isin(value.roster_cycle, (0, 1, 2)))
            or len(set(zip(value.roster_cycle.tolist(), value.roster_seqn.tolist()))) != size):
        _fail()
    if (type(value.roster_binding_sha256) is not str
            or len(value.roster_binding_sha256) != 64
            or value.roster_binding_sha256 != _roster_digest(
                value.roster_seqn, value.roster_cycle, value.roster_weight,
                frame.design_stratum, frame.design_psu)):
        _fail()
    selected_design = frame.design_index[frame.design_index >= 0]
    if (not np.array_equal(value.roster_cycle[selected_design],
                           frame.cycle_index[frame.design_index >= 0])
            or not np.array_equal(value.roster_weight[selected_design],
                                  frame.weight[frame.design_index >= 0])
            or not np.array_equal(value.roster_seqn[selected_design],
                                  frame.seqn[frame.design_index >= 0])):
        _fail()
    cr = frame.values21[:, CREATININE_SLOT]
    expected = ((frame.age_kind == 0) & np.isfinite(frame.age_value)
                & (frame.age_value >= 40) & (frame.age_value <= 79)
                & np.isin(frame.female, (0, 1)) & (value.pregnant != 1)
                & (frame.weight > 0) & (frame.design_index >= 0)
                & (frame.observed21[:, :9].sum(axis=1) >= 2)
                & np.array([item.endpoint_eligible for item in value.foot_records], bool)
                & np.isfinite(value.hba1c_percent) & (value.hba1c_percent > 0)
                & np.isfinite(value.bmi_kg_m2) & (value.bmi_kg_m2 > 0)
                & frame.observed21[:, CREATININE_SLOT]
                & np.isfinite(cr) & (cr > 0))
    if not np.array_equal(value.eligible, expected):
        _fail()
    if value.combined_support is not _support(value):
        _fail()


class PrivateArrayMapping(Mapping):
    def __init__(self, arrays: Mapping[str, np.ndarray]):
        self._arrays = dict(arrays)

    def __getitem__(self, key):
        return self._arrays[key]

    def __iter__(self):
        return iter(self._arrays)

    def __len__(self):
        return len(self._arrays)

    def __repr__(self):
        return "<PrivateD107Arrays redacted>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def to_private_arrays(value: PrivateD107Source) -> PrivateArrayMapping:
    validate_source(value)
    f = value.frame
    records = value.foot_records
    def numbers(attribute):
        return _freeze([math.nan if getattr(item, attribute) is None else getattr(item, attribute)
                        for item in records], np.float64)
    def statuses(attribute):
        return _freeze([getattr(item, attribute) for item in records], "U16")
    arrays = {
        "seqn": f.seqn, "cycle": f.cycle_index,
        "values21": f.values21, "observed21": f.observed21,
        "age_value": f.age_value, "age_lower": f.age_lower,
        "age_upper": f.age_upper, "age_kind": f.age_kind,
        "age_eligible": f.age_eligible, "female": f.female,
        "race": f.race, "education": f.education, "pir": f.pir,
        "smoking": f.smoking, "pregnant": value.pregnant,
        "weight": f.weight, "design_index": f.design_index,
        "hba1c_percent": value.hba1c_percent,
        "bmi_kg_m2": value.bmi_kg_m2,
        "creatinine_mg_dl": f.values21[:, CREATININE_SLOT],
        "left_foot_status": statuses("left_foot_status"),
        "right_foot_status": statuses("right_foot_status"),
        "left_foot_count": numbers("left_foot_count"),
        "right_foot_count": numbers("right_foot_count"),
        "left_amputation_status": statuses("left_amputation_status"),
        "right_amputation_status": statuses("right_amputation_status"),
        "left_amputation_code": numbers("left_amputation_code"),
        "right_amputation_code": numbers("right_amputation_code"),
        "left_abi_status": statuses("left_abi_status"),
        "right_abi_status": statuses("right_abi_status"),
        "left_abi": numbers("left_abi"),
        "right_abi": numbers("right_abi"),
        "insensate_total": numbers("bilateral_insensate_total"),
        "eligible": value.eligible,
        "roster_seqn": value.roster_seqn, "roster_cycle": value.roster_cycle,
        "roster_weight": value.roster_weight,
        "roster_stratum": f.design_stratum, "roster_psu": f.design_psu,
    }
    return PrivateArrayMapping({key: _freeze(array, array.dtype) for key, array in arrays.items()})


def private_equal(left: PrivateD107Source, right: PrivateD107Source) -> bool:
    validate_source(left)
    validate_source(right)
    if (left.schema != right.schema or left.combined_support is not right.combined_support
            or left.foot_records != right.foot_records
            or left.roster_binding_sha256 != right.roster_binding_sha256):
        return False
    a, b = to_private_arrays(left), to_private_arrays(right)
    return tuple(a) == tuple(b) and all(
        a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
        and a[key].tobytes() == b[key].tobytes() for key in a)


__all__ = ("KINDS", "NEW_COLUMNS", "PrivateD107Cycle", "PrivateD107Source",
           "build_cycle", "build_pooled", "build_source", "validate_source",
           "private_equal", "to_private_arrays")
