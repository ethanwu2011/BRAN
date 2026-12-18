"""NHANES D, E and F CRP projection for D64.

The caller holds the source lock. This module does not fit a model.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np

from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
import bran_nhanes_fatigue_source_d50_v2 as corrected


ERROR = "bran_fatigue_crp_source_d64_invalid"
SCHEMA = "bran-fatigue-crp-source-d64-v1"
CYCLES = ("D", "E", "F")
COLUMNS = ("SEQN", "LBXCRP")
URLS = {
    cycle: ("https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/"
            + str(year) + "/DataFiles/CRP_" + cycle + ".xpt")
    for cycle, year in (("D", 2005), ("E", 2007), ("F", 2009))
}
MAX_BYTES = 50_000_000


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    require(isinstance(path, Path) and path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1
            and 640 <= path.stat().st_size <= MAX_BYTES)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _header(path: Path) -> tuple[str, ...]:
    try:
        with HeaderOnlyXportReader(path) as reader:
            columns = tuple(reader.columns)
        require(columns and len(columns) == len(set(columns))
                and all(type(value) is str for value in columns)
                and set(COLUMNS).issubset(columns))
        return columns
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class SourceMetadata:
    paths: dict[str, Path]
    sha256: dict[str, str]
    byte_sizes: dict[str, int]
    parser_binding: dict[str, str]

    def __repr__(self):
        return "<D64CRPSourceMetadata withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCRPSource:
    keys: tuple[str, ...]
    values_mg_dl: np.ndarray
    observed: np.ndarray

    def __repr__(self):
        return "<PrivateD64CRPSource withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def source_metadata(paths: dict[str, Path | str]) -> SourceMetadata:
    """Check exact paths, file hashes and headers without reading rows."""
    try:
        require(type(paths) is dict and set(paths) == set(CYCLES))
        bound = {}
        hashes = {}
        sizes = {}
        for cycle in CYCLES:
            path = Path(paths[cycle])
            require(path.name == "CRP_" + cycle + ".xpt")
            hashes[cycle] = _sha(path)
            sizes[cycle] = path.stat().st_size
            _header(path)
            bound[cycle] = path
        return SourceMetadata(bound, hashes, sizes, corrected.parser_binding())
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def metadata_binding(value: SourceMetadata) -> dict:
    require(type(value) is SourceMetadata and set(value.paths) ==
            set(value.sha256) == set(value.byte_sizes) == set(CYCLES)
            and value.parser_binding == corrected.parser_binding()
            and all(type(value.sha256[c]) is str and len(value.sha256[c]) == 64
                    and all(x in "0123456789abcdef" for x in value.sha256[c])
                    and type(value.byte_sizes[c]) is int
                    and 640 <= value.byte_sizes[c] <= MAX_BYTES
                    and value.paths[c].name == "CRP_" + c + ".xpt"
                    for c in CYCLES))
    return {
        "schema": SCHEMA + "-binding",
        "cycles": list(CYCLES),
        "source_sha256": dict(value.sha256),
        "source_bytes": dict(value.byte_sizes),
        "source_urls": dict(URLS),
        "required_columns": list(COLUMNS),
        "crp_unit": "mg/dL",
        "lower_reportable_limit_mg_dl": 0.02,
        "parser_binding": dict(value.parser_binding),
        "patient_rows_read": False,
        "effect_fitted": False,
    }


def _authenticate(value: SourceMetadata) -> None:
    metadata_binding(value)
    for cycle in CYCLES:
        path = value.paths[cycle]
        require(_sha(path) == value.sha256[cycle]
                and path.stat().st_size == value.byte_sizes[cycle])
        _header(path)


def _project_tables(tables: dict[str, list[dict]]) -> PrivateCRPSource:
    """Join-key validation and selection of positive finite CRP values."""
    try:
        require(type(tables) is dict and set(tables) == set(CYCLES))
        records = []
        for cycle in CYCLES:
            rows = tables[cycle]
            require(type(rows) is list)
            seen = set()
            for row in rows:
                require(type(row) is dict and tuple(row) == COLUMNS)
                key = nhanes_numeric_key(row["SEQN"])
                require(key not in seen)
                seen.add(key)
                raw = row["LBXCRP"]
                try:
                    crp = float(raw)
                except (TypeError, ValueError, OverflowError):
                    crp = math.nan
                observed = math.isfinite(crp) and crp > 0
                records.append((cycle + ":" + key,
                                crp if observed else math.nan, observed))
        require(records)
        keys = tuple(item[0] for item in records)
        values = np.asarray([item[1] for item in records], np.float64)
        mask = np.asarray([item[2] for item in records], bool)
        require(len(keys) == len(set(keys)) and np.isfinite(values[mask]).all()
                and (values[mask] > 0).all() and np.isnan(values[~mask]).all())
        values.setflags(write=False)
        mask.setflags(write=False)
        return PrivateCRPSource(keys, values, mask)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def project(metadata: SourceMetadata, positional: bool = False) -> PrivateCRPSource:
    try:
        require(type(positional) is bool)
        _authenticate(metadata)
        tables = {
            cycle: corrected._read_corrected_table(
                metadata.paths[cycle], COLUMNS, positional)
            for cycle in CYCLES
        }
        result = _project_tables(tables)
        _authenticate(metadata)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def align(source: PrivateCRPSource, person_keys: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return observed CRP in the caller's fixed person order."""
    require(type(source) is PrivateCRPSource and type(person_keys) is tuple
            and len(person_keys) == len(set(person_keys))
            and all(type(key) is str and key[:2] in ("D:", "E:", "F:")
                    for key in person_keys))
    index = {key: i for i, key in enumerate(source.keys)}
    values = np.full(len(person_keys), np.nan, np.float64)
    observed = np.zeros(len(person_keys), bool)
    for i, key in enumerate(person_keys):
        j = index.get(key)
        if j is not None and source.observed[j]:
            values[i] = source.values_mg_dl[j]
            observed[i] = True
    values.setflags(write=False)
    observed.setflags(write=False)
    return values, observed


def private_equal(left: PrivateCRPSource, right: PrivateCRPSource) -> bool:
    try:
        return (type(left) is type(right) is PrivateCRPSource
                and left.keys == right.keys
                and np.array_equal(left.values_mg_dl, right.values_mg_dl,
                                   equal_nan=True)
                and np.array_equal(left.observed, right.observed))
    except Exception:
        return False
