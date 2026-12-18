"""D50 source projection, version 2, with an exact XPORT zero correction.

All ten D50 source tables are read with the corrected decoder, which is
patched in only while a table is read. The caller must hold the same source
lock used for the first D50 attempt. No clinical rule, source file, person
linkage or nonzero numeric value is changed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import threading

import numpy as np
import pandas as pd
from pandas.io.sas import sas_xport

import bran_nhanes_fatigue_source_d50 as prior


ERROR = "bran_nhanes_fatigue_source_d50_v2_invalid"
PANDAS_VERSION = "3.0.3"
PANDAS_XPORT_SHA256 = "1dba412c99ce5533800f687a11ccdaba893e3a4ed775b63236efbfb4c5f664ce"
_ORIGINAL_DECODER = sas_xport._parse_float_vec
_DECODER_LOCK = threading.RLock()

SourceMetadata = prior.SourceMetadata
PrivateFatigueSource = prior.PrivateFatigueSource
ALL_KEYS = prior.ALL_KEYS
OLD_KEYS = prior.OLD_KEYS
NEW_KEYS = prior.NEW_KEYS
source_metadata = prior.source_metadata
metadata_binding = prior.metadata_binding
private_equal = prior.private_equal
aggregate_support = prior.aggregate_support
validate_aggregate = prior.validate_aggregate


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def parser_binding() -> dict[str, str]:
    """Check the installed pandas decoder before reading any rows."""
    try:
        parser_path = Path(sas_xport.__file__)
        require(pd.__version__ == PANDAS_VERSION
                and parser_path.is_file() and not parser_path.is_symlink())
        digest = hashlib.sha256(parser_path.read_bytes()).hexdigest()
        require(digest == PANDAS_XPORT_SHA256
                and sas_xport._parse_float_vec is _ORIGINAL_DECODER)
        return {"pandas_version": PANDAS_VERSION,
                "pandas_xport_sha256": PANDAS_XPORT_SHA256,
                "zero_rule": "exact_all_eight_raw_bytes_zero_all_D50_tables"}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _decode_with_exact_zero(vec) -> np.ndarray:
    """Repair only canonical IBM all-zero bytes after original conversion."""
    decoded = _ORIGINAL_DECODER(vec)
    raw = np.ascontiguousarray(vec)
    require(raw.ndim == 1 and raw.dtype.itemsize == 8
            and decoded.shape == raw.shape)
    zero = np.all(raw.view(np.uint8).reshape(-1, 8) == 0, axis=1)
    if np.any(zero):
        decoded[zero] = 0.0
    return decoded


def _read_corrected_table(path: Path, columns: tuple[str, ...],
                          positional: bool) -> list[dict]:
    """Fully consume one D50 table while the decoder correction is scoped."""
    parser_binding()
    with _DECODER_LOCK:
        require(sas_xport._parse_float_vec is _ORIGINAL_DECODER)
        sas_xport._parse_float_vec = _decode_with_exact_zero
        try:
            rows = []
            for row in prior.iter_xport_projection(
                    path, columns, max_rows=prior.MAX_ROWS):
                require(type(row) is dict and tuple(row) == columns)
                if positional:
                    row = dict(zip(columns, tuple(row.values())))
                rows.append(row)
            require(sas_xport._parse_float_vec is _decode_with_exact_zero)
            return rows
        finally:
            sas_xport._parse_float_vec = _ORIGINAL_DECODER


def project(metadata: SourceMetadata, positional: bool = False
            ) -> PrivateFatigueSource:
    """Replay the fixed source projection with exact raw zero repair."""
    try:
        require(type(positional) is bool)
        parser_binding()
        prior._authenticate_metadata(metadata)
        tables = {}
        for cycle in prior.CYCLES:
            for kind in ("demo", "cbc", "biopro", "dpq", "bmx"):
                name = kind + "_" + cycle.lower()
                path = metadata.paths[name]
                columns = prior._columns(name, cycle)
                tables[name] = _read_corrected_table(
                    path, columns, positional)
        result = prior._project_tables(tables)
        prior._authenticate_metadata(metadata)
        parser_binding()
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
