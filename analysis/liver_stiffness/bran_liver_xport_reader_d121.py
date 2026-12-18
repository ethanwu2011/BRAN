"""Size-limited reader for D121 NHANES XPORT projections that repairs only all-zero numeric words."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Iterator

import numpy as np
import pandas as pd
from pandas.io.sas import sas_xport
from pandas.io.sas.sas_xport import XportReader

import bran_xport_zero_word_decoder_d119_v1 as decoder


SCHEMA = "bran-liver-xport-reader-d121-v1"
ERROR = "bran_liver_xport_reader_d121_invalid"
MAX_ROWS = 25_000
MAX_RECORD_LENGTH = 1_048_576
ENCODING = "ISO-8859-1"
PANDAS_VERSION = "3.0.3"
PANDAS_XPORT_SHA256 = "1dba412c99ce5533800f687a11ccdaba893e3a4ed775b63236efbfb4c5f664ce"
_BINDING_KEYS = frozenset({"schema", "pandas_version", "pandas_xport_sha256"})


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _fail() -> None:
    raise ValueError(ERROR) from None


def reader_binding() -> MappingProxyType:
    """Return package and parser-code identity without opening any XPORT input."""
    try:
        parser_path = Path(sas_xport.__file__)
        _require(parser_path.is_file() and not parser_path.is_symlink())
        digest = hashlib.sha256(parser_path.read_bytes()).hexdigest()
        return MappingProxyType({
            "schema": SCHEMA,
            "pandas_version": pd.__version__,
            "pandas_xport_sha256": digest,
        })
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def _check_reader_binding() -> None:
    binding = reader_binding()
    _require(type(binding) is type(MappingProxyType({}))
             and set(binding) == _BINDING_KEYS
             and binding["schema"] == SCHEMA
             and binding["pandas_version"] == PANDAS_VERSION
             and binding["pandas_xport_sha256"] == PANDAS_XPORT_SHA256)


def _validate_columns(columns: object) -> tuple[str, ...]:
    _require(type(columns) is tuple and len(columns) > 0)
    _require(all(type(name) is str and name and name.isascii() for name in columns))
    _require(len(columns) == len(set(columns)))
    return columns


def _field_layout(reader: object, columns: tuple[str, ...]) -> tuple[tuple[str, int, int, str], ...]:
    fields = getattr(reader, "fields", None)
    _require(type(fields) is list and fields)
    expected_offset = 0
    layout = []
    names = []
    for field in fields:
        _require(type(field) is dict and {
            "name", "ntype", "field_length", "npos"
        } <= set(field))
        raw_name = field["name"]
        _require(type(raw_name) is bytes)
        try:
            name = raw_name.decode("ascii").strip()
        except Exception:
            _fail()
        width = field["field_length"]
        offset = field["npos"]
        ntype = field["ntype"]
        _require(type(name) is str and bool(name)
                 and type(width) is int and width > 0
                 and type(offset) is int and offset == expected_offset
                 and type(ntype) is str and ntype in ("numeric", "char"))
        if ntype == "numeric":
            _require(2 <= width <= 8)
        _require(expected_offset + width <= MAX_RECORD_LENGTH)
        layout.append((name, offset, width, ntype))
        names.append(name)
        expected_offset += width
    _require(len(names) == len(set(names)))
    _require(type(reader.record_length) is int
             and reader.record_length == expected_offset
             and 0 < reader.record_length <= MAX_RECORD_LENGTH)
    _require(type(reader.columns) is list and reader.columns == names)
    lookup = {name: (offset, width, ntype) for name, offset, width, ntype in layout}
    _require(set(columns) <= set(lookup))
    return tuple((name, *lookup[name]) for name in columns)


def _numeric_value(raw: bytes, width: int, parser: object, missing_function) -> float:
    _require(type(raw) is bytes and len(raw) == width and 2 <= width <= 8)
    raw_vector = np.frombuffer(raw, dtype=f"S{width}", count=1)
    padded = parser._handle_truncated_float_vec(raw_vector, width)
    _require(padded.shape == (1,) and padded.dtype.itemsize == 8)
    missing = np.asarray(missing_function(padded), dtype=np.bool_)
    parsed = np.asarray(parser._parse_float_vec(padded), dtype=np.float64)
    _require(missing.shape == parsed.shape == (1,))
    if bool(missing[0]):
        return math.nan
    return float(decoder.correct_zero_word_only(raw, float(parsed[0])))


def _character_value(raw: bytes, encoding: str) -> str:
    _require(type(raw) is bytes and type(encoding) is str)
    try:
        return raw.rstrip().decode(encoding)
    except Exception:
        _fail()


def iter_xport_projection(
    path: str | os.PathLike[str],
    columns: tuple[str, ...],
    *,
    max_rows: int,
) -> Iterator[dict[str, object]]:
    """Yield requested fields in source order. Only literal numeric zero is repaired."""
    try:
        requested = _validate_columns(columns)
        _require(type(max_rows) is int and 0 <= max_rows <= MAX_ROWS)
        _require(isinstance(path, (str, os.PathLike)))
        source_path = Path(path)
        _require(source_path.is_file() and not source_path.is_symlink())
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()

    def read_rows() -> Iterator[dict[str, object]]:
        reader = None
        try:
            _check_reader_binding()
            reader = XportReader(source_path, encoding=ENCODING, compression=None)
            _require(type(reader.nobs) is int and 0 <= reader.nobs <= max_rows)
            layout = _field_layout(reader, requested)
            stream = reader.filepath_or_buffer
            start = reader.record_start
            _require(type(start) is int and start >= 0 and stream.tell() == start
                     and reader._encoding == ENCODING)
            parser = sas_xport
            for _ in range(reader.nobs):
                raw_record = stream.read(reader.record_length)
                _require(type(raw_record) is bytes and len(raw_record) == reader.record_length)
                row = {}
                for name, offset, width, ntype in layout:
                    raw = raw_record[offset:offset + width]
                    _require(len(raw) == width)
                    if ntype == "numeric":
                        row[name] = _numeric_value(raw, width, parser, reader._missing_double)
                    else:
                        row[name] = _character_value(raw, reader._encoding)
                yield row
            _require(stream.tell() == start + reader.record_length * reader.nobs)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            _fail()
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    _fail()

    return read_rows()


__all__ = [
    "SCHEMA",
    "ERROR",
    "MAX_ROWS",
    "PANDAS_VERSION",
    "PANDAS_XPORT_SHA256",
    "reader_binding",
    "iter_xport_projection",
]
