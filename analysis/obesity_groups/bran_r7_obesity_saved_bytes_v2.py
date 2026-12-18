"""Stable double-read helpers for the saved-byte-only recovery runner."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Callable


ERROR = "bran_r7_obesity_saved_bytes_invalid"
CHUNK = 1024 * 1024
MAX_JSON_BYTES = 20_000_000


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _metadata(value: Any) -> tuple[int, int, int, int, int, int]:
    _require(stat.S_ISREG(value.st_mode) and value.st_nlink == 1 and value.st_size > 0)
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
            value.st_ctime_ns, value.st_mode)


def _stable_fields(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    # Provider timestamps can change during hydration. Identity and payload still bind.
    return (left[:3] == right[:3] and stat.S_ISREG(left[5])
            and stat.S_ISREG(right[5]))


def _read_once(path: Any, *, read_fn: Callable[..., bytes] | None = None) -> tuple[bytes, tuple[int, ...]]:
    source = Path(path)
    _require(not source.is_symlink())
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    flags = os.O_RDONLY | nofollow
    descriptor = -1
    try:
        descriptor = os.open(source, flags)
        before = _metadata(os.fstat(descriptor))
        path_before = _metadata(os.stat(source, follow_symlinks=False))
        _require(_stable_fields(before, path_before)
                 and before[:2] == path_before[:2])
        read_impl = read_fn or os.read
        pieces = []
        count = 0
        while True:
            block = read_impl(descriptor, CHUNK)
            if not block:
                break
            _require(type(block) is bytes)
            pieces.append(block)
            count += len(block)
            _require(count <= before[2])
        after = _metadata(os.fstat(descriptor))
        path_after = _metadata(os.stat(source, follow_symlinks=False))
        data = b"".join(pieces)
        _require(_stable_fields(before, after)
                 and _stable_fields(before, path_after)
                 and before[:2] == after[:2] == path_after[:2]
                 and count == len(data) == before[2] == after[2] == path_after[2])
        return data, before
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
    finally:
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except OSError:
                pass


def _double_read(path: Any, *, read_fn: Callable[..., bytes] | None = None) -> bytes:
    first, first_meta = _read_once(path, read_fn=read_fn)
    second, second_meta = _read_once(path, read_fn=read_fn)
    _require(_stable_fields(first_meta, second_meta)
             and first_meta[:2] == second_meta[:2]
             and first_meta[2] == second_meta[2]
             and first == second)
    return first


def sha(path: Any, *, read_fn: Callable[..., bytes] | None = None) -> str:
    try:
        return hashlib.sha256(_double_read(path, read_fn=read_fn)).hexdigest()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        _require(key not in result)
        result[key] = value
    return result


def _finite_tree(value: Any) -> bool:
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_finite_tree(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _finite_tree(item)
                   for key, item in value.items())
    return False


def read(path: Any, *, read_fn: Callable[..., bytes] | None = None) -> dict[str, Any]:
    try:
        payload = _double_read(path, read_fn=read_fn)
        _require(len(payload) < MAX_JSON_BYTES)
        value = json.loads(payload, object_pairs_hook=_pairs,
                           parse_constant=lambda _value: _require(False))
        _require(type(value) is dict and _finite_tree(value))
        return value
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
