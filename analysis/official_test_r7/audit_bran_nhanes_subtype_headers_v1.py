"""Header-only audit for eight candidate NHANES subtype tables.

The module reads headers only. It opens the eight listed XPORT files with the
existing ``HeaderOnlyXportReader``, which disables record counting and every
observation API. The returned record holds file hashes and the requested
header names and types. It does not check what the variables mean.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping

from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader


SCHEMA = "bran-nhanes-subtype-headers-v1"
DEFAULT_SOURCE_ROOT = Path("$BRAN_DATA_HOME/nhanes-oculomics")

# A fixed list of public files, not a directory listing. The roles below are
# header labels, not code meanings.
_FILES: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "DIQ_D.xpt": ("diq_d", ("SEQN", "DIQ010", "DIQ040", "DID040", "DIQ050", "DIQ070", "DID070")),
    "DIQ_E.xpt": ("diq_e", ("SEQN", "DIQ010", "DIQ040", "DID040", "DIQ050", "DIQ070", "DID070")),
    "BMX_D.xpt": ("bmx_d", ("SEQN", "BMXBMI")),
    "BMX_E.xpt": ("bmx_e", ("SEQN", "BMXBMI")),
    "MCQ_D.xpt": ("mcq_d", ("SEQN",)),
    "MCQ_E.xpt": ("mcq_e", ("SEQN",)),
    "OPXRET_D.xpt": ("opxret_d", ("SEQN", "OPDURL4", "OPDURET", "OPDDRET", "OPDSRET")),
    "OPXRET_E.xpt": ("opxret_e", ("SEQN", "OPDURL4", "OPDURET", "OPDDRET", "OPDSRET")),
}

# Fixed header set for the physician-condition questions. The codes are not
# decoded here.
_MCQ_PHYSICIAN_CONDITION_FIELDS = (
    "MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F",
    "MCQ160G", "MCQ160K", "MCQ160L", "MCQ160M", "MCQ160N", "MCQ160O",
)
_ALLOWED_TYPES = frozenset(("numeric", "char"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _header_types(reader: Any) -> dict[str, str]:
    """Extract name and type from the already parsed XPORT field headers."""
    fields = getattr(reader, "fields", None)
    if not isinstance(fields, list):
        raise ValueError("header_fields_missing")
    output: dict[str, str] = {}
    for field in fields:
        if not isinstance(field, Mapping):
            raise ValueError("header_field_invalid")
        name = field.get("name")
        kind = field.get("ntype")
        if isinstance(name, bytes):
            name = name.decode("ascii")
        if not isinstance(name, str) or not name or not name.isascii():
            raise ValueError("header_name_invalid")
        name = name.upper()
        if kind not in _ALLOWED_TYPES or name in output:
            raise ValueError("header_type_invalid")
        output[name] = kind
    return output


def _requested_headers(header_types: Mapping[str, str], requested: tuple[str, ...]) -> dict[str, str | None]:
    return {name: header_types.get(name) for name in requested}


def _one_file(
    path: Path,
    requested: tuple[str, ...],
    reader_factory: Callable[[Path], Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    # HeaderOnlyXportReader never counts or reads an observation. Only its
    # constructor and ``fields`` are used.
    before = _sha256_file(path)
    with reader_factory(path) as reader:
        header_types = _header_types(reader)
    after = _sha256_file(path)
    if before != after:
        raise ValueError("source_bytes_changed_during_header_parse")
    return {
        "sha256": after,
        "requested_headers": _requested_headers(header_types, requested),
    }, header_types


def _failed() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "failed_closed",
        "patient_rows_read": False,
        "patient_counts_emitted": False,
        "source_semantics_admitted": False,
        "disease_or_obesity_phenotype_admitted": False,
        "retinal_fields_encoder_eligible": False,
        "models_used": False,
    }


def audit_headers(
    source_root: Path | str = DEFAULT_SOURCE_ROOT,
    *,
    reader_factory: Callable[[Path], Any] = HeaderOnlyXportReader,
) -> dict[str, Any]:
    """Return a header record with no rows, or a generic failure record.

    The function does not recurse, glob, count records, read rows or return
    exception details. Callers must check data permissions and variable
    meanings before any further use.
    """
    try:
        root = Path(source_root)
        if not root.is_dir() or root.is_symlink():
            raise ValueError("source_root_invalid")
        files: dict[str, dict[str, Any]] = {}
        mcq_types: dict[str, dict[str, str]] = {}
        for filename, (receipt_name, requested) in _FILES.items():
            path = root / filename
            if not path.is_file() or path.is_symlink():
                raise ValueError("declared_file_missing")
            entry, header_types = _one_file(path, requested, reader_factory)
            files[receipt_name] = entry
            if receipt_name.startswith("mcq_"):
                mcq_types[receipt_name] = header_types

        for receipt_name in ("mcq_d", "mcq_e"):
            files[receipt_name]["physician_condition_headers"] = _requested_headers(
                mcq_types[receipt_name], _MCQ_PHYSICIAN_CONDITION_FIELDS
            )

        result = {
            "schema": SCHEMA,
            "status": "completed_header_metadata_only",
            "files": files,
            "patient_rows_read": False,
            "patient_counts_emitted": False,
            "source_semantics_admitted": False,
            "disease_or_obesity_phenotype_admitted": False,
            "retinal_fields_encoder_eligible": False,
            "models_used": False,
        }
        validate_result(result)
        return result
    except Exception:
        return _failed()


def validate_result(result: Mapping[str, Any]) -> None:
    """Reject a result with unexpected keys, labels, rows or counts."""
    if not isinstance(result, Mapping):
        raise ValueError("result_invalid")
    common = {
        "schema", "status", "patient_rows_read", "patient_counts_emitted",
        "source_semantics_admitted", "disease_or_obesity_phenotype_admitted",
        "retinal_fields_encoder_eligible", "models_used",
    }
    status = result.get("status")
    expected = common | ({"files"} if status == "completed_header_metadata_only" else set())
    if set(result) != expected or result.get("schema") != SCHEMA:
        raise ValueError("result_keys_invalid")
    if status not in {"completed_header_metadata_only", "failed_closed"}:
        raise ValueError("result_status_invalid")
    for key in common - {"schema", "status"}:
        if result.get(key) is not False:
            raise ValueError("result_boundary_invalid")
    if status == "failed_closed":
        return
    files = result.get("files")
    if not isinstance(files, Mapping) or set(files) != {value[0] for value in _FILES.values()}:
        raise ValueError("result_files_invalid")
    for filename, (receipt_name, requested) in _FILES.items():
        entry = files.get(receipt_name)
        if not isinstance(entry, Mapping):
            raise ValueError("file_entry_invalid")
        allowed = {"sha256", "requested_headers"}
        if receipt_name.startswith("mcq_"):
            allowed.add("physician_condition_headers")
        if set(entry) != allowed:
            raise ValueError("file_entry_keys_invalid")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("file_hash_invalid")
        _validate_header_map(entry.get("requested_headers"), requested)
        if receipt_name.startswith("mcq_"):
            _validate_header_map(entry.get("physician_condition_headers"), _MCQ_PHYSICIAN_CONDITION_FIELDS)


def _validate_header_map(value: Any, names: tuple[str, ...]) -> None:
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError("header_map_invalid")
    for name, kind in value.items():
        if name not in names or kind is not None and kind not in _ALLOWED_TYPES:
            raise ValueError("header_value_invalid")
