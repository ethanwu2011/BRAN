"""D119 source checks, version 3, with an XPORT reader that restores only literal zeros."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import sys
from types import MappingProxyType

import numpy as np

import bran_recorded_hearing_source_d119_v2 as adapter
import bran_xport_zero_word_decoder_d119_v1 as decoder
import run_bran_recorded_hearing_source_d119_v2 as guarded_v2
import run_bran_recorded_hearing_xport_diagnostic_d119 as diagnostic


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT3"
AUDIT = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT3_AUDIT"
CACHE = OUT / "private_carrier.npz"
SCHEMA = "bran-recorded-hearing-source-d119-run-v3"
ERROR = "bran_recorded_hearing_source_d119_v3_failed"
SOURCE_EXECUTION_ADMITTED = True

DIAGNOSTIC_PROTOCOL_SHA256 = "f9951c37847b2de450330873fe602f196c27ec807d29d661e285adfddfff8657"
DIAGNOSTIC_COMPLETED_SHA256 = "1edd5e1b1f0b42ac551f6da2a147795921a9a0722759c2150d0ff23185727486"
DIAGNOSTIC_PROGRESS_SHA256 = "0128a902f5e5794c0fbe3da5c581b7dce0dbeefe95b48ef1b755b545e72c7750"
ATTEMPT2_FAILURE_SHA256 = "b169612311c76040058f81f4a778713bc664ba22d731242f05288176ed671e4f"
ATTEMPT2_PROTOCOL_SHA256 = "aaaf80245475ab98e7e3115b8d8345d45e38bb5a9ad888bef4ae744ec0ee1905"
ATTEMPT2_PROGRESS_SHA256 = "0db5026bc3db42746189f018a0a4f445584195667c558a5c1c551e8100da5781"
ATTEMPT1_FAILURE_SHA256 = "f066e664a9edba516c33bf7b51966f39caf61800baeeffc22205be28dd40f735"
ATTEMPT1_PROTOCOL_SHA256 = "c5e1c934efaa8aa97900af354c13fe667c1d826677440aeff181c0a8021eaedc"
ATTEMPT1_PROGRESS_SHA256 = "56a566a736c4584a2467db344663586d0416dd7bf738179db2a49aaafe7e1205"

FLAGS = {
    "patient_content_emitted": False,
    "model_or_checkpoint_loaded": False,
    "state_or_profile_inference_performed": False,
    "clinical_effects_performed": False,
    "old_study_rerun_or_audited": False,
}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "cache_write", "post_authentication",
          "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})


CODE_PATHS = dict(guarded_v2.CODE_PATHS)
for _name in (
    "bran_xport_zero_word_decoder_d119_v1.py",
    "run_bran_recorded_hearing_xport_diagnostic_d119.py",
    "tests/test_bran_recorded_hearing_xport_diagnostic_d119.py",
    "tests/test_bran_xport_zero_word_decoder_d119_independent.py",
    "run_bran_recorded_hearing_source_d119_v3.py",
    "tests/test_run_bran_recorded_hearing_source_d119_v3.py",
):
    CODE_PATHS[_name] = ROOT / _name
CODE = tuple(sorted(CODE_PATHS))

CACHE_KEYS = guarded_v2.CACHE_KEYS


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _regular(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 8_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _code_path(name: str) -> Path:
    require(type(name) is str and name in CODE_PATHS)
    path = CODE_PATHS[name]
    require(not path.is_symlink() and path.resolve().is_relative_to(ROOT.resolve()))
    return path


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = _code_path(name)
        _regular(path)
        result[name] = _sha(path)
    return result


def project_corrected_records(stream, fields: object, record_length: int, nobs: int,
                              requested_columns: tuple[str, ...], parser,
                              missing_function) -> tuple[dict, ...]:
    """Project a bounded stream and return rows with only literal zeros restored."""
    try:
        start = stream.tell()
        paired = diagnostic._read_projection(
            stream, fields, record_length, nobs, requested_columns, parser,
            missing_function, max_rows=adapter.MAX_ROWS_PER_TABLE)
        require(stream.tell() == start + record_length * nobs)
        require(diagnostic._projection_agrees(paired))
        return tuple(dict(row) for row in paired.corrected_rows)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _diagnostic_binding() -> dict:
    binding, _parser = diagnostic._metadata_binding()
    folder = diagnostic.OUT
    require(folder.is_dir() and not folder.is_symlink()
            and {path.name for path in folder.iterdir()} == {
                "protocol.json", "progress.json", "completed.json"}
            and folder.stat().st_mode & 0o777 == 0o700)
    protocol_path = folder / "protocol.json"
    progress_path = folder / "progress.json"
    completed_path = folder / "completed.json"
    for path, digest in ((protocol_path, DIAGNOSTIC_PROTOCOL_SHA256),
                         (progress_path, DIAGNOSTIC_PROGRESS_SHA256),
                         (completed_path, DIAGNOSTIC_COMPLETED_SHA256)):
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600 and _sha(path) == digest)
    protocol = _read(protocol_path)
    diagnostic._validate_protocol(protocol)
    require(protocol == diagnostic._protocol(binding))
    require(_read(progress_path) == {
        "schema": diagnostic.SCHEMA + "-progress", "phase": "completed",
        **diagnostic.FLAGS})
    result = {
        "zero_word_failure_attribution": True,
        "physiology_input_invariance_established": True,
        "physiology_inputs_unchanged": True,
        "source_hashes_unchanged": True,
        "paired_projection_agreement_outside_literal_zero_words": True,
    }
    completed = diagnostic._completed(protocol, DIAGNOSTIC_PROTOCOL_SHA256, result)
    require(_read(completed_path) == completed)
    return {
        "metadata_binding": binding,
        "protocol_sha256": DIAGNOSTIC_PROTOCOL_SHA256,
        "progress_sha256": DIAGNOSTIC_PROGRESS_SHA256,
        "completed_sha256": DIAGNOSTIC_COMPLETED_SHA256,
        "results": result,
    }


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True)
    source_auth, dependencies = guarded_v2._authenticate()
    diagnostic_binding = _diagnostic_binding()
    auth = {
        "source_authentication": source_auth,
        "diagnostic_binding": diagnostic_binding,
        "code_sha256": _code_hashes(),
        "zero_word_policy": "literal_all_zero_words_to_positive_zero_only",
    }
    if expected is not None:
        require(auth == expected)
    return auth, dependencies


def _validate_auth(auth: object) -> None:
    require(type(auth) is dict and set(auth) == {
        "source_authentication", "diagnostic_binding", "code_sha256", "zero_word_policy"})
    source = auth["source_authentication"]
    require(type(source) is dict and set(source) == {
        "original_attempt_binding", "source_contract_sha256", "field_notes_sha256",
        "prior_receipt_sha256", "d2r_receipt_sha256", "acquisition_receipt_sha256",
        "source_files", "header_numeric_checks", "parser_binding", "source_schema_sha256",
        "code_sha256"}
        and source["source_contract_sha256"] == adapter.CONTRACT_SHA256
        and type(source["original_attempt_binding"]) is dict
        and set(source["original_attempt_binding"]) == {
            "failure_sha256", "protocol_sha256", "progress_sha256", "code_sha256",
            "source_files", "acquisition_receipt_sha256"}
        and source["original_attempt_binding"].get("failure_sha256")
            == ATTEMPT1_FAILURE_SHA256
        and source["original_attempt_binding"].get("protocol_sha256")
            == ATTEMPT1_PROTOCOL_SHA256
        and source["original_attempt_binding"].get("progress_sha256")
            == ATTEMPT1_PROGRESS_SHA256
        and source["field_notes_sha256"] == {
            guarded_v2.HEARING_NOTE.relative_to(ROOT).as_posix():
                guarded_v2.HEARING_NOTE_SHA256,
            guarded_v2.PRESSURE_NOTE.relative_to(ROOT).as_posix():
                guarded_v2.PRESSURE_NOTE_SHA256,
            guarded_v2.CLARIFICATION_NOTE.relative_to(ROOT).as_posix():
                guarded_v2.CLARIFICATION_NOTE_SHA256,
        }
        and type(source["prior_receipt_sha256"]) is dict
        and source["prior_receipt_sha256"] == guarded_v2.PRIOR_RECEIPT_PINS
        and type(source["d2r_receipt_sha256"]) is dict
        and set(source["d2r_receipt_sha256"]) == {
            "protocol.json", "aggregate.json", "code_sha256"}
        and _hex(source["d2r_receipt_sha256"]["protocol.json"])
        and _hex(source["d2r_receipt_sha256"]["aggregate.json"])
        and type(source["d2r_receipt_sha256"]["code_sha256"]) is dict
        and all(_hex(value) for value in
                source["d2r_receipt_sha256"]["code_sha256"].values())
        and type(source["acquisition_receipt_sha256"]) is dict
        and set(source["acquisition_receipt_sha256"]) == {
            "acquisition_receipt.json", "completed.json"}
        and all(_hex(value) for value in source["acquisition_receipt_sha256"].values())
        and type(source["source_files"]) is dict
        and set(source["source_files"]) == set(adapter.TABLE_KEYS)
        and all(type(item) is dict and set(item) == {
            "path", "sha256", "lineage", "source_url"}
            and type(item["path"]) is str and _hex(item["sha256"])
            and type(item["lineage"]) is str and type(item["source_url"]) is str
            for item in source["source_files"].values())
        and source["original_attempt_binding"].get("source_files") == source["source_files"]
        and source["original_attempt_binding"].get("acquisition_receipt_sha256")
            == source["acquisition_receipt_sha256"]
        and source["original_attempt_binding"].get("code_sha256")
            == guarded_v2.ORIGINAL_CODE_SHA256
        and source["header_numeric_checks"] == {
            key: True for key in sorted(adapter.TABLE_KEYS)}
        and type(source["parser_binding"]) is dict
        and set(source["parser_binding"]) == {"pandas_version", "pandas_xport_sha256"}
        and source["parser_binding"]["pandas_version"] == "3.0.3"
        and _hex(source["parser_binding"]["pandas_xport_sha256"])
        and source["source_schema_sha256"] == adapter.SOURCE_SCHEMA_SHA256
        and type(source["code_sha256"]) is dict
        and set(source["code_sha256"]) == set(guarded_v2.CODE)
        and all(_hex(value) for value in source["code_sha256"].values()))
    binding = auth["diagnostic_binding"]
    require(type(binding) is dict and set(binding) == {
        "metadata_binding", "protocol_sha256", "progress_sha256", "completed_sha256", "results"}
        and binding["protocol_sha256"] == DIAGNOSTIC_PROTOCOL_SHA256
        and binding["progress_sha256"] == DIAGNOSTIC_PROGRESS_SHA256
        and binding["completed_sha256"] == DIAGNOSTIC_COMPLETED_SHA256
        and binding["results"] == {
            "zero_word_failure_attribution": True,
            "physiology_input_invariance_established": True,
            "physiology_inputs_unchanged": True,
            "source_hashes_unchanged": True,
            "paired_projection_agreement_outside_literal_zero_words": True,
        }
        and type(binding["metadata_binding"]) is dict)
    require(type(auth["code_sha256"]) is dict and set(auth["code_sha256"]) == set(CODE)
            and all(_hex(value) for value in auth["code_sha256"].values())
            and auth["zero_word_policy"] == "literal_all_zero_words_to_positive_zero_only")


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "source_projection_policy": "literal_all_zero_words_to_positive_zero_only",
            "cache_schema": "numeric_or_unicode_npz_allow_pickle_false",
            **auth, **FLAGS}


def _validate_protocol(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "source_projection_policy", "cache_schema",
        "source_authentication", "diagnostic_binding", "code_sha256", "zero_word_policy",
        *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["source_projection_policy"] == "literal_all_zero_words_to_positive_zero_only"
            and value["cache_schema"] == "numeric_or_unicode_npz_allow_pickle_false"
            and all(value[key] is expected for key, expected in FLAGS.items()))
    _validate_auth({key: value[key] for key in (
        "source_authentication", "diagnostic_binding", "code_sha256", "zero_word_policy")})


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object

    def __repr__(self):
        return "<D119 v3 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _open_corrected_table(path: Path, key: str, auth: dict, dependencies: tuple) -> tuple[dict, ...]:
    from pandas.io.sas import sas_xport
    from pandas.io.sas.sas_xport import XportReader

    specs = auth["source_authentication"]["source_files"]
    guarded_v2._verify_source(specs, key)
    reader = XportReader(path)
    try:
        require(reader.record_length > 0 and reader.nobs <= adapter.MAX_ROWS_PER_TABLE
                and reader.filepath_or_buffer.tell() == reader.record_start)
        rows = project_corrected_records(
            reader.filepath_or_buffer, reader.fields, reader.record_length, reader.nobs,
            tuple(adapter.COLUMNS[key]), sas_xport,
            reader._missing_double)
    finally:
        reader.close()
    guarded_v2._verify_source(specs, key)
    return rows


def _project(auth: dict, dependencies: tuple) -> PrivatePass:
    _validate_auth(auth)
    tables = {}
    for key in adapter.TABLE_KEYS:
        path = Path(auth["source_authentication"]["source_files"][key]["path"])
        tables[key] = _open_corrected_table(path, key, auth, dependencies)
    report, private = adapter.project_tables(tables)
    adapter.validate_report(report)
    adapter.validate_private(private)
    return PrivatePass(report, private)


def _private_equal(left: PrivatePass, right: PrivatePass) -> bool:
    return (type(left) is PrivatePass and type(right) is PrivatePass
            and left.report == right.report
            and adapter.private_equal(left.projection, right.projection))


def _cache_arrays(private: object) -> dict[str, np.ndarray]:
    adapter.validate_private(private)
    result = {key: np.asarray(value) for key, value in adapter.effect_arrays(private).items()}
    result.update({
        "auxu_initial": np.asarray(private.auxu_initial),
        "auxr_retest": np.asarray(private.auxr_retest),
        "auaexsts": np.asarray(private.auaexsts),
        "field_names": np.asarray(adapter.FIELDS, dtype=np.str_),
        "source_schema_sha256": np.asarray(adapter.SOURCE_SCHEMA_SHA256, dtype=np.str_),
        "source_contract_sha256": np.asarray(adapter.CONTRACT_SHA256, dtype=np.str_),
    })
    require(set(result) == set(CACHE_KEYS))
    for value in result.values():
        require(isinstance(value, np.ndarray) and value.dtype.kind in "biufSU")
    return result


def _write_cache(private: object) -> str:
    arrays = _cache_arrays(private)
    require(CACHE.parent == OUT and OUT.is_dir() and not CACHE.exists() and not CACHE.is_symlink())
    descriptor = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    _regular(CACHE)
    require(CACHE.stat().st_mode & 0o777 == 0o600)
    return _sha(CACHE)


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    require(not pending.exists() and not pending.is_symlink())
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    current = OUT / "progress.json"
    if current.exists() or current.is_symlink():
        _regular(current)
    os.replace(pending, current)


def _safe_trace(error: BaseException) -> list[dict]:
    allowed = {}
    for name in CODE:
        try:
            allowed[_code_path(name).resolve()] = name
        except OSError:
            continue
    result = []
    seen = set()
    current = error
    depth = 0
    while current is not None and id(current) not in seen and depth < 8:
        seen.add(id(current))
        trace = current.__traceback__
        while trace is not None and len(result) < 16:
            name = allowed.get(Path(trace.tb_frame.f_code.co_filename).resolve())
            if name is not None:
                result.append({"module": name, "line": int(trace.tb_lineno),
                               "exception_depth": depth})
            trace = trace.tb_next
        if len(result) >= 16:
            break
        current = current.__cause__ if current.__cause__ is not None else current.__context__
        depth += 1
    return result


def _failure(folder: Path, phase: str, error: BaseException, *, audit: bool = False) -> None:
    terminal = folder / ("audit.json" if audit else "completed.json")
    failure = folder / "failure.json"
    if folder.is_dir() and not terminal.exists() and not failure.exists():
        category = type(error).__name__
        trace = _safe_trace(error)
        _write(failure, {
            "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
            "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "error_class": category if category in ERROR_CLASSES else "other",
            "code_site": trace[-1] if trace else None, "safe_code_trace": trace, **FLAGS})


def _write_completed_exclusive(protocol_sha: str, aggregate_sha: str,
                               cache_sha: str) -> None:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", CACHE.name}
            and all(not path.is_symlink() for path in OUT.iterdir()))
    protocol_path, aggregate_path, progress_path = (
        OUT / "protocol.json", OUT / "aggregate.json", OUT / "progress.json")
    for path in (protocol_path, aggregate_path, progress_path, CACHE):
        _regular(path)
    require(_sha(protocol_path) == protocol_sha and _sha(aggregate_path) == aggregate_sha
            and _sha(CACHE) == cache_sha
            and _read(progress_path) == {
                "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    _write(OUT / "completed.json", {
        "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
        "protocol_sha256": protocol_sha, "aggregate_sha256": aggregate_sha,
        "progress_sha256": _sha(progress_path), "private_cache_sha256": cache_sha,
        "private_cache_written": True, **FLAGS})
    require({path.name for path in OUT.iterdir()} == {
        "protocol.json", "aggregate.json", "progress.json", "completed.json", CACHE.name}
        and all(not path.is_symlink() for path in OUT.iterdir())
        and OUT.stat().st_mode & 0o777 == 0o700
        and all(path.stat().st_mode & 0o777 == 0o600 for path in OUT.iterdir()))


def run_after_main_review() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True and not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    OUT.chmod(0o700)
    phase = "authentication"
    try:
        _progress(phase)
        auth, dependencies = _authenticate()
        protocol = _protocol(auth)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        protocol_sha = _sha(OUT / "protocol.json")

        phase = "first_projection"
        _progress(phase)
        first = _project(auth, dependencies)

        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == protocol_sha)

        phase = "second_projection"
        _progress(phase)
        second = _project(auth, dependencies)

        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))

        phase = "cache_write"
        _progress(phase)
        cache_sha = _write_cache(first.projection)

        phase = "post_authentication"
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == protocol_sha and _sha(CACHE) == cache_sha)
        adapter.validate_report(first.report)
        aggregate = {
            "schema": SCHEMA + "-aggregate", "status": "source_qualification_completed",
            "protocol_sha256": protocol_sha,
            "combined_source_support": first.report["combined_support"],
            "exact_private_replay_equal": True,
            "private_cache_sha256": cache_sha, "private_cache_written": True, **FLAGS,
        }
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write_completed_exclusive(protocol_sha, _sha(OUT / "aggregate.json"), cache_sha)
        return {"status": "completed_pending_saved_audit",
                "combined_source_support": aggregate["combined_source_support"],
                "private_cache_written": True, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_source_authentication() -> dict:
    bindings = guarded_v2._source_receipt_bindings()
    docs = guarded_v2._doc_hashes()
    source = guarded_v2._dependencies()
    version, parser_path = source[0], source[1]
    _regular(parser_path)
    source_auth = {
        "original_attempt_binding": bindings["original_attempt_binding"],
        "source_contract_sha256": adapter.CONTRACT_SHA256,
        "field_notes_sha256": docs,
        "prior_receipt_sha256": bindings["prior_receipt_sha256"],
        "d2r_receipt_sha256": bindings["d2r_receipt_sha256"],
        "acquisition_receipt_sha256": bindings["acquisition_receipt_sha256"],
        "source_files": bindings["source_files"],
        "header_numeric_checks": {key: True for key in sorted(adapter.TABLE_KEYS)},
        "parser_binding": {"pandas_version": version, "pandas_xport_sha256": _sha(parser_path)},
        "source_schema_sha256": adapter.SOURCE_SCHEMA_SHA256,
        "code_sha256": guarded_v2._code_hashes(),
    }
    return {
        "source_authentication": source_auth,
        "diagnostic_binding": _diagnostic_binding(),
        "code_sha256": _code_hashes(),
        "zero_word_policy": "literal_all_zero_words_to_positive_zero_only",
    }


def _saved_audit_expected() -> dict:
    expected_members = {"protocol.json", "aggregate.json", "progress.json",
                        "completed.json", CACHE.name}
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == expected_members
            and OUT.stat().st_mode & 0o777 == 0o700)
    paths = {name: OUT / name for name in expected_members}
    for path in paths.values():
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600)
    protocol = _read(paths["protocol.json"])
    _validate_protocol(protocol)
    expected_auth = _saved_source_authentication()
    require({key: protocol[key] for key in expected_auth} == expected_auth)
    protocol_sha = _sha(paths["protocol.json"])
    aggregate = _read(paths["aggregate.json"])
    cache_sha = _sha(CACHE)
    require(set(aggregate) == {
        "schema", "status", "protocol_sha256", "combined_source_support",
        "exact_private_replay_equal", "private_cache_sha256", "private_cache_written", *FLAGS}
        and aggregate["schema"] == SCHEMA + "-aggregate"
        and aggregate["status"] == "source_qualification_completed"
        and aggregate["protocol_sha256"] == protocol_sha
        and type(aggregate["combined_source_support"]) is bool
        and aggregate["exact_private_replay_equal"] is True
        and aggregate["private_cache_sha256"] == cache_sha
        and aggregate["private_cache_written"] is True
        and all(aggregate[key] is expected for key, expected in FLAGS.items()))
    progress = _read(paths["progress.json"])
    require(progress == {"schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    completed = _read(paths["completed.json"])
    require(completed == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
        "protocol_sha256": protocol_sha, "aggregate_sha256": _sha(paths["aggregate.json"]),
        "progress_sha256": _sha(paths["progress.json"]), "private_cache_sha256": cache_sha,
        "private_cache_written": True, **FLAGS})
    diagnostic_receipts = expected_auth["diagnostic_binding"]
    source_auth = expected_auth["source_authentication"]
    return {
        "schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": _sha(paths["aggregate.json"]),
        "progress_sha256": _sha(paths["progress.json"]),
        "completed_sha256": _sha(paths["completed.json"]),
        "private_cache_sha256": cache_sha,
        "receipt_hashes": {
            **source_auth["prior_receipt_sha256"],
            **{f"acquisition_{key}": value for key, value
               in source_auth["acquisition_receipt_sha256"].items()},
            "d119_diagnostic_protocol.json": diagnostic_receipts["protocol_sha256"],
            "d119_diagnostic_progress.json": diagnostic_receipts["progress_sha256"],
            "d119_diagnostic_completed.json": diagnostic_receipts["completed_sha256"],
            "d119_attempt1_failure.json": ATTEMPT1_FAILURE_SHA256,
            "d119_attempt2_failure.json": ATTEMPT2_FAILURE_SHA256,
        },
        "combined_source_support": aggregate["combined_source_support"],
        "literal_zero_correction_only": True,
        "raw_source_bytes_rehashed": False,
        "cache_decoded": False,
        "private_cache_written": True,
        **FLAGS,
    }


def audit_saved() -> dict:
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    AUDIT.chmod(0o700)
    require(AUDIT.stat().st_mode & 0o777 == 0o700)
    try:
        result = _saved_audit_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed",
                "combined_source_support": result["combined_source_support"],
                "private_cache_written": True, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error, audit=True)
        raise ValueError(ERROR) from None


def authenticate_saved(*, require_audit: bool = True) -> dict:
    """Check only the saved run-record metadata and cache file hashes."""
    try:
        result = _saved_audit_expected()
        if require_audit:
            require(AUDIT.is_dir() and not AUDIT.is_symlink()
                    and AUDIT.stat().st_mode & 0o777 == 0o700
                    and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
            audit_path = AUDIT / "audit.json"
            _regular(audit_path)
            require(audit_path.stat().st_mode & 0o777 == 0o600
                    and _read(audit_path) == result)
        return {
            "status": "saved_byte_audit_passed" if require_audit else "source_qualification_completed",
            "protocol_sha256": result["protocol_sha256"],
            "aggregate_sha256": result["aggregate_sha256"],
            "completed_sha256": result["completed_sha256"],
            "private_cache_sha256": result["private_cache_sha256"],
            "receipt_hashes": result["receipt_hashes"],
            "combined_source_support": result["combined_source_support"],
            "literal_zero_correction_only": True,
            "raw_source_bytes_rehashed": False, "cache_decoded": False,
            "private_cache_written": True, **FLAGS,
        }
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def load_private_cache() -> MappingProxyType:
    """Load only accepted numeric and Unicode source-carrier arrays."""
    try:
        authenticate_saved(require_audit=True)
        loaded = {}
        with np.load(CACHE, allow_pickle=False) as archive:
            require(set(archive.files) == set(CACHE_KEYS))
            for key in CACHE_KEYS:
                array = np.array(archive[key], copy=True)
                require(array.dtype.kind in "biufSU")
                array.setflags(write=False)
                loaded[key] = array
        require(loaded["source_schema_sha256"].item() == adapter.SOURCE_SCHEMA_SHA256
                and loaded["source_contract_sha256"].item() == adapter.CONTRACT_SHA256)
        return MappingProxyType(loaded)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


@contextmanager
def _locked_quiet():
    with guarded_v2._locked_quiet():
        yield


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--qualify-after-main-review", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args(argv)
    if not args.qualify_after_main_review and not args.audit_saved:
        print(json.dumps({"status": "not_started", "combined_source_support": False,
                          "private_cache_written": False, **FLAGS}, sort_keys=True))
        return 0
    if args.qualify_after_main_review and SOURCE_EXECUTION_ADMITTED is not True:
        print(json.dumps({"status": "not_admitted", "combined_source_support": False,
                          "private_cache_written": False, **FLAGS}, sort_keys=True))
        return 2
    execution_started = False
    try:
        with _locked_quiet():
            execution_started = True
            result = audit_saved() if args.audit_saved else run_after_main_review()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if (not execution_started and type(error) is ValueError
                and error.args == ("d79_lock_held",)):
            print(json.dumps({"status": "busy_no_execution",
                              "combined_source_support": False,
                              "private_cache_written": False, **FLAGS}, sort_keys=True))
            return 0
        print(json.dumps({"status": "closed_technical_failure",
                          "combined_source_support": False,
                          "private_cache_written": False, **FLAGS}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
