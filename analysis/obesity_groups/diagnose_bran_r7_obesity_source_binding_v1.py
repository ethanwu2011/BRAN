"""Local diagnosis of the D17 snapshot-binding mismatch.

This diagnostic stops after D17's existing canonical-order component snapshot.
It hashes source-file bytes as that existing snapshot requires but never parses
DEX payloads or calls projection, checkpoint, model, or effect code. Raw
component hashes are retained only in a mode-0600 local cache.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parent
ATTEMPT2 = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT2"
OUT = ROOT / "BRAN_R7_OBESITY_SOURCE_BINDING_DIAGNOSTIC_V1_ATTEMPT1"
CONTRACT = ROOT / "BRAN_R7_OBESITY_MODALITY_2026-10-22/CONTRACT.txt"
PLAN = ROOT / "BRAN_R7_OBESITY_MODALITY_2026-10-22/REPAIR_PLAN_V1.txt"
PLAN_SHA256 = "ee1744f7d563b2fc545a9acd0a51513e27a012205600ffb99967bfae66f8fcc2"
LOCK = Path("/private/tmp/bran_retinal_extraction_v1.lock")
FAILURE_SHA256 = "1a59b5a4e012a4786e9aa113ed42a888c1cf30cf67aef47d0fa9c7a7046c0e4b"
PROGRESS_SHA256 = "40db76fb7d603586c9ba951966164689db0ffa7ce401cda6bd027c0a574a3429"
CONTRACT_SHA256 = "ab656c4b4ec589fab4c7b67c2bcb8cff8f30ecad52cb893f4fb2977d8e1357e2"
CODE_PINS = {
    "run_bran_r7_obesity_modality_v1.py": "db2b9d344a4a60f136a556db6b9e4caf4b9350401ef0acbf36b9165f9420acf7",
    "run_bran_r7_obesity_modality_v1_attempt2.py": "b9b18897d099420149a8a143f6aae37d8f0166edda0e1f905df9ac1aea40d044",
    "run_bran_cgm_date_linked_f6.py": "d60e15d478aa8d7ef1d7c8a9063063918110604c2081b579e4351f07360122df",
    "run_bran_cgm_observed_source_d40.py": "40afeffa35ea0abef2d2fd351416670dcb143277c9ae9f5abd89f5df0b9c6ef2",
    "run_bran_source_format_d34_d35.py": "1f5d877a0920d028fc2a35af487a67e88f37be54e38fb63a55cd8baca21ecdc6",
    "run_bran_cgm_snapshot_d17.py": "a143103c6aae81e13e6569a67949ab4acf9992f27c620c8f9af2047f90c2d8eb",
    "bran_cgm_snapshot_d17.py": "45ecbd079114fbbb1940e86413718b5f61c4372a2c66fe6941feb6ed7f18040f",
    "run_bran_cgm_orthogonal_diagnostic_d13.py": "ecf2553984e6143c152992102316bef2b8dc08cc25de500f9fb72b5b7a1fb717",
    "bran_cgm_orthogonal_diagnostic_d13.py": "24f19c253adff277462bda064d006615ca62f4e9b66f8667bfcf8ef58c1aec88",
    "bran_independent_phenotype_preflight_v1.py": "0f2fa23d6f5b626292d04811a3f6046a2ada7d198521db032fee8dcde0b5ad24",
    "bran_independent_phenotype_preflight_io_v1.py": "4e17f40e79294aeb426630fefd2e95f6a422c69331113b24a4efbe922ae27b71",
    "bran_cgm_target_io_v1.py": "02f93a1760f2955054586ee1e7bb78f42fa6556b97c6fc9bd4eb1d7f43e39867",
    "run_bran_multisource_retinal_features_v2.py": "0ff4a923fbe0a69448296bbde8d09dbcae3ebb8c368b3840cee3df39a40016bb",
}
COMPONENTS = ("presence_sha256", "content_sha256", "metadata_sha256", "current_joint_sha256")
SUCCESS_FILES = frozenset(("protocol.json", "aggregate.json", "completed.json", "structure.json"))
FLAGS = {
    "source_qualified": False,
    "dex_projection_called": False,
    "checkpoint_or_model_loaded": False,
    "clustering_or_effect_called": False,
    "raw_hashes_or_source_values_emitted": False,
}


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("bran_r7_obesity_source_binding_diagnostic_failed") from None


def _sha(path: Path) -> str:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
             and path.stat().st_size < 2_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda _value: _require(False))
    _require(type(value) is dict)
    return value


def verify_attempt2(attempt_dir: Path = ATTEMPT2) -> dict:
    """Bind the exact failed run and reject any success or changed run record."""
    _require(attempt_dir.is_dir() and not attempt_dir.is_symlink())
    entries = tuple(attempt_dir.iterdir())
    _require({path.name for path in entries} == {"failure.json", "progress.json"}
             and all(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
                     for path in entries)
             and not SUCCESS_FILES.intersection(path.name for path in entries))
    failure_path = attempt_dir / "failure.json"
    progress_path = attempt_dir / "progress.json"
    _require(_sha(failure_path) == FAILURE_SHA256
             and _sha(progress_path) == PROGRESS_SHA256)
    failure = _read_json(failure_path)
    _require(failure.get("schema") == "bran-r7-obesity-modality-v1-failure"
             and failure.get("status") == "closed_technical_failure"
             and failure.get("phase") == "authentication"
             and failure.get("error_class") == "ValueError"
             and failure.get("exception_text_emitted") is False)
    return {"attempt2_failure_sha256": FAILURE_SHA256,
            "attempt2_progress_sha256": PROGRESS_SHA256}


def verify_reviewed_code(root: Path = ROOT) -> dict[str, str]:
    """Require the exact code and specification recorded for this diagnosis."""
    actual = {name: _sha(root / name) for name in CODE_PINS}
    _require(actual == CODE_PINS
             and _sha(root / str(CONTRACT.relative_to(ROOT))) == CONTRACT_SHA256
             and _sha(root / str(PLAN.relative_to(ROOT))) == PLAN_SHA256)
    return actual


def compare_components(frozen: object, current: object,
                       path_length: int, id_length: int) -> dict[str, bool]:
    """Return only equality booleans, never component values."""
    def valid(value):
        return (type(value) is dict and set(value) == set(COMPONENTS)
                and all(type(item) is str and len(item) == 64
                        and all(char in "0123456789abcdef" for char in item)
                        for item in value.values()))
    frozen_ok = valid(frozen)
    current_ok = valid(current)
    out = {
        "frozen_keyset_matches": bool(frozen_ok),
        "current_keyset_matches": bool(current_ok),
        "presence_matches": bool(frozen_ok and current_ok and frozen[COMPONENTS[0]] == current[COMPONENTS[0]]),
        "content_matches": bool(frozen_ok and current_ok and frozen[COMPONENTS[1]] == current[COMPONENTS[1]]),
        "metadata_matches": bool(frozen_ok and current_ok and frozen[COMPONENTS[2]] == current[COMPONENTS[2]]),
        "joint_matches": bool(frozen_ok and current_ok and frozen[COMPONENTS[3]] == current[COMPONENTS[3]]),
        "path_length_matches": bool(type(path_length) is int and type(id_length) is int
                                     and path_length == id_length),
    }
    return out


def _collect_current_snapshot():
    """Follow D34's unchanged D17 validation and canonical ordering path.

    This reads local source metadata and hashes the DEX files through the
    existing D17 snapshot function. It does not parse DEX payloads.
    """
    import run_bran_source_format_d34_d35 as d34

    d17_runner = d34.d17
    frozen, history = d17_runner._validate_protocol_without_raw_scan(ROOT)
    ids, _outer, _memberships = d17_runner._context(ROOT, history["upstream"])
    paths, current = d17_runner.d17._component_snapshot(history["upstream"], ids)
    return frozen["component_bindings"], current, len(paths), len(ids), d17_runner.PROTOCOL_PATH


def _write_new(path: Path, value: dict, mode: int = 0o600) -> None:
    _require(path.parent == OUT and OUT.is_dir() and not OUT.is_symlink()
             and not path.exists() and not path.is_symlink())
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    _require(path.stat().st_mode & 0o777 == mode and path.stat().st_nlink == 1)


def _progress(phase: str, status: str) -> None:
    _require(phase in {"authentication", "snapshot", "completed", "failed"}
             and status in {"running", "completed", "failed"})
    temp = OUT / "progress.next.json"
    _write_new(temp, {"schema": "bran-r7-obesity-source-binding-progress-v1",
                      "phase": phase, "status": status, **FLAGS})
    os.replace(temp, OUT / "progress.json")


def run_locked(snapshot_loader=_collect_current_snapshot) -> dict:
    """Run one locked source-snapshot comparison without running the source checks."""
    _require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    phase = "authentication"
    try:
        _progress(phase, "running")
        attempt_binding = verify_attempt2()
        code_binding = verify_reviewed_code()
        _require(_sha(CONTRACT) == CONTRACT_SHA256)
        phase = "snapshot"
        _progress(phase, "running")
        frozen, current, path_length, id_length, protocol_path = snapshot_loader()
        comparison = compare_components(frozen, current, path_length, id_length)
        private_path = OUT / "current_snapshot.private.json"
        private_bundle = {
            "schema": "bran-r7-obesity-source-binding-private-v1",
            "cache_path": str(private_path.resolve()),
            "source_protocol_path": str(Path(protocol_path).resolve()),
            "source_protocol_sha256": _sha(Path(protocol_path)),
            "attempt2_failure_sha256": attempt_binding["attempt2_failure_sha256"],
            "contract_sha256": CONTRACT_SHA256,
            "repair_plan_sha256": PLAN_SHA256,
            "reviewed_code_sha256": code_binding,
            "frozen_component_bindings": frozen,
            "current_component_bindings": current,
            "path_length_matches": comparison["path_length_matches"],
            **FLAGS,
        }
        _write_new(private_path, private_bundle, mode=0o600)
        mismatch = not all(comparison.values())
        result = {
            "schema": "bran-r7-obesity-source-binding-diagnostic-v1",
            "status": "closed_binding_mismatch" if mismatch else "previous_mismatch_not_reproduced",
            "comparison": comparison,
            "private_snapshot_cache": private_path.name,
            **FLAGS,
        }
        _write_new(OUT / "diagnostic.json", result)
        phase = "completed"
        _progress(phase, "completed")
        return {"status": result["status"], "comparison": comparison, **FLAGS}
    except BaseException as error:
        frames = [{"file": Path(item.filename).name, "line": item.lineno,
                   "function": item.name}
                  for item in traceback.extract_tb(error.__traceback__)
                  if Path(item.filename).parent == ROOT][-16:]
        kind = type(error).__name__
        if kind not in {"ValueError", "TypeError", "KeyError", "OSError", "RuntimeError",
                        "ImportError", "MemoryError", "PermissionError", "IndexError",
                        "AttributeError", "AssertionError"}:
            kind = "other"
        _write_new(OUT / "failure.json", {
            "schema": "bran-r7-obesity-source-binding-failure-v1",
            "status": "closed_technical_failure", "phase": phase,
            "error_class": kind, "code_only_frames": frames,
            "exception_text_or_locals_emitted": False, **FLAGS,
        })
        _progress(phase if phase != "completed" else "failed", "failed")
        return {"status": "closed_technical_failure", "phase": phase, **FLAGS}


@contextmanager
def _quiet_fds():
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose-after-review", action="store_true", required=True)
    args = parser.parse_args(argv)
    result = {"status": "closed_preflight_failure", **FLAGS}
    try:
        # The thread limiter and source modules load only after both descriptors
        # are redirected. No checkpoint loads or model functions are called.
        with _quiet_fds():
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=2):
                with LOCK.open("a") as lock:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        result = {"status": "busy_no_source_snapshot_executed", **FLAGS}
                    else:
                        result = run_locked()
    except BaseException:
        result = {"status": "closed_outer_failure", **FLAGS}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["status"] == "busy_no_source_snapshot_executed":
        return 75
    return 0 if result["status"] in {"closed_binding_mismatch", "previous_mismatch_not_reproduced"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
