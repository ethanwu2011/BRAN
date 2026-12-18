#!/usr/bin/env python3
"""One locked scoring of BRAN R7 on the AI-READI official test.

Modes
  --write-protocol        write SCORING_PROTOCOL_V3.json and its receipt file once.
                          Refuses when either file exists or when any execute
                          attempt folder exists.
  --selftest              synthetic backend only. Writes protocol.json,
                          aggregate.json and report.md into runs/selftest_<UTC>.
  --rehearse --attempt N  real development data only. The official test is not
                          touched. Development fold 1 people play the test
                          cohort through the new test-path loaders and every
                          code path of the execute run. Writes
                          runs/rehearsal_attempt<N>.
  --execute --attempt N   the single official test scoring. Writes
                          runs/execute_attempt<N>.

Rehearsal and execute take the shared heavy-job lock without waiting. Numerical
work never uses more than two threads. protocol.json is written before any
data access. Labels are decoded only after every prediction is computed,
validated and fixed by its digest.
"""
from __future__ import annotations

import os

# One BLAS thread per call so the replayed tuned fits match the sealed run
# bit for bit. Two pool threads and two torch threads give at most two
# compute threads at any time. Labrador inference runs in a TensorFlow
# subprocess (patient_atlas_labrador_worker.py) that inherits this
# environment, so its thread pools are capped here as well.
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
              "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "1"}
os.environ.update(THREAD_ENV)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import argparse  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import date, datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import ots_inputs as I  # noqa: E402
import ots_kernel as K  # noqa: E402
import ots_protocol as P  # noqa: E402
import ots_report  # noqa: E402

SCORE_DIR = Path(HERE)
LANE = SCORE_DIR.parent
PROJECT_ROOT = Path("$BRAN_WORKSPACE")
RUNS = SCORE_DIR / "runs"
APPROVAL = SCORE_DIR / "AUTHOR_APPROVAL.json"
LOCK_PATH = Path("/private/tmp/bran_retinal_extraction_v1.lock")
SCHEMA_RUN_PROTOCOL = "bran-official-test-scoring-run-protocol-v2"
SCHEMA_AGGREGATE = "bran-official-test-scoring-aggregate-v2"
APPROVAL_SCHEMA = "bran-official-test-author-approval-v2"
EXECUTE_PREFIX = "execute_attempt"
OUTPUT_FILES = ("protocol.json", "aggregate.json", "report.md")
OWN_CODE = ("run_score.py", "ots_protocol.py", "ots_protocol_v1.py", "ots_protocol_v2.py", "ots_kernel.py",
            "ots_backend.py", "ots_inputs.py", "ots_synthetic.py", "ots_report.py")
FLAGS = {"patient_level_output_emitted": False, "predictions_emitted": False, "labels_emitted": False,
         "bootstrap_draws_emitted": False, "encoder_updated": False, "native_heads_refit": False}


class RunnerContractError(ValueError):
    """Raised when a runner check fails. The message is a fixed code."""


def fail(code: str) -> None:
    raise RunnerContractError(code)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def own_hashes() -> dict:
    return {name: sha256_file(SCORE_DIR / name) for name in OWN_CODE if (SCORE_DIR / name).is_file()}


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def dump(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write_exclusive(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


class Channel:
    """Progress lines on a duplicate of the original stdout, so they survive the FD-quiet block."""

    def __init__(self, tag: str = "official_test_score"):
        self.start = time.monotonic()
        self.tag = tag
        sys.stdout.flush()
        self.fd = os.dup(1)

    def line(self, text: str) -> None:
        os.write(self.fd, f"[{self.tag}] elapsed={time.monotonic() - self.start:7.1f}s {text}\n".encode())

    def __call__(self, text: str) -> None:
        self.line(f"progress {text}")


def contract_error_classes() -> tuple:
    """The scoring code's own error classes, whose messages are fixed codes with no data."""
    classes = [RunnerContractError, K.ScoringContractError, I.InputContractError, P.ProtocolContractError]
    backend = sys.modules.get("ots_backend")
    if backend is not None:
        classes.append(backend.BackendContractError)
    return tuple(classes)


def reason_code(exc: BaseException) -> str:
    """A fixed code for the failure. Only the scoring code's own errors may supply their message.

    Any other exception, including errors raised inside sealed or third-party
    code whose text may hold a value such as an identifier, is recorded by its
    type name only.
    """
    text = str(exc)
    if (type(exc) in contract_error_classes() and 3 <= len(text) <= 90
            and all(ch.isascii() and (ch.isalnum() or ch in "_-.") for ch in text) and not text.isdigit()):
        return text
    return "unclassified_" + type(exc).__name__


GATE_HELPERS = ("require", "fail")


def code_site(exc: BaseException) -> dict:
    """The scoring code line that raised. A helper such as require is skipped so the line names the check itself."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).name in OWN_CODE]
    callers = [f for f in frames if f.name not in GATE_HELPERS]
    frames = callers or frames
    if not frames:
        return {"file": None, "line": None}
    return {"file": Path(frames[-1].filename).name, "line": int(frames[-1].lineno)}


DIAGNOSTIC_KEY = re.compile(r"[a-z][a-z0-9_]{0,79}")
DIAGNOSTIC_MAX_DEPTH = 3
DIAGNOSTIC_MAX_ENTRIES = 32
DIAGNOSTICS_REJECTED = {"rejected_not_aggregate_scalars": True}


def _diagnostic_value(value, depth: int):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("diagnostic_value_not_finite")
        return float(value)
    if isinstance(value, dict) and depth < DIAGNOSTIC_MAX_DEPTH and len(value) <= DIAGNOSTIC_MAX_ENTRIES:
        out = {}
        for key, item in value.items():
            if not isinstance(key, str) or DIAGNOSTIC_KEY.fullmatch(key) is None:
                raise ValueError("diagnostic_key_invalid")
            out[key] = _diagnostic_value(item, depth + 1)
        return out
    raise ValueError("diagnostic_value_invalid")


def safe_diagnostics(value) -> dict:
    """The backend's recorded check values for a failure record, aggregate scalars only.

    Only nested mappings, at most three deep, with short lower-case identifier
    keys pass, and every leaf must be a boolean, a finite float or None.
    Strings, integers, lists and arrays never pass, so an identifier, a count
    or a row cannot reach a failure record through this field. Anything else
    replaces the whole field by a fixed marker.
    """
    if value is None:
        return {}
    try:
        out = _diagnostic_value(value, 0)
    except Exception:  # noqa: BLE001  the failure record must still be written
        return dict(DIAGNOSTICS_REJECTED)
    return out if isinstance(out, dict) else dict(DIAGNOSTICS_REJECTED)


def diagnostic_lines(diagnostics: dict) -> list:
    """One log line per check and model, with the recorded scalars."""
    lines = []
    for gate, models in sorted(diagnostics.items()):
        if not isinstance(models, dict):
            lines.append(f"diagnostic gate={gate} value={models}")
            continue
        for model, values in sorted(models.items()):
            if isinstance(values, dict):
                fields = " ".join(f"{k}={v}" for k, v in sorted(values.items()))
            else:
                fields = f"value={values}"
            lines.append(f"diagnostic gate={gate} model={model} {fields}")
    return lines


# Runtime module identity

def loaded_project_modules(root: Path = PROJECT_ROOT) -> dict:
    """SHA-256 of every loaded Python module file under the project root, by relative path."""
    root = root.resolve()
    out = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        try:
            resolved = Path(path).resolve()
            relative = resolved.relative_to(root)
        except (ValueError, OSError):
            continue
        if resolved.suffix == ".py" and resolved.is_file():
            out[relative.as_posix()] = sha256_file(resolved)
    return dict(sorted(out.items()))


def check_module_files(reference: dict, root: Path = PROJECT_ROOT) -> None:
    """Every module file the rehearsal loaded still hashes to the value it recorded."""
    if not isinstance(reference, dict) or not reference:
        fail("rehearsal_module_record_missing")
    for relative, digest in reference.items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            fail("sealed_module_changed_since_rehearsal")


def check_loaded_modules(reference: dict, stage: str, root: Path = PROJECT_ROOT) -> None:
    """Loaded project modules are a subset of the rehearsed ones, with identical bytes."""
    check_module_files(reference, root)
    current = loaded_project_modules(root)
    if set(current) - set(reference):
        fail(f"module_not_loaded_by_rehearsal_{stage}")
    if any(reference[path] != digest for path, digest in current.items()):
        fail(f"module_changed_since_rehearsal_{stage}")


# Prerequisites

def _resolve(relative: str) -> Path:
    path = (LANE / relative).resolve()
    if not str(path).startswith(str(LANE.resolve()) + os.sep):
        fail("approval_path_outside_lane")
    return path


def _read_json(path: Path, code: str):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        fail(code)


def _attempt_number(name: str) -> int | None:
    digits = name[len(EXECUTE_PREFIX):]
    return int(digits) if digits.isdigit() and not digits.startswith("0") else None


def execute_attempts(runs: Path = RUNS) -> list:
    """Every execute attempt folder and what it may have exposed.

    completed               the single scoring was used and no further attempt is allowed.
    failed_before_labels    a technical failure whose aggregate records labels_decoded false.
    labels_possibly_decoded anything else, including a missing or unreadable aggregate after a
                            process kill, an aggregate that records labels_decoded true or one
                            with any other status. It counts as having used the single scoring.
    """
    out = []
    if not runs.is_dir():
        return out
    for entry in sorted(runs.iterdir(), key=lambda p: p.name):
        if not entry.name.startswith(EXECUTE_PREFIX):
            continue
        protocol = entry / "protocol.json"
        record = {"folder": entry.name, "number": _attempt_number(entry.name),
                  "protocol_sha256": sha256_file(protocol) if protocol.is_file() else None,
                  "state": "labels_possibly_decoded", "phase": None}
        aggregate = entry / "aggregate.json"
        document = None
        if aggregate.is_file():
            try:
                document = json.loads(aggregate.read_text())
            except (OSError, ValueError):
                document = None
        if isinstance(document, dict):
            record["phase"] = document.get("phase") if isinstance(document.get("phase"), str) else None
            if document.get("status") == "completed":
                record["state"] = "completed"
            elif document.get("status") == "technical_failure" and document.get("labels_decoded") is False:
                record["state"] = "failed_before_labels"
        out.append(record)
    return out


def _verifiable(record: dict) -> bool:
    """An attempt without protocol.json is verifiable only when it failed while writing that protocol."""
    if record["protocol_sha256"] is not None:
        return True
    return record["state"] == "failed_before_labels" and record["phase"] == "protocol"


def completed_execute_exists(runs: Path = RUNS) -> bool:
    return any(a["state"] == "completed" for a in execute_attempts(runs))


def _check_verifier(document: dict) -> list:
    verdict = document.get("verdict") or {}
    if (document.get("status") != "completed" or document.get("mode") != "execute"
            or verdict.get("overall") != P.build_protocol()["prerequisites"]["verifier_overall"]):
        fail("verifier_not_passed")
    exceptions = verdict.get("named_exceptions")
    if not isinstance(exceptions, list):
        fail("verifier_aggregate_schema_outdated")
    ids = []
    for item in exceptions:
        identifier = item.get("id") if isinstance(item, dict) else None
        if identifier not in P.VERIFIER_EXCEPTIONS:
            fail("verifier_exception_not_registered")
        ids.append(identifier)
    return sorted(ids)


def check_prerequisites(protocol_sha: str, attempt: int, approval_path: Path = APPROVAL, runs: Path = RUNS,
                        module_root: Path = PROJECT_ROOT) -> dict:
    """Every check that must pass before the official test may be touched."""
    attempts = execute_attempts(runs)
    if any(a["state"] == "completed" for a in attempts):
        fail("official_test_already_scored_once")
    if type(attempt) is not int or not 1 <= attempt <= 99:
        fail("execute_attempt_number_invalid")
    numbers = [a["number"] for a in attempts]
    if any(n is None for n in numbers):
        fail("execute_attempt_folder_name_invalid")
    if any(n >= attempt for n in numbers):
        fail("execute_attempt_number_not_after_earlier_attempts")
    if not approval_path.is_file():
        fail("author_approval_missing")
    approval = _read_json(approval_path, "author_approval_unreadable")
    if not isinstance(approval, dict) or approval.get("schema") != APPROVAL_SCHEMA:
        fail("author_approval_schema_invalid")
    if "template_only" in approval:
        fail("author_approval_is_the_template")
    if not isinstance(approval.get("approved_by"), str) or not approval["approved_by"].strip() \
            or "PLACEHOLDER" in approval["approved_by"]:
        fail("author_approval_name_missing")
    try:
        date.fromisoformat(str(approval.get("approved_on")))
    except ValueError:
        fail("author_approval_date_invalid")
    if approval.get("scoring_protocol_sha256") != protocol_sha:
        fail("author_approval_protocol_mismatch")
    if type(approval.get("execute_attempt")) is not int or approval["execute_attempt"] != attempt:
        fail("author_approval_attempt_mismatch")
    acknowledgements = approval.get("acknowledgements")
    if not isinstance(acknowledgements, dict) or any(acknowledgements.get(key) is not True
                                                     for key in P.ACKNOWLEDGEMENTS):
        fail("author_acknowledgement_missing")
    pins, modules, exceptions = {}, None, []
    for key in ("verify_aggregate", "rehearsal_aggregate"):
        entry = approval.get(key)
        if not isinstance(entry, dict):
            fail(f"{key}_pin_missing")
        path = _resolve(str(entry.get("path", "")))
        if not path.is_file() or sha256_file(path) != entry.get("sha256"):
            fail(f"{key}_pin_mismatch")
        document = _read_json(path, f"{key}_unreadable")
        if not isinstance(document, dict):
            fail(f"{key}_unreadable")
        if key == "verify_aggregate":
            exceptions = _check_verifier(document)
        else:
            if (document.get("status") != "rehearsal_passed" or document.get("mode") != "rehearsal"
                    or document.get("scoring_protocol_sha256") != protocol_sha):
                fail("rehearsal_not_passed")
            rehearsed = path.parent / "protocol.json"
            if (not rehearsed.is_file() or sha256_file(rehearsed) != document.get("protocol_sha256")
                    or (_read_json(rehearsed, "rehearsal_protocol_unreadable").get("receipt") or {}).get("code_sha256")
                    != own_hashes()):
                fail("execute_code_differs_from_rehearsed_code")
            modules = document.get("runtime_module_sha256")
            check_module_files(modules, module_root)
        pins[key] = {"path": str(entry["path"]), "sha256": entry["sha256"]}
    # Every earlier execute attempt must be named, and any that may have decoded labels needs an
    # acknowledged exposure and a retry with the same code, scoring protocol and rehearsal.
    earlier = approval.get("earlier_execute_attempts")
    if not isinstance(earlier, list) or not all(isinstance(e, dict) for e in earlier):
        fail("author_approval_earlier_attempts_invalid")
    named = {e.get("folder"): e for e in earlier}
    if len(named) != len(earlier) or set(named) != {a["folder"] for a in attempts}:
        fail("author_approval_earlier_attempts_incomplete")
    record, exposed = [], []
    for a in attempts:
        entry = named[a["folder"]]
        if not _verifiable(a):
            fail("earlier_execute_attempt_unverifiable")
        if entry.get("protocol_sha256") != a["protocol_sha256"]:
            fail("author_approval_earlier_attempt_pin_mismatch")
        possibly_decoded = a["state"] == "labels_possibly_decoded"
        if entry.get("labels_possibly_decoded") is not possibly_decoded:
            fail("author_approval_earlier_attempt_state_mismatch")
        if possibly_decoded:
            if entry.get("exposure_acknowledged") is not True:
                fail("label_exposure_not_acknowledged")
            earlier_protocol = _read_json(runs / a["folder"] / "protocol.json", "earlier_execute_attempt_unverifiable")
            if (earlier_protocol.get("receipt") or {}).get("code_sha256") != own_hashes():
                fail("retry_after_label_exposure_requires_identical_code")
            if earlier_protocol.get("scoring_protocol_sha256") != protocol_sha:
                fail("retry_after_label_exposure_requires_identical_protocol")
            earlier_rehearsal = ((earlier_protocol.get("prerequisites") or {}).get("rehearsal_aggregate") or {}).get("sha256")
            if earlier_rehearsal != pins["rehearsal_aggregate"]["sha256"]:
                fail("retry_after_label_exposure_requires_same_rehearsal")
            exposed.append(a["folder"])
        record.append({"folder": a["folder"], "state": a["state"], "protocol_sha256": a["protocol_sha256"]})
    return {"author_approval_sha256": sha256_file(approval_path), "approved_by": approval["approved_by"],
            "approved_on": approval["approved_on"], "execute_attempt": attempt, "earlier_execute_attempts": record,
            "label_exposed_earlier_attempts": exposed, "verifier_named_exceptions": exceptions,
            "runtime_modules": modules, **pins}


# Shared pipeline

def protocol_sha_or_memory(mode: str) -> tuple[str, bool]:
    """The fixed protocol digest. A selftest before the protocol is fixed uses the in-memory bytes."""
    if P.PROTOCOL_FILE.exists() or mode != "synthetic_selftest":
        return P.check_protocol(), True
    return P.sha256_bytes(P.protocol_bytes()), False


def run(backend, out: Path, mode: str, channel: Channel, prerequisites: dict | None = None) -> int:
    if out.exists() or out.is_symlink():
        channel.line(f"technical_failure reason=output_folder_exists folder={out.name}")
        return 1
    modules = (prerequisites or {}).get("runtime_modules")
    if mode == "execute" and not modules:
        channel.line("technical_failure reason=execute_without_rehearsal_module_record nothing_created=True")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(mode=0o700)
    state = {"phase": "protocol"}
    pin = None
    try:
        protocol_sha, protocol_on_disk = protocol_sha_or_memory(mode)
        run_protocol = canonical({
            "schema": SCHEMA_RUN_PROTOCOL, "status": "frozen_before_computation", "mode": mode,
            "scoring_protocol_sha256": protocol_sha, "scoring_protocol_file_fixed": protocol_on_disk,
            "scoring_protocol_version": P.VERSION, "prerequisites": prerequisites,
            "receipt": {"written_utc": utc_stamp(), "code_sha256": own_hashes(), "python": sys.version.split()[0],
                        "threads": "BLAS one per call, two worker threads, torch two threads, TensorFlow "
                                   "subprocess two intra-op and one inter-op",
                        "thread_environment": {k: os.environ.get(k) for k in sorted(THREAD_ENV)}},
            "backend": backend.name, "output_files": list(OUTPUT_FILES), **FLAGS})
        write_exclusive(out / "protocol.json", dump(run_protocol))
        pin = sha256_file(out / "protocol.json")
        channel.line(f"progress protocol_written sha256={pin}")
        state["phase"] = "authentication"
        auth = backend.authenticate()
        state["phase"] = "development"
        development = backend.development(channel)
        if modules:
            check_loaded_modules(modules, "development")
        channel.line("progress development_gates_passed")
        state["phase"] = "inputs_and_predictions"
        pred, prediction_receipt = backend.predictions(channel)
        state["phase"] = "prediction_validation"
        K.validate_prediction_bundle(pred)
        if modules:
            check_loaded_modules(modules, "predictions")
        lock = K.prediction_lock(pred)
        channel.line(f"progress prediction_lock sha256={lock}")
        state["phase"] = "labels"
        labels, observed, label_receipt = backend.labels(channel)
        state["phase"] = "scoring"
        results = K.score(pred, labels, observed, mode=mode)
        del labels, observed
        state["phase"] = "post_authentication"
        post = backend.post_authenticate()
        if post != auth:
            fail("references_changed_during_run")
        if own_hashes() != run_protocol["receipt"]["code_sha256"] or sha256_file(out / "protocol.json") != pin:
            fail("code_or_protocol_changed_during_run")
        if protocol_on_disk and P.check_protocol() != protocol_sha:
            fail("scoring_protocol_changed_during_run")
        if modules:
            check_loaded_modules(modules, "end")
        status = {"execute": "completed", "rehearsal": "rehearsal_passed"}.get(mode, "selftest_completed")
        aggregate = canonical({
            "schema": SCHEMA_AGGREGATE, "status": status, "mode": mode, "protocol_sha256": pin,
            "scoring_protocol_sha256": protocol_sha, "scoring_protocol_version": P.VERSION,
            "completed_utc": utc_stamp(), "prediction_lock_sha256": lock, "authentication": auth,
            "development_gates": development, "prediction_receipt": prediction_receipt,
            "label_receipt": label_receipt, "results": results, "runtime_module_sha256": loaded_project_modules(),
            "inputs_decoded": True, "labels_decoded": True, **FLAGS})
        state["phase"] = "write_outputs"
        report = ots_report.render(aggregate)
        write_exclusive(out / "aggregate.json", dump(aggregate))
        write_exclusive(out / "report.md", report.encode())
        for line in ots_report.headline(aggregate):
            channel.line(line)
        channel.line(f"completed status={status} folder={out}")
        return 0
    except BaseException as exc:  # noqa: BLE001
        labels_decoded = bool(getattr(backend, "labels_decoded", False))
        failure = canonical({
            "schema": SCHEMA_AGGREGATE, "status": "technical_failure", "mode": mode, "phase": state["phase"],
            "reason_code": reason_code(exc), "code_site": code_site(exc), "protocol_sha256": pin,
            "inputs_decoded": bool(getattr(backend, "inputs_decoded", False)), "labels_decoded": labels_decoded,
            "counts_as_single_scoring_used": labels_decoded if mode == "execute" else False,
            "retry_rule": ("a new attempt needs a new author approval that names this attempt. "
                           + ("Labels may have been decoded, so the retry must use the same code, scoring protocol "
                              "and rehearsal and the approval must acknowledge the exposure"
                              if labels_decoded else "No label was decoded")),
            # Observed values of the tolerance checks that ran, so a failure says which value missed.
            "diagnostics": safe_diagnostics(getattr(backend, "diagnostics", None)),
            **FLAGS})
        for name in ("aggregate.json", "report.md"):
            if (out / name).exists():
                (out / name).unlink()
        write_exclusive(out / "aggregate.json", dump(failure))
        write_exclusive(out / "report.md", ots_report.render_failure(failure).encode())
        channel.line(f"technical_failure phase={failure['phase']} reason={failure['reason_code']} "
                     f"inputs_decoded={failure['inputs_decoded']} labels_decoded={failure['labels_decoded']}")
        for line in diagnostic_lines(failure["diagnostics"]):
            channel.line(line)
        return 1


def _locked(fn):
    """Shared heavy-job lock without waiting, FD-level quiet and a two-thread ceiling."""
    channel = Channel()
    handle = open(LOCK_PATH, "a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        channel.line("technical_failure reason=heavy_job_lock_busy nothing_created=True")
        return 1
    try:
        from threadpoolctl import threadpool_limits
        from run_bran_multisource_retinal_features_v2 import quiet
        import torch
        torch.set_num_threads(2)
        with quiet(), threadpool_limits(limits=2):
            return fn(channel)
    finally:
        handle.close()


def rehearse(attempt: int) -> int:
    import ots_backend
    out = RUNS / f"rehearsal_attempt{attempt}"
    backend = ots_backend.RealBackend(mode="rehearsal")
    reason = backend.preflight()
    if reason is not None:
        Channel().line(f"technical_failure reason={reason} nothing_created=True")
        return 1
    return _locked(lambda channel: run(backend, out, "rehearsal", channel))


def execute(attempt: int) -> int:
    import ots_backend
    channel = Channel()
    out = RUNS / f"{EXECUTE_PREFIX}{attempt}"
    try:
        protocol_sha = P.check_protocol()
        prerequisites = check_prerequisites(protocol_sha, attempt)
    except Exception as exc:  # noqa: BLE001
        channel.line(f"technical_failure reason={reason_code(exc)} nothing_created=True official_test_touched=False")
        return 1
    backend = ots_backend.RealBackend(mode="execute")
    reason = backend.preflight()
    if reason is not None:
        channel.line(f"technical_failure reason={reason} nothing_created=True official_test_touched=False")
        return 1

    def locked(ch):
        # Another invocation may have run or failed between the first check and the lock.
        try:
            again = check_prerequisites(P.check_protocol(), attempt)
        except Exception as exc:  # noqa: BLE001
            ch.line(f"technical_failure reason={reason_code(exc)} nothing_created=True official_test_touched=False")
            return 1
        if again != prerequisites:
            ch.line("technical_failure reason=prerequisites_changed_before_lock nothing_created=True "
                    "official_test_touched=False")
            return 1
        return run(backend, out, "execute", ch, prerequisites=prerequisites)

    return _locked(locked)


def selftest() -> int:
    import ots_synthetic
    stamp = utc_stamp()
    out = RUNS / f"selftest_{stamp}"
    code = run(ots_synthetic.SyntheticBackend(), out, "synthetic_selftest", Channel("official_test_score_selftest"))
    files = sorted(p.name for p in out.iterdir())
    ok = code == 0 and files == sorted(OUTPUT_FILES)
    Channel("official_test_score_selftest").line(f"selftest {'passed' if ok else 'failed'} folder={out}")
    return 0 if ok else 1


def write_protocol() -> int:
    channel = Channel()
    try:
        receipt = P.write_protocol(utc_stamp(), sha256_file(SCORE_DIR / "ots_protocol.py"),
                                   execute_attempts_present=bool(execute_attempts(RUNS)))
    except FileExistsError:
        channel.line("refused reason=scoring_protocol_already_fixed")
        return 1
    except Exception as exc:  # noqa: BLE001
        channel.line(f"refused reason={reason_code(exc)}")
        return 1
    channel.line(f"protocol_fixed sha256={receipt['sha256']} file={P.PROTOCOL_FILE}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-protocol", action="store_true")
    group.add_argument("--selftest", action="store_true")
    group.add_argument("--rehearse", action="store_true")
    group.add_argument("--execute", action="store_true")
    parser.add_argument("--attempt", type=int)
    args = parser.parse_args(argv)
    if args.write_protocol:
        return write_protocol()
    if args.selftest:
        return selftest()
    if args.attempt is None or not 1 <= args.attempt <= 99:
        parser.error("--rehearse and --execute need --attempt between 1 and 99")
    return rehearse(args.attempt) if args.rehearse else execute(args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
