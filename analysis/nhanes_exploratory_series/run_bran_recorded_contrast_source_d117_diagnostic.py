"""Diagnostic that locates the D117 source projection failure by code location only."""
from __future__ import annotations

import argparse
import builtins
import hashlib
import json
import os
from pathlib import Path
import stat


ROOT = Path(__file__).resolve().parent
ORIGINAL_OUT = ROOT / "BRAN_RECORDED_CONTRAST_SOURCE_D117_ATTEMPT1"
OUT = ROOT / "BRAN_RECORDED_CONTRAST_SOURCE_D117_DIAGNOSTIC_ATTEMPT1"
ATTEMPT_PROTOCOL = ORIGINAL_OUT / "protocol.json"
ATTEMPT_FAILURE = ORIGINAL_OUT / "failure.json"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D117_RECORDED_CONTRAST_CONTRACT.txt"
ATTEMPT_PROTOCOL_SHA256 = "033a5044384a968c39c217270370a6753083a4b364591cc372062e98b17dc12c"
ATTEMPT_FAILURE_SHA256 = "b30ab57b3e11424eb406408910691a2109d136b074d447f22d02539efff9feda"
ATTEMPT_RUNNER_SHA256 = "f2184bf971a39ade9c8f1fedabd9b23fcb77afdb046fe50959fa77887ced5dc5"
ATTEMPT_PARSER_SHA256 = "3aac9798d0d922cf280e996706253bd9450cd63ca1c3420719270230f0dca997"
CONTRACT_SHA256 = "52d3e3b44da0a99119bacb0246b9891d47f65acff0c48995080f8e7ef653f498"
SCHEMA = "bran-recorded-contrast-source-d117-diagnostic-v1"
DIAGNOSTIC_ADMITTED = True
DIAGNOSTIC_CODE = (
    "run_bran_recorded_contrast_source_d117_diagnostic.py",
    "test_run_bran_recorded_contrast_source_d117_diagnostic.py",
)


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError("d117_diagnostic_guard") from None


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular(path: Path) -> None:
    info = os.lstat(path)
    require(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
            and info.st_nlink == 1)


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 5_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict) -> None:
    require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _canonical_sha(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _diagnostic_code_hashes() -> dict[str, str]:
    result = {}
    for name in DIAGNOSTIC_CODE:
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT.resolve()))
        _regular(path)
        result[name] = _sha(path)
    return result


def _attempt_metadata() -> tuple[dict, dict, dict[str, str]]:
    import run_bran_recorded_contrast_source_d117 as original

    require(ORIGINAL_OUT.is_dir() and not ORIGINAL_OUT.is_symlink()
            and {item.name for item in ORIGINAL_OUT.iterdir()}
            == {"protocol.json", "progress.json", "failure.json"}
            and not (ORIGINAL_OUT / "aggregate.json").exists()
            and not (ORIGINAL_OUT / "completed.json").exists()
            and not original.PRIVATE_DIR.exists() and not original.PRIVATE_DIR.is_symlink())
    require(_sha(CONTRACT) == CONTRACT_SHA256
            and _sha(ATTEMPT_PROTOCOL) == ATTEMPT_PROTOCOL_SHA256
            and _sha(ATTEMPT_FAILURE) == ATTEMPT_FAILURE_SHA256)
    protocol = _read(ATTEMPT_PROTOCOL)
    failure = _read(ATTEMPT_FAILURE)
    require(protocol.get("schema") == "bran-recorded-contrast-source-d117-v1-protocol"
            and protocol.get("status") == "frozen_before_source_projection"
            and failure.get("schema") == "bran-recorded-contrast-source-d117-v1-failure"
            and failure.get("status") == "closed_technical_failure"
            and failure.get("phase") == "first_source_projection"
            and failure.get("exception_text_serialized") is False
            and failure.get("patient_content_emitted") is False
            and failure.get("counts_or_values_emitted") is False
            and failure.get("model_loaded") is False
            and failure.get("effect_fitted") is False)
    expected_sites = [
        {"module": "run_bran_recorded_contrast_source_d117.py", "line": 652},
        {"module": "run_bran_recorded_contrast_source_d117.py", "line": 428},
        {"module": "bran_recorded_contrast_source_d117.py", "line": 499},
    ]
    require(failure.get("code_sites") == expected_sites)
    binding = protocol.get("binding")
    require(type(binding) is dict
            and binding.get("contract_sha256") == CONTRACT_SHA256
            and binding.get("code_sha256", {}).get("run_bran_recorded_contrast_source_d117.py")
            == ATTEMPT_RUNNER_SHA256
            and binding.get("code_sha256", {}).get("bran_recorded_contrast_source_d117.py")
            == ATTEMPT_PARSER_SHA256)
    exact_code = original.code_hashes()
    require(binding.get("code_sha256") == exact_code
            and _sha(ROOT / "run_bran_recorded_contrast_source_d117.py") == ATTEMPT_RUNNER_SHA256
            and _sha(ROOT / "bran_recorded_contrast_source_d117.py") == ATTEMPT_PARSER_SHA256)
    return protocol, binding, exact_code


def _exception_chain(error: BaseException, allowed_basenames: set[Path]) -> list[dict]:
    """Return only built-in exception class names and known source code locations."""
    builtin_exception_names = {}
    for value in vars(builtins).values():
        if type(value) is type and issubclass(value, BaseException):
            builtin_exception_names[value] = value.__name__
    pending = [error]
    seen: set[int] = set()
    result: list[dict] = []
    while pending and len(result) < 6:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        cls = type(current)
        class_name = builtin_exception_names.get(cls, "Exception")
        sites = []
        frame = current.__traceback__
        frames_seen = 0
        while frame is not None and frames_seen < 64 and len(sites) < 16:
            frames_seen += 1
            frame_path = Path(frame.tb_frame.f_code.co_filename).resolve()
            filename = frame_path.name
            line = frame.tb_lineno
            if frame_path in allowed_basenames and type(line) is int and line > 0:
                site = {"module": filename, "line": line}
                if site not in sites:
                    sites.append(site)
            frame = frame.tb_next
        result.append({"exception_class": class_name, "code_sites": sites})
        cause = current.__cause__
        context = current.__context__
        if cause is not None:
            pending.append(cause)
        if context is not None:
            pending.append(context)
    return result


def _failure(phase: str, error: BaseException, allowed_basenames: set[Path]) -> None:
    if (not OUT.is_dir() or OUT.is_symlink() or (OUT / "failure.json").exists()
            or (OUT / "completed.json").exists()):
        return
    _write(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_diagnostic_failure",
        "phase": phase if phase in {"attempt_binding", "before_authentication", "projection", "after_authentication"}
        else "attempt_binding",
        "exception_chain": _exception_chain(error, allowed_basenames),
    })


def run(dataset_root: str | Path | None = None,
        clinical_project_root: str | Path | None = None) -> dict:
    if DIAGNOSTIC_ADMITTED is not True:
        return {"status": "diagnostic_execution_disabled"}
    require(dataset_root is not None and clinical_project_root is not None)
    phase = "attempt_binding"
    output_created = False
    allowed_basenames = {(ROOT / name).resolve() for name in DIAGNOSTIC_CODE}
    try:
        from run_bran_fatigue_grip_source_d79 import _locked_quiet
        with _locked_quiet():
            require(not OUT.exists() and not OUT.is_symlink())
            OUT.mkdir(mode=0o700)
            output_created = True
            protocol, attempt_binding, attempt_code = _attempt_metadata()
            diagnostic_code = _diagnostic_code_hashes()
            import run_bran_recorded_contrast_source_d117 as original
            allowed_basenames.update((ROOT / name).resolve() for name in attempt_code)
            _write(OUT / "protocol.json", {
                "schema": SCHEMA + "-protocol", "status": "frozen_before_diagnostic_projection",
                "attempt_protocol_sha256": ATTEMPT_PROTOCOL_SHA256,
                "attempt_failure_sha256": ATTEMPT_FAILURE_SHA256,
                "attempt_code_map_sha256": _canonical_sha(attempt_code),
                "attempt_binding_sha256": _canonical_sha(attempt_binding),
                "diagnostic_code_sha256": diagnostic_code,
                "contract_sha256": CONTRACT_SHA256,
                "one_original_projection_call": True,
                "exception_content_released": False,
            })

            phase = "before_authentication"
            before_snapshot = original._source_authentication(
                Path(dataset_root), Path(clinical_project_root))
            before_binding = original._binding(before_snapshot)
            require(before_binding == attempt_binding)

            phase = "projection"
            projection_exception_chain = None
            try:
                original._make_projection(Path(dataset_root), Path(clinical_project_root), before_snapshot)
            except Exception as error:
                projection_exception_chain = _exception_chain(error, allowed_basenames)

            phase = "after_authentication"
            after_snapshot = original._source_authentication(
                Path(dataset_root), Path(clinical_project_root))
            after_binding = original._binding(after_snapshot)
            require(after_binding == attempt_binding == before_binding)
            require(_diagnostic_code_hashes() == diagnostic_code
                    and original.code_hashes() == attempt_code)

            status = ("diagnostic_projection_exception_captured"
                      if projection_exception_chain is not None
                      else "diagnostic_projection_returned")
            result = {
                "schema": SCHEMA + "-result", "status": status,
                "attempt_binding_sha256": _canonical_sha(attempt_binding),
                "before_binding_sha256": _canonical_sha(before_binding),
                "after_binding_sha256": _canonical_sha(after_binding),
                "source_binding_reauthenticated_after": True,
                "exception_chain": projection_exception_chain or [],
            }
            _write(OUT / "diagnostic.json", result)
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed", "status": status,
                "protocol_sha256": _sha(OUT / "protocol.json"),
                "diagnostic_sha256": _sha(OUT / "diagnostic.json"),
            })
        return {"status": status}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if (type(error) is ValueError and error.args == ("d79_lock_held",)
                and not OUT.exists() and not OUT.is_symlink()):
            return {"status": "busy_no_execution"}
        if output_created:
            _failure(phase, error, allowed_basenames)
        return {"status": "closed_diagnostic_failure"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--clinical-project-root", required=True)
    args = parser.parse_args(argv)
    result = run(args.dataset_root, args.clinical_project_root)
    print(json.dumps({"status": result["status"]}, sort_keys=True))
    return 0 if result["status"] not in {"closed_diagnostic_failure"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
