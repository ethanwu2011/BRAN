"""Disabled D102 retry with approved bounded physical DAT widths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

import acquire_bran_repeat_ogtt_d102 as base
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "private_artifacts/nhanes3_repeat_d102_source_attempt2"
ADDENDUM = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_RECORD_FRAMING_TECHNICAL_ADDENDUM_2026-10-08.txt"
ADDENDUM_SHA256 = "09a15a31a0baf52b5349dc67fafc9e6e9108767eaa69f2592e22addb5ab9c5b0"
BASE_CODE_SHA256 = "8d06ddfbc832fe9bc4ec965065dcaf768d4ca7993def56fbe390114bb8f7a308"
BASE_TEST_SHA256 = "7c6f6817e6bad5a0225715ffc63b65e88aa96e9c358a549cd67cbb21a65feb9c"
SOURCES = base.SOURCES
APPROVED_URLS = base.APPROVED_URLS
CONTRACT = base.CONTRACT
EFFECT_CONTRACT = base.EFFECT_CONTRACT
CONTRACT_SHA256 = base.CONTRACT_SHA256
EFFECT_CONTRACT_SHA256 = base.EFFECT_CONTRACT_SHA256
LAYOUT_DIR = base.LAYOUT_DIR
LAYOUT_PINS = dict(base.LAYOUT_PINS)
MAX_BYTES_PER_FILE = base.MAX_BYTES_PER_FILE
LOCK_RUNNER_SHA256 = base.LOCK_RUNNER_SHA256
LOCK_CORE_SHA256 = base.LOCK_CORE_SHA256
MIN_WIDTH = {"lab.dat": 1889, "exam.dat": 1527,
             "adult.dat": 2285, "labse.dat": 612}
ACQUISITION_ADMITTED = True
SCHEMA = "bran-repeat-ogtt-d102-public-acquisition-attempt2-v1"
ERROR = "bran_repeat_ogtt_d102_attempt2_acquisition_failed"
FLAGS = dict(base.FLAGS)
ERROR_CLASSES = base.ERROR_CLASSES


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return base._hex(value)


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _sha(path: Path) -> str:
    return base.sha(path)


def _preflight(*, expected_code_sha256: str, expected_test_sha256: str) -> dict:
    require(ACQUISITION_ADMITTED is True
            and _hex(expected_code_sha256) and _hex(expected_test_sha256)
            and SOURCES == base.SOURCES
            and MIN_WIDTH == {"lab.dat": 1889, "exam.dat": 1527,
                              "adult.dat": 2285, "labse.dat": 612}
            and all(base._approved_url(url) for _name, url, _width in SOURCES))
    checks = (
        (base.CONTRACT, base.CONTRACT_SHA256),
        (base.EFFECT_CONTRACT, base.EFFECT_CONTRACT_SHA256),
        (ADDENDUM, ADDENDUM_SHA256),
        (ROOT / "acquire_bran_repeat_ogtt_d102.py", BASE_CODE_SHA256),
        (ROOT / "test_acquire_bran_repeat_ogtt_d102.py", BASE_TEST_SHA256),
        (base.LOCK_RUNNER, base.LOCK_RUNNER_SHA256),
        (base.LOCK_CORE, base.LOCK_CORE_SHA256),
        (Path(__file__).resolve(), expected_code_sha256),
        (ROOT / "test_acquire_bran_repeat_ogtt_d102_attempt2.py", expected_test_sha256),
    )
    for path, digest in checks:
        _regular(path)
        require(_sha(path) == digest)
    for name, digest in base.LAYOUT_PINS.items():
        path = base.LAYOUT_DIR / name
        _regular(path)
        require(_sha(path) == digest)
    require(base.MAX_BYTES_PER_FILE == 512 * 1024 * 1024
            and base.CHUNK_BYTES == 65_536)
    return {"source_contract_sha256": base.CONTRACT_SHA256,
            "effect_contract_sha256": base.EFFECT_CONTRACT_SHA256,
            "framing_addendum_sha256": ADDENDUM_SHA256,
            "layout_sha256": dict(base.LAYOUT_PINS),
            "attempt1_acquisition_code_sha256": BASE_CODE_SHA256,
            "attempt1_acquisition_test_sha256": BASE_TEST_SHA256,
            "acquisition_code_sha256": expected_code_sha256,
            "acquisition_test_sha256": expected_test_sha256,
            "lock_runner_sha256": base.LOCK_RUNNER_SHA256,
            "lock_core_sha256": base.LOCK_CORE_SHA256}


def _record_shape(line: bytes, minimum: int, maximum: int) -> None:
    require(minimum <= len(line) <= maximum and line.isascii()
            and all(32 <= byte <= 126 for byte in line))


def _download(out: Path, name: str, url: str, maximum: int, opener) -> dict:
    require((name, url, maximum) in SOURCES and name in MIN_WIDTH
            and base._approved_url(url))
    request = urllib.request.Request(
        url, headers={"User-Agent": "BRAN-D102-attempt2-public-source-acquisition",
                      "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    count = 0
    records = 0
    pending = bytearray()
    with opener(request, timeout=30) as response:
        final_url = response.geturl()
        require(getattr(response, "status", None) == 200
                and base._approved_url(final_url) and final_url == url)
        expected = base._response_length(response)
        descriptor = os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as target:
            while True:
                chunk = response.read(base.CHUNK_BYTES)
                require(type(chunk) is bytes)
                if not chunk:
                    break
                count += len(chunk)
                require(count <= base.MAX_BYTES_PER_FILE)
                digest.update(chunk)
                target.write(chunk)
                pending.extend(chunk)
                while True:
                    at = pending.find(b"\n")
                    if at < 0:
                        break
                    line = bytes(pending[:at])
                    del pending[:at + 1]
                    if line.endswith(b"\r"):
                        line = line[:-1]
                    _record_shape(line, MIN_WIDTH[name], maximum)
                    records += 1
                require(len(pending) <= maximum + 1)
            target.flush()
            os.fsync(target.fileno())
    if pending:
        _record_shape(bytes(pending), MIN_WIDTH[name], maximum)
        records += 1
    require(records > 0 and (expected is None or count == expected))
    return {"url": url, "final_url": final_url, "bytes": count,
            "sha256": digest.hexdigest(),
            "content_width_min": MIN_WIDTH[name],
            "content_width_max": maximum,
            "ascii_width_range_validated": True}


def _safe_site(error: BaseException) -> dict | None:
    trace = error.__traceback__
    sites = []
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path == Path(__file__).resolve():
            sites.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return sites[-1] if sites else None


def acquire(*, expected_code_sha256: str, expected_test_sha256: str,
            opener=None) -> dict:
    require(ACQUISITION_ADMITTED is True)
    require(OUT.parent.is_dir() and not OUT.parent.is_symlink()
            and not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        auth = _preflight(expected_code_sha256=expected_code_sha256,
                          expected_test_sha256=expected_test_sha256)
        selected = base._open if opener is None else opener
        files = {}
        for index, (name, url, maximum) in enumerate(SOURCES):
            phase = f"download_{index + 1}"
            files[name] = _download(OUT, name, url, maximum, selected)
        phase = "post_download_authentication"
        require(_preflight(expected_code_sha256=expected_code_sha256,
                           expected_test_sha256=expected_test_sha256) == auth)
        for name, item in files.items():
            path = OUT / name
            _regular(path)
            require(path.stat().st_size == item["bytes"] and _sha(path) == item["sha256"])
        phase = "receipt"
        receipt = {"schema": SCHEMA + "-receipt", "files": files,
                   "status": "acquired_pending_source_qualification",
                   "format_boundary": "ascii_bounded_physical_width_no_numeric_parse",
                   **auth, **FLAGS}
        base._write_json(OUT / "acquisition_receipt.json", receipt)
        phase = "completed"
        base._write_json(OUT / "completed.next.json", {
            "schema": SCHEMA + "-completed",
            "status": "acquired_pending_source_qualification",
            "receipt_sha256": _sha(OUT / "acquisition_receipt.json"),
            "file_count": 4, **FLAGS})
        require(not (OUT / "completed.json").exists()
                and not (OUT / "completed.json").is_symlink())
        os.rename(OUT / "completed.next.json", OUT / "completed.json")
        return {"status": "acquired_pending_source_qualification", "file_count": 4,
                **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if not (OUT / "completed.json").exists() and not (OUT / "failure.json").exists():
            category = type(error).__name__
            try:
                base._write_json(OUT / "failure.json", {
                    "schema": SCHEMA + "-failure", "status": "closed_acquisition_failure",
                    "phase": phase,
                    "error_class": category if category in ERROR_CLASSES else "other",
                    "code_site": _safe_site(error), "partial_artifacts_preserved": True,
                    **FLAGS})
            except Exception:
                pass
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-after-main-review", action="store_true")
    parser.add_argument("--approved-code-sha256")
    parser.add_argument("--approved-test-sha256")
    args = parser.parse_args(argv)
    if not args.acquire_after_main_review:
        print(json.dumps({"status": "not_started", **FLAGS}, sort_keys=True))
        return 0
    try:
        with parent._locked_quiet():
            result = acquire(expected_code_sha256=args.approved_code_sha256,
                             expected_test_sha256=args.approved_test_sha256)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print(json.dumps({"status": "closed_acquisition_failure", **FLAGS}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
