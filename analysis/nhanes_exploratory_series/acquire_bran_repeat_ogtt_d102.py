"""Download four NHANES III fixed-width data files (lab, exam, adult and labse) for D102.

Files come over HTTPS from wwwn.cdc.gov only, and every line must be printable ASCII of
the record width listed in SOURCES. Before and after downloading, the script checks the
D102 source and effect notes, the saved SAS layout files, and its own SHA-256 and that
of its test against the values given on the command line. Output goes to
private_artifacts/nhanes3_repeat_d102_source_attempt1, and no values are parsed. Run
with --acquire-after-main-review, --approved-code-sha256 and --approved-test-sha256.
Without --acquire-after-main-review the script prints not_started and exits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request

import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "private_artifacts/nhanes3_repeat_d102_source_attempt1"
DOC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06"
CONTRACT = DOC / "D102_REPEAT_OGTT_SOURCE_CONTRACT.txt"
EFFECT_CONTRACT = DOC / "D102_REPEAT_OGTT_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "ff3df360ae070e3836ca753526fabdb84e9700c4b0064c4d9f561533c3ea65cc"
EFFECT_CONTRACT_SHA256 = "fc44982651c7f3119640f7864f6e827927d174b865e5a6eef67137e2c46bca7b"
LOCK_RUNNER = ROOT / "run_bran_fatigue_grip_source_d79.py"
LOCK_CORE = ROOT / "run_bran_multisource_retinal_features_v2.py"
LOCK_RUNNER_SHA256 = "4065707850438daca8df33d196f4612f6d09b8192eede976fd08a67c7d2ce793"
LOCK_CORE_SHA256 = "0ff4a923fbe0a69448296bbde8d09dbcae3ebb8c368b3840cee3df39a40016bb"
LAYOUT_DIR = DOC / "private_artifacts/nhanes3_repeat_public_documentation_20261008"
LAYOUT_PINS = {
    "lab.sas": "fe804748e3881bb8f2a92c57af816d603bdd02e1587f835547cbfc4f82ab8304",
    "exam.sas": "240d4c917c3f437063240dbb038184d8e34e2834c5d2596a3ca389ef6ccb3fe6",
    "adult.sas": "b8d61f5bc56590d95220d88058bb054995f3beb7aeb400af88868c2679f73d4c",
    "labse.sas": "d733af58ce19836507f1d287135c1a3511dbe36e8145091564d29386cbf8b786",
}
SOURCES = (
    ("lab.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/lab.dat", 1977),
    ("exam.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/exam.dat", 6233),
    ("adult.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/adult.dat", 3346),
    ("labse.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/3a/labse.dat", 693),
)
APPROVED_URLS = tuple(item[1] for item in SOURCES)
ACQUISITION_ADMITTED = True
MAX_BYTES_PER_FILE = 512 * 1024 * 1024
CHUNK_BYTES = 65_536
SCHEMA = "bran-repeat-ogtt-d102-public-acquisition-v1"
ERROR = "bran_repeat_ogtt_d102_acquisition_failed"
FLAGS = {"patient_content_emitted": False, "dat_rows_parsed": False,
         "numeric_fields_parsed": False, "clinical_analysis_performed": False}
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "OSError", "RuntimeError",
                           "PermissionError", "FileNotFoundError", "TimeoutError",
                           "HTTPError", "URLError", "UnicodeError", "MemoryError",
                           "AssertionError"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _approved_url(value: object) -> bool:
    if type(value) is not str or value not in APPROVED_URLS:
        return False
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (parsed.scheme == "https" and parsed.hostname == "wwwn.cdc.gov"
            and port in (None, 443) and parsed.username is None
            and parsed.password is None and parsed.query == "" and parsed.fragment == "")


def _preflight(*, expected_code_sha256: str, expected_test_sha256: str) -> dict:
    require(ACQUISITION_ADMITTED is True
            and _hex(expected_code_sha256) and _hex(expected_test_sha256)
            and len(SOURCES) == 4 and len(set(APPROVED_URLS)) == 4
            and SOURCES == (
                ("lab.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/lab.dat", 1977),
                ("exam.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/exam.dat", 6233),
                ("adult.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/adult.dat", 3346),
                ("labse.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/3a/labse.dat", 693))
            and all(_approved_url(url) for _name, url, _width in SOURCES))
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256),
                         (LOCK_RUNNER, LOCK_RUNNER_SHA256),
                         (LOCK_CORE, LOCK_CORE_SHA256),
                         (Path(__file__).resolve(), expected_code_sha256),
                         (ROOT / "test_acquire_bran_repeat_ogtt_d102.py", expected_test_sha256)):
        _regular(path)
        require(sha(path) == digest)
    for name, digest in LAYOUT_PINS.items():
        path = LAYOUT_DIR / name
        _regular(path)
        require(sha(path) == digest)
    require(set(LAYOUT_PINS) == {"lab.sas", "exam.sas", "adult.sas", "labse.sas"}
            and MAX_BYTES_PER_FILE == 512 * 1024 * 1024
            and CHUNK_BYTES == 65_536)
    return {"source_contract_sha256": CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
            "layout_sha256": dict(LAYOUT_PINS),
            "acquisition_code_sha256": expected_code_sha256,
            "acquisition_test_sha256": expected_test_sha256,
            "lock_runner_sha256": LOCK_RUNNER_SHA256,
            "lock_core_sha256": LOCK_CORE_SHA256}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def _open(request, timeout):
    return urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout)


def _write_json(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _safe_site(error: BaseException) -> dict | None:
    trace = error.__traceback__
    sites = []
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path == Path(__file__).resolve():
            sites.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return sites[-1] if sites else None


def _response_length(response) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    encoding = headers.get("Content-Encoding")
    require(encoding is None or str(encoding).lower() == "identity")
    value = headers.get("Content-Length")
    if value is None:
        return None
    require(type(value) is str and value.isdecimal())
    expected = int(value)
    require(1 <= expected <= MAX_BYTES_PER_FILE)
    return expected


def _record_shape(line: bytes, width: int) -> None:
    require(len(line) == width and line.isascii()
            and all(32 <= byte <= 126 for byte in line))


def _download(out: Path, name: str, url: str, width: int, opener) -> dict:
    require((name, url, width) in SOURCES and _approved_url(url))
    request = urllib.request.Request(
        url, headers={"User-Agent": "BRAN-D102-public-source-acquisition",
                      "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    count = 0
    records = 0
    pending = bytearray()
    with opener(request, timeout=30) as response:
        final_url = response.geturl()
        require(getattr(response, "status", None) == 200
                and _approved_url(final_url) and final_url == url)
        expected = _response_length(response)
        descriptor = os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as target:
            while True:
                chunk = response.read(CHUNK_BYTES)
                require(type(chunk) is bytes)
                if not chunk:
                    break
                count += len(chunk)
                require(count <= MAX_BYTES_PER_FILE)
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
                    _record_shape(line, width)
                    records += 1
                require(len(pending) <= width + 1)
            target.flush()
            os.fsync(target.fileno())
    if pending:
        _record_shape(bytes(pending), width)
        records += 1
    require(records > 0 and (expected is None or count == expected))
    return {"url": url, "final_url": final_url,
            "bytes": count, "sha256": digest.hexdigest(),
            "content_width": width, "ascii_fixed_width_validated": True}


def acquire(*, expected_code_sha256: str, expected_test_sha256: str,
            opener=None) -> dict:
    """Download the four files and write the record files.

    A failure leaves failure.json and any partial files in place.
    """
    require(ACQUISITION_ADMITTED is True)
    require(OUT.parent.is_dir() and not OUT.parent.is_symlink()
            and not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        auth = _preflight(expected_code_sha256=expected_code_sha256,
                          expected_test_sha256=expected_test_sha256)
        selected = _open if opener is None else opener
        files = {}
        for index, (name, url, width) in enumerate(SOURCES):
            phase = f"download_{index + 1}"
            files[name] = _download(OUT, name, url, width, selected)
        phase = "post_download_authentication"
        require(_preflight(expected_code_sha256=expected_code_sha256,
                           expected_test_sha256=expected_test_sha256) == auth)
        for name in files:
            path = OUT / name
            _regular(path)
            require(path.stat().st_size == files[name]["bytes"]
                    and sha(path) == files[name]["sha256"])
        phase = "receipt"
        receipt = {"schema": SCHEMA + "-receipt", "files": files,
                   "status": "acquired_pending_source_qualification",
                   "format_boundary": "ascii_fixed_width_only_no_numeric_parse",
                   **auth, **FLAGS}
        _write_json(OUT / "acquisition_receipt.json", receipt)
        phase = "completed"
        _write_json(OUT / "completed.next.json", {
            "schema": SCHEMA + "-completed",
            "status": "acquired_pending_source_qualification",
            "receipt_sha256": sha(OUT / "acquisition_receipt.json"),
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
            name = type(error).__name__
            try:
                _write_json(OUT / "failure.json", {
                    "schema": SCHEMA + "-failure", "status": "closed_acquisition_failure",
                    "phase": phase, "error_class": name if name in ERROR_CLASSES else "other",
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
