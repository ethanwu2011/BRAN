"""Repeat download of OGTT_H and GLU_H, the public NHANES 2013 to 2014 files for D101.

Files come over HTTPS from wwwn.cdc.gov only, must be 640 bytes to 20 MB, and must start
with a SAS transport header. The script writes them with their SHA-256 and a completion
record to private_artifacts/nhanes_ogtt_h_d101_source_attempt2 and parses no rows.
Without --acquire-after-main-review it prints not_started and exits.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "private_artifacts/nhanes_ogtt_h_d101_source_attempt2"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "31865ca19fd5ddf5945766ec451e00df4f58261a0b6807746473b31aca2a8c1c"
PUBLIC_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_PUBLIC_READINESS.txt"
PUBLIC_NOTE_SHA256 = "eedba65b7cd817915f034f10144201fd52680941ee8dce9f13187a1432f56979"
UNIT_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_H_INPUT_UNIT_RECEIPT.txt"
UNIT_NOTE_SHA256 = "63738481dcfdc1c83c1204d2a3d741ea1fb4d45581c7c46c298a70d04d4bcb1a"
ACQUISITION_ADMITTED = True
APPROVED_URLS = (
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/OGTT_H.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/GLU_H.xpt",
)
SOURCES = (
    ("OGTT_H.xpt", APPROVED_URLS[0]),
    ("GLU_H.xpt", APPROVED_URLS[1]),
)
XPORT_FIRST_RECORD = (
    b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"
    b"000000000000000000000000000000  "
)
XPORT_LIBRARY_PREFIX = b"SAS     SAS     SASLIB"
XPORT_MEMBER_PREFIX = (
    b"HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!"
    b"000000000000000001600000000"
)
XPORT_DESCRIPTOR_RECORD = (
    b"HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!"
    b"000000000000000000000000000000  "
)
MAX_BYTES = 20_000_000
MIN_BYTES = 640
CHUNK_BYTES = 65_536
SCHEMA = "bran-ogtt-h-d101-public-source-acquisition-v1"
ERROR = "bran_ogtt_h_d101_acquisition_failed"
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "OSError", "RuntimeError",
                           "PermissionError", "FileNotFoundError", "TimeoutError",
                           "HTTPError", "URLError", "UnicodeError", "MemoryError"})
FLAGS = {"patient_content_emitted": False, "xport_rows_parsed": False,
         "clinical_analysis_performed": False}


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _approved_url(value: object) -> bool:
    if type(value) is not str:
        return False
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (value in APPROVED_URLS
            and parsed.scheme == "https" and parsed.hostname == "wwwn.cdc.gov"
            and port in (None, 443) and parsed.username is None
            and parsed.password is None and parsed.query == ""
            and parsed.fragment == "")


def _preflight(out: Path) -> None:
    require(ACQUISITION_ADMITTED is True and out == OUT
            and _hex(CONTRACT_SHA256) and _hex(PUBLIC_NOTE_SHA256)
            and _hex(UNIT_NOTE_SHA256)
            and SOURCES == (("OGTT_H.xpt", APPROVED_URLS[0]),
                            ("GLU_H.xpt", APPROVED_URLS[1]))
            and len(set(APPROVED_URLS)) == 2
            and all(_approved_url(url) for _name, url in SOURCES))
    _regular(CONTRACT)
    _regular(PUBLIC_NOTE)
    _regular(UNIT_NOTE)
    _regular(ROOT / "test_acquire_bran_ogtt_h_d101_attempt2.py")
    require(sha(CONTRACT) == CONTRACT_SHA256
            and sha(PUBLIC_NOTE) == PUBLIC_NOTE_SHA256
            and sha(UNIT_NOTE) == UNIT_NOTE_SHA256
            and len(XPORT_FIRST_RECORD) == len(XPORT_DESCRIPTOR_RECORD) == 80
            and len(XPORT_LIBRARY_PREFIX) == 22
            and len(XPORT_MEMBER_PREFIX) == 75)


class _WhitelistedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not (_approved_url(request.full_url)
                and _approved_url(newurl)
                and request.full_url == newurl):
            return None
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _open(request, timeout):
    return urllib.request.build_opener(_WhitelistedRedirect()).open(
        request, timeout=timeout)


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
    require(MIN_BYTES <= expected <= MAX_BYTES)
    return expected


def _download(out: Path, name: str, url: str, opener) -> dict:
    require((name, url) in SOURCES and _approved_url(url))
    request = urllib.request.Request(
        url, headers={"User-Agent": "BRAN-D101-public-source-acquisition",
                      "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    count = 0
    prefix = b""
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
                require(count <= MAX_BYTES)
                prefix = (prefix + chunk)[:400]
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
    require(count >= MIN_BYTES and count % 80 == 0
            and prefix[:80] == XPORT_FIRST_RECORD
            and prefix[80:102] == XPORT_LIBRARY_PREFIX
            and prefix[240:315] == XPORT_MEMBER_PREFIX
            and prefix[320:400] == XPORT_DESCRIPTOR_RECORD
            and (expected is None or count == expected))
    return {"url": url, "final_url": final_url, "bytes": count,
            "sha256": digest.hexdigest()}


def acquire(out: Path = OUT, opener=None) -> dict:
    """Download both files into a new output folder and write the record files.

    A failure leaves failure.json and any partial files in place.
    """
    out = Path(out)
    _preflight(out)
    require(out.parent.is_dir() and not out.parent.is_symlink()
            and not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    phase = "first_download"
    try:
        selected_opener = _open if opener is None else opener
        files = {}
        for index, (name, url) in enumerate(SOURCES):
            phase = f"download_{index + 1}"
            files[name] = _download(out, name, url, selected_opener)
        phase = "receipt"
        receipt = {"schema": SCHEMA + "-receipt", "files": files,
                   "source_contract_sha256": CONTRACT_SHA256,
                   "public_readiness_sha256": PUBLIC_NOTE_SHA256,
                   "H_input_unit_receipt_sha256": UNIT_NOTE_SHA256,
                   "acquisition_code_sha256": sha(Path(__file__).resolve()),
                   "acquisition_test_sha256": sha(ROOT / "test_acquire_bran_ogtt_h_d101_attempt2.py"),
                   "xport_header_validated": True, **FLAGS}
        _write_json(out / "acquisition_receipt.json", receipt)
        phase = "completed"
        _write_json(out / "completed.next.json", {
            "schema": SCHEMA + "-completed",
            "status": "acquired_pending_source_qualification",
            "receipt_sha256": sha(out / "acquisition_receipt.json"),
            "file_count": len(SOURCES), **FLAGS})
        require(not (out / "completed.json").exists()
                and not (out / "completed.json").is_symlink())
        os.rename(out / "completed.next.json", out / "completed.json")
        return {"status": "acquired_pending_source_qualification",
                "file_count": len(SOURCES), **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if not (out / "completed.json").exists() and not (out / "failure.json").exists():
            category = type(error).__name__
            try:
                _write_json(out / "failure.json", {
                    "schema": SCHEMA + "-failure", "status": "closed_acquisition_failure",
                    "phase": phase, "error_class": category if category in ERROR_CLASSES else "other",
                    "code_site": _safe_site(error), "partial_artifacts_preserved": True,
                    **FLAGS})
            except Exception:
                pass
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-after-main-review", action="store_true")
    args = parser.parse_args(argv)
    if not args.acquire_after_main_review:
        print(json.dumps({"status": "not_started", **FLAGS}, sort_keys=True))
        return 0
    try:
        with open(os.devnull, "w", encoding="utf-8") as null:
            with redirect_stdout(null), redirect_stderr(null):
                result = acquire()
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print(json.dumps({"status": "closed_acquisition_failure", **FLAGS}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
