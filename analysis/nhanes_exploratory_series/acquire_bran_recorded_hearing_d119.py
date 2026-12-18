"""Download the three NHANES G hearing files used by D119."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "private_artifacts/nhanes_hearing_d119_source_attempt1"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D119_RECORDED_HEARING_CONTRACT.txt"
HEARING_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/HEARING_G_RECORDED_THRESHOLD_FIELDS_2026-10-20.txt"
PRESSURE_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/BPX_G_RECORDED_PRESSURE_FIELDS_2026-10-20.txt"
CONTRACT_SHA256 = "5cb0872810582d49438ed77cd49ef0a3ebc71b81a8b048cf97d1c9bf5eed6ea1"
HEARING_NOTE_SHA256 = "5825abd4d6c185b02702b4b2879d6f8a2cbeb7ac3b91875cd0e877a6a1d14f90"
PRESSURE_NOTE_SHA256 = "d6ff344fac2135d09aa37ba9d3ef758e3ecacb923d7a10cbd4ab01d974d75f33"
ACQUISITION_ADMITTED = True
SOURCES = (
    ("AUX_G.xpt", "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/AUX_G.xpt"),
    ("AUQ_G.xpt", "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/AUQ_G.xpt"),
    ("BPX_G.xpt", "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.xpt"),
)
ALLOWED_REDIRECT_HOSTS = frozenset({"wwwn.cdc.gov"})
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
SCHEMA = "bran-recorded-hearing-d119-public-acquisition-v1"
ERROR = "bran_d119_acquisition_failed"
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "OSError", "RuntimeError",
                           "PermissionError", "FileNotFoundError", "TimeoutError",
                           "HTTPError", "URLError", "UnicodeError", "MemoryError"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _approved_https_url(value: object) -> bool:
    if type(value) is not str:
        return False
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (parsed.scheme == "https" and parsed.hostname in ALLOWED_REDIRECT_HOSTS
            and port in (None, 443) and parsed.username is None
            and parsed.password is None and parsed.fragment == "")


def _preflight(out: Path) -> None:
    expected = ("AUX_G.xpt", "AUQ_G.xpt", "BPX_G.xpt")
    require(ACQUISITION_ADMITTED is True and out == OUT
            and tuple(name for name, _url in SOURCES) == expected
            and len({name for name, _url in SOURCES}) == len(SOURCES)
            and all(_approved_https_url(url) for _name, url in SOURCES)
            and len(XPORT_FIRST_RECORD) == len(XPORT_DESCRIPTOR_RECORD) == 80
            and len(XPORT_LIBRARY_PREFIX) == 22 and len(XPORT_MEMBER_PREFIX) == 75)
    for path, expected_hash in ((CONTRACT, CONTRACT_SHA256),
                                (HEARING_NOTE, HEARING_NOTE_SHA256),
                                (PRESSURE_NOTE, PRESSURE_NOTE_SHA256)):
        _regular(path)
        require(sha(path) == expected_hash)


class _WhitelistedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not (_approved_https_url(request.full_url)
                and _approved_https_url(newurl)):
            return None
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _open(request, timeout):
    return urllib.request.build_opener(_WhitelistedRedirect()).open(request, timeout=timeout)


def _write_json(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _safe_site(error: BaseException):
    trace = error.__traceback__
    sites = []
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path == Path(__file__).resolve():
            sites.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return sites[-1] if sites else None


def _response_length(response):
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
    require((name, url) in SOURCES and _approved_https_url(url))
    request = urllib.request.Request(
        url, headers={"User-Agent": "BRAN-D119-public-source-acquisition",
                      "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    count = 0
    prefix = b""
    with opener(request, timeout=30) as response:
        final_url = response.geturl()
        require(getattr(response, "status", None) == 200
                and _approved_https_url(final_url))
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
    """Download the files after checking the enable flag and the specification hash."""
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
                   "hearing_fields_note_sha256": HEARING_NOTE_SHA256,
                   "pressure_fields_note_sha256": PRESSURE_NOTE_SHA256,
                   "acquisition_code_sha256": sha(Path(__file__).resolve()),
                   "patient_content_emitted": False,
                   "xport_rows_parsed": False,
                   "clinical_analysis_performed": False}
        _write_json(out / "acquisition_receipt.json", receipt)
        phase = "completed"
        _write_json(out / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "acquired_pending_source_qualification",
            "receipt_sha256": sha(out / "acquisition_receipt.json"),
            "file_count": len(SOURCES), "patient_content_emitted": False,
            "xport_rows_parsed": False, "clinical_analysis_performed": False})
        return {"status": "acquired_pending_source_qualification",
                "file_count": len(SOURCES), "patient_content_emitted": False}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if not (out / "completed.json").exists() and not (out / "failure.json").exists():
            category = type(error).__name__
            _write_json(out / "failure.json", {
                "schema": SCHEMA + "-failure", "status": "closed_acquisition_failure",
                "phase": phase,
                "error_class": category if category in ERROR_CLASSES else "other",
                "code_site": _safe_site(error), "patient_content_emitted": False,
                "xport_rows_parsed": False, "clinical_analysis_performed": False,
                "partial_artifacts_preserved": True})
        raise ValueError(ERROR) from None


@contextmanager
def _locked_quiet():
    import run_bran_fatigue_grip_source_d79 as shared

    with shared._locked_quiet():
        yield


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-after-main-review", action="store_true")
    args = parser.parse_args(argv)
    if not args.acquire_after_main_review:
        print(json.dumps({"status": "not_started", "patient_content_emitted": False},
                         sort_keys=True))
        return 0
    acquisition_started = False
    try:
        with _locked_quiet():
            acquisition_started = True
            with open(os.devnull, "w", encoding="utf-8") as null:
                with redirect_stdout(null), redirect_stderr(null):
                    result = acquire()
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        if (not acquisition_started and type(error) is ValueError
                and str(error) == "d79_lock_held"):
            print(json.dumps({"status": "busy_no_execution",
                              "patient_content_emitted": False}, sort_keys=True))
            return 0
        print(json.dumps({"status": "closed_acquisition_failure",
                          "patient_content_emitted": False}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
