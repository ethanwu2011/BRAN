"""Download the four NHANES public files used by D113.

The command line does nothing unless its download flag is given.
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
OUT = ROOT / "private_artifacts/nhanes_renal_context_d113_source_attempt1"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D113_SOURCE_AND_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "170f8a0736d2bfb2f41c48251c4a22d826516fcb08b5a138fee007380992af8f"
ACQUISITION_ADMITTED = True
SOURCE_FILES = (
    ("dxx_a", "DXX.xpt",
     "https://wwwn.cdc.gov/nchs/data/nhanes/public/1999/datafiles/dxx.xpt"),
    ("dxx_b", "DXX_B.xpt",
     "https://wwwn.cdc.gov/nchs/data/nhanes/public/2001/datafiles/dxx_b.xpt"),
    ("urine_a", "LAB16.xpt",
     "https://wwwn.cdc.gov/nchs/data/nhanes/public/1999/datafiles/lab16.xpt"),
    ("urine_b", "L16_B.xpt",
     "https://wwwn.cdc.gov/nchs/data/nhanes/public/2001/datafiles/l16_b.xpt"),
)
SOURCES = SOURCE_FILES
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
MAX_BYTES = 64_000_000
MIN_BYTES = 640
CHUNK_BYTES = 65_536
SCHEMA = "bran-renal-context-d113-acquisition-v1"
ERROR = "bran_renal_context_d113_acquisition_failed"
ERROR_CLASSES = frozenset({
    "ValueError", "TypeError", "OSError", "RuntimeError", "PermissionError",
    "FileNotFoundError", "TimeoutError", "HTTPError", "URLError", "UnicodeError",
    "MemoryError",
})


def require(ok: object) -> None:
    if not bool(ok):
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


def _approved_https_url(value: object) -> bool:
    if type(value) is not str:
        return False
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (parsed.scheme.lower() == "https"
            and (parsed.hostname or "").lower() in ALLOWED_REDIRECT_HOSTS
            and port in (None, 443) and parsed.username is None
            and parsed.password is None and parsed.fragment == "")


def _preflight(out: Path) -> None:
    require(ACQUISITION_ADMITTED is True and _hex(CONTRACT_SHA256)
            and out == OUT and len(SOURCE_FILES) == 4
            and tuple((key, filename) for key, filename, _url in SOURCE_FILES) == (
                ("dxx_a", "DXX.xpt"), ("dxx_b", "DXX_B.xpt"),
                ("urine_a", "LAB16.xpt"), ("urine_b", "L16_B.xpt"))
            and len({key for key, _filename, _url in SOURCE_FILES}) == 4
            and len({filename for _key, filename, _url in SOURCE_FILES}) == 4
            and len({url for _key, _filename, url in SOURCE_FILES}) == 4
            and all(_approved_https_url(url) for _key, _filename, url in SOURCE_FILES))
    _regular(CONTRACT)
    require(sha(CONTRACT) == CONTRACT_SHA256)
    require(len(XPORT_FIRST_RECORD) == len(XPORT_DESCRIPTOR_RECORD) == 80
            and len(XPORT_LIBRARY_PREFIX) == 22 and len(XPORT_MEMBER_PREFIX) == 75)


class _WhitelistedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not (_approved_https_url(request.full_url)
                and _approved_https_url(newurl)):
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


def _safe_site(error: BaseException):
    trace = error.__traceback__
    sites = []
    module_path = Path(__file__).resolve()
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path == module_path:
            sites.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return sites[-1] if sites else None


def _response_headers(response):
    headers = getattr(response, "headers", None)
    require(headers is not None and callable(getattr(headers, "get", None)))
    content_type = headers.get("Content-Type")
    if content_type is not None:
        require(type(content_type) is str
                and not content_type.strip().lower().startswith("text/html"))
    encoding = headers.get("Content-Encoding")
    require(encoding is None or (type(encoding) is str
                                 and encoding.strip().lower() in {"", "identity"}))
    value = headers.get("Content-Length")
    if value is None:
        return None
    require(type(value) is str and value.isdecimal())
    expected = int(value)
    require(MIN_BYTES <= expected <= MAX_BYTES)
    return expected


def _download(out: Path, key: str, filename: str, url: str, opener) -> dict:
    require((key, filename, url) in SOURCE_FILES and _approved_https_url(url))
    request = urllib.request.Request(
        url, headers={"User-Agent": "BRAN-D113-public-source-acquisition",
                      "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    count = 0
    prefix = bytearray()
    with opener(request, timeout=30) as response:
        final_url = response.geturl()
        require(getattr(response, "status", None) == 200
                and _approved_https_url(final_url))
        expected = _response_headers(response)
        path = out / filename
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as target:
            while True:
                chunk = response.read(CHUNK_BYTES)
                require(type(chunk) is bytes)
                if not chunk:
                    break
                count += len(chunk)
                require(count <= MAX_BYTES)
                if len(prefix) < 400:
                    prefix.extend(chunk[:400 - len(prefix)])
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
    require(count >= MIN_BYTES and count % 80 == 0
            and bytes(prefix[:80]) == XPORT_FIRST_RECORD
            and bytes(prefix[80:102]) == XPORT_LIBRARY_PREFIX
            and bytes(prefix[240:315]) == XPORT_MEMBER_PREFIX
            and bytes(prefix[320:400]) == XPORT_DESCRIPTOR_RECORD
            and (expected is None or count == expected))
    return {"filename": filename, "requested_url": url, "final_url": final_url,
            "bytes": count, "sha256": digest.hexdigest()}


def _module_and_test_hashes() -> tuple[str, str]:
    module_path = Path(__file__).resolve()
    test_path = module_path.with_name("test_acquire_bran_renal_context_d113.py")
    _regular(module_path)
    _regular(test_path)
    return sha(module_path), sha(test_path)


def _write_failure(out: Path, phase: str, error: BaseException,
                   code_hashes: tuple[str, str] | None) -> None:
    if (not out.is_dir() or out.is_symlink() or (out / "completed.json").exists()
            or (out / "failure.json").exists()):
        return
    category = type(error).__name__
    payload = {
        "schema": SCHEMA + "-failure", "status": "closed_acquisition_failure",
        "phase": phase,
        "error_class": category if category in ERROR_CLASSES else "other",
        "code_site": _safe_site(error), "patient_content_emitted": False,
        "xport_rows_parsed": False, "clinical_analysis_performed": False,
        "partial_artifacts_preserved": True,
    }
    if code_hashes is not None:
        payload.update({"acquisition_code_sha256": code_hashes[0],
                        "test_code_sha256": code_hashes[1]})
    try:
        _write_json(out / "failure.json", payload)
    except Exception:
        return


def acquire(out: Path = OUT, opener=None) -> dict:
    """Download the files after checking the enable flag and the specification hash.

    Tests may inject a mocked opener. Downloads also require ACQUISITION_ADMITTED
    to be True.
    """
    out = Path(out)
    _preflight(out)
    require(out.parent.is_dir() and not out.parent.is_symlink()
            and not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    code_hashes = None
    phase = "code_hashes"
    try:
        code_hashes = _module_and_test_hashes()
        selected_opener = _open if opener is None else opener
        files = {}
        for key, filename, url in SOURCE_FILES:
            phase = "download_" + key
            files[key] = _download(out, key, filename, url, selected_opener)
        phase = "receipt"
        receipt = {
            "schema": SCHEMA + "-receipt",
            "status": "acquired_pending_source_qualification",
            "source_contract_sha256": CONTRACT_SHA256,
            "acquisition_code_sha256": code_hashes[0],
            "test_code_sha256": code_hashes[1],
            "files": files,
            "patient_content_emitted": False,
            "xport_rows_parsed": False,
            "clinical_analysis_performed": False,
        }
        _write_json(out / "acquisition_receipt.json", receipt)
        phase = "completed"
        completed_next = out / "completed.next.json"
        _write_json(completed_next, {
            "schema": SCHEMA + "-completed",
            "status": "acquired_pending_source_qualification",
            "source_contract_sha256": CONTRACT_SHA256,
            "acquisition_code_sha256": code_hashes[0],
            "test_code_sha256": code_hashes[1],
            "receipt_sha256": sha(out / "acquisition_receipt.json"),
            "file_count": 4,
            "patient_content_emitted": False,
            "xport_rows_parsed": False,
            "clinical_analysis_performed": False,
        })
        require(not (out / "completed.json").exists()
                and not (out / "completed.json").is_symlink()
                and not (out / "failure.json").exists())
        os.rename(completed_next, out / "completed.json")
        return {"status": "acquired_pending_source_qualification", "file_count": 4,
                "patient_content_emitted": False}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _write_failure(out, phase, error, code_hashes)
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-after-main-review", action="store_true")
    args = parser.parse_args(argv)
    if not args.acquire_after_main_review:
        print(json.dumps({"status": "not_started", "patient_content_emitted": False},
                         sort_keys=True))
        return 0
    if ACQUISITION_ADMITTED is not True:
        print(json.dumps({"status": "closed_acquisition_not_admitted",
                          "patient_content_emitted": False}, sort_keys=True))
        return 1
    try:
        with open(os.devnull, "w", encoding="utf-8") as null:
            with redirect_stdout(null), redirect_stderr(null):
                result = acquire()
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print(json.dumps({"status": "closed_acquisition_failure",
                          "patient_content_emitted": False}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
