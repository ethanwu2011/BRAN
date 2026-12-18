"""Download the NHANES F and G public files for the D122 asthma analysis.

The twelve XPT data files (DEMO, CBC, BMX, SPX, MCQ and SMQ) and their twelve
documentation pages come from wwwn.cdc.gov. A SHA-256 record of every saved file
is written next to them.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parent
TEST_FILE = ROOT / "tests/test_acquire_bran_asthma_attack_d122.py"
OUT = ROOT / "private_artifacts/nhanes_asthma_attack_d122"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D122_ASTHMA_CONTRACT.txt"
CONTRACT_SHA256 = "c60d8abe0a28e38582eac8d8c447e901828fb458f9838dede73b9c8517728aef"
ACQUISITION_ADMITTED = True

_COMPONENTS = ("DEMO", "CBC", "BMX", "SPX", "MCQ", "SMQ")
_DATA_NAMES = tuple(f"{component}_{cycle}.xpt"
                    for cycle in ("F", "G") for component in _COMPONENTS)
_DOC_NAMES = tuple(f"{component}_{cycle}.htm"
                   for cycle in ("F", "G") for component in _COMPONENTS)
_BASES = {"F": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/",
          "G": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/"}
_DATA_SOURCES = tuple(
    (name, _BASES[name[-5]] + name) for name in _DATA_NAMES
)
_DOC_SOURCES = tuple(
    (name, _BASES[name[-5]] + name) for name in _DOC_NAMES
)
SOURCES = _DATA_SOURCES + _DOC_SOURCES
DATA_NAMES = _DATA_NAMES
DOC_NAMES = _DOC_NAMES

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
MIN_XPORT_BYTES = 640
MAX_XPORT_BYTES = 20_000_000
MIN_HTML_BYTES = 256
MAX_HTML_BYTES = 5_000_000
CHUNK_BYTES = 65_536
SCHEMA = "bran-asthma-attack-d122-public-acquisition-v1"
ERROR = "bran_asthma_attack_d122_acquisition_failed"
LOCK_BUSY = "d79_lock_held"
ERROR_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "OSError", "RuntimeError",
    "PermissionError", "FileNotFoundError", "TimeoutError", "HTTPError",
    "URLError", "UnicodeError", "MemoryError", "AssertionError",
})
FLAGS = {
    "patient_content_emitted": False,
    "xport_rows_parsed": False,
    "clinical_analysis_performed": False,
}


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
    return (value in {url for _name, url in SOURCES}
            and parsed.scheme == "https" and parsed.hostname == "wwwn.cdc.gov"
            and port in (None, 443) and parsed.username is None
            and parsed.password is None and parsed.query == ""
            and parsed.fragment == "")


def _preflight(out: Path) -> None:
    require(ACQUISITION_ADMITTED is True and out == OUT
            and CONTRACT_SHA256 == "c60d8abe0a28e38582eac8d8c447e901828fb458f9838dede73b9c8517728aef"
            and len(DATA_NAMES) == len(DOC_NAMES) == 12 and len(SOURCES) == 24
            and DATA_NAMES == tuple(name for name, _url in _DATA_SOURCES)
            and DOC_NAMES == tuple(name for name, _url in _DOC_SOURCES)
            and SOURCES == _DATA_SOURCES + _DOC_SOURCES
            and len({url for _name, url in SOURCES}) == 24
            and all(_approved_url(url) for _name, url in SOURCES)
            and len(XPORT_FIRST_RECORD) == len(XPORT_DESCRIPTOR_RECORD) == 80
            and len(XPORT_LIBRARY_PREFIX) == 22 and len(XPORT_MEMBER_PREFIX) == 75)
    _regular(CONTRACT)
    require(sha(CONTRACT) == CONTRACT_SHA256)
    _regular(TEST_FILE)


class _WhitelistedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not (_approved_url(request.full_url) and _approved_url(newurl)
                and request.full_url == newurl):
            return None
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _open(request, timeout):
    return urllib.request.build_opener(_WhitelistedRedirect()).open(request, timeout=timeout)


def _write_json(path: Path, value: dict) -> None:
    path = Path(path)
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.fchmod(descriptor, 0o600)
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


def _limits(name: str) -> tuple[int, int]:
    return ((MIN_XPORT_BYTES, MAX_XPORT_BYTES) if name.endswith(".xpt") else
            (MIN_HTML_BYTES, MAX_HTML_BYTES))


def _response_length(response, name: str) -> int | None:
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
    minimum, maximum = _limits(name)
    require(minimum <= expected <= maximum)
    return expected


def _validate_xport(prefix: bytes, count: int, expected: int | None) -> None:
    require(count >= MIN_XPORT_BYTES and count <= MAX_XPORT_BYTES and count % 80 == 0
            and prefix[:80] == XPORT_FIRST_RECORD
            and prefix[80:102] == XPORT_LIBRARY_PREFIX
            and prefix[240:315] == XPORT_MEMBER_PREFIX
            and prefix[320:400] == XPORT_DESCRIPTOR_RECORD
            and (expected is None or count == expected))


def _validate_html(payload: bytes, name: str, count: int, expected: int | None) -> None:
    require(MIN_HTML_BYTES <= count <= MAX_HTML_BYTES
            and (expected is None or count == expected))
    text = payload.decode("utf-8", errors="strict")
    folded = text.casefold()
    stem = Path(name).stem.casefold()

    class VisibleText(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts = []

        def handle_data(self, data):
            self.parts.append(data)

    parser = VisibleText()
    parser.feed(text)
    visible_text = " ".join(parser.parts).casefold()
    file_identity = re.compile(
        r"\bdata\s+file\s*:\s*" + re.escape(stem) + r"(?:\.xpt)?\b")
    require("<html" in folded and "seqn" in folded
            and file_identity.search(visible_text) is not None
            and "respondent sequence number" in folded
            and "404 not found" not in folded and "access denied" not in folded
            and "service unavailable" not in folded)


def _read_bounded_html(path: Path) -> bytes:
    _regular(path)
    require(path.stat().st_size <= MAX_HTML_BYTES)
    return path.read_bytes()


def _download(out: Path, name: str, url: str, opener) -> dict:
    require((name, url) in SOURCES and _approved_url(url))
    minimum, maximum = _limits(name)
    request = urllib.request.Request(
        url, headers={"User-Agent": "BRAN-D122-public-source-acquisition",
                      "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    count = 0
    prefix = bytearray()
    with opener(request, timeout=30) as response:
        final_url = response.geturl()
        require(getattr(response, "status", None) == 200
                and _approved_url(final_url) and final_url == url)
        expected = _response_length(response, name)
        descriptor = os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as target:
            while True:
                chunk = response.read(CHUNK_BYTES)
                require(type(chunk) is bytes)
                if not chunk:
                    break
                count += len(chunk)
                require(count <= maximum)
                if len(prefix) < 640:
                    prefix.extend(chunk[:640 - len(prefix)])
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
    require(count >= minimum and (expected is None or count == expected))
    if name.endswith(".xpt"):
        _validate_xport(bytes(prefix), count, expected)
    else:
        payload = bytes(prefix) if count <= len(prefix) else _read_bounded_html(out / name)
        _validate_html(payload, name, count, expected)
    return {"url": url, "final_url": final_url, "bytes": count,
            "sha256": digest.hexdigest()}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def _read_json(path: Path, max_bytes: int = 1_000_000) -> dict:
    _regular(path)
    require(path.stat().st_size <= max_bytes)
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=_unique_object,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _validate_receipt(out: Path, verify_source_bytes: bool) -> dict:
    require(out == OUT and out.is_dir() and not out.is_symlink()
            and (out.stat().st_mode & 0o777) == 0o700)
    expected_entries = {name for name, _url in SOURCES} | {
        "acquisition_receipt.json", "completed.json"}
    require({path.name for path in out.iterdir()} == expected_entries)
    receipt_path = out / "acquisition_receipt.json"
    completed_path = out / "completed.json"
    receipt = _read_json(receipt_path)
    completed = _read_json(completed_path)
    require(all(type(receipt.get(key)) is bool and receipt[key] is expected
                for key, expected in FLAGS.items()))
    require(receipt == {
        "schema": SCHEMA + "-receipt",
        "source_contract_sha256": CONTRACT_SHA256,
        "acquisition_code_sha256": sha(Path(__file__).resolve()),
        "acquisition_test_sha256": sha(TEST_FILE),
        "files": receipt.get("files"),
        **FLAGS,
    })
    require(type(receipt["files"]) is dict
            and set(receipt["files"]) == {name for name, _url in SOURCES})
    for name, url in SOURCES:
        entry = receipt["files"][name]
        minimum, maximum = _limits(name)
        require(type(entry) is dict
                and set(entry) == {"url", "final_url", "bytes", "sha256"}
                and entry["url"] == url and entry["final_url"] == url
                and _approved_url(entry["url"]) and _approved_url(entry["final_url"])
                and type(entry["bytes"]) is int and minimum <= entry["bytes"] <= maximum
                and _hex(entry["sha256"]))
        if verify_source_bytes:
            path = out / name
            _regular(path)
            require((path.stat().st_mode & 0o777) == 0o600
                    and path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"])
    require(all(type(completed.get(key)) is bool and completed[key] is expected
                for key, expected in FLAGS.items())
            and type(completed.get("file_count")) is int
            and completed["file_count"] == 24)
    require(completed == {
        "schema": SCHEMA + "-completed",
        "status": "acquired_pending_source_qualification",
        "receipt_sha256": sha(receipt_path),
        "source_contract_sha256": CONTRACT_SHA256,
        "acquisition_code_sha256": sha(Path(__file__).resolve()),
        "acquisition_test_sha256": sha(TEST_FILE),
        "file_count": 24, **FLAGS,
    })
    _regular(CONTRACT)
    require(sha(CONTRACT) == CONTRACT_SHA256)
    return receipt


def authenticate_saved(out: Path = OUT) -> dict:
    """Check the saved record and the hash of every saved file without parsing them."""
    try:
        receipt = _validate_receipt(Path(out), verify_source_bytes=True)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
    return receipt


def authenticate_metadata(out: Path = OUT) -> dict:
    """Check the saved record without opening or statting the downloaded files."""
    try:
        receipt = _validate_receipt(Path(out), verify_source_bytes=False)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
    return receipt


def acquire(out: Path = OUT, opener=None) -> dict:
    """Download all files after checking the enable flag and the specification hash."""
    out = Path(out)
    _preflight(out)
    require(out.parent.is_dir() and not out.parent.is_symlink()
            and not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    os.chmod(out, 0o700)
    phase = "first_download"
    try:
        selected_opener = _open if opener is None else opener
        files = {}
        for index, (name, url) in enumerate(SOURCES):
            phase = f"download_{index + 1}"
            files[name] = _download(out, name, url, selected_opener)
        phase = "receipt"
        receipt = {
            "schema": SCHEMA + "-receipt", "files": files,
            "source_contract_sha256": CONTRACT_SHA256,
            "acquisition_code_sha256": sha(Path(__file__).resolve()),
            "acquisition_test_sha256": sha(TEST_FILE), **FLAGS,
        }
        _write_json(out / "acquisition_receipt.json", receipt)
        phase = "completed"
        _write_json(out / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "acquired_pending_source_qualification",
            "receipt_sha256": sha(out / "acquisition_receipt.json"),
            "source_contract_sha256": CONTRACT_SHA256,
            "acquisition_code_sha256": receipt["acquisition_code_sha256"],
            "acquisition_test_sha256": receipt["acquisition_test_sha256"],
            "file_count": 24, **FLAGS,
        })
        return {"status": "acquired_pending_source_qualification",
                "file_count": 24, "data_file_count": 12,
                "documentation_file_count": 12, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if not (out / "completed.json").exists() and not (out / "failure.json").exists():
            category = type(error).__name__
            try:
                _write_json(out / "failure.json", {
                    "schema": SCHEMA + "-failure", "status": "closed_acquisition_failure",
                    "phase": phase, "source_contract_sha256": CONTRACT_SHA256,
                    "acquisition_code_sha256": sha(Path(__file__).resolve()),
                    "acquisition_test_sha256": sha(TEST_FILE),
                    "error_class": category if category in ERROR_CLASSES else "other",
                    "code_site": _safe_site(error), "partial_artifacts_preserved": True,
                    **FLAGS,
                })
            except Exception:
                pass
        raise ValueError(ERROR) from None


@contextmanager
def _locked_quiet():
    import run_bran_fatigue_grip_source_d79 as parent

    with parent._locked_quiet():
        yield


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-after-main-review", action="store_true")
    args = parser.parse_args(argv)
    if not args.acquire_after_main_review:
        print(json.dumps({"status": "not_started", **FLAGS}, sort_keys=True))
        return 0
    lock_acquired = False
    try:
        with _locked_quiet():
            lock_acquired = True
            with open(os.devnull, "w", encoding="utf-8") as null:
                with redirect_stdout(null), redirect_stderr(null):
                    result = acquire()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if not lock_acquired and type(error) is ValueError and str(error) == LOCK_BUSY:
            print(json.dumps({"status": "busy_no_execution", **FLAGS}, sort_keys=True))
            return 0
        print(json.dumps({"status": "closed_acquisition_failure", **FLAGS}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
