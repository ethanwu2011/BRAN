"""Download the NHANES I (2015 to 2016) public XPT files used by D112."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request
from typing import Final, Literal


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "private_artifacts/nhanes_ogtt_i_d112_source_attempt1"
SCIENTIFIC_CONTRACT = ROOT / "BRAN_FIGURE6_WORKING_2026-10-19_V1/D112_SCIENTIFIC_CONTRACT.txt"
EXECUTION_DOCUMENTATION = (
    ROOT / "BRAN_FIGURE6_WORKING_2026-10-19_V1/NHANES_I_EXECUTION_DOCUMENTATION.txt"
)

# Hashes of the D112 specification and the NHANES I execution notes.
SCIENTIFIC_CONTRACT_SHA256: Final[str] = "e4076417a821d24ee0623cbced7dc83700ef9b7c87b4fd849df58af9c9714a3d"
EXECUTION_DOCUMENTATION_SHA256: Final[str] = "13267e58318dd73cf2a9ef3172bbdef898fd2813db078503b6077cf216e62629"
ACQUISITION_ADMITTED: Final[bool] = True

SOURCE_NAMES: Final[tuple[str, ...]] = (
    "DEMO_I.xpt",
    "CBC_I.xpt",
    "BIOPRO_I.xpt",
    "SMQ_I.xpt",
    "OGTT_I.xpt",
    "GLU_I.xpt",
    "GHB_I.xpt",
    "BMX_I.xpt",
    "FASTQX_I.xpt",
)
PUBLIC_BASE_URL: Final[str] = (
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/"
)
APPROVED_URLS: Final[tuple[str, ...]] = tuple(
    PUBLIC_BASE_URL + name for name in SOURCE_NAMES
)
SOURCES: Final[tuple[tuple[str, str], ...]] = tuple(zip(SOURCE_NAMES, APPROVED_URLS))

XPORT_FIRST_RECORD: Final[bytes] = (
    b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"
    b"000000000000000000000000000000  "
)
XPORT_LIBRARY_PREFIX: Final[bytes] = b"SAS     SAS     SASLIB"
XPORT_MEMBER_PREFIX: Final[bytes] = (
    b"HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!"
    b"000000000000000001600000000"
)
XPORT_DESCRIPTOR_RECORD: Final[bytes] = (
    b"HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!"
    b"000000000000000000000000000000  "
)

MAX_BYTES: Final[int] = 20_000_000
MIN_BYTES: Final[int] = 640
CHUNK_BYTES: Final[int] = 65_536
TIMEOUT_SECONDS: Final[int] = 30
SCHEMA: Final[str] = "bran-ogtt-i-d112-source-attempt1-v1"
ERROR: Final[str] = "bran_ogtt_i_d112_acquisition_failed"
ERROR_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "ValueError",
        "TypeError",
        "OSError",
        "RuntimeError",
        "PermissionError",
        "FileNotFoundError",
        "TimeoutError",
        "HTTPError",
        "URLError",
        "UnicodeError",
        "MemoryError",
    }
)


@dataclass(frozen=True, slots=True)
class SourceReceipt:
    name: str
    url: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class CodeSite:
    module: str
    line: int


@dataclass(frozen=True, slots=True, repr=False)
class AcquisitionResult:
    status: Literal[
        "not_started",
        "acquired_pending_source_qualification",
        "closed_acquisition_failure",
    ]
    receipts: tuple[SourceReceipt, ...] = ()
    failure_class: str | None = None
    code_site: CodeSite | None = None

    @property
    def file_count(self) -> int:
        return len(self.receipts)

    def __repr__(self) -> str:
        return f"AcquisitionResult(status={self.status!r}, file_count={self.file_count})"


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex_digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _approved_url(value: object) -> bool:
    if type(value) is not str or value not in APPROVED_URLS:
        return False
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == "wwwn.cdc.gov"
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and parsed.query == ""
        and parsed.fragment == ""
    )


def _preflight(out: Path) -> None:
    out = Path(out)
    require(
        ACQUISITION_ADMITTED is True
        and out == OUT
        and _hex_digest(SCIENTIFIC_CONTRACT_SHA256)
        and _hex_digest(EXECUTION_DOCUMENTATION_SHA256)
        and tuple(SOURCES) == tuple(zip(SOURCE_NAMES, APPROVED_URLS))
        and len(SOURCES) == 9
        and len(set(APPROVED_URLS)) == 9
        and all(_approved_url(url) for _name, url in SOURCES)
        and all(
            len(name) > 4 and name.endswith(".xpt") and name[:-4] + ".xpt" == name
            for name, _url in SOURCES
        )
    )
    _regular_file(SCIENTIFIC_CONTRACT)
    _regular_file(EXECUTION_DOCUMENTATION)
    require(
        sha256_file(SCIENTIFIC_CONTRACT) == SCIENTIFIC_CONTRACT_SHA256
        and sha256_file(EXECUTION_DOCUMENTATION) == EXECUTION_DOCUMENTATION_SHA256
        and len(XPORT_FIRST_RECORD) == len(XPORT_DESCRIPTOR_RECORD) == 80
        and len(XPORT_LIBRARY_PREFIX) == 22
        and len(XPORT_MEMBER_PREFIX) == 75
    )


class _WhitelistedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if not (
            _approved_url(request.full_url)
            and _approved_url(newurl)
            and request.full_url == newurl
        ):
            return None
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _open(request: urllib.request.Request, timeout: int):
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _WhitelistedRedirect(),
    )
    return opener.open(request, timeout=timeout)


def _write_json_exclusive(path: Path, value: dict[str, object]) -> None:
    require(
        type(value) is dict
        and path.parent.is_dir()
        and not path.parent.is_symlink()
        and not path.exists()
        and not path.is_symlink()
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _safe_site(error: BaseException) -> CodeSite | None:
    trace = error.__traceback__
    sites: list[CodeSite] = []
    module_path = Path(__file__).resolve()
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path == module_path:
            sites.append(CodeSite(module=path.name, line=int(trace.tb_lineno)))
        trace = trace.tb_next
    return sites[-1] if sites else None


def _safe_error_class(error: BaseException) -> str:
    name = type(error).__name__
    return name if name in ERROR_CLASSES else "other"


def _response_length(response) -> int | None:
    headers = getattr(response, "headers", None)
    require(headers is not None)
    encoding = headers.get("Content-Encoding")
    require(encoding is None or str(encoding).lower() == "identity")
    value = headers.get("Content-Length")
    if value is None:
        return None
    require(type(value) is str and value.isdecimal())
    expected = int(value)
    require(MIN_BYTES <= expected <= MAX_BYTES)
    return expected


def _download(out: Path, name: str, url: str, opener) -> SourceReceipt:
    require((name, url) in SOURCES and _approved_url(url))
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "BRAN-D112-public-source-acquisition",
            "Accept-Encoding": "identity",
        },
    )
    digest = hashlib.sha256()
    count = 0
    prefix = bytearray()
    target_path = out / name
    with opener(request, timeout=TIMEOUT_SECONDS) as response:
        final_url = response.geturl()
        require(
            getattr(response, "status", None) == 200
            and _approved_url(final_url)
            and final_url == url
        )
        expected = _response_length(response)
        require(not target_path.exists() and not target_path.is_symlink())
        descriptor = os.open(
            target_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "wb") as target:
            while True:
                chunk = response.read(CHUNK_BYTES)
                require(type(chunk) is bytes)
                if not chunk:
                    break
                count += len(chunk)
                require(count <= MAX_BYTES)
                if len(prefix) < 400:
                    prefix.extend(chunk[: 400 - len(prefix)])
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())

    require(
        count >= MIN_BYTES
        and count % 80 == 0
        and bytes(prefix[:80]) == XPORT_FIRST_RECORD
        and bytes(prefix[80:102]) == XPORT_LIBRARY_PREFIX
        and bytes(prefix[240:315]) == XPORT_MEMBER_PREFIX
        and bytes(prefix[320:400]) == XPORT_DESCRIPTOR_RECORD
        and (expected is None or count == expected)
    )
    return SourceReceipt(name=name, url=url, size_bytes=count, sha256=digest.hexdigest())


def _failure_record(out: Path, phase: str, error: BaseException) -> None:
    if not out.is_dir() or out.is_symlink():
        return
    path = out / "failure.json"
    if path.exists() or path.is_symlink():
        return
    site = _safe_site(error)
    payload: dict[str, object] = {
        "schema": SCHEMA + "-failure",
        "status": "closed_acquisition_failure",
        "phase": phase,
        "failure_class": _safe_error_class(error),
        "code_site": None if site is None else {"module": site.module, "line": site.line},
        "partial_artifacts_preserved": True,
    }
    try:
        _write_json_exclusive(path, payload)
    except Exception:
        return


def acquire(out: Path = OUT, opener=None) -> AcquisitionResult:
    """Download the files. Returns a not-started result unless ACQUISITION_ADMITTED is True."""
    if ACQUISITION_ADMITTED is not True:
        return AcquisitionResult(status="not_started")

    out = Path(out)
    try:
        _preflight(out)
        require(out.parent == OUT.parent and out == OUT)
        out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        require(out.parent.is_dir() and not out.parent.is_symlink())
        require(not out.exists() and not out.is_symlink())
    except Exception as error:
        return AcquisitionResult(
            status="closed_acquisition_failure",
            failure_class=_safe_error_class(error),
            code_site=_safe_site(error),
        )

    try:
        out.mkdir(mode=0o700)
    except Exception as error:
        return AcquisitionResult(
            status="closed_acquisition_failure",
            failure_class=_safe_error_class(error),
            code_site=_safe_site(error),
        )

    selected_opener = _open if opener is None else opener
    receipts: list[SourceReceipt] = []
    phase = "first_download"
    try:
        for index, (name, url) in enumerate(SOURCES):
            phase = f"download_{index + 1}"
            receipts.append(_download(out, name, url, selected_opener))
        phase = "receipt"
        receipt_payload: dict[str, object] = {
            "schema": SCHEMA + "-receipt",
            "files": [
                {
                    "name": item.name,
                    "url": item.url,
                    "size_bytes": item.size_bytes,
                    "sha256": item.sha256,
                }
                for item in receipts
            ],
        }
        _write_json_exclusive(out / "acquisition_receipt.json", receipt_payload)
        phase = "completed"
        _write_json_exclusive(
            out / "completed.json",
            {
                "schema": SCHEMA + "-completed",
                "status": "acquired_pending_source_qualification",
                "receipt_sha256": sha256_file(out / "acquisition_receipt.json"),
                "file_count": len(receipts),
            },
        )
        return AcquisitionResult(
            status="acquired_pending_source_qualification",
            receipts=tuple(receipts),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure_record(out, phase, error)
        return AcquisitionResult(
            status="closed_acquisition_failure",
            failure_class=_safe_error_class(error),
            code_site=_safe_site(error),
        )


def main() -> AcquisitionResult:
    """Command-line entry point. It always returns a not-started result, so call acquire() to download."""
    return AcquisitionResult(status="not_started")


if __name__ == "__main__":
    main()
