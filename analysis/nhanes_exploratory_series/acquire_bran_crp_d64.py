"""Download the NHANES D, E and F CRP files for D64 into a new private directory."""

import hashlib
import json
import os
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "private_artifacts" / "nhanes_crp_d64_source_attempt1"
SOURCES = {
    "CRP_D.xpt": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/CRP_D.xpt",
    "CRP_E.xpt": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/CRP_E.xpt",
    "CRP_F.xpt": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/CRP_F.xpt",
}
MAX_BYTES = 5_000_000
HEADER = b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"


def acquire(out=OUT, opener=urllib.request.urlopen):
    os.umask(0o077)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    receipt = {"schema": "bran-d64-public-source-acquisition-v1", "files": {},
               "patient_content_emitted": False, "clinical_analysis_performed": False}
    for name, url in SOURCES.items():
        request = urllib.request.Request(url, headers={"User-Agent": "BRAN-source-acquisition"})
        digest, count, prefix = hashlib.sha256(), 0, b""
        with opener(request, timeout=30) as response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError("source_response_contract")
            with (out / name).open("xb") as target:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > MAX_BYTES:
                        raise ValueError("source_size_contract")
                    prefix = (prefix + chunk)[:80]
                    digest.update(chunk)
                    target.write(chunk)
        if count < 640 or not prefix.startswith(HEADER):
            raise ValueError("source_format_contract")
        receipt["files"][name] = {"url": url, "bytes": count, "sha256": digest.hexdigest()}
    with (out / "acquisition_receipt.json").open("x") as handle:
        json.dump(receipt, handle, sort_keys=True, indent=2)
    return {"status": "acquired", "file_count": len(SOURCES), "patient_content_emitted": False}


if __name__ == "__main__":
    try:
        print(json.dumps(acquire(), sort_keys=True))
    except Exception as exc:
        print(json.dumps({"status": "failed", "exception_class": type(exc).__name__,
                          "patient_content_emitted": False}, sort_keys=True))
        raise SystemExit(1) from None
