"""Download the five NHANES F files used by D60 (DEMO, CBC, BIOPRO, BMX and DPQ).

Only file names, sizes and SHA-256 hashes are printed.
"""

from pathlib import Path
import argparse
import hashlib
import json
import os
import urllib.request


ROOT = Path(__file__).resolve().parent
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/"
NAMES = ("DEMO_F.XPT", "CBC_F.XPT", "BIOPRO_F.XPT", "BMX_F.XPT", "DPQ_F.XPT")
MAX_BYTES = 50_000_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1 or args.attempt > 3:
        raise ValueError("attempt_contract")
    out = ROOT / "private_artifacts" / ("nhanes_f_d60_source" if args.attempt == 1
                                        else f"nhanes_f_d60_source_attempt{args.attempt}")
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    receipt = {"schema": "bran-d60-public-source-acquisition-v1",
               "cycle": "F_2009_2010", "files": {},
               "patient_content_emitted": False,
               "clinical_analysis_performed": False}
    for name in NAMES:
        request = urllib.request.Request(BASE + name,
                                         headers={"User-Agent": "BRAN-source-acquisition"})
        digest = hashlib.sha256()
        count = 0
        prefix = b""
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.status != 200 or response.geturl() != BASE + name:
                raise ValueError("source_response_contract")
            with (out / name).open("xb") as target:
                while True:
                    chunk = response.read(1_048_576)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > MAX_BYTES:
                        raise ValueError("source_size_contract")
                    prefix = (prefix + chunk)[:80]
                    digest.update(chunk)
                    target.write(chunk)
        if count < 640 or not prefix.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"):
            raise ValueError("source_format_contract")
        receipt["files"][name] = {"url": BASE + name, "bytes": count,
                                  "sha256": digest.hexdigest()}
    with (out / "acquisition_receipt.json").open("x") as handle:
        json.dump(receipt, handle, sort_keys=True, indent=2)
    print(json.dumps({"status": "acquired", "file_count": len(NAMES),
                      "patient_content_emitted": False}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "failed", "exception_class": type(exc).__name__,
                          "patient_content_emitted": False}))
        raise SystemExit(1) from None
