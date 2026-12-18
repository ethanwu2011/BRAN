"""Header-only check of the CES-D Observation metadata (CD0, version 2).

The script checks the hashes of the protocol, dataset description and
observation file, then reads only the first CSV header. It never parses an
observation record or writes unknown header names.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from bran_cesd_source_cd1 import OBSERVATION_COLUMNS
from run_bran_multisource_retinal_features_v2 import quiet


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "BRAN_INDEPENDENT_PHENOTYPE_PREFLIGHT_PROTOCOL_V1.json"
SOURCE_PIN = "58d742a4c00219efce99b03f4ae8c64223afbe355ca4e0d0448274870d06e179"
DESCRIPTION_PIN = "adda335b85853cb91aa49f4830d18cb0da6466c7eafeb9550c79dd71972e43fb"
OBSERVATION_PIN = "4f85df31a90e830108b36191681ed96ca78cc534aae11c38caa01306c0a0f062"
SOURCE_RELATIVE_PATH = "clinical_data/observation.csv"
OUT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/CESD_LOCAL_METADATA_CD0_ATTEMPT2.json"


def require(value: Any) -> None:
    if not value:
        raise ValueError("cesd_cd0_metadata_contract_failed") from None


def sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header_receipt(header: list[str]) -> dict[str, Any]:
    require(type(header) is list and 0 < len(header) <= 128)
    require(all(type(name) is str and len(name) <= 200 for name in header))
    require(len(set(header)) == len(header) and header.count("") <= 1)
    # These two identifiers are the minimum check before accepting a source
    # header. No unknown header token is copied into the run record.
    require("person_id" in header and "observation_concept_id" in header)
    required = {name: name in header for name in OBSERVATION_COLUMNS}
    return {
        "required_headers": required,
        "required_header_complete": all(required.values()),
        "person_id_present": required["person_id"],
        "observation_concept_id_present": required["observation_concept_id"],
        "header_width": len(header),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run() -> None:
    require(not OUT.exists())
    require(sha(SOURCE) == SOURCE_PIN)
    protocol = json.loads(SOURCE.read_text(encoding="utf-8"))
    canonical = protocol["authentication"]["canonical_source_hashes"]["observation_csv"]
    require(canonical == OBSERVATION_PIN)
    root = Path(protocol["data_roots"]["dataset_root"])
    description = root / "dataset_description.json"
    observation = root / SOURCE_RELATIVE_PATH
    require(sha(description) == DESCRIPTION_PIN)
    before = sha(observation)
    with observation.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle, strict=True))
    result = header_receipt(header)
    require(sha(observation) == before == OBSERVATION_PIN)
    result.update(
        schema="bran-cesd-header-only-receipt-v2",
        source_protocol_sha256=SOURCE_PIN,
        dataset_description_sha256=DESCRIPTION_PIN,
        observation_sha256=OBSERVATION_PIN,
        observation_csv_sha256=OBSERVATION_PIN,
        source_relative_path=SOURCE_RELATIVE_PATH,
        source_rows_parsed=False,
        patient_level_output_emitted=False,
        performance_inspected=False,
        clinical_validity_established=False,
        study_admitted=False,
        metadata_only=True,
        technical_correction="one_optional_unprojected_unnamed_header",
        predecessor_code_sha256=sha(ROOT / "qualify_bran_cesd_metadata_cd0.py"),
        code_sha256=sha(Path(__file__)),
    )
    write_json(OUT, result)


if __name__ == "__main__":
    ok = False
    with quiet():
        try:
            run()
            ok = True
        except Exception:
            pass
    print(json.dumps({
        "status": "metadata_completed" if ok else "metadata_contract_failed",
        "patient_level_output_emitted": False,
        "source_rows_parsed": False,
    }))
    raise SystemExit(0 if ok else 1)

