"""D11 intersection of the fixed D10 SCAR codes with the M1 selected episodes."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_scar_candidate_d10 as candidate
import bran_scar_m1_intersection_d11 as kernel
import run_bran_mimic_broad_admission_m1 as m1
import run_bran_scar_source_d10 as d10
from bran_clinical_source_reader_v1 import iter_projected_csv
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_SCAR_M1_INTERSECTION_D11_ATTEMPT1"
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D11_SCAR_NEXT.txt"
D10_PROTOCOL_SHA256 = "5731e6173a246949e39e6a15225fa8996267b09153f64821a5791c11f39f46c8"
D10_AGGREGATE_SHA256 = "499126164bb9a3c9e24a7ee0ed28cf9b0aa72a92a20bd587179a071f2e56c190"
CODE = ("bran_scar_m1_intersection_d11.py", "test_bran_scar_m1_intersection_d11.py",
        "run_bran_scar_m1_intersection_d11.py", "test_run_bran_scar_m1_intersection_d11.py",
        "bran_scar_candidate_d10.py", "run_bran_scar_source_d10.py",
        "bran_clinical_source_reader_v1.py")
ERROR = "bran_scar_m1_intersection_d11_closed_failure"
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False,
         "model_loaded": False, "readout_fitted": False, "outcome_accessed": False,
         "organ_course_accessed": False, "regiscar_reconstructed": False,
         "clinical_adjudication_claimed": False,
         "reaction_onset_established": False}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _read(path: Path) -> dict:
    return d10._read(path)


def _d10_receipt() -> tuple[dict, dict, dict]:
    require(d10.OUT.is_dir() and not d10.OUT.is_symlink()
            and {item.name for item in d10.OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", "completed.json", "audit.json"})
    require(sha(d10.OUT / "protocol.json") == D10_PROTOCOL_SHA256
            and sha(d10.OUT / "aggregate.json") == D10_AGGREGATE_SHA256)
    binding = d10.source_binding()
    dictionary = _read(d10.DICTIONARY_RECEIPT)
    d10.validate_dictionary(dictionary, binding)
    protocol = _read(d10.OUT / "protocol.json")
    aggregate = _read(d10.OUT / "aggregate.json")
    require(protocol == d10.protocol(binding, sha(d10.DICTIONARY_RECEIPT)))
    d10.validate_aggregate(aggregate, D10_PROTOCOL_SHA256, dictionary)
    require(_read(d10.OUT / "progress.json") == {"phase": "completed", **d10.FLAGS})
    require(_read(d10.OUT / "completed.json") == {
        "status": "completed_source_candidates_only",
        "protocol_sha256": D10_PROTOCOL_SHA256,
        "aggregate_sha256": D10_AGGREGATE_SHA256, **d10.FLAGS})
    require(_read(d10.OUT / "audit.json") == {
        "status": "independent_source_candidate_replay_passed",
        "protocol_sha256": D10_PROTOCOL_SHA256,
        "aggregate_sha256": D10_AGGREGATE_SHA256, **d10.FLAGS})
    return binding, dictionary, aggregate


def _binding() -> dict:
    source, _dictionary, _aggregate = _d10_receipt()
    m1_aggregate = m1._read_json(m1.OUT / "aggregate.json")
    m1.validate_result(m1_aggregate)
    private_path = m1.PRIVATE / "cohort.npz"
    require(m1.PRIVATE.is_dir() and not m1.PRIVATE.is_symlink()
            and m1.PRIVATE.stat().st_mode & 0o777 == 0o700
            and {item.name for item in m1.PRIVATE.iterdir()} == {"cohort.npz"})
    require(private_path.is_file() and not private_path.is_symlink()
            and private_path.stat().st_nlink == 1
            and private_path.stat().st_mode & 0o777 == 0o600)
    private_hash = sha(private_path)
    require(private_hash == m1_aggregate["private_sha256"]["cohort.npz"])
    return {"d10_protocol_sha256": D10_PROTOCOL_SHA256,
            "d10_aggregate_sha256": D10_AGGREGATE_SHA256,
            "d10_audit_sha256": sha(d10.OUT / "audit.json"),
            "d10_dictionary_sha256": sha(d10.DICTIONARY_RECEIPT),
            "m1_binding": source,
            "m1_private_sha256": private_hash,
            "spec_sha256": sha(SPEC),
            "code_sha256": {name: sha(ROOT / name) for name in CODE}}


def _selected(binding: dict) -> dict[str, np.ndarray]:
    path = m1.PRIVATE / "cohort.npz"
    require(sha(path) == binding["m1_private_sha256"])
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == set(m1.COHORT_KEYS))
        selected = {key: data[key] for key in ("person", "episode", "roles")}
    result = kernel.selected_frame(selected)
    require(sha(path) == binding["m1_private_sha256"])
    return result


def _project(dictionary: dict, selected: dict[str, np.ndarray],
             d10_aggregate: dict) -> dict:
    codebook = candidate.bind_codebook(d10._dictionary_rows(), d10._definitions(dictionary))
    paths = d10._source_paths()
    admissions = iter_projected_csv(paths["admissions"],
        ("subject_id", "hadm_id", "admittime"), max_rows=m1.LIMITS["admissions"])
    diagnoses = iter_projected_csv(paths["diagnoses"],
        ("subject_id", "hadm_id", "icd_code", "icd_version"),
        max_rows=m1.LIMITS["diagnoses"])
    private = candidate.project_candidates(admissions, diagnoses, codebook)
    require(private.closed_support() == d10_aggregate["support"])
    return kernel.support(private, selected)


def _protocol(binding: dict) -> dict:
    return {"schema": "bran-scar-m1-intersection-d11-protocol-v1",
            "status": "frozen_before_source_intersection", "binding": binding,
            "selection": m1.SELECTION_RULE,
            "index": "M1_hospital_admission_plus_1440_minutes",
            "diagnosis_scope": "retrospective_current_discharge_codes_without_onset",
            "categories": list(candidate.CATEGORIES),
            "minimum_disclosure_cell": 20, **FLAGS}


def _aggregate(report: dict, protocol_sha256: str) -> dict:
    kernel.validate_support(report)
    return {"schema": "bran-scar-m1-intersection-d11-aggregate-v1",
            "protocol_sha256": protocol_sha256,
            "support": report, **FLAGS}


def run(owned: dict[str, bool]) -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    binding = _binding()
    frozen = _protocol(binding)
    _source, dictionary, prior = _d10_receipt()
    selected = _selected(binding)
    OUT.mkdir(mode=0o700)
    owned["value"] = True
    write_json(OUT / "protocol.json", frozen)
    write_json(OUT / "progress.json", {"phase": "source_intersection", **FLAGS})
    report = _project(dictionary, selected, prior)
    require(_binding() == binding and _protocol(binding) == frozen)
    aggregate = _aggregate(report, sha(OUT / "protocol.json"))
    write_json(OUT / "aggregate.json", aggregate)
    write_json(OUT / "progress.next.json", {"phase": "completed", **FLAGS})
    (OUT / "progress.next.json").replace(OUT / "progress.json")
    terminal = {"status": "completed_source_intersection_only",
                "protocol_sha256": sha(OUT / "protocol.json"),
                "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "completed.json", terminal)
    return terminal


def audit(preflight: dict[str, bool]) -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {item.name for item in OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", "completed.json"})
    binding = _binding()
    saved_protocol = _read(OUT / "protocol.json")
    saved_aggregate = _read(OUT / "aggregate.json")
    saved_terminal = _read(OUT / "completed.json")
    require(saved_protocol == _protocol(binding)
            and _read(OUT / "progress.json") == {"phase": "completed", **FLAGS})
    require(saved_aggregate == _aggregate(saved_aggregate["support"], sha(OUT / "protocol.json")))
    require(saved_terminal == {"status": "completed_source_intersection_only",
            "protocol_sha256": sha(OUT / "protocol.json"),
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    preflight["passed"] = True
    _source, dictionary, prior = _d10_receipt()
    report = _project(dictionary, _selected(binding), prior)
    require(report == saved_aggregate["support"] and _binding() == binding)
    receipt = {"status": "independent_source_intersection_replay_passed",
               "protocol_sha256": sha(OUT / "protocol.json"),
               "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "audit.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    owned = {"value": False}
    preflight = {"passed": False}
    locked = False
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                with threadpool_limits(limits=2):
                    result = run(owned) if args.run else audit(preflight)
        except BaseException:
            result = {"status": "technical_failure", "error": ERROR, **FLAGS}
            if owned["value"] and OUT.is_dir() and not (OUT / "completed.json").exists():
                write_json(OUT / "failure.json", result)
            elif (args.audit and locked and preflight["passed"] and OUT.is_dir()
                  and not (OUT / "audit.json").exists()
                  and not (OUT / "audit_failure.json").exists()):
                write_json(OUT / "audit_failure.json", result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 1 if result["status"] == "technical_failure" else 0


if __name__ == "__main__":
    raise SystemExit(main())
