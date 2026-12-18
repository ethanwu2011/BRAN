"""Source-only inventory of D10 SCAR-coded candidates, with an independent replay.

The dictionary mode reads only a nonpatient ICD dictionary. The run and audit
modes scan pinned admissions and diagnoses without loading states or outcomes.
No patient identifier, exact count, or row is written to the output.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

import bran_scar_candidate_d10 as kernel
import run_bran_mimic_broad_admission_m1 as m1
from bran_clinical_source_reader_v1 import iter_projected_csv
from bran_mimic_prior_disease_v1 import canonical_icd
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_SCAR_SOURCE_D10_ATTEMPT1"
DICTIONARY_RECEIPT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D10_SCAR_DICTIONARY_BINDING_V1.json"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D10_SCAR_SOURCE_CONTRACT.txt"
CODE = (
    "bran_scar_candidate_d10.py", "test_bran_scar_candidate_d10.py",
    "run_bran_scar_source_d10.py", "test_run_bran_scar_source_d10.py",
    "bran_mimic_prior_disease_v1.py", "bran_clinical_source_reader_v1.py",
    "run_bran_mimic_broad_admission_m1.py", "bran_cbc_event_adapter_v1.py",
    "run_bran_multisource_retinal_features_v2.py",
)
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False,
         "model_loaded": False, "readout_fitted": False, "outcome_accessed": False,
         "regiscar_reconstructed": False, "clinical_adjudication_claimed": False,
         "shifted_date_used_as_icd_cutoff": False}
ERROR = "bran_scar_source_d10_contract_failed"
M1_FIELDS = ("admissions", "diagnoses", "disease_dictionary")

CDC_ICD9 = "https://archive.cdc.gov/www_cdc_gov/nchs/data/icd/icdtab09add.pdf"
CDC_DRESS = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2021/icd10cm_tabular_addenda_2021.pdf"
CMS_ICD10 = "https://www.cms.gov/files/document/2016-code-tables-and-index-icd-10-cm-tabular-list-diseases-and-injuries.pdf"
PUBLIC_CODES = (
    ("9", "69513", "sjs", CDC_ICD9),
    ("9", "69514", "sjs_ten_overlap", CDC_ICD9),
    ("9", "69515", "ten", CDC_ICD9),
    ("10", "L511", "sjs", CMS_ICD10),
    ("10", "L512", "ten", CMS_ICD10),
    ("10", "L513", "sjs_ten_overlap", CMS_ICD10),
    ("10", "D7212", "dress", CDC_DRESS),
    ("9", "6930", "unclassified_drug_eruption", "public_ICD9_broad_drug_eruption_verification"),
    ("10", "L270", "unclassified_drug_eruption", CMS_ICD10),
)


def require(value: bool) -> None:
    if not value:
        raise ValueError(ERROR) from None


def _read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8_000_000)
    def no_duplicate(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result
    value = json.loads(path.read_text(), object_pairs_hook=no_duplicate,
                       parse_constant=lambda _: require(False))
    require(type(value) is dict)
    return value


def _source_paths() -> dict[str, Path]:
    return {name: Path(m1.SOURCE_INPUTS[name]) for name in M1_FIELDS}


def source_binding(*, verify_patient_sources: bool = True) -> dict:
    """Check the M1 run records and requested source hashes without private arrays."""
    require(m1.OUT.is_dir() and not m1.OUT.is_symlink())
    require({item.name for item in m1.OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", "completed.json"})
    p = m1._read_json(m1.OUT / "protocol.json")
    a = m1._read_json(m1.OUT / "aggregate.json")
    t = m1._read_json(m1.OUT / "completed.json")
    require(type(p) is dict and p == m1._protocol(p["dependency_binding"]))
    m1.validate_result(a)
    m1._validate_terminal(t, sha(m1.OUT / "protocol.json"), sha(m1.OUT / "aggregate.json"))
    pins = p["dependency_binding"]["source_sha256"]
    paths = _source_paths()
    require(set(paths) == set(M1_FIELDS))
    names_to_verify = M1_FIELDS if verify_patient_sources else ("disease_dictionary",)
    require(all(sha(paths[name]) == pins[name] for name in names_to_verify))
    return {"m1_protocol_sha256": sha(m1.OUT / "protocol.json"),
            "m1_aggregate_sha256": sha(m1.OUT / "aggregate.json"),
            "m1_completed_sha256": sha(m1.OUT / "completed.json"),
            "source_sha256": {name: pins[name] for name in M1_FIELDS}}


def dictionary_projection(rows, binding: dict) -> dict:
    """Keep only nine fixed public code and nonpatient title pairs."""
    wanted = {(version, code): (category, reference)
              for version, code, category, reference in PUBLIC_CODES}
    require(len(wanted) == 9 and all(canonical_icd(*key) == key for key in wanted))
    found = {}
    iterator = iter(rows)
    try:
        for item in iterator:
            require(type(item) is dict and set(item) == set(kernel.DICTIONARY_COLUMNS))
            key = canonical_icd(item["icd_version"], item["icd_code"])
            if key not in wanted:
                continue
            title = item["long_title"]
            require(key not in found and type(title) is str and title.strip()
                    and not any(ord(character) < 32 for character in title))
            found[key] = title
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()
    entries = [{"icd_version": version, "icd_code": code, "category": category,
                "public_reference": reference, "local_long_title": found.get((version, code)),
                "local_dictionary_mapped": (version, code) in found}
               for version, code, category, reference in PUBLIC_CODES]
    return {"schema": "bran-scar-d10-dictionary-binding-v1",
            "status": "metadata_ready_for_main_review",
            "m1_binding": binding,
            "entries": entries,
            "agep_code_mapped": False,
            "patient_source_read": False, **FLAGS}


def validate_dictionary(value: object, binding: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "m1_binding", "entries", "agep_code_mapped",
        "patient_source_read", *FLAGS})
    require(value["schema"] == "bran-scar-d10-dictionary-binding-v1"
            and value["status"] == "metadata_ready_for_main_review"
            and value["m1_binding"] == binding
            and value["agep_code_mapped"] is False
            and value["patient_source_read"] is False
            and all(value[key] is expected for key, expected in FLAGS.items()))
    entries = value["entries"]
    require(type(entries) is list and len(entries) == len(PUBLIC_CODES))
    for item, (version, code, category, reference) in zip(entries, PUBLIC_CODES):
        require(type(item) is dict and set(item) == {
            "icd_version", "icd_code", "category", "public_reference",
            "local_long_title", "local_dictionary_mapped"})
        require((item["icd_version"], item["icd_code"], item["category"],
                 item["public_reference"]) == (version, code, category, reference))
        mapped = item["local_dictionary_mapped"]
        title = item["local_long_title"]
        require(type(mapped) is bool and ((type(title) is str and bool(title.strip())
                and not any(ord(character) < 32 for character in title)) if mapped else title is None))


def _dictionary_rows():
    return iter_projected_csv(_source_paths()["disease_dictionary"],
        ("icd_code", "icd_version", "long_title"), max_rows=250000)


def current_dictionary(binding: dict) -> dict:
    result = dictionary_projection(_dictionary_rows(), binding)
    validate_dictionary(result, binding)
    return result


def _definitions(dictionary: dict) -> list[dict]:
    return [{"icd_version": item["icd_version"], "icd_code": item["icd_code"],
             "long_title": item["local_long_title"], "category": item["category"],
             "public_reference": item["public_reference"]}
            for item in dictionary["entries"] if item["local_dictionary_mapped"]]


def compute_support(dictionary: dict) -> dict:
    """One full source scan, with no M1 private cohort or outcome access."""
    book = kernel.bind_codebook(_dictionary_rows(), _definitions(dictionary))
    paths = _source_paths()
    admissions = iter_projected_csv(paths["admissions"],
        ("subject_id", "hadm_id", "admittime"), max_rows=m1.LIMITS["admissions"])
    diagnoses = iter_projected_csv(paths["diagnoses"],
        ("subject_id", "hadm_id", "icd_code", "icd_version"),
        max_rows=m1.LIMITS["diagnoses"])
    private = kernel.project_candidates(admissions, diagnoses, book)
    support = private.closed_support()
    kernel.validate_support(support)
    return support


def protocol(binding: dict, receipt_sha256: str) -> dict:
    require(type(receipt_sha256) is str and len(receipt_sha256) == 64)
    return {"schema": "bran-scar-source-d10-protocol-v1",
            "status": "frozen_after_metadata_before_patient_source",
            "m1_binding": binding, "dictionary_receipt_sha256": receipt_sha256,
            "public_codes": [list(item) for item in PUBLIC_CODES],
            "code_sha256": {name: sha(ROOT / name) for name in CODE},
            "contract_sha256": sha(CONTRACT),
            "scope": "source_wide_diagnosis_code_candidates_only",
            "m1_selected_episode_intersection_assessed": False, **FLAGS}


def validate_aggregate(value: object, protocol_sha256: str,
                       dictionary: dict | None = None) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "protocol_sha256", "support", "source_hashes_rechecked",
        "independent_clinical_outcome_assessed", *FLAGS})
    require(value["schema"] == "bran-scar-source-d10-aggregate-v1"
            and value["protocol_sha256"] == protocol_sha256
            and value["source_hashes_rechecked"] is True
            and value["independent_clinical_outcome_assessed"] is False
            and all(value[key] is expected for key, expected in FLAGS.items()))
    kernel.validate_support(value["support"])
    if dictionary is not None:
        expected_assessed = sorted({item["category"] for item in dictionary["entries"]
                                    if item["local_dictionary_mapped"]})
        require(value["support"]["assessed_categories"] == expected_assessed)


def bind_dictionary() -> dict:
    require(not DICTIONARY_RECEIPT.exists() and not DICTIONARY_RECEIPT.is_symlink())
    binding = source_binding(verify_patient_sources=False)
    result = current_dictionary(binding)
    require(source_binding(verify_patient_sources=False) == binding)
    write_json(DICTIONARY_RECEIPT, result)
    return {"status": "dictionary_metadata_ready_for_main_review", **FLAGS}


def run(state: dict, approved_dictionary_sha256: str | None) -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    require(type(approved_dictionary_sha256) is str and len(approved_dictionary_sha256) == 64
            and DICTIONARY_RECEIPT.is_file() and not DICTIONARY_RECEIPT.is_symlink()
            and sha(DICTIONARY_RECEIPT) == approved_dictionary_sha256)
    binding = source_binding()
    dictionary = _read(DICTIONARY_RECEIPT)
    validate_dictionary(dictionary, binding)
    require(dictionary == current_dictionary(binding))
    frozen = protocol(binding, sha(DICTIONARY_RECEIPT))
    OUT.mkdir(mode=0o700)
    state["owned"] = True
    write_json(OUT / "protocol.json", frozen)
    write_json(OUT / "progress.json", {"phase": "source_scan", **FLAGS})
    support = compute_support(dictionary)
    require(source_binding() == binding and dictionary == current_dictionary(binding)
            and protocol(binding, sha(DICTIONARY_RECEIPT)) == frozen)
    aggregate = {"schema": "bran-scar-source-d10-aggregate-v1",
                 "protocol_sha256": sha(OUT / "protocol.json"), "support": support,
                 "source_hashes_rechecked": True,
                 "independent_clinical_outcome_assessed": False, **FLAGS}
    validate_aggregate(aggregate, sha(OUT / "protocol.json"), dictionary)
    write_json(OUT / "aggregate.json", aggregate)
    write_json(OUT / "progress.next.json", {"phase": "completed", **FLAGS})
    os.replace(OUT / "progress.next.json", OUT / "progress.json")
    terminal = {"status": "completed_source_candidates_only",
                "protocol_sha256": sha(OUT / "protocol.json"),
                "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "completed.json", terminal)
    return {"status": terminal["status"], **FLAGS}


def audit(state: dict) -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {item.name for item in OUT.iterdir()} ==
            {"protocol.json", "progress.json", "aggregate.json", "completed.json"})
    state["audit_preflight"] = True
    saved_protocol = _read(OUT / "protocol.json")
    saved_aggregate = _read(OUT / "aggregate.json")
    saved_terminal = _read(OUT / "completed.json")
    require(_read(OUT / "progress.json") == {"phase": "completed", **FLAGS})
    binding = source_binding()
    dictionary = _read(DICTIONARY_RECEIPT)
    validate_dictionary(dictionary, binding)
    require(dictionary == current_dictionary(binding))
    require(saved_protocol == protocol(binding, sha(DICTIONARY_RECEIPT)))
    validate_aggregate(saved_aggregate, sha(OUT / "protocol.json"), dictionary)
    support = compute_support(dictionary)
    require(support == saved_aggregate["support"] and source_binding() == binding
            and dictionary == current_dictionary(binding)
            and saved_protocol == protocol(binding, sha(DICTIONARY_RECEIPT)))
    require(saved_terminal == {"status": "completed_source_candidates_only",
            "protocol_sha256": sha(OUT / "protocol.json"),
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    receipt = {"status": "independent_source_candidate_replay_passed",
               "protocol_sha256": sha(OUT / "protocol.json"),
               "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "audit.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--bind-dictionary", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--audit", action="store_true")
    parser.add_argument("--approved-dictionary-sha256")
    args = parser.parse_args()
    state = {"owned": False, "lock_acquired": False, "audit_preflight": False,
             "phase": "dictionary" if args.bind_dictionary else "audit" if args.audit else "source_scan"}
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state["lock_acquired"] = True
                require(args.run or args.approved_dictionary_sha256 is None)
                result = bind_dictionary() if args.bind_dictionary else audit(state) if args.audit else run(
                    state, args.approved_dictionary_sha256)
        except BaseException as error:
            sites = []
            tb = error.__traceback__
            while tb:
                path = Path(tb.tb_frame.f_code.co_filename)
                if path.parent == ROOT and path.name in CODE:
                    sites.append({"module": path.name, "line": tb.tb_lineno})
                tb = tb.tb_next
            result = {"status": "technical_failure", "phase": state["phase"],
                      "code_sites": sites, **FLAGS}
            if state["owned"] and not (OUT / "completed.json").exists():
                write_json(OUT / "failure.json", result)
            elif (args.audit and state["lock_acquired"] and state["audit_preflight"]
                  and OUT.is_dir() and not OUT.is_symlink()
                  and not (OUT / "audit.json").exists()
                  and not (OUT / "audit_failure.json").exists()):
                write_json(OUT / "audit_failure.json", result)
    print(json.dumps(result, sort_keys=True))
    return 1 if result["status"] == "technical_failure" else 0


if __name__ == "__main__":
    raise SystemExit(main())
