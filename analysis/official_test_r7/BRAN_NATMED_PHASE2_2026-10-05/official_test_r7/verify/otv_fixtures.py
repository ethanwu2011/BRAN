"""Synthetic project trees for the verifier selftest and unit tests.

Every file here is synthetic. Identifiers are invented strings such as
"P0001". No real code, dataset or result is copied.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import otv_registry as R

CONDITION_SOURCES = {
    "hypertension": "mhoccur_hbp", "hyperlipidemia": "mhoccur_clsh", "cancer": "mhoccur_ca",
    "kidney": "mhoccur_rnl", "myocardial_inf": "mhoccur_mi", "stroke": "mhoccur_strk",
    "arthritis": "mhoccur_ra", "osteoporosis": "mhoccur_oa", "heart_failure": "mhoccur_cvdot",
    "chronic_lung": "mhoccur_plm",
}
R7_CODES = ("mh_a1c", "mhoccur_amd", "mhoccur_ca", "mhoccur_circ", "mhoccur_clsh", "mhoccur_cns",
            "mhoccur_cogn", "mhoccur_crt", "mhoccur_cvdot", "mhoccur_ded", "mhoccur_ear", "mhoccur_fall",
            "mhoccur_gi", "mhoccur_glc", "mhoccur_hbp", "mhoccur_lbp", "mhoccur_mi", "mhoccur_oa",
            "mhoccur_obs", "mhoccur_plm", "mhoccur_ra", "mhoccur_rnl", "mhoccur_strk", "mhoccur_ua",
            "mhterm_dm2", "mhterm_predm")
CBC = ("hct", "hemoglobin", "mch", "mchc", "mcv", "plt", "rbc", "rdw", "wbc")
TARGETS = ("mlcs_bilateral_log", "moca_total", "plcs_bilateral_log", "via_m_bilateral", "via_p_bilateral")


def _w(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _j(path: Path, value) -> Path:
    return _w(path, json.dumps(value, indent=1, sort_keys=True))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


PREDECESSOR_DATA = '''
import pandas as pd
from patient_atlas_real_data import _assemble_conditions, _assemble_continuous, _assemble_eye

CONFIRMATORY_SPLITS = ("train", "val", "test")


class ConfirmatoryRawCohort:
    pass


def load_confirmatory_raw_cohort(*, project_root, dataset_root, clinical_project_root):
    participants = pd.read_csv(
        dataset_root / "participants.tsv",
        sep="\\t",
        usecols=("person_id", "clinical_site", "study_group", "age", "study_visit_date", "recommended_split"),
    )
    participants = participants.loc[participants["recommended_split"].isin(CONFIRMATORY_SPLITS)]
    _assemble_continuous(dataset_root=dataset_root, participants=participants)
    _assemble_conditions(dataset_root=dataset_root, participants=participants)
    _assemble_eye(dataset_root=dataset_root, embedding_path=clinical_project_root / "data" / "local_emb" / "aireadi_emb_ours.npy")
    return ConfirmatoryRawCohort()
'''

PREDECESSOR_RUNNER = '''
from patient_atlas_confirmatory_data import load_confirmatory_raw_cohort
from patient_atlas_development_validation import load_confirmatory_index_visit_functional_targets, load_index_visit_functional_targets
from eval_soft_patient_atlas import assert_aggregate_only_payload


def run_confirmatory(**kwargs):
    cohort = load_confirmatory_raw_cohort(**kwargs)
    train = cohort.indices_for_split("train")
    test = cohort.indices_for_split("test")
    load_index_visit_functional_targets()
    load_confirmatory_index_visit_functional_targets()
    assert_aggregate_only_payload({})
'''

PREDECESSOR_DEVELOPMENT = '''
def _load_index_visit_functional_targets(*, allowed_splits):
    source = "confirmatory" if allowed_splits == frozenset(("test",)) else "development"
    return source


def load_index_visit_functional_targets():
    return _load_index_visit_functional_targets(allowed_splits=frozenset(("train", "val")))


def load_confirmatory_index_visit_functional_targets():
    return _load_index_visit_functional_targets(allowed_splits=frozenset(("test",)))
'''

PREDECESSOR_CORE = '''
def evaluate_official_test_frozen_readouts():
    return {}
'''

REAL_DATA = '''
import pandas as pd
ALLOWED_EXPLORATORY_SPLITS = ("train", "val")
STUDY_GROUP_DIABETES = {"healthy": 0.0}


def _assemble_continuous(**kwargs):
    return None


def _assemble_conditions(*, dataset_root, participants):
    unknown = set(participants["study_group"]) - set(STUDY_GROUP_DIABETES)
    index = "diabetes"
    return unknown, index


def _assemble_eye(**kwargs):
    return None


def load_exploratory_raw_cohort(dataset_root):
    participants = pd.read_csv(dataset_root / "participants.tsv", sep="\\t", usecols=("person_id", "recommended_split"))
    return participants.loc[participants["recommended_split"].isin(ALLOWED_EXPLORATORY_SPLITS)]
'''

BRAN_LOADER = '''
from patient_atlas_real_data import load_exploratory_raw_cohort
import bran_fixture_kernel


def load(dataset_root):
    cohort = load_exploratory_raw_cohort(dataset_root)
    if set(cohort["recommended_split"]) - {"train", "val"}:
        raise ValueError("cohort_partition_mismatch")
    return bran_fixture_kernel.fit(cohort)
'''

BRAN_KERNEL = '''
from patient_atlas_raw_audit import map_measurement_features
from patient_atlas_development_validation import load_index_visit_functional_targets


def fit(cohort):
    return len(map_measurement_features(list(cohort), {"a"}))
'''

RAW_AUDIT_TAIL = '''
REQUIRED_SPLITS = ("train", "val", "test")


def map_measurement_features(values, names):
    return [value for value in values if value in names]


def audit_sources(participants):
    splits = set(participants["recommended_split"])
    if splits != set(REQUIRED_SPLITS):
        raise ValueError("splits")
    return len(participants)
'''

HEADER_READER = '''
import csv


def header(dataset_root):
    with open(dataset_root / "participants.tsv", newline="") as handle:
        return next(csv.reader([handle.readline()], delimiter="\\t"))
'''

NO_SPLIT_READER = '''
import pandas as pd


def ages(dataset_root):
    return pd.read_csv(dataset_root / "participants.tsv", sep="\\t", usecols=("person_id", "age"))
'''

LEAKS = ("symbol", "split_call", "reader", "audit_use", "private_loader", "receipt", "identity", "code",
         "no_split_reader", "adjudicated_changed", "receipt_code", "receipt_unparseable", "extraction_unreadable",
         "tower_manifest_unknown")

LANE_RUN = '''
import importlib
PROJECT_MODULES = ("bran_fixture_kernel",)


def main():
    return [importlib.import_module(name) for name in PROJECT_MODULES]
'''


def build(base: Path, *, leak: str | None = None, dataless_note: bool = False) -> R.Config:
    """Write a complete synthetic project under base and return its Config.

    leak names an optional defect to plant.
      symbol      a BRAN module imports load_confirmatory_raw_cohort
      split_call  a BRAN module calls indices_for_split("test")
      reader      a BRAN module reads recommended_split and keeps the test split
      audit_use   a BRAN module imports a split-touching function of a test-capable audit
      private_loader  a BRAN module imports the split-parameter loader and asks for the test split
      receipt     a sealed BRAN run record has official_test_loaded true
      identity    participants.tsv no longer matches the R7 development digest
      code        the predecessor code differs from the scored run
      no_split_reader       a BRAN module reads participants.tsv without the split column and is not adjudicated
      adjudicated_changed   an adjudicated participants reader was edited after adjudication
      receipt_code          a file recorded in a required run record changed after the run
      receipt_unparseable   a non-required sealed run record cannot be parsed
      extraction_unreadable a retinal extraction protocol cannot be parsed
      tower_manifest_unknown the tower record does not say whether a per-file manifest exists
    """
    root = base / "Foresight"
    dataset = base / "dataset"
    root.mkdir(parents=True)
    # Predecessor code and its recorded digests.
    files = {
        "patient_atlas_confirmatory_data.py": PREDECESSOR_DATA,
        "run_patient_atlas_confirmatory.py": PREDECESSOR_RUNNER,
        "patient_atlas_development_validation.py": PREDECESSOR_DEVELOPMENT,
        "patient_atlas_confirmatory.py": PREDECESSOR_CORE,
    }
    for name, text in files.items():
        _w(root / name, text)
    recorded = {name: _sha(root / name) for name in files}
    if leak == "code":
        _w(root / "patient_atlas_confirmatory.py", PREDECESSOR_CORE + "\n# edited after the run\n")
    _w(root / "patient_atlas_real_data.py", REAL_DATA)
    _w(root / "eval_soft_patient_atlas.py", "def assert_aggregate_only_payload(value):\n    return value\n")
    _w(root / "patient_atlas_raw_audit.py", f"CONDITION_SOURCES = {CONDITION_SOURCES!r}\n" + RAW_AUDIT_TAIL)
    _w(root / "bran_clinical_semantics_v1.py", f"CBC_FIELDS = {CBC!r}\n")
    names = {code: code.replace("_", " ") for code in R7_CODES}
    _w(root / "bran_r7_modality_atlas_a3.py", f"NAMES = {names!r}\n")
    continuous = list(CBC) + [f"lab_{i}" for i in range(48 - len(CBC))]
    binary = list(CONDITION_SOURCES) + ["diabetes"]
    features = ([{"index": i, "name": n, "type": "continuous"} for i, n in enumerate(continuous)]
                + [{"index": 48 + i, "name": n, "type": "binary"} for i, n in enumerate(binary)])
    _j(root / R.FEATURE_REGISTRY, {"features": features})
    mask = [True] * 59
    for index in (8, 9, 20, 35, 36):
        mask[index] = False
    _j(root / R.CONTINUOUS_VALIDITY_POLICY, {"policy_eligible_mask": mask})
    _j(root / R.TARGET_MANIFEST, {"targets": [{"id": t, "columns": [f"fun_{t}"]} for t in TARGETS]})
    _j(root / R.CONFIRMATORY_FUNCTIONAL_POLICY, {"authorized_split": "test", "status": "frozen_before_official_test_access"})
    _j(root / R.CONFIRMATORY_FREEZE, {"status": "frozen_before_official_test_access",
                                      "freeze_state": {"official_test_accessed": False},
                                      "readouts": {"new_readout_selection_during_test_run": False}})
    arm = {"per_target_normalized_loss": {t: 1.0 for t in TARGETS}, "confidence_interval": [0.9, 1.1],
           "family_balanced_normalized_loss": 1.0}
    _j(root / R.OT_RESULT_NAME, {
        "acceptance": {"both_beats_each_single_modality_with_holm_fwer_0_05": False},
        "arm_results": {"both": arm, "eye_only": arm, "blood_only": arm},
        "primary_contrasts": {"blood_minus_both": {"loss_difference": 0.05}},
        "code_sha256": recorded, "official_test_accessed": True, "readout_selection_used_test": False,
        "representation_refit_for_test": False, "patient_rows_emitted": False, "patient_identifiers_emitted": False,
        "patient_vectors_emitted": False, "per_patient_predictions_emitted": False,
        "same_complete_case_patients_all_arms": True, "scope": "fixture", "schema_version": "fixture",
        "test_patient_count": 61, "outer_train_patient_count": 300,
        "target_test_counts": {t: 50 for t in TARGETS}, "target_outer_train_counts": {t: 250 for t in TARGETS},
    })
    # Dataset and identity pins.
    rows = ["person_id\trecommended_split"]
    dev_ids = []
    for i in range(1, 81):
        split = "test" if i % 5 == 0 else ("val" if i % 7 == 0 else "train")
        rows.append(f"P{i:04d}\t{split}")
        if split != "test":
            dev_ids.append(f"P{i:04d}")
    expected_people = len(dev_ids)
    digest = _digest_json(dev_ids)
    if leak == "identity":
        # One official test person is relabeled as training after the R7
        # selection digest was recorded, so the digest no longer matches.
        rows[-1] = "P0080\ttrain"
    participants = _w(dataset / "participants.tsv", "\n".join(rows) + "\n")
    participants_sha = _sha(participants)
    selection = _j(root / R.SELECTION_PROTOCOL, {"selection": {"people": expected_people,
                                                               "patient_order_sha256": digest},
                                                 "flags": {"official_test_images_encoded": False}})
    _w(root / R.PAIRED_SOURCE_MODULE, f"PROTOCOL_SHA256 = {_sha(selection)!r}\n")
    _w(root / R.DATASET_MODULE, f"from pathlib import Path\nDATASET = Path({str(dataset)!r})\n")
    _w(root / R.SUPPORT_MATERIALIZER_MODULE,
       "from types import MappingProxyType\n"
       f"CANONICAL_DATASET_SOURCES = MappingProxyType({{'participants_tsv': {{'path': 'participants.tsv', 'sha256': {participants_sha!r}}}}})\n")
    _j(root / R.SOURCE_POLICY, {"scope": "exploratory_train_validation_only",
                                "source_hashes": {"participants_tsv": participants_sha}})
    _j(root / R.NAMED_FM_PROTOCOL, {"data_roots": {"dataset_root": str(dataset)}, "scope": {"official_test_loaded": False}})
    provenance = {"source_counts": {"brset": 10, "odir": 5}, "ai_readi_source_tag_count": 0,
                  "per_file_identity_manifest_available": False}
    if leak == "tower_manifest_unknown":
        del provenance["per_file_identity_manifest_available"]
    _j(root / R.EYE_TOWER_CONTRACT, {"source_cache_provenance": provenance,
                                     "use_policy": {"frozen": True, "paired_ai_readi_images_used_for_adaptation": 0}})
    for name in R.RETINAL_EXTRACTION_PROTOCOLS:
        if not (root / name).exists():
            _j(root / name, {"flags": {"official_test_images_encoded": False}})
    if leak == "extraction_unreadable":
        _w(root / R.RETINAL_EXTRACTION_PROTOCOLS[1], "{not json")
    # BRAN code and analysis folders.
    _w(root / "run_bran_fixture_fit.py", BRAN_LOADER)
    _w(root / "bran_fixture_kernel.py", BRAN_KERNEL)
    header_reader = _w(root / "bran_fixture_header.py", HEADER_READER)
    adjudicated = {"bran_fixture_header.py": {"sha256": _sha(header_reader),
                                              "reason": "reads one header line and never parses a record"}}
    if leak == "adjudicated_changed":
        _w(header_reader, HEADER_READER + "\n# edited after adjudication\n")
    if leak == "no_split_reader":
        _w(root / "bran_fixture_ages.py", NO_SPLIT_READER)
    # Code recorded by run records. A record in an analysis folder names that folder's files relative to its
    # parent and root files with the project/ prefix, and one record nests its maps one level.
    lane_code = _w(root / R.LANE_PARENTS[0] / "tuned_benchmark" / "tb_fixture.py", "VALUE = 1\n")
    root_code = {"run_bran_fixture_fit.py": _sha(root / "run_bran_fixture_fit.py"),
                 "bran_fixture_kernel.py": _sha(root / "bran_fixture_kernel.py")}
    code_maps = {
        R.REQUIRED_MANIFESTS[0]: {"code_sha256": root_code},
        "BRAN_OVERNIGHT_2026-10-01/tuned_benchmark/runs/execute_attempt1/protocol.json": {"code_sha256": {
            "tuned_benchmark/tb_fixture.py": _sha(lane_code),
            "project/bran_fixture_kernel.py": root_code["bran_fixture_kernel.py"]}},
        "BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/EXECUTE_ATTEMPT1/protocol.json": {"binding": {"code_sha256": {
            "own": {"tb_fixture.py": _sha(lane_code)}, "reused": root_code}}},
    }
    _w(root / "test_run_bran_fixture_fit.py", "from patient_atlas_confirmatory_data import load_confirmatory_raw_cohort\n")
    lane_parent = root / R.LANE_PARENTS[0]
    lane = lane_parent / "fixture_lane"
    _w(lane / "run.py", LANE_RUN)
    if leak == "symbol":
        _w(root / "bran_fixture_leak.py",
           "from patient_atlas_confirmatory_data import load_confirmatory_raw_cohort\n\n"
           "def go(**kwargs):\n    return load_confirmatory_raw_cohort(**kwargs)\n")
    if leak == "split_call":
        _w(lane / "leak.py", "def go(cohort):\n    return cohort.indices_for_split('test')\n")
    if leak == "private_loader":
        _w(root / "bran_fixture_private.py",
           "from patient_atlas_development_validation import _load_index_visit_functional_targets\n\n"
           "def go():\n    return _load_index_visit_functional_targets(allowed_splits=frozenset(('test',)))\n")
    if leak == "audit_use":
        _w(root / "bran_fixture_audit.py",
           "from patient_atlas_raw_audit import audit_sources\n\n"
           "def go(frame):\n    return audit_sources(frame)\n")
    if leak == "reader":
        _w(root / "bran_fixture_reader.py",
           "import pandas as pd\n\n"
           "def go(path):\n    frame = pd.read_csv(path, usecols=('person_id', 'recommended_split'))\n"
           "    return frame.loc[frame['recommended_split'].isin(('train', 'val', 'test'))]\n")
    # Sealed run records.
    for name in R.REQUIRED_MANIFESTS:
        target = root / name
        if target.exists():
            continue
        _j(target, {"status": "completed", "official_test_used": False, "scope": {"patient_count": 1928},
                    **code_maps.get(name, {})})
    # The EBC analysis keeps its own files next to its run folder.
    _w(root / R.LANE_PARENTS[0] / "eye_blood_completion" / "tb_fixture.py", "VALUE = 1\n")
    if leak == "receipt_code":
        _w(lane_code, "VALUE = 2\n")
    if leak == "receipt_unparseable":
        _w(root / "BRAN_R7_FIXTURE_BROKEN" / "aggregate.json", "{not json")
    if leak == "receipt":
        _j(root / "BRAN_R7_FIXTURE_ATTEMPT1" / "aggregate.json", {"official_test_loaded": True})
    _j(root / "BRAN_R7_FIXTURE_HISTORY" / "aggregate.json", {"predecessor_official_test_accessed": True})
    return R.Config(root=root, lane_dirs=(lane,), runs=base / "runs", lock_path=base / "lock",
                    identity_check=True, label="synthetic", expected_development_people=expected_people,
                    adjudicated_no_split_readers=adjudicated)
