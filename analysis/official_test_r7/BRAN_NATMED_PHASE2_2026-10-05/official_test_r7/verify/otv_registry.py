"""Fixed registry for the official-test exclusion verifier.

Every path, symbol and token the verifier relies on is declared here, before
any computation. This module opens no participant file.

The verifier separates two questions.

1. Whether any BRAN run (the R7 lineage and every analysis built on it) ever
   decoded or scored the 26 condition labels or the nine blood counts of the
   AI-READI official test people, or let them into any fold, fit or selection.
2. Exactly what the predecessor confirmatory run of 26 August 2026 read for
   those people. The manuscript calls this run the predecessor model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path("$BRAN_WORKSPACE")
LANE = ROOT / "BRAN_NATMED_PHASE2_2026-10-05" / "official_test_r7"
VERIFY_DIR = LANE / "verify"
RUNS = VERIFY_DIR / "runs"
LOCK_PATH = Path("/private/tmp/bran_retinal_extraction_v1.lock")

SCHEMA_PROTOCOL = "bran-official-test-exclusion-verify-protocol-v2"
SCHEMA_AGGREGATE = "bran-official-test-exclusion-verify-aggregate-v2"
OUTPUT_FILES = ("protocol.json", "aggregate.json", "report.md")
COUNT_FLOOR = 20


class VerifierContractError(ValueError):
    """Raised when a verifier check fails. The message is a fixed code with no data."""

# The official-test result written by the predecessor run. Only the three
# result blocks are read as results. The provenance keys below are read as
# access-log evidence. target_test_counts is read for its key names only.
OT_RESULT_NAME = "PATIENT_ATLAS_OFFICIAL_TEST_RESULT_V1.json"
OT_RESULT_BLOCKS = ("acceptance", "arm_results", "primary_contrasts")
OT_BOOLEAN_KEYS = (
    "official_test_accessed", "readout_selection_used_test", "representation_refit_for_test",
    "patient_rows_emitted", "patient_identifiers_emitted", "patient_vectors_emitted",
    "per_patient_predictions_emitted", "same_complete_case_patients_all_arms",
)
OT_STRING_KEYS = ("scope", "schema_version", "run_schema_version", "confirmatory_freeze_sha256",
                  "confirmatory_functional_policy_sha256", "target_manifest_sha256", "source_policy_sha256",
                  "preprocessor_bundle_sha256", "vector_schema_sha256")
OT_COUNT_KEYS = ("test_patient_count", "outer_train_patient_count", "complete_case_test_count",
                 "complete_case_outer_train_count")
OT_KEY_NAME_ONLY = ("target_test_counts", "target_outer_train_counts")

# Code that produced the official-test result, as listed in its code_sha256 block.
PREDECESSOR_CODE = ("patient_atlas_confirmatory.py", "patient_atlas_confirmatory_data.py",
                    "patient_atlas_development_validation.py", "run_patient_atlas_confirmatory.py")
PREDECESSOR_LOADER_MODULE = "patient_atlas_confirmatory_data.py"
PREDECESSOR_LOADER_FUNCTION = "load_confirmatory_raw_cohort"
PREDECESSOR_RUNNER_FUNCTION = "run_confirmatory"
REAL_DATA_MODULE = "patient_atlas_real_data.py"
RAW_AUDIT_MODULE = "patient_atlas_raw_audit.py"
FEATURE_REGISTRY = "PATIENT_ATLAS_FEATURE_REGISTRY.json"
TARGET_MANIFEST = "PATIENT_ATLAS_TARGET_MANIFEST.json"
CONFIRMATORY_FREEZE = "PATIENT_ATLAS_CONFIRMATORY_READOUT_FREEZE_V1.json"
CONFIRMATORY_FUNCTIONAL_POLICY = "PATIENT_ATLAS_CONFIRMATORY_FUNCTIONAL_SOURCE_POLICY_V1.json"
CONTINUOUS_VALIDITY_POLICY = "PATIENT_ATLAS_CONTINUOUS_VALIDITY_POLICY_V1.json"
SOURCE_POLICY = "PATIENT_ATLAS_SOURCE_POLICY.json"
ASSEMBLY_CALLS = ("_assemble_continuous", "_assemble_conditions", "_assemble_eye")

# R7 endpoint and blood-count definitions, read from sealed code by AST.
R7_ENDPOINT_MODULE = "bran_r7_modality_atlas_a3.py"
R7_ENDPOINT_SYMBOL = "NAMES"
CBC_MODULE = "bran_clinical_semantics_v1.py"
CBC_SYMBOL = "CBC_FIELDS"

# Symbols whose use allows the official test split. A reference to any of
# them outside the predecessor code is a hit and the verdict fails.
TEST_CAPABLE_SYMBOLS = frozenset({
    "load_confirmatory_raw_cohort", "load_confirmatory_index_visit_functional_targets",
    "_load_confirmatory_functional_source_policy", "run_confirmatory",
    "evaluate_official_test_frozen_readouts", "ConfirmatoryRawCohort", "CONFIRMATORY_SPLITS",
})
TEST_CAPABLE_MODULES = frozenset({"patient_atlas_confirmatory_data", "patient_atlas_confirmatory",
                                  "run_patient_atlas_confirmatory"})
# A private helper that takes allowed_splits. A call that passes a test split is a hit.
SPLIT_PARAMETER_FUNCTIONS = frozenset({"_load_index_visit_functional_targets", "indices_for_split"})
OFFICIAL_SPLIT_TOKENS = frozenset({"test", "official_test", "official-test", "holdout"})
TRAIN_VAL_SETS = (frozenset({"train", "val"}), frozenset({"train", "val", "validation"}))
GUARD_NAMES = frozenset({"ALLOWED_EXPLORATORY_SPLITS", "OfficialTestRefusal", "_normalize_split",
                         "_OFFICIAL_SPLITS", "_ALLOWED_SPLITS", "validate_development_partitions"})
GUARD_TEXT_FRAGMENTS = ("official-test", "official test", "official_test", "cohort_partition_mismatch",
                        "refuses", "train/validation only", "train/val")
AIREADI_PARTICIPANT_MARKERS = ("recommended_split", "participants.tsv")
CONFIRMATORY_PREFLIGHT = ("PreflightStage", "CONFIRMATORY")
OT_JSON_TOKEN = OT_RESULT_NAME

# Top-level entry files of the BRAN code base. Their import closure, plus the
# analysis folders below, is the BRAN code closure.
ENTRY_PREFIXES = ("run_bran_", "bran_", "audit_bran_", "build_bran_", "check_bran_", "qa_bran_",
                  "diagnose_bran_", "close_bran_", "authenticate_bran_")
LANE_PARENTS = ("BRAN_OVERNIGHT_2026-10-01", "BRAN_NATMED_PUSH_2026-10-02")
LANE_NAMES = {
    "BRAN_OVERNIGHT_2026-10-01": ("eye_blood_completion", "missingness_baselines", "discovery_recovery_deficit",
                                  "tuned_benchmark", "undiagnosed_detection", "knhanes_modalities",
                                  "discovery_retina_taught_axis", "knhanes_2024_external", "native_vs_fm"),
    "BRAN_NATMED_PUSH_2026-10-02": ("eye_loss_diagnostic", "fig4_low_hb_clinical_use", "fig6_discovery_expansion",
                                    "r8_retinal_route", "subgroup_discovery"),
}
LANE_SUBFOLDERS = ("tests", "fixtures", "phenoage_amendment1")

# Sealed run records read for access-log evidence. Only aggregate JSON
# records are read, never anything under a private folder.
MANIFEST_DIR_PREFIXES = ("BRAN_ROBUST_CLINICAL_R7_", "BRAN_R7_", "BRAN_NAMED_FM_", "BRAN_RETINAL_",
                         "BRAN_MULTISOURCE_", "BRAN_V5_", "BRAN_SCREENING_JOINT", "BRAN_JOINT_LAB",
                         "BRAN_INFORMATION_MATCHED", "BRAN_ANCHOR", "BRAN_EXTERNAL_CBC", "BRAN_OBSERVED_CBC",
                         "BRAN_RAW_TEACHER", "BRAN_NATIVE_SCREENING", "BRAN_OVERNIGHT_DIAGNOSTIC")
MANIFEST_FILE_NAMES = frozenset({"protocol.json", "aggregate.json", "completed.json", "results.json",
                                 "manifest.json", "audit.json", "failure.json"})
MANIFEST_NAME_TOKENS = ("PROTOCOL", "AGGREGATE", "REPLAY", "RECEIPT", "RESULT")
MANIFEST_MAX_BYTES = 8 * 1024 * 1024
MANIFEST_EXCLUDED_PARTS = ("private", "inventory", "features", "cache")
REQUIRED_MANIFESTS = (
    "BRAN_ROBUST_CLINICAL_R7_FIT_ATTEMPT1/protocol.json",
    "BRAN_R7_MODALITY_ATLAS_A3_ATTEMPT1/protocol.json",
    "BRAN_R7_INFORMATION_MATCHED_F1_ATTEMPT2/protocol.json",
    "BRAN_R7_COMPLETION_UTILITY_U2_ATTEMPT1/protocol.json",
    "BRAN_NAMED_FM_PROTOCOL_V1_ATTEMPT2.json",
    "BRAN_RETINAL_EXTRACTION_PROTOCOL_V1.json",
    "BRAN_RETINAL_EXTRACTION_PROTOCOL_V2.json",
    "BRAN_RETINAL_EXTRACTION_PROTOCOL_V3.json",
    "BRAN_OVERNIGHT_2026-10-01/tuned_benchmark/runs/execute_attempt1/protocol.json",
    "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/protocol.json",
    "BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/EXECUTE_ATTEMPT1/protocol.json",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/EXECUTE_ATTEMPT3/protocol.json",
)
# Every code_sha256 map inside a required run record, at any depth, names files
# by a path relative to the project root, the record's analysis folder or that
# folder's parent. A "project/" prefix names the project root. A nested map, such
# as {"own": {...}, "reused": {...}}, is followed one level. Every entry must
# resolve to a readable file whose current SHA-256 equals the recorded one.
RECEIPT_CODE_KEY = "code_sha256"
RECEIPT_CODE_ROOT_PREFIX = "project/"

# Closure modules that name participants.tsv and call a tabular reader but never
# name recommended_split. Each was read and adjudicated, and is pinned by its
# SHA-256, so any later edit fails the verdict until it is adjudicated again.
# Any other such module fails the verdict.
ADJUDICATED_NO_SPLIT_READERS = {
    "bran_clinical_utility_schema_v1.py": {
        "sha256": "f7dd66e4b17638572bda2f30ca6f9d2dc46d0f55bf49c26c9eed407786ab782a",
        "reason": "inspect_header reads one bounded header line of participants.tsv and never parses a record"},
    "run_bran_cesd_source_cd1.py": {
        "sha256": "bfde90e9f4d00053d2df0c574424b72a61886ef10e62cfbaa669685fcc0e1855",
        "reason": "participants rows are read only through bran_community_function_support_v1.index_visits, which "
                  "keeps train and validation rows and requires them to equal the development context identities "
                  "from bran_disease_structure_experiment_v1._context"},
    "run_bran_cesd_source_cd1_v2.py": {
        "sha256": "18f32fe8f0b8b54c0900a36c8d0d00abdacb2938fb703a06a48dde6c9cda8166",
        "reason": "the attempt 2 copy of run_bran_cesd_source_cd1.py with the same index_visits call and the same "
                  "development context identities"},
    "run_bran_cgm_visit_source_d30.py": {
        "sha256": "3ed78fac5dced448a291cd02e289805abd30b796e4e738cba07b87beef59550f",
        "reason": "_clinical_projection keeps only participants rows whose person_id is among the development "
                  "context identities returned by the D17 runner, and requires that set to be complete, before any "
                  "array is built"},
}

# Facts the verifier records as named exceptions rather than as verified. A
# passed verdict carries them, and the scoring runner requires a listed
# acknowledgement for each one before the official test is touched.
TOWER_EXCEPTION = "retinal_tower_exclusion_by_source_tag_only"
NAMED_EXCEPTIONS = {
    TOWER_EXCEPTION: "the adapted retinal tower contract records no per-file identity manifest, so its exclusion "
                     "of AI-READI rests on source tags only, and the tower embedded every AI-READI photograph, "
                     "official test photographs included, at inference",
}

# A key whose lower-cased name contains "official" or "test" together with one
# of these verbs records an access. A True value in a BRAN run record is a violation.
ACCESS_VERBS = ("accessed", "loaded", "used", "encoded", "scored", "included", "decoded", "allowed", "read")
TEST_KEY_TOKENS = ("official", "test_split", "official_test", "holdout")

# Identity check. The sealed paired source pins the retinal extraction
# protocol whose selection block holds the digest of the ordered AI-READI
# development identities used by every R7 fit.
PAIRED_SOURCE_MODULE = "bran_multisource_paired_source_v1.py"
PAIRED_SOURCE_PIN_SYMBOL = "PROTOCOL_SHA256"
SELECTION_PROTOCOL = "BRAN_RETINAL_EXTRACTION_PROTOCOL_V3.json"
DATASET_MODULE = "run_bran_retinal_extraction_v1.py"
DATASET_SYMBOL = "DATASET"
SUPPORT_MATERIALIZER_MODULE = "patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer.py"
SUPPORT_SOURCES_SYMBOL = "CANONICAL_DATASET_SOURCES"
NAMED_FM_PROTOCOL = "BRAN_NAMED_FM_PROTOCOL_V1_ATTEMPT2.json"
EXPECTED_DEVELOPMENT_PEOPLE = 1928

# Retinal tower provenance.
EYE_TOWER_CONTRACT = "EXTERNAL_EYE_TOWER_CONTRACT.json"
RETINAL_EXTRACTION_PROTOCOLS = ("BRAN_RETINAL_EXTRACTION_PROTOCOL_V1.json", "BRAN_RETINAL_EXTRACTION_PROTOCOL_V2.json",
                                "BRAN_RETINAL_EXTRACTION_PROTOCOL_V3.json")

# macOS marks iCloud-evicted files with this st_flags bit. Reading such a file
# would trigger a download, so the verifier does not read it and treats it as
# unverifiable.
SF_DATALESS = 0x40000000


@dataclass(frozen=True)
class Config:
    """Every location the verifier reads. Tests build a synthetic one."""

    root: Path
    lane_dirs: tuple = field(default_factory=tuple)
    runs: Path = RUNS
    lock_path: Path = LOCK_PATH
    identity_check: bool = True
    dataset_root_override: Path | None = None
    label: str = "real"
    expected_development_people: int = EXPECTED_DEVELOPMENT_PEOPLE
    adjudicated_no_split_readers: dict = field(default_factory=dict)
    lane_parents: tuple = LANE_PARENTS

    def path(self, name: str) -> Path:
        return self.root / name


def real_lane_dirs(root: Path = ROOT) -> tuple:
    out = []
    for parent, names in LANE_NAMES.items():
        for name in names:
            out.append(root / parent / name)
    return tuple(out)


def real_config(identity_check: bool = True) -> Config:
    return Config(root=ROOT, lane_dirs=real_lane_dirs(ROOT), runs=RUNS, lock_path=LOCK_PATH,
                  identity_check=identity_check, label="real",
                  adjudicated_no_split_readers=dict(ADJUDICATED_NO_SPLIT_READERS))
