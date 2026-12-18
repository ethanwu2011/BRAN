"""Source check for the recorded CES-D-10 depression score in AI-READI (CD1).

Checks the source file hashes, the local CES-D metadata and the public REDCap and OMOP
mapping files, then reads the observation table twice with the CD1 parser and requires
identical arrays. The arrays are saved to a private folder, and support flags are
written for all participants and for each eligible disease cohort. No model is fitted.

    python run_bran_cesd_source_cd1_v2.py
    python run_bran_cesd_source_cd1_v2.py --audit
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

import bran_cesd_source_cd1 as source
import bran_community_function_support_v1 as visit_kernel
import run_bran_community_function_support_v3 as cohort_support
from bran_disease_structure_experiment_v1 import _context
from patient_atlas_v6_2_expanded_endpoint_evaluation import EXPECTED_ELIGIBLE_SOURCE_CODES
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "BRAN_INDEPENDENT_PHENOTYPE_PREFLIGHT_PROTOCOL_V1.json"
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/CD1_SOURCE_SPECIFICATION.txt"
CD0 = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/CESD_LOCAL_METADATA_CD0_ATTEMPT2.json"
MAPPING_RECEIPT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/CESD10_MAPPING_RECEIPT.json"
MAPPING_DIR = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/public_cesd_mapping"
OUT = ROOT / "BRAN_CESD_SOURCE_CD1_ATTEMPT2"
PRIVATE = ROOT / "private_artifacts/bran_cesd_source_cd1_attempt2"
REPLAY = ROOT / "BRAN_CESD_SOURCE_CD1_ATTEMPT2_REPLAY.json"
SOURCE_PIN = "58d742a4c00219efce99b03f4ae8c64223afbe355ca4e0d0448274870d06e179"
DESCRIPTION_PIN = "adda335b85853cb91aa49f4830d18cb0da6466c7eafeb9550c79dd71972e43fb"
OBSERVATION_PIN = "4f85df31a90e830108b36191681ed96ca78cc534aae11c38caa01306c0a0f062"
MAPPING_COMMIT = "3a47c45be2af0529a1c6ac65cbe6c63e2d26b89f"
MAPPING_BYTES = {
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/public_cesd_mapping/REDCap_Data_Dictionary_and_OMOP_Mappings.csv":
        "04f677cb5eab5339bad1109a278df9927a2ddfbe6ce41d4032ee31cd1bf87547",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/public_cesd_mapping/AIREADiPilot_OpenSource_PilotDataDictionary_2024Apr15.csv":
        "151e41fa7348c54dd830de37f65ef8e42dad418f38467469b197c3c98a5478ab",
}
COHORTS = ("overall", *tuple(EXPECTED_ELIGIBLE_SOURCE_CODES))
CODE = (
    "bran_cesd_source_cd1.py",
    "test_bran_cesd_source_cd1.py",
    "qualify_bran_cesd_metadata_cd0_v2.py",
    "test_qualify_bran_cesd_metadata_cd0_v2.py",
    "run_bran_cesd_source_cd1.py",
    "run_bran_cesd_source_cd1_v2.py",
    "test_run_bran_cesd_source_cd1_v2.py",
    "run_bran_cesd_source_cd1_attempt2.sh",
    "test_run_bran_cesd_source_cd1.py",
    "run_bran_cesd_source_cd1_attempt1.sh",
)
DEPENDENCY_CODE = (
    "bran_community_function_support_v1.py",
    "run_bran_community_function_support_v3.py",
    "bran_disease_structure_experiment_v1.py",
    "patient_atlas_v6_2_expanded_endpoint_evaluation.py",
)
LEGACY_CD0_CODE = "qualify_bran_cesd_metadata_cd0.py"
LEGACY_CD0_FAILURE = "BRAN_CLINICAL_DISCOVERY_2026-09-30/CD0_ATTEMPT1_TECHNICAL_FAILURE.txt"
FLAGS = {
    "patient_level_output_emitted": False,
    "small_cells_emitted": False,
    "models_fitted": 0,
    "performance_inspected": False,
    "study_admitted": False,
}
PHASES = ("authentication", "canonical_context", "index_visits", "source_projection",
          "private_write", "post_authentication", "completed")
ERROR = "cesd_source_cd1_runner_failed"


def require(value: Any) -> None:
    if not value:
        raise ValueError(ERROR) from None


def sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 10_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def _hex(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_cd0(root: Path) -> str:
    try:
        import qualify_bran_cesd_metadata_cd0_v2 as checker
    except Exception:
        raise ValueError(ERROR) from None
    receipt_path = root / CD0.relative_to(ROOT)
    receipt = read(receipt_path)
    require(receipt.get("schema") == "bran-cesd-header-only-receipt-v2")
    require(receipt.get("source_protocol_sha256") == SOURCE_PIN)
    require(receipt.get("dataset_description_sha256") == DESCRIPTION_PIN)
    require(receipt.get("observation_csv_sha256") == OBSERVATION_PIN)
    require(receipt.get("source_relative_path") == "clinical_data/observation.csv")
    require(receipt.get("required_header_complete") is True)
    require(receipt.get("person_id_present") is True)
    require(receipt.get("observation_concept_id_present") is True)
    require(receipt.get("source_rows_parsed") is False)
    require(receipt.get("study_admitted") is False)
    require(receipt.get("patient_level_output_emitted") is False)
    require(receipt.get("code_sha256") == sha(root / "qualify_bran_cesd_metadata_cd0_v2.py"))
    require(receipt.get("predecessor_code_sha256") == sha(root / "qualify_bran_cesd_metadata_cd0.py"))
    require(getattr(checker, "SOURCE_RELATIVE_PATH", None) == "clinical_data/observation.csv")
    return sha(receipt_path)


def _validate_public_mapping(root: Path) -> tuple[str, dict[str, str]]:
    receipt_path = root / MAPPING_RECEIPT.relative_to(ROOT)
    receipt = read(receipt_path)
    require(receipt.get("schema_version") == "bran-cesd10-mapping-receipt-v1")
    require(receipt.get("public_commit") == MAPPING_COMMIT)
    require(receipt.get("metadata_only") is True and receipt.get("patient_rows_read") is False)
    require(receipt.get("performance_inspected") is False)
    require(receipt.get("item_answer_rows", {}).get("scored_target_concept_ids_by_value") == {
        "0": "2005200141", "1": "2005200142", "2": "2005200143", "3": "2005200144"})
    require(receipt.get("total_row", {}).get("target_concept_id") == "1761347")
    require(receipt.get("no_response_row", {}).get("source_code") == "ces_nd")
    hashes = {}
    for relative, expected in MAPPING_BYTES.items():
        path = root / relative
        require(path.parent == root / MAPPING_DIR.relative_to(ROOT) and sha(path) == expected)
        hashes[relative] = expected
    listed = {item.get("local_path"): item.get("sha256") for item in receipt.get("public_files", [])
              if type(item) is dict}
    require(all(listed.get(relative) == expected for relative, expected in MAPPING_BYTES.items()))
    return sha(receipt_path), hashes


def _code_hashes(root: Path) -> dict[str, str]:
    result = {}
    for name in CODE:
        path = root / name
        require(path.parent == root and not path.is_symlink())
        result[name] = sha(path)
    return result


def validate_fold_hashes(fold_hashes):
    require(type(fold_hashes) is dict and set(fold_hashes) == {"outer", "inner"})
    require(_hex(fold_hashes["outer"]) and type(fold_hashes["inner"]) is list
            and len(fold_hashes["inner"]) == 5 and all(_hex(v) for v in fold_hashes["inner"]))


def authenticate(root: Path = ROOT) -> dict[str, Any]:
    """Check the source, metadata, mapping and code hashes and return the binding."""
    source_path = root / SOURCE.relative_to(ROOT)
    spec_path = root / SPEC.relative_to(ROOT)
    require(sha(source_path) == SOURCE_PIN)
    protocol = read(source_path)
    for name, expected in protocol.get("expected_hashes", {}).items():
        path = root / name
        require(path.parent == root and sha(path) == expected)
    dataset_root = Path(protocol["data_roots"]["dataset_root"])
    canonical = protocol["authentication"]["canonical_source_hashes"]
    require(canonical["observation_csv"] == OBSERVATION_PIN)
    paths = {
        "participants": dataset_root / "participants.tsv",
        "visits": dataset_root / "clinical_data/visit_occurrence.csv",
        "observation": dataset_root / "clinical_data/observation.csv",
    }
    source_sha256 = {
        "participants_tsv": canonical["participants_tsv"],
        "visit_occurrence_csv": canonical["visit_occurrence_csv"],
        "observation_csv": canonical["observation_csv"],
    }
    require(sha(dataset_root / "dataset_description.json") == DESCRIPTION_PIN)
    require(all(sha(paths[name]) == expected for name, expected in {
        "participants": source_sha256["participants_tsv"],
        "visits": source_sha256["visit_occurrence_csv"],
        "observation": OBSERVATION_PIN,
    }.items()))
    cd0_sha256 = _validate_cd0(root)
    mapping_receipt_sha256, mapping_sha256 = _validate_public_mapping(root)
    code_sha256 = _code_hashes(root)
    dependency_code_sha256 = {
        name: sha(root / name) for name in DEPENDENCY_CODE
    }
    original_cd0_code_sha256 = sha(root / LEGACY_CD0_CODE)
    original_cd0_failure_sha256 = sha(root / LEGACY_CD0_FAILURE)
    spec_sha256 = sha(spec_path)
    fold_hashes = {
        "outer": protocol["authentication"]["outer_fold_sha256"],
        "inner": protocol["authentication"]["inner_fold_sha256"],
    }
    validate_fold_hashes(fold_hashes)
    return {
        "source_protocol": protocol,
        "paths": paths,
        "source_sha256": source_sha256,
        "dataset_description_sha256": DESCRIPTION_PIN,
        "source_protocol_sha256": SOURCE_PIN,
        "fold_hashes": fold_hashes,
        "cd0_receipt_sha256": cd0_sha256,
        "mapping_receipt_sha256": mapping_receipt_sha256,
        "public_mapping_sha256": mapping_sha256,
        "spec_sha256": spec_sha256,
        "code_sha256": code_sha256,
        "dependency_code_sha256": dependency_code_sha256,
        "original_cd0_code_sha256": original_cd0_code_sha256,
        "original_cd0_failure_sha256": original_cd0_failure_sha256,
        "attempt1_failure_sha256": sha(root / "BRAN_CLINICAL_DISCOVERY_2026-09-30/CD1_ATTEMPT1_TECHNICAL_FAILURE.txt"),
    }


def _binding_record(binding: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_protocol_sha256": binding["source_protocol_sha256"],
        "dataset_description_sha256": binding["dataset_description_sha256"],
        "source_sha256": dict(binding["source_sha256"]),
        "source_relative_paths": {
            "participants": "participants.tsv",
            "visits": "clinical_data/visit_occurrence.csv",
            "observation": "clinical_data/observation.csv",
        },
        "fold_hashes": dict(binding["fold_hashes"]),
        "cd0_receipt_sha256": binding["cd0_receipt_sha256"],
        "mapping_receipt_sha256": binding["mapping_receipt_sha256"],
        "public_mapping_sha256": dict(binding["public_mapping_sha256"]),
        "spec_sha256": binding["spec_sha256"],
        "code_sha256": dict(binding["code_sha256"]),
        "dependency_code_sha256": dict(binding["dependency_code_sha256"]),
        "original_cd0_code_sha256": binding["original_cd0_code_sha256"],
        "original_cd0_failure_sha256": binding["original_cd0_failure_sha256"],
        "attempt1_failure_sha256": binding["attempt1_failure_sha256"],
    }


def _project_observation_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        require(type(header) is list and len(header) == len(set(header)))
        require("person_id" in header and "observation_concept_id" in header)
        require(all(name in header for name in source.OBSERVATION_COLUMNS))
        for row in reader:
            require(None not in row)
            yield {name: row[name] for name in source.OBSERVATION_COLUMNS}


def _project_observation_rows_replay(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        require(type(header) is list and len(header) == len(set(header)))
        positions = {name: header.index(name) for name in source.OBSERVATION_COLUMNS}
        require("person_id" in positions and "observation_concept_id" in positions)
        for values in reader:
            require(len(values) == len(header))
            yield {name: values[positions[name]] for name in source.OBSERVATION_COLUMNS}


def _row_binding(person: str, day: str, visit: str) -> str:
    token = "bran-cd1-v1\x1f" + person + "\x1f" + day + "\x1f" + visit
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _freeze(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def build(
    binding: dict[str, Any],
    callback: Callable[[str], None] | None = None,
    *,
    context_loader: Callable[..., Any] = _context,
    cohort_selector: Callable[..., Any] = cohort_support.select_eligible_cohorts,
    visit_indexer: Callable[..., Any] = visit_kernel.index_visits,
    parser: Callable[..., Any] = source.parse,
    observation_projector: Callable[..., Any] = _project_observation_rows,
) -> dict[str, np.ndarray]:
    """Build the CES-D arrays in the participant order of the AI-READI context."""
    try:
        callback = callback or (lambda _phase: None)
        context, folds_raw, ids, _ = context_loader(ROOT, binding["source_protocol"])
        require(type(ids) is tuple and len(ids) > 0)
        folds = np.asarray(folds_raw, dtype=np.int64)
        require(folds.ndim == 1 and folds.shape == (len(ids),) and set(folds.tolist()) == set(range(5)))
        eligible = cohort_selector(context, folds)
        require(type(eligible) is dict and tuple(eligible) == COHORTS[1:])
        membership = np.zeros((len(ids), len(COHORTS)), dtype=bool)
        membership[:, 0] = True
        for column, name in enumerate(COHORTS[1:], start=1):
            value = eligible[name]
            require(type(value) is np.ndarray and value.dtype == np.bool_ and value.shape == (len(ids),))
            membership[:, column] = value
        callback("canonical_context")
        with binding["paths"]["participants"].open(newline="", encoding="utf-8-sig") as participants, \
             binding["paths"]["visits"].open(newline="", encoding="utf-8-sig") as visits:
            indices = visit_indexer(participants, visits, ids)
        require(type(indices) is tuple)
        callback("index_visits")
        by_person = {}
        for item in indices:
            require(type(item) is tuple and len(item) == 3 and item[0] in ids and item[0] not in by_person)
            by_person[item[0]] = (item[1], item[2])
        if indices:
            parsed = parser(observation_projector(binding["paths"]["observation"]), tuple(indices))
            require(type(parsed) is source.PrivateCESDSource)
        else:
            parsed = None
        callback("source_projection")
        id_index = {person: index for index, person in enumerate(ids)}
        scores = np.full(len(ids), np.nan, dtype=np.float64)
        observed = np.zeros(len(ids), dtype=np.bool_)
        row_binding = np.empty(len(ids), dtype="U64")
        for person, index in id_index.items():
            day, visit = by_person.get(person, ("UNLINKED", "UNLINKED"))
            row_binding[index] = _row_binding(person, day, visit)
        if parsed is not None:
            for subset_index, (person, _day, _visit) in enumerate(indices):
                target_index = id_index[person]
                if bool(parsed.observed[subset_index]):
                    scores[target_index] = parsed.scores[subset_index]
                    observed[target_index] = True
        arrays = {
            "scores": _freeze(scores),
            "observed": _freeze(observed),
            "folds": _freeze(folds.copy()),
            "cohort_membership": _freeze(membership),
            "row_binding": _freeze(row_binding),
        }
        validate_arrays(arrays)
        return arrays
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_arrays(arrays: dict[str, np.ndarray]) -> None:
    require(type(arrays) is dict and set(arrays) == {
        "scores", "observed", "folds", "cohort_membership", "row_binding"})
    scores, observed = arrays["scores"], arrays["observed"]
    folds, membership, bindings = arrays["folds"], arrays["cohort_membership"], arrays["row_binding"]
    require(type(scores) is np.ndarray and scores.dtype == np.float64 and scores.ndim == 1)
    n = scores.shape[0]
    require(type(observed) is np.ndarray and observed.dtype == np.bool_ and observed.shape == (n,))
    require(type(folds) is np.ndarray and folds.dtype == np.int64 and folds.shape == (n,)
            and set(folds.tolist()) == set(range(5)))
    require(type(membership) is np.ndarray and membership.dtype == np.bool_
            and membership.shape == (n, len(COHORTS)) and membership[:, 0].all())
    require(type(bindings) is np.ndarray and bindings.dtype.kind == "U" and bindings.shape == (n,)
            and len(set(bindings.tolist())) == n
            and all(_hex(value) for value in bindings.tolist()))
    require(np.isnan(scores[~observed]).all())
    if observed.any():
        values = scores[observed]
        require(np.isfinite(values).all() and np.equal(values, np.floor(values)).all()
                and (values >= 0).all() and (values <= 30).all())


def cohort_masks(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    validate_arrays(arrays)
    result = {}
    for column, name in enumerate(COHORTS):
        mask = np.logical_and(arrays["observed"], arrays["cohort_membership"][:, column])
        result[name] = _freeze(mask)
    return result


def summarize(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    validate_arrays(arrays)
    families = {}
    for name, mask in cohort_masks(arrays).items():
        test_support = all(bool(np.sum(mask & (arrays["folds"] == fold)) >= 20) for fold in range(5))
        train_support = all(bool(np.sum(mask & (arrays["folds"] != fold)) >= 80) for fold in range(5))
        nonconstant = all(np.unique(arrays["scores"][mask & (arrays["folds"] != fold)]).size > 1
                          for fold in range(5))
        usable = bool(np.sum(mask) >= 100)
        families[name] = {
            "minimum_usable_met": usable,
            "each_test_fold_at_least_20": test_support,
            "each_training_partition_at_least_80": train_support,
            "nonconstant_training_target": nonconstant,
            "readout_support_qualified": usable and test_support and train_support and nonconstant,
        }
    result = {
        "schema": "bran-cesd-source-cd1-support-v1",
        "families": families,
        "exact_counts_released": False,
        "score_values_released": False,
        **FLAGS,
    }
    validate_report(result)
    return result


def validate_report(report: dict[str, Any]) -> None:
    require(type(report) is dict and set(report) == {
        "schema", "families", "exact_counts_released", "score_values_released", *FLAGS})
    require(report["schema"] == "bran-cesd-source-cd1-support-v1")
    require(report["exact_counts_released"] is False and report["score_values_released"] is False)
    require(all(report[key] is value for key, value in FLAGS.items()))
    families = report["families"]
    require(type(families) is dict and set(families) == set(COHORTS))
    keys = {"minimum_usable_met", "each_test_fold_at_least_20",
            "each_training_partition_at_least_80", "nonconstant_training_target",
            "readout_support_qualified"}
    for name in COHORTS:
        values = families[name]
        require(type(values) is dict and set(values) == keys and all(type(v) is bool for v in values.values()))
        require(values["readout_support_qualified"] == all(values.values()))


def _arrays_equal(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    validate_arrays(left)
    validate_arrays(right)
    return all(np.array_equal(left[name], right[name], equal_nan=left[name].dtype.kind == "f")
               for name in left)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir())
    pending = OUT / "progress.next.json"
    _write_json(pending, {"phase": phase, **FLAGS})
    pending.replace(OUT / "progress.json")


def _write_private(arrays: dict[str, np.ndarray]) -> str:
    validate_arrays(arrays)
    require(not PRIVATE.exists() and not PRIVATE.is_symlink())
    PRIVATE.mkdir(mode=0o700, parents=True)
    target = PRIVATE / "outcomes.npz"
    with target.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    os.chmod(target, 0o600)
    return sha(target)


def _load_private() -> dict[str, np.ndarray]:
    path = PRIVATE / "outcomes.npz"
    require(path.is_file() and not path.is_symlink() and (path.stat().st_mode & 0o777) == 0o600)
    with np.load(path, allow_pickle=False) as handle:
        arrays = {name: handle[name] for name in handle.files}
    validate_arrays(arrays)
    return arrays


def _protocol(binding: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "bran-cesd-source-cd1-protocol-v1",
        "binding": _binding_record(binding),
        "source_protocol": binding["source_protocol"],
        "cohorts": list(COHORTS),
        "source_relative_path": "clinical_data/observation.csv",
        "complete_ten_item_only": True,
        "target_is_depression_diagnosis": False,
        "independent_replay_required": True,
        **FLAGS,
    }


def audit() -> dict[str, Any]:
    require(OUT.is_dir() and PRIVATE.is_dir() and REPLAY.is_file())
    require({item.name for item in OUT.iterdir()} == {
        "protocol.json", "aggregate.json", "completed.json", "progress.json"})
    binding = authenticate()
    protocol = read(OUT / "protocol.json")
    require(protocol == _protocol(binding))
    aggregate = read(OUT / "aggregate.json")
    completed = read(OUT / "completed.json")
    progress = read(OUT / "progress.json")
    arrays = _load_private()
    require("report" in aggregate)
    validate_report(aggregate["report"])
    report = summarize(arrays)
    require(aggregate == {
        "schema": "bran-cesd-source-cd1-aggregate-v1",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "private_sha256": sha(PRIVATE / "outcomes.npz"),
        "source_postauthenticated": True,
        "independent_replay_passed": True,
        "report": report,
        **FLAGS,
    })
    require(completed == {
        "status": "completed_source_qualification",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "replay_sha256": sha(REPLAY),
        **FLAGS,
    })
    require(progress == {"phase": "completed", **FLAGS})
    rebuilt = build(binding, observation_projector=_project_observation_rows_replay)
    require(_arrays_equal(arrays, rebuilt))
    replay = read(REPLAY)
    require(replay == {
        "schema": "bran-cesd-source-cd1-replay-v1",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "private_sha256": sha(PRIVATE / "outcomes.npz"),
        "exact_private_arrays": True,
        **FLAGS,
    })
    require(authenticate() == binding)
    return {"status": "independent_replay_passed", **FLAGS}


def run(audit_mode: bool = False) -> dict[str, Any]:
    owner = {"owned": False, "phase": "authentication"}
    try:
        with quiet():
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if audit_mode:
                    return audit()
                require(not OUT.exists() and not OUT.is_symlink())
                require(not REPLAY.exists() and not REPLAY.is_symlink())
                binding = authenticate()
                OUT.mkdir(mode=0o700)
                owner["owned"] = True
                _write_json(OUT / "protocol.json", _protocol(binding))
                _progress("canonical_context")
                def callback(phase: str) -> None:
                    owner["phase"] = phase
                    _progress(phase)
                arrays = build(binding, callback=callback)
                replay_arrays = build(binding, callback=lambda _phase: None,
                                      observation_projector=_project_observation_rows_replay)
                require(_arrays_equal(arrays, replay_arrays))
                report = summarize(arrays)
                _progress("private_write")
                private_sha256 = _write_private(arrays)
                _progress("post_authentication")
                require(authenticate() == binding)
                aggregate = {
                    "schema": "bran-cesd-source-cd1-aggregate-v1",
                    "protocol_sha256": sha(OUT / "protocol.json"),
                    "private_sha256": private_sha256,
                    "source_postauthenticated": True,
                    "independent_replay_passed": True,
                    "report": report,
                    **FLAGS,
                }
                _write_json(OUT / "aggregate.json", aggregate)
                _write_json(REPLAY, {
                    "schema": "bran-cesd-source-cd1-replay-v1",
                    "protocol_sha256": aggregate["protocol_sha256"],
                    "aggregate_sha256": sha(OUT / "aggregate.json"),
                    "private_sha256": private_sha256,
                    "exact_private_arrays": True,
                    **FLAGS,
                })
                _progress("completed")
                _write_json(OUT / "completed.json", {
                    "status": "completed_source_qualification",
                    "protocol_sha256": aggregate["protocol_sha256"],
                    "aggregate_sha256": sha(OUT / "aggregate.json"),
                    "replay_sha256": sha(REPLAY),
                    **FLAGS,
                })
                return {"status": "completed_source_qualification", **FLAGS}
    except BaseException:
        if owner["owned"] and OUT.is_dir() and not (OUT / "completed.json").exists():
            _write_json(OUT / "failure.json", {
                "status": "technical_failure",
                "phase": owner["phase"],
                "error": ERROR,
                **FLAGS,
            })
        return {"status": "closed_failure_or_busy", "phase": owner["phase"], **FLAGS}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    result = run(audit_mode=args.audit)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] in {"completed_source_qualification", "independent_replay_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
