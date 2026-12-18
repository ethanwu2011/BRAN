"""Retry runner for the community function support check (version 2).

The retry keeps the v1 source and support rules. It accepts a wider in-memory
context but selects only the verified eligible source codes. It does not look
at model performance or write patient-level data.
"""
from __future__ import annotations

import hashlib
import fcntl
import json
from pathlib import Path

import numpy as np

import bran_community_function_support_v1 as kernel
from patient_atlas_v6_2_expanded_endpoint_evaluation import EXPECTED_ELIGIBLE_SOURCE_CODES
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "BRAN_INDEPENDENT_PHENOTYPE_PREFLIGHT_PROTOCOL_V1.json"
SOURCE_PIN = "58d742a4c00219efce99b03f4ae8c64223afbe355ca4e0d0448274870d06e179"
OUT = ROOT / "BRAN_COMMUNITY_FUNCTION_SUPPORT_CF1_ATTEMPT2"
PREDECESSOR_RUNNER = "run_bran_community_function_support_v1.py"
PREDECESSOR_FAILURE_PATH = f"{PREDECESSOR_RUNNER}:84"
PREDECESSOR_OUT = ROOT / "BRAN_COMMUNITY_FUNCTION_SUPPORT_CF1_ATTEMPT1"
PREDECESSOR_PROTOCOL = PREDECESSOR_OUT / "protocol.json"
PREDECESSOR_FAILURE = PREDECESSOR_OUT / "failure.json"
PREDECESSOR_COMPLETED = PREDECESSOR_OUT / "completed.json"
CODE = (
    "bran_community_function_support_v1.py",
    "bran_community_function_candidates_v1.py",
    PREDECESSOR_RUNNER,
    "run_bran_community_function_support_v2.py",
    "test_run_bran_community_function_support_v2.py",
)
FLAGS = {
    "patient_level_output_emitted": False,
    "counts_or_score_values_emitted": False,
    "models_fitted": 0,
    "performance_results_inspected": False,
    "study_admitted": False,
}
PHASES = (
    "authentication",
    "canonical_context",
    "index_visits",
    "measurement_support",
    "post_authentication",
    "completed",
)
ERROR = "community_function_support_runner_v2_failed"


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 5_000_000)
    value = json.loads(path.read_text())
    require(type(value) is dict)
    return value


def authenticate():
    require(sha(SOURCE) == SOURCE_PIN)
    protocol = read(SOURCE)
    for name, pin in protocol["expected_hashes"].items():
        require((ROOT / name).parent == ROOT and sha(ROOT / name) == pin)
    root = Path(protocol["data_roots"]["dataset_root"])
    sources = {
        "measurement": root / "clinical_data/measurement.csv",
        "participants": root / "participants.tsv",
        "visits": root / "clinical_data/visit_occurrence.csv",
    }
    pins = {
        "measurement": protocol["measurement_sha256"],
        "participants": protocol["authentication"]["canonical_source_hashes"]["participants_tsv"],
        "visits": protocol["authentication"]["canonical_source_hashes"]["visit_occurrence_csv"],
    }
    require(all(path.is_file() and not path.is_symlink() and sha(path) == pins[name]
                for name, path in sources.items()))
    return protocol, sources, pins


def progress(phase):
    require(phase in PHASES)
    pending = OUT / "progress.next.json"
    write_json(pending, {"phase": phase, **FLAGS})
    pending.replace(OUT / "progress.json")


def _text_sha(value):
    require(type(value) is str and value)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_hex(value):
    return type(value) is str and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def validate_predecessor_metadata(
    protocol,
    failure,
    current_code_hashes,
    protocol_sha256,
    failure_sha256,
    completed_exists=False,
):
    """Validate the metadata of the failed first run, which holds no rows."""
    try:
        require(type(protocol) is dict and type(failure) is dict)
        require(type(current_code_hashes) is dict)
        require(_sha256_hex(protocol_sha256) and _sha256_hex(failure_sha256))
        require(type(completed_exists) is bool and not completed_exists)
        stored_code_hashes = protocol.get("code_sha256")
        require(type(stored_code_hashes) is dict and stored_code_hashes)
        require(set(stored_code_hashes) == set(current_code_hashes))
        require(all(_sha256_hex(value) for value in stored_code_hashes.values()))
        require(all(current_code_hashes[name] == stored_code_hashes[name] for name in stored_code_hashes))
        predecessor_code_hash = stored_code_hashes.get(PREDECESSOR_RUNNER)
        require(_sha256_hex(predecessor_code_hash))
        require(failure.get("status") == "technical_failure")
        require(failure.get("phase") == "canonical_context")
        sites = failure.get("code_sites")
        require(type(sites) is list and any(
            type(site) is dict and site.get("module") == PREDECESSOR_RUNNER and site.get("line") == 84
            for site in sites
        ))
        failure_path_hash = _text_sha(PREDECESSOR_FAILURE_PATH)
        return {
            "runner": PREDECESSOR_RUNNER,
            "predecessor_code_sha256": predecessor_code_hash,
            "attempt1_protocol_sha256": protocol_sha256,
            "attempt1_failure_sha256": failure_sha256,
            "failure_path": PREDECESSOR_FAILURE_PATH,
            "failure_path_sha256": failure_path_hash,
            "failure_status": "technical_failure",
            "failure_phase": "canonical_context",
        }
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def predecessor_metadata():
    """Read and bind the protocol and final failure record of the first run."""
    try:
        protocol = read(PREDECESSOR_PROTOCOL)
        failure = read(PREDECESSOR_FAILURE)
        require(not PREDECESSOR_COMPLETED.exists() and not PREDECESSOR_COMPLETED.is_symlink())
        stored_code_hashes = protocol.get("code_sha256")
        require(type(stored_code_hashes) is dict and stored_code_hashes)
        current_code_hashes = {}
        for name in stored_code_hashes:
            path = ROOT / name
            require(path.parent == ROOT and not path.is_symlink())
            current_code_hashes[name] = sha(path)
        return validate_predecessor_metadata(
            protocol,
            failure,
            current_code_hashes,
            sha(PREDECESSOR_PROTOCOL),
            sha(PREDECESSOR_FAILURE),
            completed_exists=False,
        )
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _validate_folds(folds):
    require(type(folds) is np.ndarray and folds.ndim == 1 and folds.dtype.kind in "iu")
    require(folds.size > 0 and set(folds.tolist()) == set(range(5)))


def _binary_labels(labels, observed, shape):
    require(type(labels) is np.ndarray and labels.ndim == 1 and labels.shape == shape)
    require(labels.dtype.kind in "biuf")
    require(type(observed) is np.ndarray and observed.ndim == 1
            and observed.shape == shape and observed.dtype == np.dtype(bool))
    observed_labels = labels[observed]
    if labels.dtype.kind == "f":
        require(np.isfinite(observed_labels).all())
    require(np.isin(observed_labels, np.asarray((0, 1), dtype=labels.dtype)).all())
    return labels


def select_eligible_cohorts(context, folds):
    """Select exactly the verified eligible source codes from context."""
    try:
        require(type(context) is dict)
        labels_by_source = context.get("labels_by_source")
        observed_by_source = context.get("observed_by_source")
        require(type(labels_by_source) is dict and type(observed_by_source) is dict)
        _validate_folds(folds)
        names = tuple(EXPECTED_ELIGIBLE_SOURCE_CODES)
        require(len(names) == 26 and len(set(names)) == 26)
        cohorts = {}
        for name in names:
            require(name in labels_by_source and name in observed_by_source)
            observed = observed_by_source[name]
            require(type(observed) is np.ndarray and observed.ndim == 1
                    and observed.shape == folds.shape and observed.dtype == np.dtype(bool))
            labels = _binary_labels(labels_by_source[name], observed, folds.shape)
            mask = np.logical_and(observed, labels == 1)
            mask.setflags(write=False)
            cohorts[name] = mask
        require(tuple(cohorts) == names)
        return cohorts
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def run():
    phase, created, result = "authentication", False, None
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                require(not OUT.exists() and not OUT.is_symlink())
                protocol_source, paths, pins = authenticate()
                predecessor = predecessor_metadata()
                OUT.mkdir(mode=0o700)
                created = True
                protocol = {
                    "schema": "bran-community-function-support-cf1-protocol-v2",
                    "source_protocol_sha256": SOURCE_PIN,
                    "source_sha256": pins,
                    "code_sha256": {name: sha(ROOT / name) for name in CODE},
                    "predecessor": predecessor,
                    "predecessor_code_sha256": predecessor["predecessor_code_sha256"],
                    "predecessor_protocol_sha256": predecessor["attempt1_protocol_sha256"],
                    "predecessor_failure_sha256": predecessor["attempt1_failure_sha256"],
                    "predecessor_failure_path_sha256": predecessor["failure_path_sha256"],
                    "eligible_source_codes": list(EXPECTED_ELIGIBLE_SOURCE_CODES),
                    "parameters": kernel.PARAMETERS,
                    "fields": kernel.FIELDS,
                    "fold_hashes": {
                        "outer": protocol_source["authentication"]["outer_fold_sha256"],
                        "inner": protocol_source["authentication"]["inner_fold_sha256"],
                    },
                    "cohorts": "canonical_plus_exact_expected_eligible_source_codes",
                    "frozen_before_support_inspection": True,
                    **FLAGS,
                }
                write_json(OUT / "protocol.json", protocol)
                protocol_pin = sha(OUT / "protocol.json")
                phase = "canonical_context"
                progress(phase)
                from bran_disease_structure_experiment_v1 import _context
                context, folds, ids, _ = _context(ROOT, protocol_source)
                require(type(ids) is tuple and len(folds) == len(ids))
                eligible = select_eligible_cohorts(context, folds)
                cohorts = {"canonical": np.ones(len(ids), bool), **eligible}
                phase = "index_visits"
                progress(phase)
                with paths["participants"].open(newline="", encoding="utf-8-sig") as participants, paths["visits"].open(newline="", encoding="utf-8-sig") as visits:
                    indices = kernel.index_visits(participants, visits, ids)
                phase = "measurement_support"
                progress(phase)
                with paths["measurement"].open(newline="", encoding="utf-8") as handle:
                    private = kernel.parse(handle, indices, ids)
                report = kernel.summarize(private, folds, cohorts)
                require(report == kernel.summarize(private, folds, cohorts))
                phase = "post_authentication"
                progress(phase)
                require(authenticate() == (protocol_source, paths, pins))
                require(all(sha(ROOT / name) == pin for name, pin in protocol["code_sha256"].items()))
                require(sha(OUT / "protocol.json") == protocol_pin)
                aggregate = {
                    "schema": "bran-community-function-support-cf1-aggregate-v2",
                    "protocol_sha256": protocol_pin,
                    "report": report,
                    "source_postauthenticated": True,
                    **FLAGS,
                }
                write_json(OUT / "aggregate.json", aggregate)
                phase = "completed"
                progress(phase)
                write_json(OUT / "completed.json", {
                    "status": "completed_support_preflight",
                    "protocol_sha256": protocol_pin,
                    "aggregate_sha256": sha(OUT / "aggregate.json"),
                    **FLAGS,
                })
                result = {"status": "completed_support_preflight", "phase": phase, **FLAGS}
        except BaseException as error:
            sites, traceback = [], error.__traceback__
            while traceback:
                path = Path(traceback.tb_frame.f_code.co_filename)
                if path.parent == ROOT and path.name in CODE:
                    sites.append({"module": path.name, "line": traceback.tb_lineno})
                traceback = traceback.tb_next
            result = {"status": "technical_failure", "phase": phase, "code_sites": sites, **FLAGS}
            if created and not (OUT / "completed.json").exists() and not (OUT / "failure.json").exists():
                write_json(OUT / "failure.json", result)
    return result


if __name__ == "__main__":
    outcome = run()
    print(json.dumps(outcome, sort_keys=True))
    raise SystemExit(0 if outcome["status"] == "completed_support_preflight" else 1)
