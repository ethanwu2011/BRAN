"""D50 NHANES fatigue analysis, attempt 2 (technical correction).

Nothing runs without a flag. Run with --run-after-main-review, or check saved
outputs with --audit-receipts. The run writes aggregate run records only,
never participant data.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np

from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
ATTEMPT = 2
OUT = ROOT / "BRAN_NHANES_FATIGUE_D50_ATTEMPT2"
OLD_PROTOCOL = ROOT / "BRAN_NHANES_JOINT_LABS_PROTOCOL_V1.json"
OLD_MANIFEST = ROOT / "BRAN_NHANES_JOINT_LABS_V1" / "manifest.json"
DESIGN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30" / "D50_NHANES_FATIGUE_FROZEN_DESIGN.txt"
METADATA_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30" / "D50_NHANES_PUBLIC_METADATA.txt"
SOURCE_PREFLIGHT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30" / "D50_SOURCE_BYTES_PREFLIGHT_2026-10-03.json"
CORRECTION_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30" / "D50_ATTEMPT2_TECHNICAL_CORRECTION.txt"
ATTEMPT1_OUT = ROOT / "BRAN_NHANES_FATIGUE_D50_ATTEMPT1"
SOURCE_DIAGNOSTIC = ROOT / "BRAN_D50_SOURCE_DIAGNOSTIC_ATTEMPT1"
ZERO_DIAGNOSTIC = ROOT / "BRAN_D50_ZERO_DIAGNOSTIC_ATTEMPT1"
ERROR = "bran_nhanes_fatigue_d50_runner_failed"
PHASES = ("authentication", "source_projection", "source_qualification",
          "state_and_effect", "post_authentication", "completed")
PARAMETERS = {
    "attempt": 2,
    "cycle_D": "discovery_2005_2006",
    "cycle_E": "characterization_2007_2008",
    "fold": 4,
    "r7_attempt": 1,
    "r7_component_role": "R",
    "target": "DPQ040",
    "companion": "other_eight_DPQs_sum_0_to_24",
    "domain": "adult_complete_DPQs_observed_hemoglobin_finite_BMI_sex_positive_MEC_weight_valid_design",
    "admitted_canonical_field_count": 43,
    "ridge_alpha": 100.0,
    "bootstrap_draws": 1000,
    "bootstrap_min_valid": 900,
    "bootstrap_seed": 103050,
    "threads": 2,
    "source_projection_passes": 2,
    "effect_replays": 2,
    "clinical_admission": False,
    "patient_level_output_emitted": False,
}
CODE = (
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D50_NHANES_FATIGUE_FROZEN_DESIGN.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D50_NHANES_PUBLIC_METADATA.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D50_SOURCE_BYTES_PREFLIGHT_2026-10-03.json",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D50_ATTEMPT2_TECHNICAL_CORRECTION.txt",
    "run_bran_nhanes_fatigue_d50_attempt2.py",
    "test_run_bran_nhanes_fatigue_d50_attempt2.py",
    "bran_nhanes_fatigue_source_d50_v2.py",
    "test_bran_nhanes_fatigue_source_d50_v2.py",
    "run_bran_nhanes_fatigue_d50.py",
    "test_run_bran_nhanes_fatigue_d50.py",
    "bran_nhanes_fatigue_source_d50.py",
    "test_bran_nhanes_fatigue_source_d50.py",
    "bran_nhanes_fatigue_state_d50.py",
    "test_bran_nhanes_fatigue_state_d50.py",
    "bran_nhanes_fatigue_effect_d50.py",
    "test_bran_nhanes_fatigue_effect_d50.py",
    "bran_joint_lab_cache_v1.py",
    "bran_joint_lab_task_contract_v1.py",
    "bran_knhanes_input_kernel_v1.py",
    "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_source_reader_v1.py",
    "bran_nhanes_chemistry_binding_v1.py",
    "bran_nhanes_chemistry_observation_v2.py",
    "bran_clinical_semantics_v1.py",
    "bran_clinical_chemistry_semantics_v1.py",
    "bran_multisource_age_v2.py",
    "bran_multisource_batches_v2.py",
    "bran_r7_fixed_state_p1.py",
    "bran_v5_state_routes.py",
    "bran_robust_clinical_r7.py",
    "run_bran_r7_fixed_state_p1.py",
    "run_bran_robust_clinical_r7.py",
    "run_bran_multisource_retinal_features_v2.py",
    "bran_platelet_course_d12.py",
    "run_bran_d50_source_diagnostic.py",
    "run_bran_d50_zero_diagnostic.py",
)
REUSED_SOURCE_CODE = (
    "bran_clinical_semantics_v1.py",
    "bran_nhanes_source_reader_v1.py",
    "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_chemistry_binding_v1.py",
    "bran_nhanes_chemistry_observation_v2.py",
    "bran_clinical_chemistry_semantics_v1.py",
)
RESULT_SCHEMA = "bran-nhanes-fatigue-d50-result-v1"
PARSER_BINDING = {
    "pandas_version": "3.0.3",
    "pandas_xport_sha256": "1dba412c99ce5533800f687a11ccdaba893e3a4ed775b63236efbfb4c5f664ce",
    "zero_rule": "exact_all_eight_raw_bytes_zero_all_D50_tables",
}
ATTEMPT1_EVIDENCE = {
    "protocol_sha256": "ccc42117f74875031fb0ebd56de08b4a9124409bb053b08851d2fb6652b53151",
    "progress_sha256": "29a344a5b013c7a466f294a22c2d707efb92fd3ceceb4ae29671b950a934fe7c",
    "failure_sha256": "d04a50dbdb1047c4607b975b88ac0e711bc9b096e5ce9bcf886e64d6af37e4a1",
}
SOURCE_DIAGNOSTIC_EVIDENCE = {
    "protocol_sha256": "ee7f518a222cb3d723f78dd69890591fc5789493372e4200ab32f28e696c5ed5",
    "aggregate_sha256": "dfef61e7ce2a7884a2823efb9b10c3ef197d4cdee3535d75e6e8971b1fff397e",
    "completed_sha256": "58b70210c165d04c8ccbc0ec8b18d53831c9bf66c79ebba7465a158e415706eb",
    "runner_sha256": "23104c662bee0c0155b5520f32fef2719a18211b571f98d484c837ca2c2feb5d",
}
ZERO_DIAGNOSTIC_EVIDENCE = {
    "protocol_sha256": "28997f66c03229b4e43e5fd8ba9a5ec81c6143f3ef8b8d6c4434591beec397da",
    "aggregate_sha256": "9656356373aa6fd9d9bb406834f1a0d4a0bd406e195f14d1beeb75ea13da63c7",
    "completed_sha256": "08e0e95ca81d34bacb3a346a52aa32c8eaed436fa5f4194652109f628608c9d2",
    "runner_sha256": "88df12f2c75055c68e5fe03d55005d968fe65926d2f9c09edb32188e75b361b5",
}
FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "scores_or_predictions_exported": False,
    "state_coordinates_exported": False,
    "bootstrap_draws_exported": False,
    "encoder_retrained": False,
    "encoder_unseen_validation_claimed": False,
    "fatigue_diagnosis_claimed": False,
    "causal_effect_claimed": False,
    "clinical_admission": False,
    "population_inference_claimed": False,
}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE}


def runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "sklearn": importlib.metadata.version("scikit-learn"),
        "torch": importlib.metadata.version("torch"),
    }


def _is_sha(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value)


def _checkpoint_matches(path: Path, pin: str) -> bool:
    return (isinstance(path, Path) and path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1
            and path.stat().st_mode & 0o777 == 0o600
            and _is_sha(pin) and sha(path) == pin)


def _read_json(path: Path, maximum: int = 5_000_000) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1 and path.stat().st_size <= maximum)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _progress(state: dict, phase: str) -> None:
    require(phase in PHASES)
    state["phase"] = phase
    write_json(OUT / "progress.next.json", {
        "phase": phase, "pid": os.getpid(),
        "patient_level_output_emitted": False,
    })
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def _r7_binding():
    import run_bran_r7_fixed_state_p1 as p1
    import run_bran_robust_clinical_r7 as r7

    terminal = p1.authenticate(1)
    require(type(terminal) is dict and set(terminal) == {
        "status", "protocol_sha256", "aggregate_sha256", "source_rows_read",
        "checkpoint_bytes_reloaded_here", "patient_level_output_emitted"}
        and terminal["status"] == "aggregate_terminal_authenticated"
        and terminal["source_rows_read"] is False
        and terminal["checkpoint_bytes_reloaded_here"] is False
        and terminal["patient_level_output_emitted"] is False
        and _is_sha(terminal["protocol_sha256"])
        and _is_sha(terminal["aggregate_sha256"]))
    p1_out = p1.paths(1)
    p1_protocol = _read_json(p1_out / "protocol.json")
    require(type(p1_protocol.get("r7_fit_receipt")) is dict
            and set(p1_protocol["r7_fit_receipt"]) == {
                "protocol_sha256", "aggregate_sha256", "terminal_sha256"})
    fit_receipt = p1_protocol["r7_fit_receipt"]
    require(all(_is_sha(value) for value in fit_receipt.values()))
    fit_out, fit_private = r7.paths("fit", 1)
    require(sha(fit_out / "protocol.json") == fit_receipt["protocol_sha256"]
            and sha(fit_out / "aggregate.json") == fit_receipt["aggregate_sha256"]
            and sha(fit_out / "completed.json") == fit_receipt["terminal_sha256"])
    manifest = p1_protocol.get("r7_checkpoint_manifest")
    require(type(manifest) is dict and manifest.get("component_role") == "R"
            and type(manifest.get("folds")) is list
            and len(manifest["folds"]) == 5)
    fold = manifest["folds"][4]
    require(type(fold) is dict and fold.get("fold") == 4
            and type(fold.get("binding")) is dict
            and fold["binding"].get("role") == "R"
            and fold["binding"].get("fold") == 4
            and _is_sha(fold.get("checkpoint_sha256"))
            and _is_sha(fold["binding"].get("transform_sha256")))
    return p1, r7, terminal, fit_receipt, fold, fit_private / "fold4_R.pt"


def _source_metadata():
    import bran_nhanes_fatigue_source_d50_v2 as source

    old = _read_json(OLD_PROTOCOL)
    manifest = _read_json(OLD_MANIFEST, 20_000)
    require(set(manifest) == {"aggregate_sha256", "patient_level_output_emitted",
                              "protocol_sha256", "split_salt_sha256", "training_started"}
            and manifest["protocol_sha256"] == sha(OLD_PROTOCOL)
            and manifest["patient_level_output_emitted"] is False
            and manifest["training_started"] is False)
    reused = old.get("code_sha256")
    require(type(reused) is dict and all(
        type(reused.get(name)) is str and _is_sha(reused[name])
        and sha(ROOT / name) == reused[name] for name in REUSED_SOURCE_CODE))
    files = old.get("source_files")
    require(type(files) is dict and all(
        type(files.get(f"demo_{cycle}")) is dict for cycle in ("d", "e")))
    source_root = Path(files["demo_d"]["path"]).parent
    new_paths = {
        f"{kind}_{cycle}": source_root / f"{kind.upper()}_{cycle.upper()}.xpt"
        for cycle in ("d", "e") for kind in ("dpq", "bmx")
    }
    metadata = source.source_metadata(OLD_PROTOCOL, new_paths)
    binding = source.metadata_binding(metadata)
    require(set(binding) == {"old_protocol_sha256", "source_sha256"}
            and _is_sha(binding["old_protocol_sha256"])
            and set(binding["source_sha256"]) == set(source.ALL_KEYS)
            and all(_is_sha(value) for value in binding["source_sha256"].values()))
    preflight = _read_json(SOURCE_PREFLIGHT, 20_000)
    require(set(preflight) == {
        "status", "old_protocol_sha256", "old_protocol_matches_completed_source_manifest",
        "six_reused_source_semantic_modules_match_original_protocol",
        "source_values_projected", "model_loaded", "clinical_effect_fitted", "source_sha256"}
        and preflight["status"] == "ten_source_byte_bindings_verified_without_value_projection"
        and preflight["old_protocol_matches_completed_source_manifest"] is True
        and preflight["six_reused_source_semantic_modules_match_original_protocol"] is True
        and preflight["source_values_projected"] is False
        and preflight["model_loaded"] is False
        and preflight["clinical_effect_fitted"] is False
        and preflight["old_protocol_sha256"] == binding["old_protocol_sha256"]
        and preflight["source_sha256"] == binding["source_sha256"])
    legacy_binding = {
        "completed_manifest_sha256": sha(OLD_MANIFEST),
        "old_protocol_sha256": sha(OLD_PROTOCOL),
        "reused_source_code_sha256": {name: reused[name]
                                       for name in REUSED_SOURCE_CODE},
    }
    return source, metadata, binding, legacy_binding


def _technical_binding(source_api) -> dict:
    require(source_api.parser_binding() == PARSER_BINDING)
    require(ATTEMPT1_OUT.is_dir() and not ATTEMPT1_OUT.is_symlink()
            and {item.name for item in ATTEMPT1_OUT.iterdir()} ==
                {"protocol.json", "progress.json", "failure.json"})
    require(sha(ATTEMPT1_OUT / "protocol.json") ==
            ATTEMPT1_EVIDENCE["protocol_sha256"]
            and sha(ATTEMPT1_OUT / "progress.json") ==
                ATTEMPT1_EVIDENCE["progress_sha256"]
            and sha(ATTEMPT1_OUT / "failure.json") ==
                ATTEMPT1_EVIDENCE["failure_sha256"])
    for directory, expected in (
            (SOURCE_DIAGNOSTIC, SOURCE_DIAGNOSTIC_EVIDENCE),
            (ZERO_DIAGNOSTIC, ZERO_DIAGNOSTIC_EVIDENCE)):
        require(directory.is_dir() and not directory.is_symlink()
                and {item.name for item in directory.iterdir()} ==
                    {"protocol.json", "aggregate.json", "completed.json"}
                and sha(directory / "protocol.json") == expected["protocol_sha256"]
                and sha(directory / "aggregate.json") == expected["aggregate_sha256"]
                and sha(directory / "completed.json") == expected["completed_sha256"])
    require(sha(ROOT / "run_bran_d50_source_diagnostic.py") ==
            SOURCE_DIAGNOSTIC_EVIDENCE["runner_sha256"]
            and sha(ROOT / "run_bran_d50_zero_diagnostic.py") ==
            ZERO_DIAGNOSTIC_EVIDENCE["runner_sha256"])
    return {
        "parser_binding": dict(PARSER_BINDING),
        "correction_note_sha256": sha(CORRECTION_NOTE),
        "attempt1": dict(ATTEMPT1_EVIDENCE),
        "source_diagnostic": dict(SOURCE_DIAGNOSTIC_EVIDENCE),
        "zero_diagnostic": dict(ZERO_DIAGNOSTIC_EVIDENCE),
    }


def _arrays(source):
    return {
        "field_names": source.field_names,
        "values": source.values,
        "observed": source.observed,
        "age_value": source.age_value,
        "age_lower": source.age_lower,
        "age_upper": source.age_upper,
        "age_kind": source.age_kind,
    }


def _effect_inputs(source, state_result):
    from bran_knhanes_input_kernel_v1 import ADMITTED_CANONICAL_INDICES

    indices = tuple(ADMITTED_CANONICAL_INDICES)
    require(len(indices) == 43 and tuple(sorted(indices)) == indices)
    raw_values = np.asarray(state_result.raw_clinical[:, indices], dtype=np.float64)
    raw_observed = np.asarray(state_result.clinical_mask[:, indices], dtype=bool)
    observed_fraction = raw_observed.mean(axis=1, dtype=np.float64)
    frame = SimpleNamespace(state192=state_result.state192,
                            available=state_result.available)
    return frame, raw_values, raw_observed, observed_fraction


def _closed_result(source_support: dict, effect: dict | None) -> dict:
    return {
        "schema": RESULT_SCHEMA,
        "status": ("completed" if effect is not None and
                   effect.get("status") in ("supported", "unsupported") else
                   "unsupported_source_support"),
        "source_qualification": source_support,
        "effect": effect,
        "flags": dict(FLAGS),
    }


def _validate_result(report: dict) -> None:
    import bran_nhanes_fatigue_effect_d50 as effect
    import bran_nhanes_fatigue_source_d50_v2 as source

    require(type(report) is dict and set(report) == {
        "schema", "status", "source_qualification", "effect", "flags"}
        and report["schema"] == RESULT_SCHEMA
        and report["status"] in ("completed", "unsupported_source_support")
        and report["flags"] == FLAGS)
    support = report["source_qualification"]
    require(type(support) is dict)
    source.validate_aggregate(support)
    if support["status"] == "supported_source_only":
        require(report["status"] == "completed"
                and type(report["effect"]) is dict)
        effect.validate_aggregate(report["effect"])
    else:
        require(report["status"] == "unsupported_source_support"
                and report["effect"] is None)


def _validate_protocol(protocol: dict) -> None:
    require(type(protocol) is dict and set(protocol) == {
        "schema", "status", "attempt", "parameters", "design_sha256",
        "metadata_note_sha256", "source_preflight_sha256", "source_binding",
        "technical_binding", "legacy_binding", "r7_terminal",
        "r7_fit_receipt", "r7_fold4", "code_sha256", "runtime_versions",
        "patient_level_output_emitted"}
        and protocol["schema"] == "bran-nhanes-fatigue-d50-attempt2-protocol-v1"
        and protocol["status"] == "frozen_before_projection"
        and protocol["attempt"] == ATTEMPT and protocol["parameters"] == PARAMETERS
        and _is_sha(protocol["design_sha256"])
        and _is_sha(protocol["metadata_note_sha256"])
        and _is_sha(protocol["source_preflight_sha256"])
        and protocol["patient_level_output_emitted"] is False
        and protocol["code_sha256"] == code_hashes()
        and protocol["runtime_versions"] == runtime_versions())
    technical = protocol["technical_binding"]
    require(type(technical) is dict and set(technical) == {
        "parser_binding", "correction_note_sha256", "attempt1",
        "source_diagnostic", "zero_diagnostic"}
        and technical["parser_binding"] == PARSER_BINDING
        and _is_sha(technical["correction_note_sha256"])
        and technical["attempt1"] == ATTEMPT1_EVIDENCE
        and technical["source_diagnostic"] == SOURCE_DIAGNOSTIC_EVIDENCE
        and technical["zero_diagnostic"] == ZERO_DIAGNOSTIC_EVIDENCE)
    binding = protocol["source_binding"]
    require(type(binding) is dict
            and set(binding) == {"old_protocol_sha256", "source_sha256"}
            and _is_sha(binding["old_protocol_sha256"])
            and type(binding["source_sha256"]) is dict
            and set(binding["source_sha256"]) == {
                "demo_d", "cbc_d", "biopro_d", "dpq_d", "bmx_d",
                "demo_e", "cbc_e", "biopro_e", "dpq_e", "bmx_e"}
            and all(_is_sha(value) for value in binding["source_sha256"].values()))
    require(type(protocol["r7_terminal"]) is dict
            and set(protocol["r7_terminal"]) == {
                "status", "protocol_sha256", "aggregate_sha256",
                "source_rows_read", "checkpoint_bytes_reloaded_here",
                "patient_level_output_emitted"}
            and protocol["r7_terminal"]["status"] == "aggregate_terminal_authenticated"
            and _is_sha(protocol["r7_terminal"]["protocol_sha256"])
            and _is_sha(protocol["r7_terminal"]["aggregate_sha256"])
            and protocol["r7_terminal"]["source_rows_read"] is False
            and protocol["r7_terminal"]["checkpoint_bytes_reloaded_here"] is False
            and protocol["r7_terminal"]["patient_level_output_emitted"] is False)
    legacy = protocol["legacy_binding"]
    require(type(legacy) is dict and set(legacy) == {
        "completed_manifest_sha256", "old_protocol_sha256",
        "reused_source_code_sha256"}
        and _is_sha(legacy["completed_manifest_sha256"])
        and _is_sha(legacy["old_protocol_sha256"])
        and type(legacy["reused_source_code_sha256"]) is dict
        and set(legacy["reused_source_code_sha256"]) == set(REUSED_SOURCE_CODE)
        and all(_is_sha(value) for value in
                legacy["reused_source_code_sha256"].values()))
    receipt = protocol["r7_fit_receipt"]
    require(type(receipt) is dict and set(receipt) == {
        "protocol_sha256", "aggregate_sha256", "terminal_sha256"}
        and all(_is_sha(value) for value in receipt.values()))
    fold = protocol["r7_fold4"]
    require(type(fold) is dict and set(fold) == {
        "fold", "checkpoint_sha256", "binding", "transform_sha256"}
        and fold["fold"] == 4 and _is_sha(fold["checkpoint_sha256"])
        and type(fold["binding"]) is dict and fold["binding"].get("role") == "R"
        and fold["binding"].get("fold") == 4
        and _is_sha(fold["transform_sha256"])
        and fold["binding"].get("transform_sha256") == fold["transform_sha256"])


def authenticate_receipts() -> dict:
    """Verify the saved aggregate outputs and hashes without reading source values."""
    import bran_nhanes_fatigue_effect_d50 as effect

    require(OUT.is_dir() and not OUT.is_symlink())
    require({item.name for item in OUT.iterdir()} == {
        "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    require(all(item.is_file() and not item.is_symlink()
                and item.stat().st_nlink == 1 for item in OUT.iterdir()))
    protocol = _read_json(OUT / "protocol.json")
    _validate_protocol(protocol)
    source_api, _, source_binding, legacy_binding = _source_metadata()
    technical_binding = _technical_binding(source_api)
    require(source_binding == protocol["source_binding"]
            and technical_binding == protocol["technical_binding"]
            and legacy_binding == protocol["legacy_binding"]
            and set(source_api.ALL_KEYS) ==
                set(protocol["source_binding"]["source_sha256"]))
    r7_binding = _r7_binding()
    require(r7_binding[2] == protocol["r7_terminal"]
            and r7_binding[3] == protocol["r7_fit_receipt"]
            and r7_binding[4]["fold"] == protocol["r7_fold4"]["fold"]
            and r7_binding[4]["checkpoint_sha256"] ==
                protocol["r7_fold4"]["checkpoint_sha256"]
            and r7_binding[4]["binding"] == protocol["r7_fold4"]["binding"]
            and _checkpoint_matches(
                r7_binding[5], protocol["r7_fold4"]["checkpoint_sha256"]))
    require(sha(DESIGN) == protocol["design_sha256"]
            and sha(METADATA_NOTE) == protocol["metadata_note_sha256"]
            and sha(SOURCE_PREFLIGHT) == protocol["source_preflight_sha256"])
    require(sha(CORRECTION_NOTE) ==
            protocol["technical_binding"]["correction_note_sha256"])
    require(sha(OLD_MANIFEST) == protocol["legacy_binding"]["completed_manifest_sha256"]
            and sha(OLD_PROTOCOL) == protocol["legacy_binding"]["old_protocol_sha256"])
    for name, pin in protocol["legacy_binding"]["reused_source_code_sha256"].items():
        require(sha(ROOT / name) == pin)
    terminal, fit_receipt, fold, _ = r7_binding[2:6]
    require(terminal == protocol["r7_terminal"]
            and fit_receipt == protocol["r7_fit_receipt"]
            and fold["fold"] == protocol["r7_fold4"]["fold"]
            and fold["checkpoint_sha256"] == protocol["r7_fold4"]["checkpoint_sha256"]
            and fold["binding"] == protocol["r7_fold4"]["binding"])
    aggregate = _read_json(OUT / "aggregate.json")
    _validate_result(aggregate)
    progress = _read_json(OUT / "progress.json", 20_000)
    require(progress == {"phase": "completed", "pid": progress.get("pid"),
                         "patient_level_output_emitted": False}
            and type(progress["pid"]) is int and progress["pid"] > 0)
    completed = _read_json(OUT / "completed.json", 20_000)
    require(set(completed) == {"status", "protocol_sha256", "aggregate_sha256",
                              "patient_level_output_emitted"}
            and completed["status"] == "authenticated_completed"
            and completed["protocol_sha256"] == sha(OUT / "protocol.json")
            and completed["aggregate_sha256"] == sha(OUT / "aggregate.json")
            and completed["patient_level_output_emitted"] is False)
    return {"status": "authenticated_completed",
            "protocol_sha256": completed["protocol_sha256"],
            "aggregate_sha256": completed["aggregate_sha256"],
            "source_sha256": dict(protocol["source_binding"]["source_sha256"]),
            "technical_binding": dict(protocol["technical_binding"]),
            "r7_checkpoint_sha256": protocol["r7_fold4"]["checkpoint_sha256"],
            "source_rows_read": False,
            "checkpoint_bytes_reloaded_here": False,
            "patient_level_output_emitted": False}


def run(state: dict) -> None:
    import bran_nhanes_fatigue_effect_d50 as effect
    import bran_nhanes_fatigue_state_d50 as state_api
    import bran_nhanes_fatigue_source_d50_v2 as source_api

    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    state["out_created"] = True
    _progress(state, "authentication")
    source, metadata, source_binding, legacy_binding = _source_metadata()
    technical_binding = _technical_binding(source)
    p1_module, r7, r7_terminal, fit_receipt, fold, checkpoint_path = _r7_binding()
    transform_pin = fold["binding"]["transform_sha256"]
    protocol = {
        "schema": "bran-nhanes-fatigue-d50-attempt2-protocol-v1",
        "status": "frozen_before_projection",
        "attempt": ATTEMPT,
        "parameters": dict(PARAMETERS),
        "design_sha256": sha(DESIGN),
        "metadata_note_sha256": sha(METADATA_NOTE),
        "source_preflight_sha256": sha(SOURCE_PREFLIGHT),
        "source_binding": source_binding,
        "technical_binding": technical_binding,
        "legacy_binding": legacy_binding,
        "r7_terminal": r7_terminal,
        "r7_fit_receipt": fit_receipt,
        "r7_fold4": {
            "fold": 4,
            "checkpoint_sha256": fold["checkpoint_sha256"],
            "binding": fold["binding"],
            "transform_sha256": transform_pin,
        },
        "code_sha256": code_hashes(),
        "runtime_versions": runtime_versions(),
        "patient_level_output_emitted": False,
    }
    _validate_protocol(protocol)
    write_json(OUT / "protocol.json", protocol)
    protocol_pin = sha(OUT / "protocol.json")

    _progress(state, "source_projection")
    first = source_api.project(metadata, positional=False)
    second = source_api.project(metadata, positional=True)
    require(source_api.private_equal(first, second))
    support = source_api.aggregate_support(first)
    source_api.validate_aggregate(support)
    support_second = source_api.aggregate_support(second)
    require(support == support_second)
    _progress(state, "source_qualification")
    if support["status"] != "supported_source_only":
        result = _closed_result(support, None)
        _validate_result(result)
        _progress(state, "post_authentication")
        require(code_hashes() == protocol["code_sha256"]
                and sha(OUT / "protocol.json") == protocol_pin
                and _technical_binding(source) == technical_binding)
        post_source, _, post_binding, post_legacy = _source_metadata()
        require(post_binding == source_binding and post_legacy == legacy_binding
                and post_source.ALL_KEYS == source.ALL_KEYS)
        require(p1_module.authenticate(1) == r7_terminal)
        write_json(OUT / "aggregate.json", result)
        _progress(state, "completed")
        write_json(OUT / "completed.json", {
            "status": "authenticated_completed",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            "patient_level_output_emitted": False,
        })
        authenticate_receipts()
        return

    _progress(state, "state_and_effect")
    # Each replay loads the exact checkpoint named in the run record independently.
    model_a, transform_a = r7.load_checkpoint(
        checkpoint_path, fold["checkpoint_sha256"], fold["binding"])
    state_a = state_api.infer(_arrays(first), model_a, transform_a, transform_pin)
    frame_a, raw_a, mask_a, fraction_a = _effect_inputs(first, state_a)
    prepared_a = effect.prepare_question(
        frame_a, first.companion, first.hemoglobin, first.bmi, first.age_bound,
        first.age_censored, first.sex, fraction_a, first.weights, first.cycle,
        first.domain, raw_a, mask_a, first.discovery_target)
    target_a = (first.cycle_e_target if prepared_a.status == "supported"
                else np.full_like(first.cycle_e_target, np.nan))
    report_a = effect.analyze_question(
        prepared_a, target_a, first.design_index,
        first.roster_weights, first.roster_stratum, first.roster_psu)
    effect.validate_aggregate(report_a)

    model_b, transform_b = r7.load_checkpoint(
        checkpoint_path, fold["checkpoint_sha256"], fold["binding"])
    state_b = state_api.infer(_arrays(second), model_b, transform_b, transform_pin)
    require(state_api.private_equal(state_a, state_b))
    frame_b, raw_b, mask_b, fraction_b = _effect_inputs(second, state_b)
    prepared_b = effect.prepare_question(
        frame_b, second.companion, second.hemoglobin, second.bmi,
        second.age_bound, second.age_censored, second.sex, fraction_b,
        second.weights, second.cycle, second.domain, raw_b, mask_b,
        second.discovery_target)
    require(effect.private_equal(prepared_a, prepared_b))
    target_b = (second.cycle_e_target if prepared_b.status == "supported"
                else np.full_like(second.cycle_e_target, np.nan))
    report_b = effect.analyze_question(
        prepared_b, target_b, second.design_index,
        second.roster_weights, second.roster_stratum, second.roster_psu)
    effect.validate_aggregate(report_b)
    require(report_a == report_b)
    result = _closed_result(support, report_a)
    _validate_result(result)

    _progress(state, "post_authentication")
    post_source_api, post_metadata, post_binding, post_legacy = _source_metadata()
    require(post_binding == source_binding and post_legacy == legacy_binding)
    # Rechecking the source hashes does not project the sources or keep any further values.
    require(post_source_api.metadata_binding(post_metadata) == source_binding)
    require(_technical_binding(post_source_api) == technical_binding)
    post_r7 = _r7_binding()
    require(post_r7[2] == r7_terminal and post_r7[3] == fit_receipt
            and post_r7[4] == fold)
    _p1_out = p1_module.paths(1)
    require(sha(_p1_out / "protocol.json") == r7_terminal["protocol_sha256"]
            and sha(DESIGN) == protocol["design_sha256"]
            and sha(METADATA_NOTE) == protocol["metadata_note_sha256"]
            and sha(SOURCE_PREFLIGHT) == protocol["source_preflight_sha256"]
            and sha(CORRECTION_NOTE) ==
                protocol["technical_binding"]["correction_note_sha256"]
            and code_hashes() == protocol["code_sha256"]
            and sha(OUT / "protocol.json") == protocol_pin)
    write_json(OUT / "aggregate.json", result)
    _progress(state, "completed")
    write_json(OUT / "completed.json", {
        "status": "authenticated_completed",
        "protocol_sha256": protocol_pin,
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "patient_level_output_emitted": False,
    })
    authenticate_receipts()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run-after-main-review", action="store_true")
    action.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_receipts:
        try:
            with quiet():
                receipt = authenticate_receipts()
            print(json.dumps(receipt, sort_keys=True))
            return 0
        except Exception:
            print(json.dumps({"status": "not_authenticated",
                              "source_rows_read": False,
                              "checkpoint_bytes_reloaded_here": False,
                              "patient_level_output_emitted": False}, sort_keys=True))
            return 1

    state = {"phase": "authentication", "out_created": False,
             "job_started": False, "lock_busy": False}
    ok = False
    try:
        with quiet():
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    state["lock_busy"] = True
                    raise
                state["job_started"] = True
                import torch
                torch.set_num_threads(2)
                try:
                    from threadpoolctl import threadpool_limits
                    threadpool_limits(limits=2)
                except ImportError:
                    pass
                run(state)
                ok = True
    except Exception as exc:
        out_created = state["out_created"]
        if (state["job_started"] and out_created and OUT.is_dir()
                and not (OUT / "completed.json").exists()):
            try:
                allowed = {(ROOT / name).resolve(): name for name in CODE}
                frames = [
                    {"file": allowed[Path(frame.filename).resolve()], "line": frame.lineno,
                     "function": frame.name}
                    for frame in traceback.extract_tb(exc.__traceback__)
                    if Path(frame.filename).resolve() in allowed
                ][-12:]
                safe_class = type(exc).__name__ if type(exc).__name__ in {
                    "ValueError", "TypeError", "OSError", "RuntimeError",
                    "AssertionError", "ImportError", "MemoryError"} else "Exception"
                write_json(OUT / "failure.json", {
                    "status": "technical_failure",
                    "phase": state["phase"] if state["phase"] in PHASES else "authentication",
                    "code": "D50_RUNNER_FAILED",
                    "exception_class": safe_class,
                    "code_frames": frames,
                    "patient_level_output_emitted": False,
                })
            except Exception:
                pass
    status = ("completed" if ok else "lock_busy" if state["lock_busy"]
              else "not_started" if not state["job_started"] else "not_completed")
    print(json.dumps({"status": status,
                      "phase": state["phase"] if state["job_started"] else None,
                      "patient_level_output_emitted": False}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
