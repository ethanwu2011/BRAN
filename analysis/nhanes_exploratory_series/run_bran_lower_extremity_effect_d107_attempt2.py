"""Second run of the D107 clinical readout after a technical failure, with the analysis unchanged.

It uses bran_pair1_dependency_d107_attempt2.py and checks the saved failure of
the first run. The runner reads only the completed and audited D107 source cache.
It never opens source files or calls the source runner. The clinical protocol is
written before the dependency or model is prepared.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D107_SOURCE_AND_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "793d74fc3701d2a80f37ad2d5802d760e4464afd70f9d8705b8b394ee73b1ed3"
SCHEMA = "bran-lower-extremity-effect-d107-v1"
ERROR = "bran_lower_extremity_effect_d107_runner_failed"

SOURCE_OUT = ROOT / "BRAN_LOWER_EXTREMITY_SOURCE_D107_ATTEMPT1"
SOURCE_AUDIT = ROOT / "BRAN_LOWER_EXTREMITY_SOURCE_D107_ATTEMPT1_AUDIT"
SOURCE_PRIVATE = ROOT / "private_artifacts/bran_lower_extremity_source_d107_attempt1"
SOURCE_CACHE = SOURCE_PRIVATE / "lower_extremity_source.npz"
SOURCE_MANIFEST = SOURCE_PRIVATE / "manifest.json"

OUT = ROOT / "BRAN_LOWER_EXTREMITY_EFFECT_D107_ATTEMPT2"
AUDIT = ROOT / "BRAN_LOWER_EXTREMITY_EFFECT_D107_ATTEMPT2_AUDIT"
LOCK = Path("/private/tmp/bran_retinal_extraction_v1.lock")

# Hashes of the saved D107 source run records, filled in after the source run
# and its audit.
SOURCE_PINS = {
    "protocol.json": "aedebe50d7134373ace655ee0807a44326e5fae6ea4b7af650c79b452e4bfa9d",
    "aggregate.json": "5679c88467c659e18b84da8ca3c643ce71a5f1e0c11de722dc97a5313f21ad62",
    "completed.json": "849954c0812227b9ad2d0393e7be8cb0817a30954df9cb354fafa49a5807affc",
    "audit.json": "810b5199b0b810170a21d04775aa8e174a3ea291a4f7f22f837c8187277f9cbe",
    "private_cache.npz": "894d5a4b31f933bc6b74e233133902f1e079a44c4434926ac8e093578d6e891f",
    "private_manifest.json": "3447c0876df34100695d078f9f80b64436f905224b5acf61878e5e56c6ac8854",
}
EXECUTION_ADMITTED = True

PHASES = ("authentication", "protocol", "first_source", "first_dependency",
          "first_state", "first_effect", "between_pass_authentication",
          "second_source", "second_dependency", "second_state", "second_effect",
          "private_replay", "post_authentication", "aggregate", "completed",
          "receipt_audit")
FLAGS = {
    "patient_content_emitted": False,
    "raw_source_or_checkpoint_read_during_saved_audit": False,
    "new_encoder_or_direction_fitted": False,
    "historical_effect_rerun": False,
    "fixed_D2R_pair_reused": True,
    "cross_sectional_only": True,
}

# The private cache registry written by the source runner. It is repeated here
# so that checking the saved files does not import a source reader.
CACHE_NAMES = frozenset({
    "seqn", "cycle", "values21", "observed21", "age_value", "age_lower",
    "age_upper", "age_kind", "age_eligible", "female", "race", "education",
    "pir", "smoking", "pregnant", "weight", "design_index", "hba1c_percent",
    "bmi_kg_m2", "creatinine_mg_dl", "left_foot_status", "right_foot_status",
    "left_foot_count", "right_foot_count", "left_amputation_status",
    "right_amputation_status", "left_amputation_code", "right_amputation_code",
    "left_abi_status", "right_abi_status", "left_abi", "right_abi",
    "insensate_total", "eligible", "roster_seqn", "roster_cycle",
    "roster_weight", "roster_stratum", "roster_psu", "source_projection_sha256",
    "roster_binding_sha256",
})

CODE = (
    "run_bran_lower_extremity_effect_d107.py",
    "test_run_bran_lower_extremity_effect_d107.py",
    "bran_pair1_dependency_d107.py",
    "test_bran_pair1_dependency_d107.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D107_ATTEMPT2_TECHNICAL_RETRY.txt",
    "run_bran_lower_extremity_effect_d107_attempt2.py",
    "test_run_bran_lower_extremity_effect_d107_attempt2.py",
    "bran_lower_extremity_effect_d107.py",
    "test_bran_lower_extremity_effect_d107.py",
    "bran_lower_extremity_source_d107.py",
    "test_bran_lower_extremity_source_d107.py",
    "bran_lower_extremity_cache_d107.py",
    "test_bran_lower_extremity_cache_d107.py",
    "bran_lower_extremity_state_d107.py",
    "bran_bronchodilator_state_d93.py",
    "bran_pair1_dependency_d107_attempt2.py",
    "test_bran_pair1_dependency_d107_attempt2.py",
    "bran_bronchodilator_source_d93.py",
    "bran_bronchodilator_effect_d93.py",
    "test_bran_bronchodilator_state_d93.py",
    "test_bran_bronchodilator_source_d93.py",
    "test_bran_bronchodilator_effect_d93.py",
    "bran_nhanes_joint_labs_v1.py",
    "run_bran_external_cbc_comparison_v1.py",
    "run_patient_atlas_v6_2_expanded_endpoint_evaluation.py",
    "patient_atlas_real_data.py",
    "patient_atlas_prospective_policy.py",
    "patient_atlas_disease_targets.py",
    "patient_atlas_disease_folds.py",
    "patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer.py",
    "run_bran_anchor_ablation_v2.py",
    "run_bran_overnight_diagnostic_v1.py",
    "run_bran_robust_clinical_r7.py",
    "bran_robust_clinical_r7.py",
    "run_bran_multisource_fit_v3.py",
    "bran_multisource_native_transform_v3.py",
    "bran_multisource_data_v2.py",
    "bran_multisource_batches_v2.py",
    "bran_multisource_outcomes_v2.py",
    "bran_multisource_age_v2.py",
    "bran_r7_fixed_state_p1.py",
    "bran_v5_state_routes.py",
    "bran_broad_clinical_state_v1.py",
    "bran_nhanes_v5_state.py",
    "bran_joint_lab_task_contract_v1.py",
    "bran_clinical_semantics_v1.py",
    "bran_knhanes_input_kernel_v1.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_kernel.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_pipeline.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_nhanes.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_survey.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_stage_a.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_kernel.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_paths.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_protocol.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D107_SOURCE_AND_EFFECT_CONTRACT.txt",
)

SOURCE_SCHEMA = "bran-lower-extremity-source-d107-v1"
SOURCE_FLAGS = (
    "patient_content_emitted", "role_counts_or_small_cells_emitted",
    "mortality_source_opened", "historical_backend_invoked",
    "model_or_effect_performed",
)

DEPENDENCY_RECEIPT_KEYS = frozenset({
    "schema", "contract_sha256", "d2r_protocol_sha256",
    "d2r_aggregate_sha256", "bran_direction_sha256", "raw_direction_sha256",
    "checkpoint_sha256", "checkpoint_binding_sha256", "transform_sha256",
    "source_metadata_sha256", "code_sha256", "original_ai_source_sha256",
    "source_root_binding_sha256", "patient_content_emitted",
    "historical_effects_executed",
})
PREPARED_RECEIPT_KEYS = DEPENDENCY_RECEIPT_KEYS | {
    "pair_parameters_sha256", "ai_state_replay_exact",
}
REPLAY_RECEIPT_KEYS = frozenset({
    "schema", "source_cache_sha256", "dependency_receipt_sha256",
    "prepared_receipt", "prepared_receipt_sha256", "pair_parameters_sha256",
    "state_sha256", "score_sha256", "effect_private_sha256",
    "effect_aggregate_sha256",
})


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _regular(path: Path, *, private: bool = False) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    if private:
        require(path.stat().st_mode & 0o777 == 0o600)


def _directory(path: Path, *, private: bool = False) -> None:
    require(path.is_dir() and not path.is_symlink())
    if private:
        require(path.stat().st_mode & 0o777 == 0o700)


def _hash(path: Path) -> str:
    _regular(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path, *, private: bool = False) -> dict:
    _regular(path, private=private)
    require(path.stat().st_size <= 8_000_000)

    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result)
            result[key] = value
        return result

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict, *, private: bool = False) -> None:
    require(type(value) is dict and path.parent.is_dir()
            and not path.parent.is_symlink() and not path.exists()
            and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = ROOT / name
        result[name] = _hash(path)
    return result


def _digest_private(value: object) -> str:
    """Hash private replay material without returning its contents."""
    digest = hashlib.sha256()

    def visit(item: object) -> None:
        import numpy as np
        from collections.abc import Mapping
        if isinstance(item, np.ndarray):
            digest.update(b"array")
            digest.update(item.dtype.str.encode())
            digest.update(repr(tuple(item.shape)).encode())
            digest.update(item.tobytes())
            return
        if isinstance(item, Mapping):
            digest.update(b"mapping")
            for key in sorted(item):
                digest.update(str(key).encode())
                visit(item[key])
            return
        if isinstance(item, (tuple, list)):
            digest.update(b"sequence")
            digest.update(str(len(item)).encode())
            for child in item:
                visit(child)
            return
        if isinstance(item, float) and math.isnan(item):
            digest.update(b"nan")
            return
        digest.update(type(item).__name__.encode())
        digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def _authenticate_dependency():
    """Check dependency metadata without preparing a model."""
    import bran_pair1_dependency_d107_attempt2 as dependency
    return dependency, dependency.authenticate_metadata()


def _source_pins() -> dict[str, str]:
    require(type(SOURCE_PINS) is dict and set(SOURCE_PINS) == {
        "protocol.json", "aggregate.json", "completed.json", "audit.json",
        "private_cache.npz", "private_manifest.json"})
    require(all(_hex(value) for value in SOURCE_PINS.values()))
    return dict(SOURCE_PINS)


def _validate_dependency_receipt(value: object) -> None:
    require(type(value) is dict and set(value) == DEPENDENCY_RECEIPT_KEYS)
    require(value["schema"] == "bran-pair1-dependency-d107-v1"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["patient_content_emitted"] is False
            and value["historical_effects_executed"] is False)
    for key in (
        "contract_sha256", "d2r_protocol_sha256", "d2r_aggregate_sha256",
        "bran_direction_sha256", "raw_direction_sha256", "checkpoint_sha256",
        "checkpoint_binding_sha256", "transform_sha256",
        "source_root_binding_sha256",
    ):
        require(_hex(value[key]))
    for key in ("source_metadata_sha256", "code_sha256",
                "original_ai_source_sha256"):
        require(type(value[key]) is dict and value[key]
                and all(type(name) is str and _hex(pin)
                        for name, pin in value[key].items()))


def _validate_prepared_receipt(value: object, dependency_receipt: dict) -> None:
    require(type(value) is dict and set(value) == PREPARED_RECEIPT_KEYS)
    _validate_dependency_receipt({key: value[key]
                                  for key in DEPENDENCY_RECEIPT_KEYS})
    require(_hex(value["pair_parameters_sha256"])
            and value["ai_state_replay_exact"] is True)
    for key in DEPENDENCY_RECEIPT_KEYS:
        require(value[key] == dependency_receipt[key])


def _validate_replay_receipt(value: object, binding: dict,
                             aggregate_effect: dict | None = None) -> None:
    require(type(value) is dict and set(value) == REPLAY_RECEIPT_KEYS)
    require(value["schema"] == SCHEMA + "-private-replay-v1")
    for key in ("source_cache_sha256", "dependency_receipt_sha256",
                "prepared_receipt_sha256", "pair_parameters_sha256",
                "state_sha256", "score_sha256", "effect_private_sha256",
                "effect_aggregate_sha256"):
        require(_hex(value[key]))
    require(value["source_cache_sha256"] == binding["source_cache_sha256"]
            and value["dependency_receipt_sha256"] ==
            binding["dependency_receipt_sha256"])
    _validate_prepared_receipt(value["prepared_receipt"],
                               binding["dependency_receipt"])
    prepared = value["prepared_receipt"]
    require(value["prepared_receipt_sha256"] == _digest_private(prepared)
            and value["pair_parameters_sha256"] ==
            prepared["pair_parameters_sha256"])
    if aggregate_effect is not None:
        require(value["effect_aggregate_sha256"] ==
                _digest_private(aggregate_effect))


def _manifest_types(entry: dict) -> None:
    require(type(entry) is dict and set(entry) == {"dtype", "shape", "sha256"}
            and type(entry["dtype"]) is str and type(entry["shape"]) is list
            and all(type(value) is int and value >= 0 for value in entry["shape"])
            and _hex(entry["sha256"]))


def _saved_source_receipts() -> dict:
    """Check the saved source run records without loading cache arrays."""
    pins = _source_pins()
    _directory(SOURCE_OUT)
    _directory(SOURCE_AUDIT)
    _directory(SOURCE_PRIVATE, private=True)
    require(not any((SOURCE_OUT / name).exists()
                    for name in ("failure.json", "rejected_completed.json")))
    require(not any((SOURCE_AUDIT / name).exists()
                    for name in ("failure.json", "rejected_audit.json")))
    paths = {
        "protocol.json": SOURCE_OUT / "protocol.json",
        "aggregate.json": SOURCE_OUT / "aggregate.json",
        "completed.json": SOURCE_OUT / "completed.json",
        "audit.json": SOURCE_AUDIT / "audit.json",
        "private_cache.npz": SOURCE_CACHE,
        "private_manifest.json": SOURCE_MANIFEST,
    }
    for name, path in paths.items():
        _regular(path, private=name in {"private_cache.npz", "private_manifest.json"})
        require(_hash(path) == pins[name])
    protocol = _read(paths["protocol.json"])
    aggregate = _read(paths["aggregate.json"])
    completed = _read(paths["completed.json"])
    audit = _read(paths["audit.json"])
    manifest = _read(paths["private_manifest.json"], private=True)
    require(protocol["schema"] == SOURCE_SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_source_projection"
            and protocol["source_passes"] == 2
            and protocol["source_support_rule"] ==
            "eligible200_zero40_positive40_design_df20"
            and protocol["source_contract_sha256"] == CONTRACT_SHA256
            and type(protocol["code_sha256"]) is dict
            and len(protocol["code_sha256"]) > 0
            and all(_hex(value) for value in protocol["code_sha256"].values()))
    for name, expected in protocol["code_sha256"].items():
        require(type(name) is str and not Path(name).is_absolute()
                and ".." not in Path(name).parts)
        require(_hash(ROOT / name) == expected)
    require(aggregate["schema"] == SOURCE_SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_only"
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["protocol_sha256"] == pins["protocol.json"]
            and aggregate["private_cache_sha256"] == pins["private_cache.npz"]
            and aggregate["private_manifest_sha256"] == pins["private_manifest.json"]
            and aggregate["independent_replay_exact"] is True
            and aggregate["post_authentication_passed"] is True)
    require(all(key in aggregate and aggregate[key] is False for key in SOURCE_FLAGS))
    require(completed["schema"] == SOURCE_SCHEMA + "-completed"
            and completed["status"] == "completed_pending_saved_byte_audit"
            and completed["protocol_sha256"] == pins["protocol.json"]
            and completed["aggregate_sha256"] == pins["aggregate.json"]
            and completed["private_cache_sha256"] == pins["private_cache.npz"]
            and completed["private_manifest_sha256"] == pins["private_manifest.json"])
    require(audit["schema"] == SOURCE_SCHEMA + "-audit"
            and audit["status"] == "saved_byte_audit_passed"
            and audit["protocol_sha256"] == pins["protocol.json"]
            and audit["aggregate_sha256"] == pins["aggregate.json"]
            and audit["private_cache_sha256"] == pins["private_cache.npz"]
            and audit["private_manifest_sha256"] == pins["private_manifest.json"])
    require(manifest["schema"] == SOURCE_SCHEMA + "-private-manifest"
            and manifest["cache_sha256"] == pins["private_cache.npz"]
            and type(manifest["arrays"]) is dict
            and set(manifest["arrays"]) == CACHE_NAMES)
    for entry in manifest["arrays"].values():
        _manifest_types(entry)
    return {
        "pins": pins,
        "protocol": protocol,
        "aggregate": aggregate,
        "completed": completed,
        "audit": audit,
        "manifest": manifest,
        "combined_source_support": aggregate["combined_source_support"],
    }


def _load_cached_source(saved: dict):
    """Load only the private NPZ cache that was already checked."""
    require(type(saved) is dict and type(saved["combined_source_support"]) is bool)
    import numpy as np
    import bran_lower_extremity_cache_d107 as cache

    _regular(SOURCE_CACHE, private=True)
    require(_hash(SOURCE_CACHE) == saved["pins"]["private_cache.npz"])
    manifest = saved["manifest"]["arrays"]
    with np.load(SOURCE_CACHE, allow_pickle=False) as archive:
        require(set(archive.files) == CACHE_NAMES)
        arrays = {}
        for name in sorted(CACHE_NAMES):
            value = np.array(archive[name], copy=True)
            require(not value.dtype.hasobject)
            entry = manifest[name]
            require(value.dtype.str == entry["dtype"]
                    and list(value.shape) == entry["shape"]
                    and hashlib.sha256(value.tobytes()).hexdigest() == entry["sha256"])
            arrays[name] = value
    return cache.from_arrays(arrays, saved["combined_source_support"])


def _authenticate_prior_failure() -> None:
    prior = ROOT / "BRAN_LOWER_EXTREMITY_EFFECT_D107_ATTEMPT1"
    require(prior.is_dir() and not prior.is_symlink()
            and {p.name for p in prior.iterdir()} ==
            {"protocol.json", "failure.json", "progress.json"})
    pins = {
        "protocol.json": "3ca5986d60336131546fc897d4069cb2ad855e21d69a524f1d022152d1770d5a",
        "failure.json": "e02ff95bcaaea6c0dca01ff38900e09b0a0ad65525bc796fb25b426bd2ab45d5",
        "progress.json": "5117a3a38d6a3b4a3d537eb0b96ef8915ffc9f8e5030ba26b8d910d2aa9e68ea",
    }
    require(all(_hash(prior / name) == pin for name, pin in pins.items()))
    require(_read(prior / "failure.json")["status"] == "closed_technical_failure"
            and _read(prior / "progress.json")["phase"] == "first_dependency")
    require(_hash(ROOT / "run_bran_lower_extremity_effect_d107.py") ==
            "ea145ca5087b44c30c936514ddec2d5f99b90dd58f6745f7f6241989b760298b")
    require(_hash(ROOT / "bran_pair1_dependency_d107.py") ==
            "4482c498615e03b0004200df39598ebecfdd1c8433f21ba2a1df46ffe7192ff2")


def _preflight_saved_source() -> dict:
    _authenticate_prior_failure()
    require(EXECUTION_ADMITTED is True)
    require(_hash(CONTRACT) == CONTRACT_SHA256)
    saved = _saved_source_receipts()
    binding = {
        "source_receipt_sha256": saved["pins"],
        "source_protocol_sha256": saved["pins"]["protocol.json"],
        "source_aggregate_sha256": saved["pins"]["aggregate.json"],
        "source_completed_sha256": saved["pins"]["completed.json"],
        "source_audit_sha256": saved["pins"]["audit.json"],
        "source_cache_sha256": saved["pins"]["private_cache.npz"],
        "source_manifest_sha256": saved["pins"]["private_manifest.json"],
        "source_combined_support": saved["combined_source_support"],
        "source_protocol_schema": saved["protocol"]["schema"],
        "source_manifest_schema": saved["manifest"]["schema"],
        "contract_sha256": CONTRACT_SHA256,
        "code_sha256": _code_hashes(),
    }
    # A run without source support stops before the fixed-axis dependency is
    # checked or prepared, so that path stays source-only.
    if saved["combined_source_support"] is False:
        return binding
    dependency, dependency_binding = _authenticate_dependency()
    dependency_receipt = dependency.safe_receipt(dependency_binding)
    _validate_dependency_receipt(dependency_receipt)
    binding["dependency_receipt"] = dependency_receipt
    binding["dependency_receipt_sha256"] = _digest_private(dependency_receipt)
    return binding


def _protocol(binding: dict) -> dict:
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_dependency_or_clinical_compute",
        "binding": binding,
        "question": "fixed_D2R_pair1_bilateral_insensate_sites",
        "source_gate": "one_combined_source_support_boolean",
        "effect_family": ["bran", "raw"],
        "score_units": "original_AI_READI_reference_SD_each_axis",
        "R7_frame": "fold0_clinical_only_19_fields_plus_typed_age",
        "two_full_private_passes": True,
        "new_encoder_or_direction": False,
        "historical_effect_rerun": False,
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def _progress(phase: str) -> None:
    require(phase in PHASES)
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _unsupported_effect_report() -> dict:
    import bran_lower_extremity_effect_d107 as effect

    def cell():
        return {
            "status": "unsupported", "reason": "source",
            "beta_insensate_sites_per_original_AI_reference_SD": None,
            "se_insensate_sites": None, "ci97_5_low_insensate_sites": None,
            "ci97_5_high_insensate_sites": None, "p_unadjusted": None,
            "p_holm": None,
        }

    report = {
        "schema": effect.SCHEMA,
        "status": "completed_fixed_family",
        "outcome": "bilateral_insensate_sites_total_0_to_6",
        "effect_units": "insensate_sites_per_original_AI_reference_SD",
        "interval_percent": 97.5,
        "family_size": 2,
        "effects": {"bran": cell(), "raw": cell()},
        "full_roster_taylor": True,
        "frozen_D2R_profiles": True,
        "cross_sectional_only": True,
        "patient_content_emitted": False,
    }
    effect.validate_report(report)
    return report


def _pass(saved: dict, prefix: str, binding: dict):
    require(prefix in ("first", "second"))
    import bran_lower_extremity_state_d107 as state
    import bran_lower_extremity_effect_d107 as effect

    _progress(prefix + "_source")
    source_private = _load_cached_source(saved)
    _progress(prefix + "_dependency")
    dependency, dependency_binding = _authenticate_dependency()
    dependency_receipt = dependency.safe_receipt(dependency_binding)
    _validate_dependency_receipt(dependency_receipt)
    require(_digest_private(dependency_receipt) ==
            binding["dependency_receipt_sha256"]
            and dependency_receipt == binding["dependency_receipt"])
    prepared = dependency.prepare(dependency_binding)
    require(type(prepared.receipt["transform_sha256"]) is str)
    _progress(prefix + "_state")
    scores = state.infer_and_score(
        source_private, prepared.fixed_pair, prepared.model, prepared.transform,
        prepared.receipt["transform_sha256"])
    _progress(prefix + "_effect")
    analysis = effect.analyze(
        source_private, scores.bran_frozen_output, scores.raw_frozen_output,
        scores.bran_reference_sd, scores.raw_reference_sd)
    effect.validate_report(analysis.aggregate)
    prepared_receipt = dependency.safe_receipt(prepared)
    _validate_prepared_receipt(prepared_receipt, dependency_receipt)
    require(prepared_receipt["pair_parameters_sha256"] == prepared.pair_digest)
    replay_receipt = {
        "schema": SCHEMA + "-private-replay-v1",
        "source_cache_sha256": saved["pins"]["private_cache.npz"],
        "dependency_receipt_sha256": _digest_private(dependency_receipt),
        "prepared_receipt": prepared_receipt,
        "prepared_receipt_sha256": _digest_private(prepared_receipt),
        "pair_parameters_sha256": prepared.pair_digest,
        "state_sha256": _digest_private(scores.state192),
        "score_sha256": _digest_private({
            "state_available": scores.state_available,
            "candidate": scores.candidate,
            "bran": scores.bran_frozen_output,
            "raw": scores.raw_frozen_output,
            "bran_reference_sd": scores.bran_reference_sd,
            "raw_reference_sd": scores.raw_reference_sd,
        }),
        "effect_private_sha256": _digest_private({
            "input_arrays": analysis.input_arrays,
            "preparation": analysis.preparation,
        }),
        "effect_aggregate_sha256": _digest_private(analysis.aggregate),
    }
    _validate_replay_receipt(replay_receipt, binding, analysis.aggregate)
    return source_private, prepared, scores, analysis, replay_receipt


def _replay_equal(first, second) -> bool:
    import bran_lower_extremity_state_d107 as state
    import bran_lower_extremity_effect_d107 as effect
    import bran_lower_extremity_source_d107 as source
    import bran_pair1_dependency_d107_attempt2 as dependency

    return (source.private_equal(first[0], second[0])
            and dependency.same_private(first[1], second[1])
            and state.private_equal(first[2], second[2])
            and effect.private_equal(first[3], second[3])
            and first[3].aggregate == second[3].aggregate
            and first[4] == second[4])


def _aggregate(binding: dict, protocol_sha: str, effect_report: dict,
               *, source_supported: bool, replay_equal: bool,
               replay_receipt: dict | None) -> dict:
    status = "completed_fixed_family" if source_supported else "completed_source_unsupported"
    value = {
        "schema": SCHEMA + "-aggregate",
        "status": status,
        "protocol_sha256": protocol_sha,
        "source_combined_support": source_supported,
        "effect": effect_report,
        "private_replay_receipt": replay_receipt,
        "two_full_private_passes_equal": replay_equal if source_supported else False,
        "original_bran_digest_equal": replay_equal if source_supported else False,
        "original_raw_digest_equal": replay_equal if source_supported else False,
        **FLAGS,
    }
    return value


def _safe_trace(error: BaseException) -> list[dict]:
    # Keep only known static code locations from exceptions. Exception text,
    # arguments, locals and private values are never read.
    permitted = {str(ROOT / name) for name in CODE}
    frames = []
    seen_errors = set()
    current_error = error
    while current_error is not None and len(seen_errors) < 8:
        if id(current_error) in seen_errors:
            break
        seen_errors.add(id(current_error))
        current = current_error.__traceback__
        while current is not None and len(frames) < 40:
            path = Path(current.tb_frame.f_code.co_filename)
            if str(path) in permitted:
                frames.append({"module": path.name, "line": int(current.tb_lineno)})
            current = current.tb_next
        current_error = current_error.__context__
    return frames


def _failure(folder: Path, phase: str, error: BaseException) -> None:
    if (not folder.is_dir() or folder.is_symlink()
            or any((folder / name).exists() for name in ("failure.json", "completed.json", "audit.json"))):
        return
    allowed = {"ValueError", "TypeError", "KeyError", "OSError", "PermissionError",
               "RuntimeError", "MemoryError", "AssertionError", "ImportError",
               "IndexError", "OverflowError", "AttributeError"}
    name = type(error).__name__ if type(error).__name__ in allowed else "Exception"
    try:
        _write(folder / "failure.json", {
            "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "exception_class": name, "safe_code_trace": _safe_trace(error), **FLAGS,
        })
    except OSError:
        pass


def _run_locked() -> dict:
    require(EXECUTION_ADMITTED is True and not OUT.exists() and not OUT.is_symlink()
            and not AUDIT.exists() and not AUDIT.is_symlink())
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    phase = "authentication"
    try:
        binding = _preflight_saved_source()
        phase = "protocol"
        protocol = _protocol(binding)
        _write(OUT / "protocol.json", protocol)
        protocol_sha = _hash(OUT / "protocol.json")
        _progress(phase)
        if binding["source_combined_support"] is False:
            phase = "aggregate"
            _progress(phase)
            report = _unsupported_effect_report()
            aggregate = _aggregate(binding, protocol_sha, report,
                                   source_supported=False, replay_equal=False,
                                   replay_receipt=None)
            _write(OUT / "aggregate.json", aggregate)
            phase = "completed"
            _progress(phase)
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed",
                "status": "completed_source_unsupported",
                "protocol_sha256": protocol_sha,
                "aggregate_sha256": _hash(OUT / "aggregate.json"),
                "progress_sha256": _hash(OUT / "progress.json"),
                **FLAGS,
            })
            return {"status": "completed_source_unsupported", **FLAGS}
        phase = "first_effect"
        first = _pass(_saved_source_receipts(), "first", binding)
        phase = "between_pass_authentication"
        _progress(phase)
        second = _pass(_saved_source_receipts(), "second", binding)
        phase = "private_replay"
        _progress(phase)
        require(_replay_equal(first, second))
        phase = "post_authentication"
        _progress(phase)
        require(_preflight_saved_source() == binding
                and _hash(OUT / "protocol.json") == protocol_sha)
        phase = "aggregate"
        _progress(phase)
        report = first[3].aggregate
        aggregate = _aggregate(binding, protocol_sha, report,
                               source_supported=True, replay_equal=True,
                               replay_receipt={
                                   "schema": SCHEMA + "-private-replay-v1",
                                   "first": first[4], "second": second[4],
                                   "exact_equal": True,
                               })
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_pending_saved_receipt_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "progress_sha256": _hash(OUT / "progress.json"),
            **FLAGS,
        })
        return {"status": "completed_pending_saved_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_audit_expected() -> dict:
    _authenticate_prior_failure()
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    saved = _saved_source_receipts()
    protocol = _read(OUT / "protocol.json")
    require(protocol["schema"] == SCHEMA + "-protocol"
            and protocol == _protocol(protocol["binding"]))
    binding = protocol["binding"]
    require(type(binding) is dict and binding["source_receipt_sha256"] == saved["pins"]
            and binding["source_combined_support"] is saved["combined_source_support"]
            and binding["source_cache_sha256"] == saved["pins"]["private_cache.npz"]
            and binding["contract_sha256"] == CONTRACT_SHA256
            and binding["code_sha256"] == _code_hashes())
    if saved["combined_source_support"]:
        _validate_dependency_receipt(binding["dependency_receipt"])
        require(binding["dependency_receipt_sha256"] ==
                _digest_private(binding["dependency_receipt"]))
        dependency, dependency_binding = _authenticate_dependency()
        actual_dependency_receipt = dependency.safe_receipt(dependency_binding)
        _validate_dependency_receipt(actual_dependency_receipt)
        require(actual_dependency_receipt == binding["dependency_receipt"])
    protocol_sha = _hash(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(type(aggregate) is dict and set(aggregate) == {
        "schema", "status", "protocol_sha256", "source_combined_support", "effect",
        "private_replay_receipt",
        "two_full_private_passes_equal", "original_bran_digest_equal",
        "original_raw_digest_equal", *FLAGS})
    require(aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["protocol_sha256"] == protocol_sha
            and aggregate["source_combined_support"] is saved["combined_source_support"])
    import bran_lower_extremity_effect_d107 as effect
    effect.validate_report(aggregate["effect"])
    if aggregate["source_combined_support"]:
        require(aggregate["status"] == "completed_fixed_family"
                and aggregate["two_full_private_passes_equal"] is True
                and aggregate["original_bran_digest_equal"] is True
                and aggregate["original_raw_digest_equal"] is True
                and type(aggregate["private_replay_receipt"]) is dict
                and aggregate["private_replay_receipt"]["schema"] ==
                SCHEMA + "-private-replay-v1"
                and aggregate["private_replay_receipt"]["exact_equal"] is True
                and type(aggregate["private_replay_receipt"]["first"]) is dict
                and aggregate["private_replay_receipt"]["second"] ==
                aggregate["private_replay_receipt"]["first"])
        replay = aggregate["private_replay_receipt"]
        _validate_replay_receipt(replay["first"], binding,
                                 aggregate["effect"])
        _validate_replay_receipt(replay["second"], binding,
                                 aggregate["effect"])
        require(replay["first"] == replay["second"])
    else:
        require(aggregate["status"] == "completed_source_unsupported"
                and aggregate["two_full_private_passes_equal"] is False
                and aggregate["original_bran_digest_equal"] is False
                and aggregate["original_raw_digest_equal"] is False
                and aggregate["private_replay_receipt"] is None)
    require(all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    completed = _read(OUT / "completed.json")
    expected_status = ("completed_fixed_family" if aggregate["source_combined_support"]
                       else "completed_source_unsupported")
    require(completed == {
        "schema": SCHEMA + "-completed", "status": (
            "completed_pending_saved_receipt_audit"
            if expected_status == "completed_fixed_family"
            else expected_status),
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
    return {
        "schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "completed_sha256": _hash(OUT / "completed.json"), **FLAGS,
    }


def audit_receipts() -> dict:
    require(EXECUTION_ADMITTED is True and SOURCE_PINS is not None
            and not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    os.chmod(AUDIT, 0o700)
    try:
        value = _saved_audit_expected()
        _write(AUDIT / "audit.json", value)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if (AUDIT / "audit.json").exists():
            raise ValueError(ERROR) from None
        _failure(AUDIT, "receipt_audit", error)
        raise ValueError(ERROR) from None


@contextmanager
def _quiet():
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        for fd in (saved_out, saved_err, null):
            os.close(fd)


def run(*, audit_only: bool = False) -> dict:
    if not EXECUTION_ADMITTED:
        return {"status": "disabled_pending_main_review", **FLAGS}
    try:
        with _quiet(), threadpool_limits(limits=2):
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                return audit_receipts() if audit_only else _run_locked()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return {"status": "closed_receipt_audit_failure" if audit_only
                else "closed_technical_failure", **FLAGS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    result = (run(audit_only=True) if args.audit_receipts else run()
              if args.run_after_main_review
              else {"status": "disabled_pending_main_review", **FLAGS})
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] in {
        "disabled_pending_main_review", "completed_pending_saved_receipt_audit",
        "completed_source_unsupported", "saved_byte_audit_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
