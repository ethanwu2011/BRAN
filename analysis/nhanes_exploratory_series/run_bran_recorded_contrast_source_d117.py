"""D117 source run for recorded contrast sensitivity in AI-READI.

Checks the source file hashes, the folds and the saved CF2 and CQ5 runs, then builds the
D117 arrays twice with bran_recorded_contrast_source_d117 and requires the two passes to
be identical. If the support floors are met, the arrays go to a private cache. No model
is loaded and no effect is fitted. Run with --run, --dataset-root and
--clinical-project-root, or with --audit-saved to recheck the saved outputs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RECORDED_CONTRAST_SOURCE_D117_ATTEMPT1"
AUDIT = ROOT / "BRAN_RECORDED_CONTRAST_SOURCE_D117_ATTEMPT1_AUDIT"
PRIVATE_DIR = ROOT / "private_artifacts" / "bran_recorded_contrast_source_d117_attempt1"
CACHE = PRIVATE_DIR / "source_cache.npz"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D117_RECORDED_CONTRAST_CONTRACT.txt"
CONTRACT_SHA256 = "52d3e3b44da0a99119bacb0246b9891d47f65acff0c48995080f8e7ef653f498"
SOURCE_EXECUTION_ADMITTED = True
SCHEMA = "bran-recorded-contrast-source-d117-v1"
ERROR = "recorded_contrast_source_d117_failed"

CF2_OUT = ROOT / "BRAN_COMMUNITY_FUNCTION_CF2_ATTEMPT1"
CF2_REPLAY = ROOT / "BRAN_COMMUNITY_FUNCTION_CF2_REPLAY.json"
CF2_PROTOCOL_SHA256 = "9b29d0bbb8a0b6ca9dc2b58f4324b5078f5c8c5008175b80de9a202dcdb942d2"
CQ5_OUT = ROOT / "BRAN_OCULAR_CQ5_ATTEMPT1"
CQ5_PROTOCOL_SHA256 = "0a82650fab5e41f5e34ccd804aa83ba8d714619195402130dd16c4da7f2d4547"
CQ5_AGGREGATE_SHA256 = "d53a1202b80e29a745780bfbfc792b97099149913de9f3cf85186fc35db0af9b"
SOURCE_POLICY_SHA256 = "57f8499830c94503353e529e9229f79d9f3e9afdec620b69ac4113b268a816c3"
EXPECTED_PARTICIPANT_COUNT = 1928

FLAGS = {
    "patient_content_emitted": False,
    "counts_or_values_emitted": False,
    "model_loaded": False,
    "effect_fitted": False,
    "historical_effect_rerun": False,
    "official_test_used": False,
}
PHASES = (
    "authentication", "first_source_projection", "between_pass_authentication",
    "second_source_projection", "exact_private_replay", "final_authentication", "completed",
)

# Files hashed into the D117 source protocol. The clinical, effect and reporting
# modules are not part of this step. Code used by CF2 and CQ5 is checked through
# the hashes saved in their protocols.
CODE = (
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D117_RECORDED_CONTRAST_CONTRACT.txt",
    "run_bran_recorded_contrast_source_d117.py",
    "test_run_bran_recorded_contrast_source_d117.py",
    "bran_recorded_contrast_source_d117.py",
    "tests/test_bran_recorded_contrast_source_d117.py",
    "bran_community_function_support_v1.py",
    "bran_community_exam_cf1c.py",
    "run_bran_community_exam_cf1c.py",
    "run_bran_community_function_support_v2.py",
    "bran_ocular_cq5_io.py",
    "bran_photopic_contrast_pc1.py",
    "bran_vision_logmar_preflight_io_v2.py",
    "run_bran_ocular_cq5.py",
    "run_bran_community_function_cf2.py",
    "bran_community_function_r7_cf2.py",
    "bran_community_function_readout_cf2.py",
    "run_bran_community_function_support_v3.py",
    "bran_visual_function_io_v1.py",
    "patient_atlas_raw_audit.py",
    "patient_atlas_real_data.py",
    "patient_atlas_preflight.py",
    "patient_atlas_disease_folds.py",
    "patient_atlas_disease_targets.py",
    "patient_atlas_disease_readout.py",
    "patient_atlas_disease_group_readout.py",
    "patient_atlas_aireadi_v5_evaluation.py",
    "patient_atlas_prospective_policy.py",
    "patient_atlas_v6_2_expanded_endpoint_evaluation.py",
    "patient_atlas_v6_2_expanded_endpoint_atlas.py",
    "patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer.py",
    "patient_atlas_preprocessing.py",
    "run_patient_atlas_v6_2_screening.py",
    "run_patient_atlas_v6_2_expanded_endpoint_evaluation.py",
    "eval_soft_patient_atlas.py",
    "run_bran_anchor_ablation_v2.py",
    "run_bran_overnight_diagnostic_v1.py",
    "bran_independent_coverage_experiment_v1.py",
    "bran_clinical_semantics_v1.py",
    "bran_multisource_protocol_v2.py",
    "run_bran_multisource_paired_binding_v2.py",
    "bran_multisource_data_v2.py",
    "bran_multisource_batches_v2.py",
    "run_bran_fatigue_grip_source_d79.py",
    "run_bran_multisource_retinal_features_v2.py",
    "run_bran_r7_fixed_state_p1.py",
    "run_bran_r7_head_blocks_i1.py",
    "run_bran_robust_clinical_r7.py",
    "audit_bran_robust_clinical_r7_v2.py",
    "PATIENT_ATLAS_FEATURE_REGISTRY.json",
)

CACHE_KEYS = (
    "c59", "cm59", "retina384", "retina_mask", "age_value", "age_lower",
    "age_upper", "age_kind", "age_observed", "folds", "eligible_feature_indices",
    "names", "context_clinical5", "contextmask", "photo2", "photo_observed",
    "y", "target_observed", "history4", "history_mask4", "clinical_observed",
    "eligible", "common",
)


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular(path: Path, *, mode: int | None = None) -> os.stat_result:
    info = os.lstat(path)
    require(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode) and info.st_nlink == 1)
    if mode is not None:
        require(stat.S_IMODE(info.st_mode) == mode)
    return info


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 5_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict, *, mode: int = 0o600) -> None:
    require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts)
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT.resolve()))
        _regular(path)
        result[name] = _sha(path)
    return result


def _parent_code_hashes(protocol: dict) -> dict[str, str]:
    hashes = protocol.get("code_sha256")
    if hashes is None and type(protocol.get("binding")) is dict:
        hashes = protocol["binding"].get("code_sha256")
    require(type(hashes) is dict and bool(hashes))
    for name, pin in hashes.items():
        relative = Path(name)
        require(type(name) is str and not relative.is_absolute() and ".." not in relative.parts and _hex(pin))
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT.resolve()) and _sha(path) == pin)
    return dict(hashes)


def _validate_fold4(cf2_binding: dict) -> tuple[dict, dict]:
    r7 = cf2_binding.get("r7")
    require(type(r7) is dict and type(r7.get("source_binding")) is dict
            and type(r7.get("checkpoint_manifest")) is dict)
    source_binding = r7["source_binding"]
    manifest = r7["checkpoint_manifest"]
    rows = manifest.get("folds")
    require(manifest.get("component_role") == "R" and type(rows) is list and len(rows) == 5)
    require([row.get("fold") if type(row) is dict else None for row in rows] == list(range(5)))
    require(type(source_binding.get("inner_fold_sha256")) is list
            and len(source_binding["inner_fold_sha256"]) == 5
            and type(source_binding.get("transform_sha256")) is list
            and len(source_binding["transform_sha256"]) == 5)
    for key in ("outer_fold_sha256", *("inner_fold_sha256", "transform_sha256")):
        values = source_binding.get(key)
        if key == "outer_fold_sha256":
            require(_hex(values))
        else:
            require(all(_hex(value) for value in values))
    fold4 = rows[4]
    binding, checkpoint = fold4.get("binding"), fold4.get("checkpoint_sha256")
    require(type(binding) is dict and _hex(checkpoint)
            and binding.get("fold") == 4 and binding.get("role") == "R"
            and binding.get("training_recipe") == "robust_clinical_r7"
            and binding.get("outer_fold_sha256") == source_binding["outer_fold_sha256"]
            and binding.get("inner_fold_sha256") == source_binding["inner_fold_sha256"][4]
            and binding.get("transform_sha256") == source_binding["transform_sha256"][4]
            and _hex(binding.get("clinical_field_order_sha256")))
    return source_binding, {"fold": 4, "checkpoint_sha256": checkpoint, "binding": binding}


def _saved_parents() -> dict:
    """Check the saved CF2 and CQ5 run files by hash and status.

    Their aggregate files are hashed but not read.
    """
    cf2_protocol_path = CF2_OUT / "protocol.json"
    cf2_aggregate_path = CF2_OUT / "aggregate.json"
    cf2_completed_path = CF2_OUT / "completed.json"
    require(_hex(CF2_PROTOCOL_SHA256) and _sha(cf2_protocol_path) == CF2_PROTOCOL_SHA256)
    cf2 = _read(cf2_protocol_path)
    cf2_terminal = _read(cf2_completed_path)
    cf2_aggregate_sha256 = _sha(cf2_aggregate_path)
    require(cf2.get("schema") == "bran-community-function-cf2-protocol-v1"
            and type(cf2.get("binding")) is dict
            and cf2_terminal.get("status") == "completed_pending_independent_replay"
            and cf2_terminal.get("protocol_sha256") == CF2_PROTOCOL_SHA256
            and cf2_terminal.get("aggregate_sha256") == cf2_aggregate_sha256
            and cf2_terminal.get("patient_level_output_emitted") is False)
    replay = _read(CF2_REPLAY)
    require(replay.get("status") == "independent_source_state_readout_bootstrap_replay_passed"
            and replay.get("protocol_sha256") == CF2_PROTOCOL_SHA256
            and replay.get("aggregate_sha256") == cf2_aggregate_sha256
            and replay.get("patient_level_output_emitted") is False)
    cf2_codes = _parent_code_hashes(cf2)
    cf2_binding = cf2["binding"]
    r7_source_binding, fold4 = _validate_fold4(cf2_binding)

    cq5_protocol_path = CQ5_OUT / "protocol.json"
    cq5_aggregate_path = CQ5_OUT / "aggregate.json"
    cq5_terminal_path = CQ5_OUT / "completed.json"
    cq5_audit_path = CQ5_OUT / "audit.json"
    require(_sha(cq5_protocol_path) == CQ5_PROTOCOL_SHA256
            and _sha(cq5_aggregate_path) == CQ5_AGGREGATE_SHA256)
    cq5 = _read(cq5_protocol_path)
    cq5_terminal = _read(cq5_terminal_path)
    cq5_audit = _read(cq5_audit_path)
    require(cq5.get("schema") == "bran-ocular-cq5-protocol-v1"
            and type(cq5.get("binding")) is dict
            and cq5["binding"].get("cf2_binding") == cf2_binding
            and cq5_terminal.get("status") == "unsupported_source_support"
            and cq5_terminal.get("protocol_sha256") == CQ5_PROTOCOL_SHA256
            and cq5_terminal.get("aggregate_sha256") == CQ5_AGGREGATE_SHA256
            and cq5_terminal.get("patient_level_output_emitted") is False
            and cq5_audit.get("status") == "independent_source_state_readout_replay_passed"
            and cq5_audit.get("protocol_sha256") == CQ5_PROTOCOL_SHA256
            and cq5_audit.get("aggregate_sha256") == CQ5_AGGREGATE_SHA256
            and cq5_audit.get("patient_level_output_emitted") is False)
    cq5_codes = _parent_code_hashes(cq5)
    return {
        "cf2_binding": cf2_binding,
        "r7_source_binding": r7_source_binding,
        "r7_fold4": fold4,
        "parent_code_sha256": {**cf2_codes, **cq5_codes},
        "lineage_sha256": hashlib.sha256(json.dumps(
            {"cf2_binding": cf2_binding, "cq5_protocol_sha256": CQ5_PROTOCOL_SHA256},
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest(),
        "receipts": {
            "cf2_protocol_sha256": CF2_PROTOCOL_SHA256,
            "cf2_aggregate_sha256": cf2_aggregate_sha256,
            "cf2_replay_sha256": _sha(CF2_REPLAY),
            "cq5_protocol_sha256": CQ5_PROTOCOL_SHA256,
            "cq5_aggregate_sha256": CQ5_AGGREGATE_SHA256,
            "cq5_completed_sha256": _sha(cq5_terminal_path),
            "cq5_audit_sha256": _sha(cq5_audit_path),
        },
    }


def _source_authentication(dataset_root: Path, clinical_project_root: Path) -> dict:
    """Check the current sources and the saved runs this step depends on.

    This covers the source file hashes, the source policy, the support file, the folds and
    the saved CF2 and CQ5 runs.
    """
    require(_sha(CONTRACT) == CONTRACT_SHA256)
    parents = _saved_parents()
    current_code = code_hashes()
    import run_bran_community_function_support_v2 as prior_support
    protocol, paths, source_pins = prior_support.authenticate()
    require(Path(dataset_root).resolve() == Path(protocol["data_roots"]["dataset_root"]).resolve())
    import patient_atlas_preflight as preflight
    import patient_atlas_real_data as real_data
    policy, policy_sha = real_data._read_policy(ROOT)
    require(policy_sha == SOURCE_POLICY_SHA256 == preflight.SOURCE_POLICY_SHA256)
    current_sources = real_data._verify_source_hashes(
        policy, dataset_root=Path(dataset_root).resolve(),
        clinical_project_root=Path(clinical_project_root).resolve())
    expected = policy.get("source_hashes")
    require(type(expected) is dict and current_sources == expected)
    require(source_pins["participants"] == current_sources["participants_tsv"]
            and source_pins["measurement"] == current_sources["measurement_csv"]
            and source_pins["visits"] == current_sources["visit_occurrence_csv"])
    from patient_atlas_v6_2_expanded_endpoint_evaluation import (
        FROZEN_SUPPORT_RECEIPT_NAME, FROZEN_SUPPORT_RECEIPT_SHA256,
        load_eligible_support_receipt,
    )
    support = load_eligible_support_receipt(
        ROOT / FROZEN_SUPPORT_RECEIPT_NAME, project_root=ROOT)
    require(support.receipt_sha256 == FROZEN_SUPPORT_RECEIPT_SHA256
            and _hex(support.receipt_sha256))
    return {
        "contract_sha256": CONTRACT_SHA256,
        "source_policy_sha256": policy_sha,
        "source_hashes": current_sources,
        "support_source_pins": dict(source_pins),
        "support_protocol_sha256": prior_support.SOURCE_PIN,
        "source_support_receipt_sha256": support.receipt_sha256,
        "source_paths": paths,
        "outer_fold_sha256": parents["r7_source_binding"]["outer_fold_sha256"],
        "inner_fold_sha256": list(parents["r7_source_binding"]["inner_fold_sha256"]),
        "r7_source_binding": parents["r7_source_binding"],
        "r7_fold4": parents["r7_fold4"],
        "lineage_sha256": parents["lineage_sha256"],
        "parent_receipts": parents["receipts"],
        "parent_code_sha256": parents["parent_code_sha256"],
        "code_sha256": current_code,
    }


def _make_projection(dataset_root: Path, clinical_project_root: Path, snapshot: dict):
    """Load the AI-READI context and build one projection from freshly opened files."""
    import bran_recorded_contrast_source_d117 as parser
    import run_bran_community_function_support_v2 as prior_support
    from bran_independent_coverage_experiment_v1 import _local_canonical_ids
    from patient_atlas_v6_2_expanded_endpoint_evaluation import (
        EXACT_INNER_FOLD_ASSIGNMENT_SHA256, EXACT_OUTER_FOLD_HASH,
        FROZEN_SUPPORT_RECEIPT_NAME, FROZEN_SUPPORT_RECEIPT_SHA256,
        load_eligible_support_receipt, validate_support_against_observed,
    )
    from run_patient_atlas_v6_2_expanded_endpoint_evaluation import _load_actual_v6_2_context
    import run_bran_anchor_ablation_v2 as anchor
    import run_bran_overnight_diagnostic_v1 as fold_builder
    import run_bran_community_exam_cf1c as exam
    import bran_ocular_cq5_io as acuity
    import patient_atlas_real_data as real_data
    import bran_multisource_protocol_v2 as protocol_helpers

    support = load_eligible_support_receipt(
        ROOT / FROZEN_SUPPORT_RECEIPT_NAME, project_root=ROOT)
    context = _load_actual_v6_2_context(
        root=ROOT, dataset_root=dataset_root,
        clinical_project_root=clinical_project_root, support=support)
    folds = np.asarray(context["outer_assignment"])
    require(folds.dtype.kind in "iu" and folds.shape == (EXPECTED_PARTICIPANT_COUNT,)
            and set(folds.tolist()) == set(range(5))
            and snapshot["outer_fold_sha256"] == EXACT_OUTER_FOLD_HASH
            and support.receipt_sha256 == FROZEN_SUPPORT_RECEIPT_SHA256
            and support.receipt_sha256 == snapshot["source_support_receipt_sha256"])
    validate_support_against_observed(
        support, context["labels_by_source"], context["observed_by_source"], folds)
    require(len(support.eligible_sources) == 26)
    for fold in range(5):
        _, inner_hash = fold_builder._inner_context(context, np.flatnonzero(folds != fold), fold)
        require(inner_hash == EXACT_INNER_FOLD_ASSIGNMENT_SHA256[fold]
                == snapshot["inner_fold_sha256"][fold])

    raw = context["raw_cohort"]
    feature = context["feature_cohort"]
    ids = _local_canonical_ids(raw.patient_ids)
    require(tuple(map(str, feature.patient_ids)) == ids
            and set(str(value).strip().lower() for value in raw.split_labels) <= {"train", "val"})
    c59, cm59, eligible_matrix, retina384, retina_mask, names = anchor._actual_arrays(ROOT, context)
    c59 = np.asarray(c59)
    cm59 = np.asarray(cm59, dtype=bool)
    eligible_matrix = np.asarray(eligible_matrix, dtype=bool)
    names = tuple(names)
    require(c59.shape == cm59.shape == (len(ids), 59)
            and eligible_matrix.shape == (len(ids), 59)
            and names == tuple(real_data._load_registry(ROOT)[0]))
    require(protocol_helpers.digest(list(names))
            == snapshot["r7_fold4"]["binding"]["clinical_field_order_sha256"])
    eligible_indices = tuple(anchor.ELIGIBLE_CONTINUOUS_INDICES)
    require(len(eligible_indices) == 43 and eligible_indices == tuple(
        int(index) for index in np.flatnonzero(eligible_matrix[0, :48])))
    require(np.array_equal(eligible_matrix[:, :48],
                           np.broadcast_to(eligible_matrix[0, :48], eligible_matrix[:, :48].shape)))
    retina_mask = np.asarray(retina_mask, dtype=bool)
    retina384 = np.asarray(retina384)
    require(retina_mask.shape == (len(ids),) and retina384.shape == (len(ids), 384)
            and np.isfinite(retina384[retina_mask]).all())

    ages = np.asarray(raw.ages, dtype=np.float64)
    age_kind = np.where(np.isfinite(ages) & (ages >= 0), 0, 3).astype(np.int64)
    age_value = ages.copy()
    age_value[age_kind == 3] = np.nan
    age_lower = np.full(len(ids), np.nan, dtype=np.float64)
    age_upper = np.full(len(ids), np.nan, dtype=np.float64)
    age_observed = age_kind == 0

    context_names = parser.CONTEXT_NAMES
    context_indices = tuple(names.index(name) for name in context_names)
    context5 = np.asarray(c59[:, context_indices], dtype=np.float64).copy()
    contextmask = np.asarray(cm59[:, context_indices], dtype=bool).copy()
    history_names = parser.HISTORY_NAMES
    require(set(context["labels_by_source"]) == set(context["observed_by_source"]))
    history4 = np.column_stack([context["labels_by_source"][name] for name in history_names])
    history_mask4 = np.column_stack([context["observed_by_source"][name] for name in history_names])
    endpoints = tuple(prior_support.EXPECTED_ELIGIBLE_SOURCE_CODES)
    require(len(endpoints) == 26 and len(set(endpoints)) == 26)

    source_paths = snapshot["source_paths"]
    require(set(source_paths) == {"participants", "visits", "measurement"}
            and Path(source_paths["participants"]).is_file()
            and Path(source_paths["visits"]).is_file()
            and Path(source_paths["measurement"]).is_file())
    with Path(source_paths["participants"]).open("r", newline="", encoding="utf-8-sig") as participants, \
            Path(source_paths["visits"]).open("r", newline="", encoding="utf-8-sig") as visits, \
            Path(source_paths["measurement"]).open("r", newline="", encoding="utf-8-sig") as labels, \
            Path(source_paths["measurement"]).open("r", newline="", encoding="utf-8-sig") as mars, \
            Path(source_paths["measurement"]).open("r", newline="", encoding="utf-8-sig") as photopic:
        projection = parser.project_source(
            participants, visits, labels, mars, photopic, ids,
            c59=c59, cm59=cm59, clinical_names=names,
            eligible_input_indices=eligible_indices, endpoint_names=endpoints,
            retina384=retina384, retina_mask=np.asarray(retina_mask, dtype=bool),
            age_value=age_value, age_lower=age_lower, age_upper=age_upper,
            age_kind=age_kind, age_observed=age_observed, folds=folds,
            context_clinical5=context5, contextmask=contextmask,
            history4=history4, history_mask4=history_mask4,
        )
    require(parser.validate_projection(projection)
            and projection.names == names
            and projection.eligible_feature_indices == eligible_indices
            and support.receipt_sha256 == snapshot["source_support_receipt_sha256"])
    return projection


def _cache_arrays(projection) -> dict[str, np.ndarray]:
    import bran_recorded_contrast_source_d117 as parser
    require(parser.validate_projection(projection))
    arrays = {
        "c59": projection.c59,
        "cm59": projection.cm59,
        "retina384": projection.retina384,
        "retina_mask": projection.retina_mask,
        "age_value": projection.age_value,
        "age_lower": projection.age_lower,
        "age_upper": projection.age_upper,
        "age_kind": projection.age_kind,
        "age_observed": projection.age_observed,
        "folds": projection.folds,
        "eligible_feature_indices": np.asarray(projection.eligible_feature_indices, dtype=np.int64),
        "names": np.asarray(projection.names, dtype=np.str_),
        "context_clinical5": projection.context_clinical5,
        "contextmask": projection.contextmask,
        "photo2": projection.photo2,
        "photo_observed": projection.photo_observed,
        "y": projection.y,
        "target_observed": projection.target_observed,
        "history4": projection.history4,
        "history_mask4": projection.history_mask4,
        "clinical_observed": projection.clinical_observed,
        "eligible": projection.eligible,
        "common": projection.eligible,
    }
    require(set(arrays) == set(CACHE_KEYS))
    result = {}
    for name, value in arrays.items():
        array = np.array(value, copy=True, order="C")
        require(array.dtype.kind in "biufU" and array.dtype.kind != "O")
        result[name] = array
    _validate_cache_arrays(result)
    return result


def _validate_cache_arrays(arrays: dict[str, np.ndarray]) -> bool:
    require(type(arrays) is dict and set(arrays) == set(CACHE_KEYS))
    require(all(type(value) is np.ndarray and value.dtype.kind in "biufU"
                and value.dtype.kind != "O" for value in arrays.values()))
    n = arrays["folds"].shape[0]
    require(n > 0 and arrays["c59"].shape == arrays["cm59"].shape == (n, 59)
            and arrays["retina384"].shape == (n, 384) and arrays["retina_mask"].shape == (n,)
            and arrays["age_value"].shape == arrays["age_lower"].shape
            == arrays["age_upper"].shape == arrays["age_kind"].shape
            == arrays["age_observed"].shape == arrays["folds"].shape
            and arrays["eligible_feature_indices"].shape == (43,)
            and arrays["names"].shape == (59,)
            and arrays["context_clinical5"].shape == arrays["contextmask"].shape == (n, 5)
            and arrays["photo2"].shape == (n, 2)
            and arrays["photo_observed"].shape == arrays["y"].shape
            == arrays["target_observed"].shape == arrays["clinical_observed"].shape
            == arrays["eligible"].shape == arrays["common"].shape == (n,)
            and arrays["history4"].shape == arrays["history_mask4"].shape == (n, 4))
    require(arrays["cm59"].dtype == np.dtype(bool)
            and arrays["retina_mask"].dtype == arrays["age_observed"].dtype == np.dtype(bool)
            and arrays["contextmask"].dtype == arrays["photo_observed"].dtype == np.dtype(bool)
            and arrays["target_observed"].dtype == arrays["history_mask4"].dtype == np.dtype(bool)
            and arrays["clinical_observed"].dtype == arrays["eligible"].dtype
            == arrays["common"].dtype == np.dtype(bool)
            and arrays["folds"].dtype.kind in "iu"
            and arrays["eligible_feature_indices"].dtype.kind in "iu"
            and arrays["names"].dtype.kind == "U")
    require(np.array_equal(arrays["eligible"], arrays["common"])
            and np.array_equal(arrays["target_observed"], np.isfinite(arrays["y"]))
            and np.array_equal(arrays["age_observed"], arrays["age_kind"] == 0)
            and np.isin(arrays["folds"], (0, 1, 2, 3, 4)).all()
            and set(arrays["folds"].tolist()) == set(range(5))
            and len(set(arrays["names"].tolist())) == 59
            and np.array_equal(arrays["clinical_observed"],
                               np.any(arrays["cm59"][:, arrays["eligible_feature_indices"]], axis=1)))
    for name, mask in (("c59", arrays["cm59"]), ("retina384", arrays["retina_mask"]),
                       ("context_clinical5", arrays["contextmask"]),
                       ("photo2", np.broadcast_to(arrays["photo_observed"][:, None], (n, 2))),
                       ("history4", arrays["history_mask4"])):
        values = arrays[name]
        require(np.isfinite(values[mask]).all())
    require(np.all(arrays["c59"][~arrays["cm59"]] == 0.0)
            and np.all(arrays["retina384"][~arrays["retina_mask"]] == 0.0)
            and np.all(arrays["context_clinical5"][~arrays["contextmask"]] == 0.0)
            and np.all(arrays["history4"][~arrays["history_mask4"]] == 0.0)
            and np.isnan(arrays["photo2"][~np.broadcast_to(arrays["photo_observed"][:, None], (n, 2))]).all()
            and np.isnan(arrays["y"][~arrays["target_observed"]]).all()
            and np.isin(arrays["history4"][arrays["history_mask4"]], (0.0, 1.0)).all())
    age_kind = arrays["age_kind"]
    reported = age_kind == 0
    interval = age_kind == 1
    right_censored = age_kind == 2
    unknown = age_kind == 3
    require(np.isin(age_kind, (0, 1, 2, 3)).all()
            and np.isfinite(arrays["age_value"][reported]).all()
            and np.all(arrays["age_value"][reported] >= 0)
            and np.isfinite(arrays["age_lower"][interval | right_censored]).all()
            and np.all(arrays["age_lower"][interval | right_censored] >= 0)
            and np.isfinite(arrays["age_upper"][interval]).all()
            and np.all(arrays["age_upper"][interval] >= arrays["age_lower"][interval])
            and np.isnan(arrays["age_value"][~reported]).all()
            and np.isnan(arrays["age_upper"][right_censored | unknown]).all()
            and np.isnan(arrays["age_lower"][unknown]).all())
    for column, name in enumerate(("hba1c", "glucose", "vit_bmi_vsorres",
                                   "vit_sysbp_vsorres", "vit_diabp_vsorres")):
        positions = np.flatnonzero(arrays["names"] == name)
        require(len(positions) == 1)
        source_index = int(positions[0])
        require(np.array_equal(arrays["contextmask"][:, column], arrays["cm59"][:, source_index])
                and np.array_equal(
                    arrays["context_clinical5"][arrays["contextmask"][:, column], column],
                    arrays["c59"][arrays["cm59"][:, source_index], source_index]))
    return True


def _save_cache(arrays: dict[str, np.ndarray]) -> str:
    _validate_cache_arrays(arrays)
    require(not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink())
    parent = PRIVATE_DIR.parent
    require(parent.is_dir() and not parent.is_symlink())
    PRIVATE_DIR.mkdir(mode=0o700)
    require(stat.S_IMODE(os.lstat(PRIVATE_DIR).st_mode) == 0o700)
    fd = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    _regular(CACHE, mode=0o600)
    return _sha(CACHE)


def _binding(snapshot: dict) -> dict:
    return {
        "schema": SCHEMA + "-binding",
        "contract_sha256": snapshot["contract_sha256"],
        "source_policy_sha256": snapshot["source_policy_sha256"],
        "source_hashes": dict(snapshot["source_hashes"]),
        "support_source_pins": dict(snapshot["support_source_pins"]),
        "support_protocol_sha256": snapshot["support_protocol_sha256"],
        "source_support_receipt_sha256": snapshot.get("source_support_receipt_sha256"),
        "outer_fold_sha256": snapshot["outer_fold_sha256"],
        "inner_fold_sha256": list(snapshot["inner_fold_sha256"]),
        "r7_source_binding": snapshot["r7_source_binding"],
        "r7_fold4": snapshot["r7_fold4"],
        "lineage_sha256": snapshot["lineage_sha256"],
        "parent_receipts": dict(snapshot["parent_receipts"]),
        "parent_code_sha256": dict(snapshot["parent_code_sha256"]),
        "code_sha256": dict(snapshot["code_sha256"]),
    }


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir())
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _failure(phase: str, error: BaseException) -> None:
    if not OUT.is_dir() or (OUT / "completed.json").exists() or (OUT / "failure.json").exists():
        return
    allowed = {Path(name).name for name in CODE}
    sites = []
    trace = error.__traceback__
    while trace:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in allowed:
            sites.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    _write(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
        "phase": phase if phase in PHASES else "authentication",
        "code_sites": sites[-8:], "exception_text_serialized": False, **FLAGS,
    })


def run(dataset_root: str | Path | None = None,
        clinical_project_root: str | Path | None = None) -> dict:
    """Run both source passes on the given data roots.

    Returns early when SOURCE_EXECUTION_ADMITTED is not True.
    """
    if SOURCE_EXECUTION_ADMITTED is not True:
        return {"status": "source_execution_disabled", **FLAGS}
    require(dataset_root is not None and clinical_project_root is not None)
    phase = "authentication"
    output_created = False
    try:
        from run_bran_fatigue_grip_source_d79 import _locked_quiet
        with _locked_quiet():
            require(not OUT.exists() and not OUT.is_symlink()
                    and not AUDIT.exists() and not AUDIT.is_symlink()
                    and not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink())
            OUT.mkdir(mode=0o700)
            output_created = True
            snapshot = _source_authentication(Path(dataset_root), Path(clinical_project_root))
            frozen = _binding(snapshot)
            _write(OUT / "protocol.json", {
                "schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
                "binding": frozen,
                "source_projection": {
                    "pass_count": 2, "combined_support_is_single_boolean": True,
                    "cache_schema": list(CACHE_KEYS), "cache_allow_pickle": False,
                    "cache_mode": "0600", "patient_content_emitted": False,
                },
                "source_bytes_reauthenticated_before_between_after": True,
                **FLAGS,
            })
            protocol_sha = _sha(OUT / "protocol.json")
            phase = "first_source_projection"
            _progress(phase)
            first = _make_projection(Path(dataset_root), Path(clinical_project_root), snapshot)

            phase = "between_pass_authentication"
            _progress(phase)
            middle = _source_authentication(Path(dataset_root), Path(clinical_project_root))
            require(_binding(middle) == frozen and _sha(OUT / "protocol.json") == protocol_sha)

            phase = "second_source_projection"
            _progress(phase)
            second = _make_projection(Path(dataset_root), Path(clinical_project_root), middle)
            phase = "exact_private_replay"
            _progress(phase)
            import bran_recorded_contrast_source_d117 as parser
            require(parser.exact_equal(first, second))

            phase = "final_authentication"
            _progress(phase)
            final = _source_authentication(Path(dataset_root), Path(clinical_project_root))
            require(_binding(final) == frozen and _sha(OUT / "protocol.json") == protocol_sha)
            require(first.combined_support is second.combined_support)
            cache_sha = None
            if first.combined_support:
                cache_sha = _save_cache(_cache_arrays(first))
            status = "supported_source_projection" if first.combined_support else "unsupported_source_support"
            aggregate = {
                "schema": SCHEMA + "-aggregate", "status": status,
                "protocol_sha256": protocol_sha,
                "combined_source_support": first.combined_support,
                "exact_private_replay_equal": True,
                "cache_sha256": cache_sha,
                "cache_saved": cache_sha is not None,
                "source_bytes_reauthenticated_before_between_after": True,
                **FLAGS,
            }
            _write(OUT / "aggregate.json", aggregate)
            phase = "completed"
            _progress(phase)
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed", "status": status,
                "protocol_sha256": protocol_sha,
                "aggregate_sha256": _sha(OUT / "aggregate.json"),
                "progress_sha256": _sha(OUT / "progress.json"), **FLAGS,
            })
        return {"status": status, "combined_source_support": first.combined_support, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if (type(error) is ValueError and error.args == ("d79_lock_held",)
                and not OUT.exists() and not OUT.is_symlink()
                and not AUDIT.exists() and not AUDIT.is_symlink()
                and not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink()):
            return {"status": "busy_no_execution", **FLAGS}
        if output_created:
            _failure(phase, error)
        return {"status": "closed_technical_failure", **FLAGS}


def _validate_saved(require_audit: bool = True) -> dict:
    require(type(require_audit) is bool)
    require(OUT.is_dir() and not OUT.is_symlink() and not (OUT / "failure.json").exists())
    expected = {"protocol.json", "aggregate.json", "completed.json", "progress.json"}
    require({item.name for item in OUT.iterdir()} == expected)
    require(all(item.is_file() and not item.is_symlink() and item.stat().st_nlink == 1
                for item in OUT.iterdir()))
    protocol = _read(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    completed = _read(OUT / "completed.json")
    progress = _read(OUT / "progress.json")
    psha, asha, csha, prsha = (_sha(OUT / name) for name in
                                ("protocol.json", "aggregate.json", "completed.json", "progress.json"))
    binding = protocol.get("binding")
    require(type(binding) is dict)
    parents = _saved_parents()
    from patient_atlas_v6_2_expanded_endpoint_evaluation import (
        FROZEN_SUPPORT_RECEIPT_NAME, FROZEN_SUPPORT_RECEIPT_SHA256,
    )
    import patient_atlas_real_data as real_data
    saved_policy, saved_policy_sha = real_data._read_policy(ROOT)
    require(_sha(ROOT / "PATIENT_ATLAS_SOURCE_POLICY.json") == SOURCE_POLICY_SHA256
            and saved_policy_sha == SOURCE_POLICY_SHA256
            and _sha(ROOT / FROZEN_SUPPORT_RECEIPT_NAME) == FROZEN_SUPPORT_RECEIPT_SHA256
            and binding.get("source_policy_sha256") == SOURCE_POLICY_SHA256
            and binding.get("source_support_receipt_sha256") == FROZEN_SUPPORT_RECEIPT_SHA256
            and binding.get("outer_fold_sha256") == parents["r7_source_binding"]["outer_fold_sha256"]
            and binding.get("inner_fold_sha256") == parents["r7_source_binding"]["inner_fold_sha256"]
            and binding.get("r7_source_binding") == parents["r7_source_binding"]
            and binding.get("r7_fold4") == parents["r7_fold4"]
            and binding.get("lineage_sha256") == parents["lineage_sha256"]
            and binding.get("parent_receipts") == parents["receipts"]
            and binding.get("parent_code_sha256") == parents["parent_code_sha256"])
    source_hashes = binding.get("source_hashes")
    support_pins = binding.get("support_source_pins")
    require(type(source_hashes) is dict and source_hashes == saved_policy.get("source_hashes")
        and set(source_hashes) == {
        "participants_tsv", "participants_json", "measurement_csv", "observation_csv",
        "visit_occurrence_csv", "retinal_manifest_tsv", "eye_embedding_npy",
        "eye_embedding_metadata_parquet",
    } and all(_hex(value) for value in source_hashes.values())
        and type(support_pins) is dict and set(support_pins) == {"participants", "measurement", "visits"}
        and support_pins["participants"] == source_hashes["participants_tsv"]
        and support_pins["measurement"] == source_hashes["measurement_csv"]
        and support_pins["visits"] == source_hashes["visit_occurrence_csv"]
        and binding.get("support_protocol_sha256") == "58d742a4c00219efce99b03f4ae8c64223afbe355ca4e0d0448274870d06e179")
    require(_sha(CONTRACT) == CONTRACT_SHA256
            and protocol.get("schema") == SCHEMA + "-protocol"
            and protocol.get("status") == "frozen_before_source_projection"
            and binding.get("schema") == SCHEMA + "-binding"
            and binding.get("contract_sha256") == CONTRACT_SHA256
            and binding.get("code_sha256") == code_hashes())
    source_projection = protocol.get("source_projection")
    require(type(source_projection) is dict
            and source_projection.get("pass_count") == 2
            and source_projection.get("combined_support_is_single_boolean") is True
            and source_projection.get("cache_schema") == list(CACHE_KEYS)
            and source_projection.get("cache_allow_pickle") is False
            and source_projection.get("cache_mode") == "0600"
            and source_projection.get("patient_content_emitted") is False
            and protocol.get("source_bytes_reauthenticated_before_between_after") is True
            and all(protocol.get(key) is value for key, value in FLAGS.items()))
    expected_status = ("supported_source_projection"
                       if aggregate.get("combined_source_support") is True
                       else "unsupported_source_support")
    require(aggregate.get("schema") == SCHEMA + "-aggregate"
            and aggregate.get("protocol_sha256") == psha
            and type(aggregate.get("combined_source_support")) is bool
            and aggregate.get("status") == expected_status
            and aggregate.get("exact_private_replay_equal") is True
            and aggregate.get("cache_saved") is aggregate["combined_source_support"]
            and aggregate.get("source_bytes_reauthenticated_before_between_after") is True
            and all(aggregate.get(key) is value for key, value in FLAGS.items()))
    require(completed.get("schema") == SCHEMA + "-completed"
            and completed.get("status") == aggregate["status"]
            and completed.get("protocol_sha256") == psha
            and completed.get("aggregate_sha256") == asha
            and completed.get("progress_sha256") == prsha
            and all(completed.get(key) is value for key, value in FLAGS.items()))
    require(progress.get("schema") == SCHEMA + "-progress" and progress.get("phase") == "completed"
            and all(progress.get(key) is value for key, value in FLAGS.items()))

    cache_sha = None
    if aggregate["combined_source_support"]:
        require(PRIVATE_DIR.is_dir() and not PRIVATE_DIR.is_symlink()
                and stat.S_IMODE(os.lstat(PRIVATE_DIR).st_mode) == 0o700
                and {item.name for item in PRIVATE_DIR.iterdir()} == {CACHE.name})
        _regular(CACHE, mode=0o600)
        cache_sha = _sha(CACHE)
        require(cache_sha == aggregate.get("cache_sha256"))
    else:
        require(aggregate.get("cache_sha256") is None
                and not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink())

    hashes = {"protocol_sha256": psha, "aggregate_sha256": asha,
              "completed_sha256": csha, "progress_sha256": prsha,
              "cache_sha256": cache_sha}
    audit_sha = None
    if require_audit:
        require(AUDIT.is_dir() and not AUDIT.is_symlink()
                and {item.name for item in AUDIT.iterdir()} == {"audit.json"})
        audit_path = AUDIT / "audit.json"
        _regular(audit_path)
        audit = _read(audit_path)
        audit_sha = _sha(audit_path)
        require(audit.get("schema") == SCHEMA + "-audit"
                and audit.get("status") == "saved_source_audit_passed"
                and audit.get("receipt_hashes") == hashes
                and audit.get("source_bytes_read") is False
                and audit.get("cache_decoded") is False
                and audit.get("model_bytes_loaded") is False
                and all(audit.get(key) is value for key, value in FLAGS.items()))
    if require_audit:
        hashes["audit_sha256"] = audit_sha
    return {"status": "saved_source_receipt_authenticated", "protocol": protocol,
            "aggregate": aggregate, "completed": completed,
            "receipt_hashes": hashes, "cache_sha256": cache_sha,
            "source_bytes_read": False, "cache_decoded": False,
            "model_bytes_loaded": False, **FLAGS}


def saved_receipt(require_audit: bool = True) -> dict:
    """Check the saved D117 outputs and the cache hash.

    The sources are not read and the cache is not decoded.
    """
    return _validate_saved(require_audit=require_audit)


def authenticate_saved(require_audit: bool = True) -> dict:
    """Alias of saved_receipt used by the clinical step."""
    return saved_receipt(require_audit=require_audit)


def audit_saved() -> dict:
    """Check the saved outputs and write audit.json with their hashes.

    The sources and the cache contents are not read.
    """
    try:
        from run_bran_fatigue_grip_source_d79 import _locked_quiet
        with _locked_quiet():
            require(not AUDIT.exists() and not AUDIT.is_symlink())
            receipt = saved_receipt(require_audit=False)
            AUDIT.mkdir(mode=0o700)
            _write(AUDIT / "audit.json", {
                "schema": SCHEMA + "-audit", "status": "saved_source_audit_passed",
                "receipt_hashes": receipt["receipt_hashes"],
                "source_bytes_read": False, "cache_decoded": False,
                "model_bytes_loaded": False, **FLAGS,
            })
        return {"status": "saved_source_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return {"status": "closed_saved_audit_failure", **FLAGS}


def load_private_cache() -> dict[str, np.ndarray]:
    """Load the cached source arrays for the clinical step.

    The saved outputs and the cache hash are checked first.
    """
    receipt = saved_receipt(require_audit=True)
    require(receipt["aggregate"]["combined_source_support"] is True
            and receipt["cache_sha256"] is not None)
    _regular(CACHE, mode=0o600)
    with np.load(CACHE, allow_pickle=False) as archive:
        require(set(archive.files) == set(CACHE_KEYS))
        arrays = {name: archive[name].copy() for name in CACHE_KEYS}
    _validate_cache_arrays(arrays)
    require(_sha(CACHE) == receipt["cache_sha256"])
    return arrays


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    parser.add_argument("--dataset-root")
    parser.add_argument("--clinical-project-root")
    args = parser.parse_args(argv)
    if args.run:
        result = run(args.dataset_root, args.clinical_project_root)
    else:
        result = audit_saved()
    print(json.dumps({key: value for key, value in result.items()
                      if key in {"status", "combined_source_support", *FLAGS}}, sort_keys=True))
    return 0 if result.get("status") not in {
        "closed_technical_failure", "closed_saved_audit_failure"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
