"""Source qualification and R7 fold-zero condition landscape run for Figure 6D (attempt 4).

No individual values are printed or written. Source and model work runs only
when ENABLED is True and admission_protocol_attempt4.json lists the requested
mode.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parents[2]
NETWORK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NETWORK))

for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "2"

import numpy as np

ADMISSION = NETWORK / "admission_protocol_attempt4.json"
SOURCE_OUT = NETWORK / "source_qualification_attempt4"
RUN_OUT = NETWORK / "run_attempt4"
PRIVATE = ROOT / "private_artifacts" / "bran_figure6_network_attempt4"
EXTERNAL_PROTOCOL = ROOT / "BRAN_EXTERNAL_CBC_COMPARISON_PROTOCOL_V1.json"
PAIRED_PUBLIC = ROOT / "BRAN_MULTISOURCE_PAIRED_BINDING_V2_ATTEMPT1" / "aggregate.json"
DOCUMENTARY_BINDINGS = NETWORK / "documentary_bindings_v1.json"
PAIR_RUNNER = "run_bran_multisource_paired_binding_v2.py"
SOURCE_IO = "bran_september_push_io_v1.py"
P1_RUNNER = "run_bran_r7_fixed_state_p1.py"
R7_RUNNER = "run_bran_robust_clinical_r7.py"
LANDSCAPE = "bran_condition_landscape_v1.py"
MAPPING = "bran_figure6_source_mapping_v1.py"
RUNNER = "run_bran_figure6_network_attempt4.py"
ENABLED = True
ERROR = "figure6_network_runner_failed"
SITE_TO_CODE = {"UW": 0, "UCSD": 1, "UAB": 2}
SITE_LEVELS = (0, 1, 2)
CODE_FILES = (
    "BRAN_EXTERNAL_CBC_COMPARISON_PROTOCOL_V1.json",
    "bran_condition_landscape_v1.py",
    "bran_r7_fixed_state_p1.py",
    "bran_v5_state_routes.py",
    "bran_multisource_age_v2.py",
    "bran_multisource_batches_v2.py",
    "bran_multisource_binding_v3.py",
    "bran_multisource_data_v2.py",
    "bran_multisource_fit_v2.py",
    "bran_multisource_local_sources_v2.py",
    "bran_multisource_model_v2.py",
    "bran_multisource_native_transform_v3.py",
    "bran_multisource_paired_source_v1.py",
    "bran_multisource_protocol_v2.py",
    "bran_multisource_reference_predictions_v2.py",
    "bran_multisource_reference_roles_v2.py",
    "bran_multisource_warmstart_v3.py",
    "bran_september_push_io_v1.py",
    "run_bran_joint_lab_comparison_v1.py",
    "run_bran_multisource_paired_binding_v2.py",
    "run_bran_multisource_retinal_features_v2.py",
    "run_bran_r7_fixed_state_p1.py",
    "run_bran_robust_clinical_r7.py",
    "BRAN_FIGURE_REVISION_2026-10-21_V2/network/bran_figure6_source_mapping_v1.py",
    "BRAN_FIGURE_REVISION_2026-10-21_V2/network/run_bran_figure6_network_attempt4.py",
)


def _require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _digest_array(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _read_json(path, max_bytes=5_000_000):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= max_bytes)

    def unique(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda _: _require(False))
    _require(type(value) is dict)
    return value


def _write_json(path, value, private=False):
    path = Path(path)
    mode = 0o600 if private else 0o644
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _code_hashes():
    return {name: _sha(ROOT / name) for name in CODE_FILES}


def _validate_admission(mode):
    _require(ENABLED is True and mode in ("qualify", "run"))
    admission = _read_json(ADMISSION)
    _require(admission.get("schema") == "bran-figure6-network-admission-v1"
             and admission.get("status") == "reviewed_frozen"
             and admission.get("main_review_token")
             and type(admission.get("enabled_modes")) is list
             and mode in admission.get("enabled_modes", [])
             and "qualify" in admission.get("enabled_modes", [])
             and set(admission.get("enabled_modes", [])) <= {"qualify", "run"}
             and len(set(admission.get("enabled_modes", []))) == len(admission.get("enabled_modes", []))
             and admission.get("code_sha256") == _code_hashes()
             and admission.get("mode_approval", {}).get(mode) is True)
    bindings = admission.get("source_bindings")
    _require(type(bindings) is dict)
    required = (
        "external_protocol_sha256", "dataset_root_sha256", "participants_json_sha256",
        "paired_public_receipt_sha256", "paired_source_receipt_sha256", "row_order_sha256",
        "development_split_sha256", "endpoint_order_sha256", "age_mapping_receipt_sha256",
        "clinical_fraction_receipt_sha256", "site_mapping_receipt_sha256",
        "documentary_bindings_sha256",
        "r7_p1_protocol_sha256", "r7_fit_protocol_sha256", "r7_fold0_checkpoint_sha256",
        "r7_fold0_transform_sha256", "r7_v3_source_binding_sha256",
        "disclosure_review_receipt_sha256",
    )
    if mode == "qualify":
        required = tuple(key for key in required if key not in
                         ("row_order_sha256", "development_split_sha256", "endpoint_order_sha256"))
    else:
        required += ("qualification_aggregate_sha256", "qualification_private_binding_sha256")
    _require(all(type(bindings.get(key)) is str and len(bindings[key]) == 64
                 and set(bindings[key]) <= set("0123456789abcdef") for key in required))
    _require(_sha(NETWORK / "NETWORK_AGGREGATE_DISCLOSURE_REVIEW_V1.txt")
             == bindings["disclosure_review_receipt_sha256"])
    documentary = _read_json(DOCUMENTARY_BINDINGS)
    _require(_sha(DOCUMENTARY_BINDINGS) == bindings["documentary_bindings_sha256"]
             and documentary.get("schema") == "bran-figure6-documentary-bindings-v1"
             and documentary.get("status") == "documentary_metadata_qualified_not_source_rows"
             and documentary.get("patient_rows_accessed") is False
             and documentary.get("model_loaded") is False
             and documentary.get("states_computed") is False
             and documentary.get("external_protocol_sha256") == bindings["external_protocol_sha256"]
             and documentary.get("paired_public_receipt_sha256") == bindings["paired_public_receipt_sha256"]
             and documentary.get("paired_source_receipt_sha256") == bindings["paired_source_receipt_sha256"]
             and documentary.get("r7_v3_source_binding_sha256") == bindings["r7_v3_source_binding_sha256"]
             and documentary.get("p1_protocol_sha256") == bindings["r7_p1_protocol_sha256"]
             and documentary.get("checkpoint_sha256") == bindings["r7_fold0_checkpoint_sha256"]
             and documentary.get("fold0_transform_sha256") == bindings["r7_fold0_transform_sha256"]
             and documentary.get("endpoint_names") == admission.get("endpoint_names")
             and documentary.get("endpoint_order_sha256") == bindings.get("endpoint_order_sha256", documentary.get("endpoint_order_sha256"))
             and documentary.get("mapping_commitments", {}).get("age") == bindings["age_mapping_receipt_sha256"]
             and documentary.get("mapping_commitments", {}).get("fraction") == bindings["clinical_fraction_receipt_sha256"]
             and documentary.get("mapping_commitments", {}).get("site") == bindings["site_mapping_receipt_sha256"]
             and documentary.get("source_mapping", {}).get("age", {}).get("metadata_sha256")
             == documentary.get("participants_json_sha256")
             and documentary.get("source_mapping", {}).get("age", {}).get("unit") == "years"
             and documentary.get("source_mapping", {}).get("age", {}).get("mapped_carrier") == "paired.age_value"
             and documentary.get("source_mapping", {}).get("age", {}).get("unknown_kind") == 3
             and documentary.get("source_mapping", {}).get("site", {}).get("metadata_sha256")
             == documentary.get("participants_json_sha256")
             and documentary.get("source_mapping", {}).get("fraction", {}).get("definition")
             == "observed_original_admitted_slots_before_route_masking"
             and documentary.get("source_mapping", {}).get("fraction", {}).get("denominator") == 43
             and documentary.get("source_mapping", {}).get("development_splits") == ["train", "val"]
             and documentary.get("source_mapping", {}).get("official_test_excluded") is True)
    _require(type(admission.get("source_mapping")) is dict
             and admission["source_mapping"].get("site_to_code") == SITE_TO_CODE
             and admission["source_mapping"].get("site_levels") == list(SITE_LEVELS)
             and admission["source_mapping"].get("unknown_site_rule") == "reject"
             and admission["source_mapping"].get("age_kind_reported") == 0
             and admission["source_mapping"].get("clinical_slot_count") == 43
             and admission["source_mapping"].get("split_levels") == ["train", "val"]
             and admission["source_mapping"].get("age_definition")
             == "paired.age_kind==0_finite_nonnegative_raw_cohort_age_years"
             and admission["source_mapping"].get("clinical_fraction_definition")
             == "mean(paired.cm[:,paired.eligible_indices])_before_route_masking"
             and admission["source_mapping"].get("slot_indices")
             == documentary["source_mapping"]["fraction"]["slot_indices"]
             and admission["source_mapping"].get("site_to_code")
             == documentary["source_mapping"]["site"]["source_to_integer"]
             and admission["source_mapping"].get("site_levels")
             == documentary["source_mapping"]["site"]["site_levels"]
             and admission["source_mapping"].get("unknown_site_rule")
             == documentary["source_mapping"]["site"]["unknown_site_rule"])
    endpoint_names = admission.get("endpoint_names")
    _require(type(endpoint_names) is list and len(endpoint_names) == 26
             and len(set(endpoint_names)) == 26
             and all(type(name) is str and name and name.isprintable() for name in endpoint_names))
    return admission, bindings


def _load_source_context():
    import bran_multisource_binding_v3 as binding
    import bran_multisource_reference_predictions_v2 as references

    external = _read_json(EXTERNAL_PROTOCOL)
    external_root = Path(external["data_roots"]["dataset_root"]).resolve()
    documentary = _read_json(DOCUMENTARY_BINDINGS)
    _require(external_root == Path(documentary["dataset_root"]).resolve())
    participants = external_root / "participants.json"
    _require(participants.is_file() and not participants.is_symlink())
    sources = binding.load_bound_sources()
    paired = sources.paired
    native_source = binding.roles.old.origin.native.source
    native_root = Path(native_source.io.joint.old_protocol()["data_roots"]["dataset_root"]).resolve()
    _require(native_root == external_root)
    names = references._endpoint_names(paired, sources.context)
    aligned = references._align(paired, native_source, names, sources.context)
    context, folds, clinical, clinical_mask, eligible, _, retinal_mask, ages, names, labels, observed = aligned
    folds = np.asarray(folds, dtype=np.int64)
    names = tuple(names)
    raw = context["raw_cohort"]
    features = context["feature_cohort"]
    ids = tuple(map(str, raw.patient_ids))
    splits = np.asarray(raw.split_labels, dtype="U8")
    site_ids = np.asarray(tuple(map(str, raw.site_ids)), dtype="U64")
    _require(len(ids) >= 100 and len(ids) == len(set(ids)) and len(splits) == len(ids)
             and len(site_ids) == len(ids)
             and tuple(map(str, features.patient_ids)) == ids
             and set(splits.tolist()) <= {"train", "val"})
    bundle_record = {"v3_source_binding": sources.receipt()}
    return (paired, external, participants, context, np.asarray(folds, dtype=np.int64), clinical,
            clinical_mask, eligible, retinal_mask, np.asarray(ages, dtype=np.float64),
            tuple(names), ids, splits, site_ids, labels, observed, bundle_record)


def _validate_paired_context(paired, bundle, bindings, admission):
    import bran_figure6_source_mapping_v1 as mapping
    from bran_multisource_batches_v2 import transform_hash

    (bound_paired, external, participants, context, folds, clinical, clinical_mask, eligible,
     retinal_mask, raw_ages, names, ids, splits, site_ids, labels_by_source,
     observed_by_source, bundle_record) = bundle
    _require(paired is bound_paired)
    raw = context["raw_cohort"]
    _require(paired.folds.shape == folds.shape and np.array_equal(paired.folds, folds)
             and np.array_equal(paired.c, clinical, equal_nan=True)
             and np.array_equal(paired.cm, clinical_mask)
             and np.array_equal(paired.rm, retinal_mask)
             and tuple(paired.names) == names
             and tuple(paired.eligible_indices) == tuple(map(int, np.flatnonzero(eligible[0]))))
    _require(eligible.shape == clinical.shape and eligible.dtype == np.bool_
             and np.array_equal(eligible, np.broadcast_to(eligible[0], eligible.shape))
             and len(paired.transforms) == 5 and len(paired.endpoint_names) == 26
             and len(set(paired.endpoint_names)) == 26)
    ages = np.asarray(raw_ages, dtype=np.float64)
    age_kind = np.where(np.isfinite(ages) & (ages >= 0), 0, 3).astype(np.int64)
    age_value = ages.copy()
    age_value[age_kind == 3] = np.nan
    _require(np.array_equal(paired.age_kind, age_kind)
             and np.array_equal(paired.age_value, age_value, equal_nan=True))
    labels = np.column_stack([labels_by_source[name] for name in paired.endpoint_names]).astype(np.float64)
    label_observed = np.column_stack([observed_by_source[name]
                                      for name in paired.endpoint_names]).astype(np.bool_)
    _require(np.array_equal(paired.labels, labels, equal_nan=True)
             and np.array_equal(paired.labelmask, label_observed))
    _require(type(paired.receipt) is dict and _sha(PAIRED_PUBLIC) == bindings["paired_public_receipt_sha256"]
             and _read_json(PAIRED_PUBLIC) == paired.receipt)
    _require(paired.receipt.get("official_test_used") is False
             and tuple(paired.endpoint_names) == tuple(admission["endpoint_names"]))
    source_receipt = source_receipt_for_pair(paired)
    source_receipt_hash = _digest_bytes(json.dumps(source_receipt, sort_keys=True, separators=(",", ":"),
                                                   allow_nan=False).encode("utf-8"))
    _require(source_receipt_hash == bindings["paired_source_receipt_sha256"])
    _require(_sha(EXTERNAL_PROTOCOL) == bindings["external_protocol_sha256"]
             and _sha(participants) == bindings["participants_json_sha256"]
             and _digest_bytes(str(Path(external["data_roots"]["dataset_root"]).resolve()).encode())
             == bindings["dataset_root_sha256"])
    _require(_digest_bytes(_json_bytes(bundle_record["v3_source_binding"]))
             == bindings["r7_v3_source_binding_sha256"])
    row_hash = _digest_bytes(_json_bytes(list(ids)))
    split_hash = _digest_array(splits)
    endpoint_hash = _digest_bytes(_json_bytes(list(paired.endpoint_names)))
    if "row_order_sha256" in bindings:
        _require(row_hash == bindings["row_order_sha256"]
                 and split_hash == bindings["development_split_sha256"]
                 and endpoint_hash == bindings["endpoint_order_sha256"])
    site_receipt = {
        "source_to_integer": SITE_TO_CODE,
        "site_levels": list(SITE_LEVELS),
        "unknown_site_rule": "reject",
        "receipt_sha256": bindings["site_mapping_receipt_sha256"],
    }
    site_codes, site_levels = mapping.site_codes(site_ids, site_receipt)
    fraction_receipt = {
        "definition": "observed_original_admitted_slots_before_route_masking",
        "slot_indices": list(paired.eligible_indices),
        "denominator": 43,
        "receipt_sha256": bindings["clinical_fraction_receipt_sha256"],
    }
    age_years, age_reported = mapping.reported_age(paired.age_value, paired.age_kind)
    fraction = mapping.clinical_observation_fraction(paired.cm, paired.eligible_indices, fraction_receipt)
    development = mapping.development_mask(splits)
    _require(admission["source_mapping"].get("age_definition")
             == "paired.age_kind==0_finite_nonnegative_raw_cohort_age_years"
             and admission["source_mapping"].get("clinical_fraction_definition")
             == "mean(paired.cm[:,paired.eligible_indices])_before_route_masking")
    _require(transform_hash(paired.transforms[0]) == bindings["r7_fold0_transform_sha256"])
    array_hashes = {
        "clinical_values": _digest_array(paired.c),
        "clinical_mask": _digest_array(paired.cm),
        "retinal_mask": _digest_array(paired.rm),
        "labels": _digest_array(paired.labels),
        "label_observed": _digest_array(paired.labelmask),
        "age_value": _digest_array(paired.age_value),
        "age_kind": _digest_array(paired.age_kind),
        "site_codes": _digest_array(site_codes),
        "clinical_observation_fraction": _digest_array(fraction),
        "development": _digest_array(development),
        "endpoint_order": endpoint_hash,
        "row_order": row_hash,
        "split_labels": split_hash,
        "transform0": transform_hash(paired.transforms[0]),
        "retinal_values": _digest_array(paired.r),
    }
    public_support = {"source_receipts_and_ordering_bound": True}
    private_record = {
        "schema": "bran-figure6-network-source-binding-v1",
        "status": "source_inputs_qualified",
        "hashes": array_hashes,
        "source_receipt_sha256": bindings["paired_source_receipt_sha256"],
        "paired_public_receipt_sha256": bindings["paired_public_receipt_sha256"],
        "documentary_bindings_sha256": bindings["documentary_bindings_sha256"],
        "p1_protocol_sha256": bindings["r7_p1_protocol_sha256"],
        "source_mapping_receipts": {
            "age": bindings["age_mapping_receipt_sha256"],
            "clinical_fraction": bindings["clinical_fraction_receipt_sha256"],
            "site": bindings["site_mapping_receipt_sha256"],
        },
        "r7_fold0_checkpoint_sha256": bindings["r7_fold0_checkpoint_sha256"],
        "r7_fold0_transform_sha256": bindings["r7_fold0_transform_sha256"],
        "r7_v3_source_binding_sha256": bindings["r7_v3_source_binding_sha256"],
    }
    arrays = {
        "labels": paired.labels,
        "label_observed": paired.labelmask,
        "age_years": age_years,
        "age_reported": age_reported,
        "site_code": site_codes,
        "clinical_observation_fraction": fraction,
        "development": development,
    }
    return arrays, paired.endpoint_names, site_levels, private_record, public_support


def source_receipt_for_pair(paired):
    import bran_september_push_io_v1 as source_io
    receipt = source_io.source_receipt()
    digest = _digest_bytes(json.dumps(receipt, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode("utf-8"))
    _require(digest == paired.receipt.get("source_receipt_sha256"))
    return receipt


def _verify_r7_protocol(admission, bindings, paired, v3_source_binding):
    import bran_r7_fixed_state_p1 as p1
    import run_bran_r7_fixed_state_p1 as p1_runner
    from bran_multisource_batches_v2 import transform_hash

    p1_runner.authenticate(1)
    path = p1_runner.paths(1) / "protocol.json"
    _require(_sha(path) == bindings["r7_p1_protocol_sha256"])
    protocol = p1_runner._read(path)
    import run_bran_robust_clinical_r7 as r7
    fit_out, _ = r7.paths("fit", 1)
    fit_protocol_path = fit_out / "protocol.json"
    _require(_sha(fit_protocol_path) == bindings["r7_fit_protocol_sha256"]
             and protocol["r7_fit_receipt"]["protocol_sha256"] == _sha(fit_protocol_path))
    fit_protocol = p1_runner._read(fit_protocol_path)
    _require(fit_protocol["source_binding"] == protocol["r7_source_binding"])
    source_binding = protocol["r7_source_binding"]
    _require(source_binding == v3_source_binding)
    manifest = protocol["r7_checkpoint_manifest"]
    p1_runner.validate_checkpoint_manifest(manifest, "R", source_binding)
    item = manifest["folds"][0]
    binding = item["binding"]
    _require(item["fold"] == 0 and binding["fold"] == 0 and binding["role"] == "R"
             and item["checkpoint_sha256"] == bindings["r7_fold0_checkpoint_sha256"]
             and binding["transform_sha256"] == bindings["r7_fold0_transform_sha256"]
             and transform_hash(paired.transforms[0]) == binding["transform_sha256"]
             and protocol["r7_fit_receipt"]["protocol_sha256"] == bindings["r7_fit_protocol_sha256"])
    return protocol, item


def _route_states(paired, item):
    import torch
    import run_bran_robust_clinical_r7 as r7
    import bran_r7_fixed_state_p1 as p1
    from bran_clinical_semantics_v1 import CBC_FIELDS
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_outcomes_v2 import original_age
    from bran_v5_state_routes import ROUTES, state_routes

    _, private = r7.paths("fit", 1)
    slots = tuple(paired.names.index(name) for name in CBC_FIELDS)
    path = private / "fold0_R.pt"

    def infer_once():
        model, transform = r7.load_checkpoint(path, item["checkpoint_sha256"], item["binding"])
        before, transform_pin, gradients = p1._validate_r7(
            model, transform, 0, slots, paired.transforms[0])
        clinical, clinical_mask = transform.clinical(paired.c, paired.cm)
        retinal, retinal_mask = transform.retinal(paired.r, paired.rm)
        age = original_age(paired)
        args = (tensor(clinical), tensor(clinical_mask, torch.bool), tensor(retinal),
                tensor(retinal_mask, torch.bool), age, transform.age_mean, transform.age_scale)
        routed = state_routes(model, *args)
        _require(p1._role_unchanged(before, transform_pin, gradients, model, transform))
        output = {
            "states": {route: routed.states[route].detach().cpu().numpy().astype(np.float64, copy=True)
                       for route in ROUTES},
            "available": {route: routed.available[route].detach().cpu().numpy().astype(np.bool_, copy=True)
                           for route in ROUTES},
        }
        del model, routed
        return output

    return infer_once()


def _analysis_inputs(source_arrays, routes):
    arrays = dict(source_arrays)
    for route in ("both", "clinical", "retinal"):
        arrays[f"state_{route}"] = routes["states"][route]
        arrays[f"available_{route}"] = routes["available"][route]
    return arrays


def _source_pass(bindings, admission):
    bundle = _load_source_context()
    paired = bundle[0]
    source_arrays, names, levels, private_record, public_support = _validate_paired_context(
        paired, bundle, bindings, admission)
    _verify_r7_protocol(admission, bindings, paired, bundle[-1]["v3_source_binding"])
    return paired, bundle, source_arrays, names, levels, private_record, public_support


def qualify(admission, bindings):
    paired, bundle, source_arrays, names, levels, private_record, public_support = _source_pass(
        bindings, admission)
    replay_paired, replay_bundle, replay_arrays, replay_names, replay_levels, replay_record, replay_support = _source_pass(
        bindings, admission)
    _require(private_record["hashes"] == replay_record["hashes"]
             and private_record["source_receipt_sha256"] == replay_record["source_receipt_sha256"]
             and private_record["source_mapping_receipts"] == replay_record["source_mapping_receipts"]
             and names == replay_names == tuple(admission["endpoint_names"])
             and levels == replay_levels == tuple(SITE_LEVELS)
             and public_support == replay_support)
    qualification_commitments = dict(private_record["hashes"])
    qualification_commitments.update({
        "source_receipt_sha256": private_record["source_receipt_sha256"],
        "source_mapping_receipts": private_record["source_mapping_receipts"],
        "documentary_bindings_sha256": private_record["documentary_bindings_sha256"],
    })
    private_record = dict(private_record)
    private_record["independent_source_reload_equal"] = True
    _require(not SOURCE_OUT.exists() and not SOURCE_OUT.is_symlink())
    SOURCE_OUT.mkdir(mode=0o700)
    private_dir = PRIVATE / "source"
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_dir.mkdir(mode=0o700, exist_ok=False)
    _write_json(private_dir / "binding.json", private_record, private=True)
    _write_json(SOURCE_OUT / "aggregate.json", {
        "schema": "bran-figure6-network-source-qualification-v1",
        "status": "source_inputs_qualified",
        "support": public_support,
        "independent_source_reload_equal": True,
        "patient_level_output_emitted": False,
        "states_or_inference_emitted": False,
    })
    _write_json(SOURCE_OUT / "completed.json", {
        "status": "source_qualification_completed",
        "aggregate_sha256": _sha(SOURCE_OUT / "aggregate.json"),
        "private_binding_sha256": _sha(private_dir / "binding.json"),
        "qualification_commitments": qualification_commitments,
        "patient_level_output_emitted": False,
    })


def _verify_source_replay(original_record, bindings, admission):
    paired, bundle, source_arrays, names, levels, replay_record, _ = _source_pass(bindings, admission)
    _require(replay_record["hashes"] == original_record["hashes"]
             and replay_record["source_receipt_sha256"] == original_record["source_receipt_sha256"]
             and names == tuple(admission["endpoint_names"])
             and levels == tuple(SITE_LEVELS))
    hashes = replay_record["hashes"]
    _require(hashes["row_order"] == bindings["row_order_sha256"]
             and hashes["split_labels"] == bindings["development_split_sha256"]
             and hashes["endpoint_order"] == bindings["endpoint_order_sha256"])
    return paired, source_arrays, names, levels, bundle[-1]["v3_source_binding"]


def _private_result_hash(result):
    digest = hashlib.sha256()
    for key in sorted(result._private):
        value = result._private[key]
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _code_sites(error):
    sites = []
    seen = set()
    visited = set()
    current = error
    while current is not None and id(current) not in visited and len(visited) < 16:
        visited.add(id(current))
        try:
            frames = traceback.extract_tb(current.__traceback__)
        except Exception:
            break
        for frame in frames[-24:]:
            filename = Path(frame.filename).name
            function = str(frame.name)
            line = int(frame.lineno)
            key = (filename, line, function)
            if filename.endswith(".py") and key not in seen:
                sites.append({"filename": filename, "line": line, "function": function})
                seen.add(key)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return sites


def _record_failure(mode, sites):
    target = SOURCE_OUT if mode == "qualify" else RUN_OUT
    if not target.exists() and not target.is_symlink():
        try:
            target.mkdir(mode=0o700)
        except Exception:
            return
    if not target.is_dir() or target.is_symlink() or (target / "completed.json").exists():
        return
    if (target / "failure.json").exists() or (target / "failure.json").is_symlink():
        return
    try:
        _write_json(target / "failure.json", {
            "status": "failed", "phase": mode, "failure_code": ERROR,
            "code_sites": sites, "patient_level_output_emitted": False,
        }, private=False)
    except Exception:
        pass


def run_effect(admission, bindings):
    import bran_condition_landscape_v1 as landscape

    _require(SOURCE_OUT.is_dir() and not SOURCE_OUT.is_symlink()
             and not RUN_OUT.exists() and not RUN_OUT.is_symlink())
    terminal = _read_json(SOURCE_OUT / "completed.json")
    source_aggregate = _read_json(SOURCE_OUT / "aggregate.json")
    private_path = PRIVATE / "source" / "binding.json"
    source_record = _read_json(private_path)
    _require(terminal["status"] == "source_qualification_completed"
             and terminal["aggregate_sha256"] == _sha(SOURCE_OUT / "aggregate.json")
             and terminal["private_binding_sha256"] == _sha(private_path)
             and terminal["qualification_commitments"] == {
                 **source_record["hashes"],
                 "source_receipt_sha256": source_record["source_receipt_sha256"],
                 "source_mapping_receipts": source_record["source_mapping_receipts"],
                 "documentary_bindings_sha256": source_record["documentary_bindings_sha256"],
             }
             and source_aggregate["status"] == "source_inputs_qualified")
    _require(terminal["aggregate_sha256"] == bindings["qualification_aggregate_sha256"]
             and terminal["private_binding_sha256"] == bindings["qualification_private_binding_sha256"])
    paired, source_arrays, names, levels, v3_source_binding = _verify_source_replay(
        source_record, bindings, admission)
    _require(names == tuple(admission["endpoint_names"]))
    r7_protocol, item = _verify_r7_protocol(admission, bindings, paired, v3_source_binding)
    routes = _route_states(paired, item)
    first_inputs = _analysis_inputs(source_arrays, routes)
    first_result = landscape.analyze(first_inputs, names, levels)
    replay_paired, replay_arrays, replay_names, replay_levels, replay_v3_source_binding = _verify_source_replay(
        source_record, bindings, admission)
    replay_protocol, replay_item = _verify_r7_protocol(
        admission, bindings, replay_paired, replay_v3_source_binding)
    replay_routes = _route_states(replay_paired, replay_item)
    _require(all(np.array_equal(routes["states"][route], replay_routes["states"][route])
                 and np.array_equal(routes["available"][route], replay_routes["available"][route])
                 for route in ("both", "clinical", "retinal")))
    second_result = landscape.analyze(_analysis_inputs(replay_arrays, replay_routes), replay_names, replay_levels)
    _require(landscape.exact_private_equal(first_result, second_result)
             and r7_protocol == replay_protocol and item == replay_item)
    aggregate = first_result.aggregate
    _require(landscape.validate_aggregate(aggregate) is True)
    RUN_OUT.mkdir(mode=0o700)
    private_run = PRIVATE / "run"
    private_run.mkdir(mode=0o700, exist_ok=False)
    _write_json(RUN_OUT / "aggregate.json", aggregate)
    replay_receipt = {
        "schema": "bran-figure6-network-private-replay-v1",
        "source_binding_sha256": terminal["private_binding_sha256"],
        "private_analysis_sha256": _private_result_hash(first_result),
        "private_replay_sha256": _private_result_hash(second_result),
        "r7_fold0_checkpoint_sha256": bindings["r7_fold0_checkpoint_sha256"],
        "r7_fold0_transform_sha256": bindings["r7_fold0_transform_sha256"],
        "route_state_replay_equal": True,
        "analysis_replay_equal": True,
        "patient_level_output_emitted": False,
    }
    _write_json(private_run / "replay.json", replay_receipt, private=True)
    _write_json(RUN_OUT / "completed.json", {
        "status": "completed_exact_replay",
        "aggregate_sha256": _sha(RUN_OUT / "aggregate.json"),
        "private_replay_receipt_sha256": _sha(private_run / "replay.json"),
        "patient_level_output_emitted": False,
    })


def execute(mode, enabled=False):
    try:
        _require(enabled is True and ENABLED is True)
        admission, bindings = _validate_admission(mode)
        _require(not (SOURCE_OUT / "failure.json").exists() and not (RUN_OUT / "failure.json").exists())
        if mode == "qualify":
            qualify(admission, bindings)
        else:
            run_effect(admission, bindings)
    except Exception as error:
        _record_failure(mode, _code_sites(error))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("qualify", "run"), required=True)
    parser.add_argument("--enable-after-review", action="store_true")
    args = parser.parse_args()
    status = "failed"
    failure_sites = []
    try:
        from run_bran_multisource_retinal_features_v2 import LOCK, quiet
        with quiet():
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    status = "lock_busy"
                else:
                    import torch
                    torch.set_num_threads(2)
                    torch.set_num_interop_threads(2)
                    result = execute(args.mode, args.enable_after_review)
                    status = "source_qualification_completed" if args.mode == "qualify" else "completed_exact_replay"
    except Exception as error:
        status = "failed"
        failure_sites = _code_sites(error)
        _record_failure(args.mode, failure_sites)
    print(json.dumps({"status": status,
                      "failure_code": ERROR if status == "failed" else None,
                      "code_sites": failure_sites,
                      "patient_level_output_emitted": False,
                      "states_or_inference_emitted": False}))
    if status == "lock_busy":
        return 2
    return 0 if status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
