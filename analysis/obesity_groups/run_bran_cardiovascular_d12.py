"""Runner for the D12 exploratory readout of recorded MI and stroke history."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cardiovascular_d12 as numerical
import bran_cardiovascular_history_d11 as d11
import patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer as materializer
import run_bran_cardiovascular_history_d11_preflight as prior_run
import run_bran_community_function_support_v2 as source
import run_bran_r7_head_blocks_i1 as r7_identity
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CARDIOVASCULAR_D12_ATTEMPT1"
PRIOR = ROOT / "BRAN_CARDIOVASCULAR_HISTORY_D11_PREFLIGHT_ATTEMPT1"
D11_PROTOCOL_SHA256 = "e5fe960ee43ec3bc3b2730d8c9fd3302801efca7fd04e89050d4206b766d2b6e"
D11_AGGREGATE_SHA256 = "df01b6eb33431fdbaabf8271cc36b6e019c8ce3c2b5fad24f1e6a97936267294"
ERROR = "bran_cardiovascular_d12_failed"
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False,
         "incident_event_claim": False, "independent_validation_claim": False,
         "clinical_novelty_from_native_history_head_claim": False}
CODE = tuple(sorted(set(prior_run.CODE) | {
    "bran_cardiovascular_d12.py", "test_bran_cardiovascular_d12.py",
    "run_bran_cardiovascular_d12.py", "test_run_bran_cardiovascular_d12.py",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D12_CARDIOVASCULAR_PROPOSAL.txt",
    "run_bran_r7_modality_atlas_a3.py", "bran_r7_modality_atlas_a3.py",
    "bran_r7_fixed_state_p1.py",
    "run_bran_robust_clinical_r7.py", "bran_v5_state_routes.py",
    "bran_multisource_binding_v3.py", "bran_multisource_batches_v2.py",
    "bran_multisource_outcomes_v2.py", "bran_clinical_semantics_v1.py",
    "patient_atlas_real_data.py", "run_bran_multisource_retinal_features_v2.py",
}))


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def read_json(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text())
    require(type(value) is dict)
    return value


def write_exclusive(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())


def prior_receipt():
    require(PRIOR.is_dir() and not PRIOR.is_symlink()
            and {entry.name for entry in PRIOR.iterdir()} == {
                "protocol.json", "aggregate.json", "completed.json",
                "audit_receipt.json", "frozen_code"}
            and sha(PRIOR / "protocol.json") == D11_PROTOCOL_SHA256
            and sha(PRIOR / "aggregate.json") == D11_AGGREGATE_SHA256)
    protocol = read_json(PRIOR / "protocol.json")
    prior_run.verify_code(protocol)
    aggregate = read_json(PRIOR / "aggregate.json")
    prior_run.validate_aggregate(aggregate)
    audit = read_json(PRIOR / "audit_receipt.json")
    require(audit == {
        "status": "independent_full_source_history_projection_replay_passed",
        "protocol_sha256": D11_PROTOCOL_SHA256,
        "aggregate_sha256": D11_AGGREGATE_SHA256,
        "completed_sha256": sha(PRIOR / "completed.json"),
        "source_rows_reread": True, **prior_run.FLAGS})
    require(aggregate["support"]["stage"] == "source_upper_bound"
            and all(aggregate["support"]["results"][history][panel][
                "crossfit_comparator_feasible"] is True
                for history in d11.HISTORIES
                for panel in ("main", "measured_interaction_subset")))
    return {"protocol_sha256": D11_PROTOCOL_SHA256,
            "aggregate_sha256": D11_AGGREGATE_SHA256,
            "audit_receipt_sha256": sha(PRIOR / "audit_receipt.json"),
            "binding": protocol["binding"]}


def authenticate():
    previous = prior_receipt()
    current = prior_run.authenticate()
    require(canonical(current) == previous["binding"])
    r7 = r7_identity.authenticate()
    require(r7["source_binding"] == current["r7_source_binding"]
            and [item["checkpoint_sha256"] for item in
                 r7["checkpoint_manifest"]["folds"]] == current["r7_checkpoint_sha256"])
    return canonical({"d11": previous, "r7": r7,
                      "outer_fold_sha256": current["outer_fold_sha256"],
                      "registry_sha256": current["registry_sha256"]})


def protocol(binding):
    require(type(binding) is dict)
    return canonical({
        "schema": "bran-cardiovascular-d12-protocol-v1",
        "status": "frozen_before_retinal_route_inference_and_effect_fitting",
        "binding": binding,
        "code_sha256": {name: sha(ROOT / name) for name in CODE},
        "family": list(d11.FAMILY), "histories": list(d11.HISTORIES),
        "context": list(d11.CONTEXT), "comparator_arms": list(numerical.ARMS),
        "retinal_route": "retinal_only_with_original_age_context",
        "native_head": "screening_joint_head_26_probability",
        "score_contrast": "checkpoint_specific_outer_training_q20_to_q80",
        "readout": "fixed_l2_one_logistic_absolute_standardized_history_prevalence",
        "bootstrap_draws": numerical.DRAWS, "bootstrap_min_valid": numerical.MIN_VALID,
        "bootstrap_seed": numerical.SEED, "multiplicity": "holm_four_fixed_slots",
        "comparator_train_score_rule": "current_outer_fold_checkpoint_for_train_and_test",
        "endpoint_interpretation": "index_linked_ever_told_not_incident_event",
        "physical_ldl_sbp_units": "unresolved_percentile_interactions_only",
        **FLAGS})


def freeze_code(p):
    frozen = OUT / "frozen_code"
    frozen.mkdir(mode=0o700)
    for name, digest in p["code_sha256"].items():
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        target.chmod(0o600)
        require(sha(target) == digest)


def verify_code(p):
    frozen = OUT / "frozen_code"
    require(frozen.is_dir() and not frozen.is_symlink())
    require({path.relative_to(frozen).as_posix() for path in frozen.rglob("*")
             if path.is_file()} == set(p["code_sha256"]))
    for name, digest in p["code_sha256"].items():
        target = frozen / name
        require(target.is_file() and not target.is_symlink()
                and target.stat().st_mode & 0o777 == 0o600
                and sha(target) == digest)


def load_projection(binding):
    """Rebuild exactly the D11 index-linked projection on the R7 frame."""
    from bran_disease_structure_experiment_v1 import _context, prior
    import bran_september_push_io_v1 as native

    pinned = binding["d11"]["binding"]
    p, paths, pins = source.authenticate()
    require(pins == pinned["source_file_sha256"])
    dataset = Path(p["data_roots"]["dataset_root"])
    require(dict(materializer.authenticate_canonical_dataset_sources(dataset)) ==
            pinned["canonical_observation_sources_sha256"])
    context, folds, ids, _ = _context(ROOT, p)
    old_context, old_folds, clinical, observed, eligible, retinal, retinal_mask, ages, names = native.load_context()
    cohort = old_context["raw_cohort"]
    old_ids = prior.coverage.original._local_canonical_ids(cohort.patient_ids)
    require(ids == old_ids and np.array_equal(folds, old_folds))
    r7 = binding["r7"]
    require(r7_identity.authenticate() == r7)
    bound = r7_identity.sources(r7)
    paired = bound.paired
    require(np.array_equal(folds, paired.folds)
            and tuple(names) == tuple(paired.names)
            and np.array_equal(paired.c, clinical, equal_nan=True)
            and np.array_equal(paired.cm, observed)
            and np.array_equal(paired.r, retinal, equal_nan=True)
            and np.array_equal(paired.rm, retinal_mask)
            and np.array_equal(paired.age_value, ages, equal_nan=True))
    raw_indices = tuple(map(int, np.flatnonzero(eligible[0])))
    require(eligible.shape == clinical.shape
            and np.array_equal(eligible, np.broadcast_to(eligible[0], eligible.shape))
            and raw_indices == tuple(paired.eligible_indices)
            and len(raw_indices) == d11.RAW_WIDTH
            and paired.r.shape == (len(folds), 384)
            and tuple(cohort.patient_ids) == tuple(context["raw_cohort"].patient_ids))
    fold_assignment = dict(zip(cohort.patient_ids, map(int, folds.tolist())))
    fold_map = SimpleNamespace(as_mapping=lambda: fold_assignment)
    participants = materializer._load_dataset_participants(dataset, cohort=cohort,
                                                           fold_map=fold_map)
    visits = materializer._load_dataset_visit_dates(dataset)
    histories = materializer._load_dataset_observations(
        dataset, participants=participants, visit_dates=visits)
    projection = d11.qualify(tuple(cohort.patient_ids), tuple(cohort.split_labels),
                             folds, histories, ages, tuple(names), clinical,
                             observed, raw_indices, retinal_mask)
    source_support = d11.summarize_support(projection)
    d11.validate_support(source_support)
    require(source_support == read_json(PRIOR / "aggregate.json")["support"])
    return projection, paired, source_support


def infer_native(paired, binding, callback):
    """Infer full-row native retinal probabilities with independent R7 reload."""
    import torch
    import bran_r7_fixed_state_p1 as p1
    import run_bran_r7_modality_atlas_a3 as a3
    import run_bran_robust_clinical_r7 as r7
    from bran_clinical_semantics_v1 import CBC_FIELDS
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_outcomes_v2 import original_age
    from bran_v5_state_routes import state_routes

    torch.set_num_threads(2)
    p1.validate_evaluation_inputs(paired, lambda *args: None)
    age = original_age(paired)
    slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
    manifest = binding["r7"]["checkpoint_manifest"]
    require(manifest.get("component_role") == "R"
            and len(manifest.get("folds", [])) == 5)
    _, private = r7.paths("fit", 1)
    native_by_fold = {}
    route_by_fold = {}
    for fold in range(5):
        callback("retinal_native_inference", fold)
        item = manifest["folds"][fold]
        require(item["fold"] == fold
                and item["checkpoint_sha256"] == binding["d11"]["binding"][
                    "r7_checkpoint_sha256"][fold])

        def load():
            return r7.load_checkpoint(private / f"fold{fold}_R.pt",
                                      item["checkpoint_sha256"], item["binding"])

        model, transform = load()
        before, pin, gradients = p1._validate_r7(
            model, transform, fold, slots, paired.transforms[fold])
        c, cm = transform.clinical(paired.c, paired.cm)
        r, rm = transform.retinal(paired.r, paired.rm)
        args = (tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool),
                age, transform.age_mean, transform.age_scale)
        routed = state_routes(model, *args)
        probabilities = a3._native_route_probabilities(model, routed)["retinal"]
        require(p1._role_unchanged(before, pin, gradients, model, transform))
        replay, replay_transform = load()
        rb, rp, rg = p1._validate_r7(replay, replay_transform, fold,
                                     slots, paired.transforms[fold])
        replayed = state_routes(replay, *args)
        second = a3._native_route_probabilities(replay, replayed)["retinal"]
        require(replay is not model and p1.replay_equal(routed, replayed)
                and torch.equal(probabilities, second)
                and p1._role_unchanged(rb, rp, rg, replay, replay_transform))
        native_by_fold[fold] = probabilities.detach().cpu().numpy().astype(np.float64, copy=True)
        route_by_fold[fold] = routed.available["retinal"].detach().cpu().numpy().astype(bool, copy=True)
        del model, transform, replay, replay_transform, routed, replayed
        del probabilities, second, c, cm, r, rm, args
    return native_by_fold, route_by_fold


def evaluate(binding, callback):
    callback("source_projection", None)
    projection, paired, _ = load_projection(binding)
    native_by_fold, route_by_fold = infer_native(paired, binding, callback)
    callback("exact_route_support", None)
    endpoint_names = tuple(paired.endpoint_names)
    checkpoint_sha256 = tuple(binding["d11"]["binding"]["r7_checkpoint_sha256"])
    scores = d11.bind_heldout_retinal_native_scores(
        projection, route_name="retinal", endpoint_names=endpoint_names,
        native_probabilities_by_fold=native_by_fold,
        retinal_available_by_fold=route_by_fold,
        checkpoint_sha256=checkpoint_sha256)
    support = d11.summarize_support(projection, scores.exact_route_available)
    d11.validate_support(support)
    callback("readout_and_bootstrap", None)
    report = numerical.evaluate(projection, scores, native_by_fold, route_by_fold,
                                paired.r, paired.rm, endpoint_names)
    numerical.validate_report(report)
    require(report["support"] == support)
    callback("post_authentication", None)
    require(authenticate() == binding)
    return {"schema": "bran-cardiovascular-d12-run-aggregate-v1",
            "report": report, "source_postauthenticated": True,
            "checkpoint_reload_replay_equal": True,
            "native_retinal_only_route_with_age": True,
            "same_fold_train_and_test_scores": True, **FLAGS}


def validate_aggregate(value):
    require(type(value) is dict and set(value) == {
        "schema", "report", "source_postauthenticated",
        "checkpoint_reload_replay_equal", "native_retinal_only_route_with_age",
        "same_fold_train_and_test_scores", *FLAGS})
    require(value["schema"] == "bran-cardiovascular-d12-run-aggregate-v1"
            and all(value[name] is True for name in (
                "source_postauthenticated", "checkpoint_reload_replay_equal",
                "native_retinal_only_route_with_age", "same_fold_train_and_test_scores"))
            and all(value[name] is expected for name, expected in FLAGS.items()))
    numerical.validate_report(value["report"])


def run():
    require(not OUT.exists() and not OUT.is_symlink())
    binding = authenticate()
    p = protocol(binding)
    OUT.mkdir(mode=0o700)
    write_exclusive(OUT / "protocol.json", p)
    freeze_code(p)
    result = evaluate(binding, lambda *args: None)
    validate_aggregate(result)
    require(authenticate() == binding and protocol(binding) == p)
    verify_code(p)
    write_exclusive(OUT / "aggregate.json", result)
    write_exclusive(OUT / "completed.json", {
        "status": "completed_pending_independent_replay",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})


def audit():
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "frozen_code", "aggregate.json", "completed.json"})
    p = read_json(OUT / "protocol.json")
    binding = authenticate()
    require(p == protocol(binding))
    verify_code(p)
    aggregate = read_json(OUT / "aggregate.json")
    validate_aggregate(aggregate)
    completed = read_json(OUT / "completed.json")
    require(completed == {"status": "completed_pending_independent_replay",
                          "protocol_sha256": sha(OUT / "protocol.json"),
                          "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    replay = evaluate(binding, lambda *args: None)
    require(replay == aggregate and authenticate() == binding
            and p == protocol(binding))
    verify_code(p)
    return {"status": "independent_full_source_state_readout_bootstrap_replay_passed",
            "protocol_sha256": sha(OUT / "protocol.json"),
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            "completed_sha256": sha(OUT / "completed.json"),
            "source_rows_reread": True, "r7_checkpoints_reloaded": True,
            "effects_refitted": True, **FLAGS}


def sanitized_failure(phase, target):
    write_exclusive(target, {"status": "technical_failure", "phase": phase,
                             "error_code": ERROR, **FLAGS})


def main(argv=None):
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute-approved", action="store_true")
    group.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute_approved and not args.audit:
        print(json.dumps({"status": "approval_required", **FLAGS}))
        return 2
    ok = False
    owned = False
    audit_started = False
    phase = "authentication"
    with quiet():
        try:
            with LOCK.open("a+b") as handle, threadpool_limits(limits=2):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit:
                    require(OUT.is_dir() and not OUT.is_symlink()
                            and (OUT / "completed.json").is_file()
                            and not (OUT / "audit_receipt.json").exists()
                            and not (OUT / "audit_failure.json").exists()
                            and not (OUT / "failure.json").exists())
                    audit_started = True
                    phase = "independent_replay"
                    write_exclusive(OUT / "audit_receipt.json", audit())
                else:
                    require(not OUT.exists() and not OUT.is_symlink())
                    owned = True
                    phase = "effect_run"
                    run()
                ok = True
        except BaseException:
            if owned and OUT.is_dir() and not (OUT / "completed.json").exists():
                try:
                    (OUT / "aggregate.json").unlink(missing_ok=True)
                    sanitized_failure(phase, OUT / "failure.json")
                except BaseException:
                    pass
            elif audit_started:
                try:
                    sanitized_failure(phase, OUT / "audit_failure.json")
                except BaseException:
                    pass
    print(json.dumps({"status": "completed" if ok and args.execute_approved else
                      "audit_passed" if ok else "closed_failure_or_busy", **FLAGS}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
