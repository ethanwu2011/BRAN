"""Runner for the CQ5 characterization of visual acuity with R7 states within recorded cataract history.

The analysis runs once. It never writes row-level data or fits an encoder.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_ocular_cq5_io as ocular
import bran_community_function_r7_cf2 as frames
import bran_community_function_readout_cf2 as evaluator
import run_bran_community_function_cf2 as previous
import run_bran_community_exam_cf1c as support
import run_bran_r7_head_blocks_i1 as identity
from run_bran_community_function_support_v3 import select_eligible_cohorts
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OCULAR_CQ5_ATTEMPT1"
CODE = ("bran_ocular_cq5_io.py", "test_bran_ocular_cq5_io.py",
        "run_bran_ocular_cq5.py", "test_run_bran_ocular_cq5.py")
ERROR = "ocular_cq5_execution_failed"
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False,
         "encoder_fitted": False, "clinical_subtype_claimed": False,
         "prospective_prediction": False, "external_validation": False}
PHASES = ("authentication", "source_alignment", "target_qualification",
          "state_inference", "fixed_readouts_and_bootstrap", "post_authentication", "completed")


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def canonical(value):
    """Match the JSON representation that is written and later audited."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def exclusion_receipt(names):
    """Exercise the actual clinical mapper on synthetic source labels only."""
    import pandas as pd
    from patient_atlas_raw_audit import map_measurement_features
    from bran_visual_function_io_v1 import registry_contract
    require(type(names) is tuple and len(names) == 59 and len(set(names)) == 59)
    require(registry_contract(ROOT)["numerical_visual_targets_in_input_schema"] is False)
    aliases = ("viaodpscore", "viaospscore", "plcsodlog", "plcsoslog")
    labels = [*aliases]
    for _, title in ocular.CONCEPTS.values():
        labels.extend((title, "viaodpscore, " + title))
    require(set(aliases).isdisjoint(names))
    require(map_measurement_features(pd.Series(labels, dtype="string"), set(names[:48])).isna().all())
    return {"registry_excludes_numeric_logmar": True,
            "actual_input_mapper_rejects_synthetic_target_labels": True,
            "target_fields_absent_from_raw_controls": True}


def authenticate():
    binding = previous.authenticate()
    from patient_atlas_real_data import _load_registry
    names, _ = _load_registry(ROOT)
    erasure = exclusion_receipt(tuple(names))
    return {"cf2_binding": binding, "acuity_input_exclusion": erasure,
            "code_sha256": {name: sha(ROOT / name) for name in CODE}}


def protocol(binding):
    import scipy
    import sklearn
    import torch
    contrast_slots = {
        "context_minus_context_state": "combined_vs_context",
        "raw_context_minus_context_state": "combined_vs_raw_clinical",
        "context_clinical_state_minus_context_state": "combined_vs_retinal_only_R7",
        "raw_multimodal_minus_context_state": "combined_vs_raw_multimodal",
    }
    targets = (ocular.TARGET, *ocular.SECONDARY)
    hypotheses = [{"target": target, "contrast_slot": contrast,
                   "clinical_meaning": contrast_slots[contrast],
                   "target_role": "primary" if target == ocular.TARGET else "secondary"}
                  for target in targets for contrast in evaluator.CONTRAST_NAMES]
    return canonical({
        "schema": "bran-ocular-cq5-protocol-v1", "binding": binding,
        "question": "recorded_cataract_history_same_diagnosis_visual_function",
        "cohort_source_code": ocular.DIAGNOSIS,
        "primary_target": ocular.TARGET,
        "secondary_targets": list(ocular.SECONDARY),
        "target_rule": "mean_of_both_signed_photopic_logmar_scores_on_unique_canonical_index_visit",
        "secondary_population": "same_bilaterally_observed_people_as_primary",
        "eye_laterality_of_cataract": "not_available_one_or_both_eyes_recorded",
        "diagnosis_role": "recorded_history_positive_only_not_adjudicated_eye_specific_disease",
        "cataract_surgery_context": "not_authenticated_not_adjusted",
        "prior_exposure": "both_eye_specific_photopic_logmar_targets_completed_in_visual_function_v1",
        "arms": list(evaluator.ARM_NAMES),
        "contrasts": list(evaluator.CONTRAST_NAMES),
        "arm_slot_meaning": {"context": "age_hba1c_bmi_sbp",
                             "context_state": "context_plus_combined_R7",
                             "raw_context": "age_plus_all_eligible_raw_clinical",
                             "context_retina": "context_plus_raw_retinal",
                             "context_clinical_state": "context_plus_retinal_only_R7",
                             "raw_multimodal": "age_plus_eligible_raw_clinical_plus_raw_retinal"},
        "contrast_slot_meaning": contrast_slots,
        "hypotheses": hypotheses,
        "holm_family": len(hypotheses),
        "ridge_alpha": evaluator.RIDGE_ALPHA,
        "draws": evaluator.BOOTSTRAP_DRAWS,
        "minimum_valid_draws": evaluator.MIN_VALID_BOOTSTRAP,
        "minimum_total": ocular.MINIMUM_TOTAL,
        "minimum_per_fold": ocular.MINIMUM_PER_FOLD,
        "state_frames": "matching_R7_outer_fold_no_coordinate_pooling",
        "runtime": {"numpy": np.__version__, "scipy": scipy.__version__,
                    "sklearn": sklearn.__version__, "torch": torch.__version__,
                    "threads": 2},
        "limits": ["cross_sectional_characterization", "reused_development_data",
                   "eye_specific_cataract_status_unknown", "cataract_surgery_unqualified",
                   "prior_acuity_endpoint_exposure",
                   "no_complete_eye_exam_claim", "fixed_fit_uncertainty"],
        **FLAGS,
    })


def qualified_inputs(binding):
    """Return private arrays after exact source and R7 alignment."""
    from bran_disease_structure_experiment_v1 import _context, prior
    import bran_september_push_io_v1 as native
    p, paths, pins = support.source.authenticate()
    context, folds, ids, _ = _context(ROOT, p)
    bound = identity.sources(binding["cf2_binding"]["r7"])
    old_context, old_folds, c, cm, eligible, r, rm, ages, names = native.load_context()
    old_ids = prior.coverage.original._local_canonical_ids(old_context["raw_cohort"].patient_ids)
    require(ids == old_ids and np.array_equal(folds, old_folds)
            and np.array_equal(folds, bound.paired.folds))
    for left, right in ((bound.paired.c, c), (bound.paired.cm, cm), (bound.paired.r, r),
                        (bound.paired.rm, rm), (bound.paired.age_value, ages)):
        require(np.array_equal(left, right, equal_nan=True))
    require(tuple(names) == tuple(bound.paired.names))
    require(tuple(map(int, np.flatnonzero(eligible[0]))) == tuple(bound.paired.eligible_indices))
    require(exclusion_receipt(tuple(names)) == binding["acuity_input_exclusion"])
    cohorts = select_eligible_cohorts(context, folds)
    require(ocular.DIAGNOSIS in cohorts)
    with paths["participants"].open(newline="", encoding="utf-8-sig") as a, \
            paths["visits"].open(newline="", encoding="utf-8-sig") as b:
        index = ocular.visits.index_visits(a, b, ids)
    with paths["measurement"].open(newline="", encoding="utf-8-sig") as handle:
        acuity = ocular.parse(handle, index, ids)
    require(support.source.authenticate() == (p, paths, pins))
    return bound, folds, acuity, cohorts[ocular.DIAGNOSIS]


def infer_frames(bound, binding, callback):
    """Replay frozen R7 and retain the retinal-only state in the declared slot."""
    try:
        import torch
        import bran_r7_fixed_state_p1 as p1
        import run_bran_robust_clinical_r7 as r7
        from bran_clinical_semantics_v1 import CBC_FIELDS
        from bran_multisource_batches_v2 import tensor
        from bran_multisource_outcomes_v2 import original_age
        from bran_v5_state_routes import state_routes
        torch.set_num_threads(2)
        paired = bound.paired
        age = original_age(paired)
        slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
        _, private = r7.paths("fit", 1)
        output, common = {}, None
        for fold in range(5):
            callback("state_inference", fold)
            item = binding["checkpoint_manifest"]["folds"][fold]
            require(item["fold"] == fold)

            def load():
                return r7.load_checkpoint(private / f"fold{fold}_R.pt",
                                          item["checkpoint_sha256"], item["binding"])

            model, transform = load()
            before, pin, gradients = p1._validate_r7(model, transform, fold, slots,
                                                       paired.transforms[fold])
            c, cm = transform.clinical(paired.c, paired.cm)
            r, rm = transform.retinal(paired.r, paired.rm)
            args = (tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool), age,
                    transform.age_mean, transform.age_scale)
            routed = state_routes(model, *args)
            require(p1._role_unchanged(before, pin, gradients, model, transform))
            replay, replay_transform = load()
            rb, rp, rg = p1._validate_r7(replay, replay_transform, fold, slots,
                                         paired.transforms[fold])
            second = state_routes(replay, *args)
            require(replay is not model and p1.replay_equal(routed, second)
                    and p1._role_unchanged(rb, rp, rg, replay, replay_transform))
            available = np.logical_and.reduce(
                [routed.available[route].numpy() for route in ("both", "clinical", "retinal")])
            design, support_mask = frames.designs(paired.c, paired.cm, tuple(paired.names),
                tuple(paired.eligible_indices), paired.age_value, paired.r, paired.rm,
                routed.states["both"].numpy(), routed.states["clinical"].numpy(), available)
            retinal_state = routed.states["retinal"].numpy()
            require(retinal_state.shape == (len(available), 192)
                    and np.isfinite(retinal_state[available]).all())
            retinal_state = np.where(available[:, None], retinal_state, np.nan)
            # This evaluator slot is declared as retinal-only R7 in the protocol.
            design["context_clinical_state"] = np.column_stack(
                (design["context"], retinal_state))
            design["context_clinical_state"].setflags(write=False)
            require(common is None or np.array_equal(common, support_mask))
            common, output[fold] = support_mask, design
            del model, replay, routed, second, c, cm, r, rm, args
        return frames.PrivateFrames(output, common)
    except Exception:
        raise ValueError(ERROR) from None


def evaluate(binding, callback):
    callback("source_alignment")
    bound, folds, acuity, cataract = qualified_inputs(binding)
    callback("target_qualification")
    gate = ocular.support(acuity, cataract, folds)
    if not all(gate.values()):
        return gate, None, {name: {"status": "suppressed_without_supported_readout"}
                            for name in (ocular.TARGET, *ocular.SECONDARY)}
    private = infer_frames(bound, binding["cf2_binding"]["r7"], callback)
    callback("fixed_readouts_and_bootstrap")
    with threadpool_limits(limits=2):
        result = evaluator.evaluate(private.fold_designs, acuity.targets(),
            {ocular.DIAGNOSIS: cataract}, folds, shared_availability=private.common,
            context_column_names=("age", *frames.CONTEXT), features_qualified=True,
            target_erasure_verified=True, future_information_excluded=True)
    evaluator.validate_result(result)
    require(result["prespecified_hypothesis_count"] == 12
            and set(result["results"]) == {ocular.DIAGNOSIS}
            and set(result["results"][ocular.DIAGNOSIS])
            == {ocular.TARGET, *ocular.SECONDARY})
    observed = {}
    eligible = cataract & acuity.observed & private.common
    for name, values in acuity.targets().items():
        pair = result["results"][ocular.DIAGNOSIS][name]
        if pair["status"] != "supported":
            observed[name] = {"status": "suppressed_without_supported_readout"}
            continue
        require(eligible.sum() >= ocular.MINIMUM_TOTAL)
        require(all((eligible & (folds == fold)).sum() >= ocular.MINIMUM_PER_FOLD
                    for fold in range(5)))
        measured = values[eligible]
        require(np.isfinite(measured).all())
        observed[name] = {"status": "observed_oof_population",
                          "mean_logmar": float(np.mean(measured)),
                          "median_logmar": float(np.median(measured)),
                          "sd_logmar": float(np.std(measured, ddof=1))}
    return gate, result, observed


def progress(phase, fold=None):
    require(phase in PHASES and (fold is None or type(fold) is int and fold in range(5)))
    write_json(OUT / "progress.next.json", {"phase": phase, "fold": fold,
                                             "pid": os.getpid(), **FLAGS})
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def run(state):
    require(not OUT.exists() and not OUT.is_symlink())
    binding = authenticate()
    OUT.mkdir(mode=0o700)
    state["owned"] = True
    frozen = protocol(binding)
    write_json(OUT / "protocol.json", frozen)
    def callback(phase, fold=None):
        state["phase"] = phase
        progress(phase, fold)
    callback("authentication")
    gate, result, observed = evaluate(binding, callback)
    callback("post_authentication")
    require(authenticate() == binding and protocol(binding) == frozen)
    aggregate = {"schema": "bran-ocular-cq5-aggregate-v1",
                 "protocol_sha256": sha(OUT / "protocol.json"),
                 "source_support": gate, "report": result,
                 "observed_on_oof_evaluation_population": observed,
                 "source_postauthenticated": True, **FLAGS}
    write_json(OUT / "aggregate.json", aggregate)
    callback("completed")
    terminal = {"status": "unsupported_source_support" if result is None
                else "completed_pending_independent_review",
                "protocol_sha256": sha(OUT / "protocol.json"),
                "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "completed.json", terminal)
    return {"status": terminal["status"], **FLAGS}


def audit():
    """Independently replay source, states, readout and support under the same lock."""
    require(OUT.is_dir() and not OUT.is_symlink())
    require(not (OUT / "failure.json").exists() and not (OUT / "audit.json").exists())
    expected = {"protocol.json", "aggregate.json", "completed.json", "progress.json"}
    require({path.name for path in OUT.iterdir()} == expected)
    require(all((OUT / name).is_file() and not (OUT / name).is_symlink() for name in expected))
    with (OUT / "protocol.json").open() as handle:
        saved_protocol = json.load(handle)
    with (OUT / "aggregate.json").open() as handle:
        aggregate = json.load(handle)
    with (OUT / "completed.json").open() as handle:
        terminal = json.load(handle)
    binding = authenticate()
    require(saved_protocol == protocol(binding))
    require(aggregate["schema"] == "bran-ocular-cq5-aggregate-v1"
            and aggregate["protocol_sha256"] == sha(OUT / "protocol.json")
            and aggregate["source_postauthenticated"] is True
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    require(terminal["status"] in {"unsupported_source_support",
                                   "completed_pending_independent_review"}
            and terminal["protocol_sha256"] == sha(OUT / "protocol.json")
            and terminal["aggregate_sha256"] == sha(OUT / "aggregate.json")
            and all(terminal[key] is value for key, value in FLAGS.items()))
    if aggregate["report"] is not None:
        evaluator.validate_result(aggregate["report"])
    gate, result, observed = evaluate(binding, lambda *args: None)
    require(gate == aggregate["source_support"] and result == aggregate["report"]
            and observed == aggregate["observed_on_oof_evaluation_population"])
    require(authenticate() == binding)
    receipt = {"status": "independent_source_state_readout_replay_passed",
               "protocol_sha256": sha(OUT / "protocol.json"),
               "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "audit.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    state = {"phase": "authentication", "owned": False}
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = audit() if args.audit else run(state)
        except BaseException as error:
            sites = []
            tb = error.__traceback__
            while tb:
                path = Path(tb.tb_frame.f_code.co_filename)
                if path.parent == ROOT and path.suffix == ".py":
                    sites.append({"module": path.name, "line": tb.tb_lineno})
                tb = tb.tb_next
            result = {"status": "technical_failure", "phase": state["phase"],
                      "code_sites": sites, **FLAGS}
            if state["owned"] and not (OUT / "completed.json").exists():
                write_json(OUT / "failure.json", result)
    print(json.dumps(result, sort_keys=True))
    return 1 if result["status"] == "technical_failure" else 0


if __name__ == "__main__":
    raise SystemExit(main())
