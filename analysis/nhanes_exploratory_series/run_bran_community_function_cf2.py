"""Runner for the CF2 characterization of recorded contrast scores with frozen R7 states.

No encoder is fitted. The source population is people with a positive,
internally consistent recorded score, which does not imply a formally completed
clinical exam.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_community_exam_cf1c as exam_kernel
import bran_community_function_readout_cf2 as evaluator
import bran_community_function_r7_cf2 as frames
import run_bran_community_exam_cf1c as support
import run_bran_r7_head_blocks_i1 as identity
from run_bran_community_function_support_v3 import select_eligible_cohorts
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_COMMUNITY_FUNCTION_CF2_ATTEMPT1"
REPLAY = ROOT / "BRAN_COMMUNITY_FUNCTION_CF2_REPLAY.json"
SUPPORT_PINS = {"protocol.json": "85195caa9dbaae93b225e41fdd78fa76ec787b2412d50304e00e28082ee1493c",
    "aggregate.json": "4c611280b525563623f5e85a90cc6d9cee009ce87dfb99269c38d7dba84bc635"}
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/CF2_ANALYSIS_SPECIFICATION.txt"
PUBLIC_MAP = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/EXAM_PUBLIC_MAP_V1.json"
CODE = (Path(__file__).name, "test_run_bran_community_function_cf2.py",
    "run_bran_community_function_cf2_attempt1.sh",
    "bran_community_function_readout_cf2.py", "test_bran_community_function_readout_cf2.py",
    "bran_community_function_r7_cf2.py", "test_bran_community_function_r7_cf2.py",
    "patient_atlas_raw_audit.py", "patient_atlas_real_data.py", "bran_clinical_semantics_v1.py")
TARGET = "bilateral_positive_mesopic_recorded_log_contrast"
COHORTS = ("canonical_population", *support.source.EXPECTED_ELIGIBLE_SOURCE_CODES)
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False, "encoder_fitted": False,
    "external_validation": False, "validated_subtypes_established": False, "completed_exam_claim": False,
    "prospective_prediction": False}
PHASES = ("authentication", "source_loading", "source_alignment", "target_qualification", "state_inference",
    "fixed_readouts_and_bootstrap", "post_authentication", "completed")
ERROR = "community_function_cf2_failed"
TARGET_CONSTRAINTS = {"final_letter_min": .04, "final_letter_max": 1.92,
    "final_letter_grid": .04, "misses_min": 0, "misses_max": 9,
    "not_done_checkbox": "unmapped_in_public_OMOP_dictionary_no_direct_assertion",
    "form_status": "not_ascertained_no_completed_exam_claim"}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def target_exclusion_receipt(names, endpoint_names):
    """Schema-only test that the real raw mapper excludes the target fields."""
    import pandas as pd
    from patient_atlas_raw_audit import map_measurement_features
    from bran_clinical_semantics_v1 import CBC_FIELDS
    require(type(names) is tuple and len(names)==59 and len(set(names))==59)
    require(type(endpoint_names) is tuple and len(endpoint_names)==26
            and set(endpoint_names)==set(support.source.EXPECTED_ELIGIBLE_SOURCE_CODES))
    source_aliases=tuple(exam_kernel.ALIASES.values())
    require(set(source_aliases).isdisjoint(names) and set(source_aliases).isdisjoint(endpoint_names)
            and set(source_aliases).isdisjoint(CBC_FIELDS))
    probes=pd.Series([alias for alias in source_aliases]+
        [exam_kernel.ALIASES[name]+", "+spec[1] for name,spec in exam_kernel.prior.FIELDS.items()])
    require(map_measurement_features(probes,set(names[:48])).isna().all())
    return {"source_aliases":list(source_aliases),"actual_input_mapper_rejects_targets_and_companions":True,
        "native_26_head_labels_disjoint":True,"native_nine_cbc_targets_disjoint":True,
        "target_fields_never_added_to_state_or_raw_controls":True}


def authenticate():
    require((support.OUT / "completed.json").is_file() and not (support.OUT / "failure.json").exists())
    require(all(sha(support.OUT / name) == pin for name, pin in SUPPORT_PINS.items()))
    p, a, c = [support.source.read(support.OUT / name) for name in ("protocol.json", "aggregate.json", "completed.json")]
    require(a["protocol_sha256"] == c["protocol_sha256"] == SUPPORT_PINS["protocol.json"]
            and c["aggregate_sha256"] == SUPPORT_PINS["aggregate.json"] and a["source_postauthenticated"] is True)
    exam_kernel.validate(a["report"], COHORTS)
    require(all(a["report"]["cohort_contrast_support"]["canonical_population"].values()))
    require(all(sha(ROOT / name) == pin for name, pin in p["code_sha256"].items()))
    public = support.source.read(PUBLIC_MAP)
    constraints = public["mars_input_constraints"]
    require(public["source"]["commit"] == "3a47c45be2af0529a1c6ac65cbe6c63e2d26b89f"
            and constraints["final_correct_letter_min"] == .04
            and constraints["final_correct_letter_max"] == 1.92
            and constraints["miss_min"] == 0 and constraints["miss_max"] == 9)
    require(all(field["map_to_omop"] is False for field in public["mars_not_done_mapping"]))
    formulas={item["field_id"]:item["calculation_string"] for item in public["mars_calculation_contracts"]}
    for light in ("plcs","mlcs"):
        for eye in ("od","os"):
            require(formulas[light+eye+"log"]==f"if([{light}cmpyn(999)] = '0', [{light}{eye}fcl] - ([{light}{eye}miss] * 0.04), '')")
    model = identity.authenticate()
    require(model["source_binding"]["outer_fold_sha256"] == p["fold_hashes"]["outer"]
            and model["source_binding"]["inner_fold_sha256"] == p["fold_hashes"]["inner"])
    closure = {**model["code_sha256"], **p["code_sha256"], **{name: sha(ROOT / name) for name in CODE}}
    from patient_atlas_real_data import _load_registry
    names,_=_load_registry(ROOT)
    erasure=target_exclusion_receipt(names,tuple(support.source.EXPECTED_ELIGIBLE_SOURCE_CODES))
    return {"support_pins": SUPPORT_PINS, "support_protocol": p, "r7": model,
            "code_sha256": closure, "spec_sha256": sha(SPEC),
            "public_map_sha256": sha(PUBLIC_MAP),
            "target_exclusion": erasure,
            "registry_sha256": sha(ROOT / "PATIENT_ATLAS_FEATURE_REGISTRY.json")}


def protocol(binding):
    import scipy, sklearn, torch
    return {"schema": "bran-community-function-cf2-protocol-v1", "binding": binding,
        "cohorts": list(COHORTS), "targets": [TARGET], "arms": list(evaluator.ARM_NAMES),
        "contrasts": list(evaluator.CONTRAST_NAMES), "ridge_alpha": 1., "readout_selection": False,
        "draws": evaluator.BOOTSTRAP_DRAWS, "minimum_valid_draws": evaluator.MIN_VALID_BOOTSTRAP,
        "holm_family": len(COHORTS) * len(evaluator.CONTRAST_NAMES), "seed": 20260930,
        "bootstrap": "matched_participant_within_outer_fold_fixed_fit",
        "p_value": "two_sided_finite_sample_bootstrap_sign_tail_approximation",
        "field_contract": exam_kernel.PARAMETERS,
        "target_constraints": TARGET_CONSTRAINTS,
        "state_frames": "matching_R7_outer_fold_no_coordinate_pooling",
        "runtime": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                    "torch": torch.__version__, "threads": 2},
        "limits": ["reused_development_data", "source_exposure_not_external_validation",
                   "positive_recorded_scores_only", "examination_status_not_ascertained",
                   "cross_sectional_characterization", "fixed_fit_uncertainty"], **FLAGS}


def qualified_target(exam):
    require(type(exam) is exam_kernel.PrivateExam)
    keep = exam.contrast_mask.copy()
    for final,misses in ((4,5),(6,7)):
        letter = exam.values[:,final]
        keep &= (letter >= .04) & (letter <= 1.92)
        keep &= np.isclose(letter / .04,np.round(letter / .04),rtol=0,atol=1e-6)
        keep &= (exam.values[:,misses] >= 0) & (exam.values[:,misses] <= 9)
    target = np.where(keep,exam.contrast_mean,np.nan)
    target.setflags(write=False)
    return target


def qualified_inputs(binding):
    """Return private inputs only. The caller holds the lock and suppresses output."""
    from bran_disease_structure_experiment_v1 import _context, prior
    import bran_september_push_io_v1 as native
    p, paths, pins = support.source.authenticate()
    ctx, folds, ids, _ = _context(ROOT, p)
    bound = identity.sources(binding["r7"])
    oldctx, oldfolds, c, cm, eligible, r, rm, ages, names = native.load_context()
    oldids = prior.coverage.original._local_canonical_ids(oldctx["raw_cohort"].patient_ids)
    require(ids == oldids and np.array_equal(folds, oldfolds) and np.array_equal(folds, bound.paired.folds))
    for left, right in ((bound.paired.c,c), (bound.paired.cm,cm), (bound.paired.r,r),
                        (bound.paired.rm,rm), (bound.paired.age_value,ages)):
        require(np.array_equal(left, right, equal_nan=True))
    require(tuple(names) == tuple(bound.paired.names) and set(exam_kernel.ALIASES.values()).isdisjoint(names))
    require(not any(name.lower().startswith(("mlcs", "plcs", "mss")) for name in names))
    require(tuple(map(int, np.flatnonzero(eligible[0]))) == tuple(bound.paired.eligible_indices))
    require(target_exclusion_receipt(tuple(names),tuple(bound.paired.endpoint_names))==binding["target_exclusion"])
    with paths["participants"].open(newline="", encoding="utf-8-sig") as a, paths["visits"].open(newline="", encoding="utf-8-sig") as b:
        index = exam_kernel.prior.index_visits(a, b, ids)
    with paths["measurement"].open(newline="", encoding="utf-8-sig") as h:
        exam = exam_kernel.parse(h, index, ids)
    cohorts = {"canonical_population": np.ones(len(ids),bool), **select_eligible_cohorts(ctx,folds)}
    support_report = exam_kernel.summarize(exam,folds,cohorts)
    require(support_report == support.source.read(support.OUT / "aggregate.json")["report"])
    require(support.source.authenticate() == (p,paths,pins))
    return bound, folds, exam, cohorts


def evaluate(binding, callback):
    callback("source_loading")
    bound, folds, exam, cohorts = qualified_inputs(binding)
    callback("source_alignment")
    import bran_r7_fixed_state_p1 as old
    old.validate_evaluation_inputs(bound.paired, lambda *args: None)
    callback("target_qualification")
    private = frames.infer(bound,binding["r7"],callback)
    callback("fixed_readouts_and_bootstrap")
    with threadpool_limits(limits=2):
        result = evaluator.evaluate(private.fold_designs,{TARGET:qualified_target(exam)},cohorts,folds,
            shared_availability=private.common, context_column_names=("age",*frames.CONTEXT),
            features_qualified=True,target_erasure_verified=True,future_information_excluded=True)
    evaluator.validate_result(result)
    return result


def progress(state, phase, fold=None):
    require(phase in PHASES and (fold is None or type(fold) is int and fold in range(5)))
    state["phase"] = phase
    write_json(OUT / "progress.next.json", {"phase":phase,"fold":fold,"pid":os.getpid(),**FLAGS})
    os.replace(OUT / "progress.next.json",OUT / "progress.json")


def run(state):
    require(not OUT.exists() and not OUT.is_symlink())
    binding = authenticate()
    OUT.mkdir(mode=0o700)
    state["owned"] = True
    p = protocol(binding)
    write_json(OUT / "protocol.json",p)
    callback = lambda phase,fold=None: progress(state,phase,fold)
    callback("authentication")
    report = evaluate(binding,callback)
    callback("post_authentication")
    require(authenticate() == binding and protocol(binding) == p)
    result = {"schema":"bran-community-function-cf2-aggregate-v1", "protocol_sha256":sha(OUT / "protocol.json"),
        "report":report,"source_postauthenticated":True,"five_checkpoint_replays_equal":True,**FLAGS}
    write_json(OUT / "aggregate.json",result)
    callback("completed")
    terminal = {"status":"completed_pending_independent_replay","protocol_sha256":sha(OUT / "protocol.json"),
        "aggregate_sha256":sha(OUT / "aggregate.json"),**FLAGS}
    write_json(OUT / "completed.json",terminal)
    return {"status":terminal["status"],**FLAGS}


def audit():
    require({p.name for p in OUT.iterdir()} == {"protocol.json","progress.json","aggregate.json","completed.json"})
    require(all(p.is_file() and not p.is_symlink() for p in OUT.iterdir()))
    p,a,c = [support.source.read(OUT / name) for name in ("protocol.json","aggregate.json","completed.json")]
    require(set(a) == {"schema","protocol_sha256","report","source_postauthenticated","five_checkpoint_replays_equal",*FLAGS})
    require(all(a[k] is v for k,v in FLAGS.items()) and a["source_postauthenticated"] is True
            and a["five_checkpoint_replays_equal"] is True)
    require(a["schema"] == "bran-community-function-cf2-aggregate-v1")
    evaluator.validate_result(a["report"])
    binding = authenticate()
    require(p == protocol(binding) and c["aggregate_sha256"] == sha(OUT / "aggregate.json")
            and c["protocol_sha256"] == a["protocol_sha256"] == sha(OUT / "protocol.json"))
    require(c == {"status":"completed_pending_independent_replay","protocol_sha256":sha(OUT/"protocol.json"),
                  "aggregate_sha256":sha(OUT/"aggregate.json"),**FLAGS})
    progress_receipt = support.source.read(OUT/"progress.json")
    require(set(progress_receipt) == {"phase","fold","pid",*FLAGS}
            and progress_receipt["phase"] == "completed" and progress_receipt["fold"] is None
            and type(progress_receipt["pid"]) is int and progress_receipt["pid"] > 0
            and all(progress_receipt[k] is v for k,v in FLAGS.items()))
    require(evaluate(binding,lambda *args:None) == a["report"] and authenticate() == binding)
    result = {"status":"independent_source_state_readout_bootstrap_replay_passed",
        "protocol_sha256":sha(OUT / "protocol.json"),"aggregate_sha256":sha(OUT / "aggregate.json"),**FLAGS}
    require(not REPLAY.exists())
    write_json(REPLAY,result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    state={"phase":"authentication","owned":False}
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                result=audit() if args.audit else run(state)
        except BaseException as exc:
            sites=[]
            tb=exc.__traceback__
            while tb:
                path=Path(tb.tb_frame.f_code.co_filename)
                if path.parent==ROOT and path.suffix==".py":
                    sites.append({"module":path.name,"line":tb.tb_lineno})
                tb=tb.tb_next
            result={"status":"technical_failure","phase":state["phase"],"code_sites":sites,**FLAGS}
            if state["owned"] and not (OUT/"completed.json").exists():
                write_json(OUT/"failure.json",result)
    print(json.dumps(result,sort_keys=True))
    return 1 if result["status"]=="technical_failure" else 0


if __name__=="__main__":
    raise SystemExit(main())
