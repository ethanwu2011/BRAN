"""Runner for the D116 two-pass clinical evaluation from the hash-checked local cache."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import torch

import bran_insulin_glucose_effect_d116 as effect
import bran_insulin_glucose_state_d116 as bridge
import bran_ogtt_insulin_source_d116 as adapter
import run_bran_fatigue_grip_source_d79 as lock_owner
import run_bran_ogtt_insulin_source_d116 as source
import run_bran_task_balance_d103 as model_interface
from run_bran_multisource_retinal_features_v2 import sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_INSULIN_GLUCOSE_D116_ATTEMPT1"
AUDIT = ROOT / "BRAN_INSULIN_GLUCOSE_D116_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_INSULIN_OGTT_CONTRACT.txt"
CONTRACT_SHA256 = "a1d9d706568f862633dfcb391f7d11b80d10b42538adbc7842c4df969a78850d"
SOURCE_PINS = {
    "protocol.json": "ec2ae353b876d54efb377c33234a6855f05aa544e9aa45e0ff840226105683cc",
    "aggregate.json": "3e31a88e524bb3d060c4ac0f6d6e0bb1d980feb7d2645dc657ffcd85e5428aec",
    "completed.json": "9b76c8156c583ea0b9ca4418ff4144b90d65098657f331fd50edeb547474f1eb",
    "audit.json": "7efb2fcb27ba2b26b9196fbea02c08ae97eee5ea03cd18bc2bf4d231711d2a9d",
}
CLINICAL_EXECUTION_ADMITTED = True
SCHEMA = "bran-insulin-glucose-d116-run-v1"
ERROR = "bran_insulin_glucose_d116_failed"
FLAGS = {
    "patient_content_emitted": False, "encoder_refitted": False,
    "H_outcomes_used_for_direction_learning": False,
    "prior_study_rerun": False, "raw_source_tables_reopened": False,
    "previously_exposed_population": True,
    "physiological_effect_modification_claimed": False,
}
PARAMETERS = {
    "fold": 4, "state_dimensions": 192, "chemistry_glucose_erased_index": 17,
    "learning_cycle": "G", "evaluation_cycle": "H",
    "mean_loss_ridge_penalty": 1.0, "family_size": 2,
    "interval_percent": 97.5, "private_passes": 2, "threads": 2,
}
DECLARATIONS = {
    "population": "recorded_morning_OGTT_completers_age20_to79",
    "eligibility": {
        "reported_food_fast_minutes_minimum": 540,
        "challenge_draw_minutes_inclusive": [105, 135],
        "GTDCODE": 0, "GTXDRANK": 1, "PHDSESN": 0,
        "reported_insulin_uU_ml_minimum": 1.0,
        "minimum_observed_CBC_anchors": 2,
        "positive_observed_assays": ["OGTT", "fasting_glucose", "HbA1c", "BMI"],
        "RIDEXPRG1_excluded": True, "additional_DIQ_exclusion": False,
    },
    "assays": {
        "G_insulin": "reported_Roche", "H_insulin": "reported_Tosoh",
        "pooled_or_calibrated": False,
        "coefficient_scale": "H_mg_dl_per_doubling_H_reported_insulin_per_G_modifier_SD",
    },
    "representation": {
        "R7_fold": 4, "state_dimensions": 192, "retinal_input_present": False,
        "chemistry_glucose_value_and_flag_erased": True,
        "raw_branch": "same_people_frozen43_values_and43_flags",
    },
    "learning": {
        "direction_knots_and_normalization": "G_only",
        "H_use": "frozen_basis_nuisance_and_partial_interaction_estimation",
        "penalty": 1.0, "tuning_performed": False,
    },
    "inference_limits": {
        "previously_exposed_G_and_H": True,
        "inherited_encoder_exposure_fully_resolved": False,
        "intervals_condition_on_G_direction_and_nuisance_basis": True,
        "G_learning_uncertainty_included": False,
        "historical_question_selection_uncertainty_included": False,
        "national_population_inference": False,
        "full_roster_Taylor_with_H_survey_design": True,
        "assay_selection_and_nuisance_misspecification_resolved": False,
        "physiological_compensation_causality_subtype_or_utility_established": False,
        "BRAN_minus_raw_superiority_test": False,
    },
}
PHASES = ("authentication", "first_cache_state_effect", "between_authentication",
          "second_cache_state_effect", "exact_private_replay",
          "final_authentication", "completed")
CODE = tuple(sorted(set(source.CODE) | set(model_interface.CODE) | {
    "bran_insulin_glucose_state_d116.py", "test_bran_insulin_glucose_state_d116.py",
    "bran_insulin_glucose_effect_d116.py", "test_bran_insulin_glucose_effect_d116.py",
    "run_bran_insulin_glucose_d116.py", "test_run_bran_insulin_glucose_d116.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_INSULIN_OGTT_CONTRACT.txt",
}))


def require(value):
    if not bool(value):
        raise ValueError(ERROR) from None


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def _read(path):
    return model_interface._read(path)


def _write(path, value):
    model_interface._write(path, value)


def code_hashes():
    result = {}
    for name in CODE:
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts)
        path = ROOT / relative
        model_interface._regular(path)
        require(path.resolve().is_relative_to(ROOT.resolve()))
        result[name] = sha(path)
    return result


def progress(phase):
    require(phase in PHASES)
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def source_binding():
    require(isinstance(SOURCE_PINS, dict)
            and set(SOURCE_PINS) == {"protocol.json", "aggregate.json",
                                     "completed.json", "audit.json"}
            and all(_hex(x) for x in SOURCE_PINS.values()))
    saved = source.authenticate_saved(require_audit=True)
    paths = {name: source.OUT / name for name in
             ("protocol.json", "aggregate.json", "completed.json")}
    paths["audit.json"] = source.AUDIT / "audit.json"
    require(all(sha(paths[name]) == value for name, value in SOURCE_PINS.items()))
    require(saved["aggregate"]["combined_source_support"] is True)
    cache = source.CACHE
    require(cache.is_file() and not cache.is_symlink()
            and cache.stat().st_nlink == 1 and cache.stat().st_mode & 0o777 == 0o600)
    return {"receipts": dict(SOURCE_PINS), "cache_sha256": sha(cache),
            "source_protocol": saved["protocol"]}


def saved_binding():
    """Check only the saved run records, code and cache file hashes."""
    require(CLINICAL_EXECUTION_ADMITTED is True and _hex(CONTRACT_SHA256)
            and CONTRACT.is_file() and not CONTRACT.is_symlink()
            and sha(CONTRACT) == CONTRACT_SHA256)
    s = source_binding()
    old = model_interface._d50_saved_receipt()
    return {
        "contract_sha256": CONTRACT_SHA256, "source": s,
        "d50_receipts": old["pins"], "r7_fold4": old["protocol"]["r7_fold4"],
        "code_sha256": code_hashes(), "parameters": dict(PARAMETERS),
    }, old["protocol"]


def preflight():
    binding, old = saved_binding()
    r7, fold, checkpoint = model_interface._r7_model_only(old)
    require(fold["fold"] == 4
            and fold["checkpoint_sha256"] == binding["r7_fold4"]["checkpoint_sha256"])
    return binding, (r7, fold, checkpoint)


@dataclass(frozen=True, repr=False)
class PrivateClinicalPass:
    source_private: object
    state_pass: object
    analysis: object

    def __repr__(self):
        return "<D116 private clinical pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def private_pass(live):
    with np.load(source.CACHE, allow_pickle=False) as archive:
        private = adapter.restore_cache_arrays({key: archive[key] for key in archive.files})
    require(private.combined_support is True)
    r7, fold, checkpoint = live
    model, transform = r7.load_checkpoint(
        checkpoint, fold["checkpoint_sha256"], fold["binding"])
    state = bridge.build(private, model, transform, fold["binding"]["transform_sha256"])
    analysis = effect.analyze_family(state.effect_inputs)
    require(effect.validate_aggregate(analysis.aggregate))
    return PrivateClinicalPass(private, state, analysis)


def exact_private(left, right):
    require(type(left) is type(right) is PrivateClinicalPass)
    return bool(adapter.private_equal(left.source_private, right.source_private)
                and bridge.private_equal(left.state_pass, right.state_pass)
                and effect.exact_private_equal(left.analysis, right.analysis))


def failure(folder, phase, error, *, audit=False):
    terminal = "audit.json" if audit else "completed.json"
    if not folder.is_dir() or (folder / terminal).exists() or (folder / "failure.json").exists():
        return
    allowed = {Path(name).name for name in CODE}
    sites = []
    trace = error.__traceback__
    while trace:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in allowed:
            sites.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    cls = type(error).__name__
    _write(folder / "failure.json", {
        "schema": SCHEMA + "-failure",
        "status": "closed_saved_audit_failure" if audit else "closed_technical_failure",
        "phase": phase if phase in PHASES else "authentication",
        "error_class": cls if cls in model_interface.ERROR_CLASSES else "other",
        "code_sites": sites[-8:], **FLAGS,
    })


def run():
    require(CLINICAL_EXECUTION_ADMITTED is True)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        progress(phase)
        binding, live = preflight()
        protocol = {"schema": SCHEMA + "-protocol",
                    "status": "frozen_before_effect", "binding": binding, **FLAGS}
        _write(OUT / "protocol.json", protocol)
        protocol_sha = sha(OUT / "protocol.json")
        phase = "first_cache_state_effect"
        progress(phase)
        first = private_pass(live)
        phase = "between_authentication"
        progress(phase)
        current, live2 = preflight()
        require(current == binding and sha(OUT / "protocol.json") == protocol_sha)
        phase = "second_cache_state_effect"
        progress(phase)
        second = private_pass(live2)
        phase = "exact_private_replay"
        progress(phase)
        require(exact_private(first, second))
        phase = "final_authentication"
        progress(phase)
        current, _ = preflight()
        require(current == binding and sha(OUT / "protocol.json") == protocol_sha)
        require(effect.validate_aggregate(first.analysis.aggregate))
        _write(OUT / "aggregate.json", {
            "schema": SCHEMA + "-aggregate", "status": "completed_pending_saved_audit",
            "protocol_sha256": protocol_sha, "analysis": first.analysis.aggregate,
            "exact_private_replay_equal": True,
            "declarations": DECLARATIONS, **FLAGS,
        })
        phase = "completed"
        progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            "progress_sha256": sha(OUT / "progress.json"), **FLAGS,
        })
        return {"status": "completed_pending_saved_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        failure(OUT, phase, error)
        return {"status": "closed_technical_failure", **FLAGS}


def audit_expected():
    require(OUT.is_dir() and not OUT.is_symlink() and {
        p.name for p in OUT.iterdir()
    } == {"protocol.json", "aggregate.json", "completed.json", "progress.json"})
    binding, _ = saved_binding()
    psha = sha(OUT / "protocol.json")
    require(_read(OUT / "protocol.json") == {
        "schema": SCHEMA + "-protocol", "status": "frozen_before_effect",
        "binding": binding, **FLAGS})
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256", "analysis",
                               "exact_private_replay_equal", "declarations", *FLAGS})
    require(aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_pending_saved_audit"
            and aggregate["protocol_sha256"] == psha
            and aggregate["exact_private_replay_equal"] is True
            and aggregate["declarations"] == DECLARATIONS
            and all(aggregate[k] is v for k, v in FLAGS.items()))
    require(effect.validate_aggregate(aggregate["analysis"]))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
        "protocol_sha256": psha, "aggregate_sha256": sha(OUT / "aggregate.json"),
        "progress_sha256": sha(OUT / "progress.json"), **FLAGS})
    return {
        "schema": SCHEMA + "-audit", "status": "saved_audit_passed",
        "protocol_sha256": psha, "aggregate_sha256": sha(OUT / "aggregate.json"),
        "completed_sha256": sha(OUT / "completed.json"),
        "progress_sha256": sha(OUT / "progress.json"),
        "source_receipts": dict(SOURCE_PINS), "code_sha256": binding["code_sha256"],
        "model_loaded": False, "cache_decoded": False, **FLAGS,
    }


def authenticate_saved():
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {x.name for x in AUDIT.iterdir()} == {"audit.json"})
    expected = audit_expected()
    require(_read(AUDIT / "audit.json") == expected)
    return {"protocol": _read(OUT / "protocol.json"),
            "aggregate": _read(OUT / "aggregate.json"),
            "completed": _read(OUT / "completed.json"), "audit": expected}


def audit_saved():
    require(CLINICAL_EXECUTION_ADMITTED is True)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = audit_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        failure(AUDIT, "authentication", error, audit=True)
        return {"status": "closed_saved_audit_failure", **FLAGS}


def main(argv=None):
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args(argv)
    result = {"status": "closed_technical_failure", **FLAGS}
    try:
        with lock_owner._locked_quiet():
            torch.set_num_threads(2)
            result = audit_saved() if args.audit_saved else run()
    except Exception as error:
        # This fixed lock message means no analysis or audit ran.
        result = {"status": "busy_no_execution" if (
            type(error) is ValueError and str(error) == "d79_lock_held"
        ) else "closed_technical_failure", **FLAGS}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] in {
        "completed_pending_saved_audit", "saved_audit_passed"
    } else 1


if __name__ == "__main__":
    raise SystemExit(main())
