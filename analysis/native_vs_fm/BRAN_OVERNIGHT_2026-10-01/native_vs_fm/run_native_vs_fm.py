#!/usr/bin/env python3
"""Runner for BRAN native heads versus tuned and nonlinear foundation-model readouts.

Modes
  --selftest        Synthetic fixtures only. Writes protocol.json, aggregate.json
                    and report.md into a new runs/selftest_<UTC stamp>/ folder.
  --execute         Real data through the sealed F1 adapter. Takes the shared
                    heavy-job lock without waiting, writes protocol.json before
                    any data access, limits
                    numerical work to two threads and writes only protocol.json,
                    aggregate.json and report.md into runs/execute_attempt<N>/.
  --write-template  Rewrites protocol_template.json from the code.

Stdout carries progress lines and the final aggregate summary only. Library
output is silenced at the descriptor level as in the existing runners.

Amendment 1 (AMENDMENT_1_GROUPS.md) was written before attempt 2. It adds the
tuned BRAN clinical state, the native clinical-route head, condition-group
macros and a labeled secondary family of paired contrasts with a Holm
adjustment. It also refits Labrador clinical + age and the three PCA-64 +
clinical + age foundation-model readouts, the strongest tuned foundation-model
arms, and compares the native heads with every foundation-model readout. It
adds a preflight that stops before the lock and before any attempt folder is
made unless the external volume holding the F1 sources is mounted and every
source path the adapter hashes exists.
"""
from __future__ import annotations

import os

# Same thread environment as the tuned benchmark runner, set before numpy
# loads, so that the replayed logistic fits run exactly as they did there.
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys

sys.dont_write_bytecode = True

import nvf_paths

nvf_paths.install()

import argparse
import dataclasses
import fcntl
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from threadpoolctl import threadpool_limits

import bran_information_matched_fm_v2 as bench
import nvf_groups
import nvf_kernel
import nvf_mlp
import nvf_native
import nvf_report
import tb_kernel as kernel
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

tb_run = nvf_paths.tuned_runner()

HERE, ROOT, TUNED, OVERNIGHT = nvf_paths.HERE, nvf_paths.ROOT, nvf_paths.TUNED, nvf_paths.OVERNIGHT
RUNS = HERE / "runs"
TEMPLATE = HERE / "protocol_template.json"
OWN_CODE = ("run_native_vs_fm.py", "nvf_paths.py", "nvf_kernel.py", "nvf_mlp.py", "nvf_native.py", "nvf_report.py",
            "nvf_groups.py", "nvf_fixtures.py", "protocol_template.json", "README.md", "AMENDMENT_1_GROUPS.md",
            "tests/test_nvf_mlp.py", "tests/test_nvf_kernel.py", "tests/test_nvf_native.py",
            "tests/test_nvf_runner.py", "tests/test_nvf_selftest.py", "tests/test_nvf_groups.py")
PROTOCOL_SCHEMA = "bran-native-vs-fm-protocol-v2"
AGGREGATE_SCHEMA = "bran-native-vs-fm-aggregate-v2"
OUTPUT_FILES = ("protocol.json", "aggregate.json", "report.md")
# The sealed F1 adapter hashes source files on this volume, and attempt 1
# stopped with FileNotFoundError while the volume was disconnected. The
# preflight checks that the volume is mounted, not just an empty leftover
# folder, and that every external source path named in the adapter's protocols
# exists. It reads those protocol JSON files and stats the paths. It never
# opens or reads a file on the volume.
EXTERNAL_VOLUME = Path("/Volumes/Extreme")
EXTERNAL_SOURCE_PROTOCOLS = ("PATIENT_ATLAS_V5_RETFOUND_GREEN_PROTOCOL_V1.json",
                             "PATIENT_ATLAS_V5_VISIONFM_PROTOCOL_V1.json",
                             "PATIENT_ATLAS_V5_FOUNDATION_COMPARATORS_PROTOCOL_V1.json",
                             "BRAN_NAMED_FM_PROTOCOL_V1_ATTEMPT2.json")
# bran_named_fm_experiment_v1_attempt2.authenticate_artifacts hashes these files under the Labrador model root.
LABRADOR_MODEL_FILES = ("saved_model.pb", "variables/variables.data-00000-of-00001", "variables/variables.index")
TUNED_ATTEMPT = TUNED / "runs" / "execute_attempt1"
TUNED_EXPECTED = {"protocol_sha256": "134b8da3819ab247199d92b9b3340779744dbb09d175f9d8d0e18f4138a80c95",
                  "aggregate_sha256": "e67e3a01fdee9cfe00eea6c03c038b97691db5b77e13b8aad5427fde75424a1f"}
A3_ATTEMPT = ROOT / "BRAN_R7_MODALITY_ATLAS_A3_ATTEMPT1"
A3_REPLAY = ROOT / "BRAN_R7_MODALITY_ATLAS_A3_REPLAY.json"
A3_EXPECTED = {"protocol_sha256": "7b5f92c5ec6c9a8a703908ae17e8016bd732651c88c5be9c5ea544926f93c698",
               "aggregate_sha256": "2c5ec02bb03e0fce16df761f48db6a7bcf1572c7a201e8640278585e769cee0d"}
RUNTIME_KEYS = ("python", "numpy", "scipy", "sklearn", "threadpoolctl")
LAYOUT = kernel.PRODUCTION
MLP_SPEC = nvf_mlp.PRODUCTION
DISCLOSURES = (
    "BRAN encoder and native heads saw the 26 condition labels in outer-fold training while the foundation models did not",
    "native heads are a jointly trained multitask head while comparator probes are fitted per endpoint",
    "reused development data with five outer participant folds, not an external or untouched test",
    "RETFound-Green is not the original RETFound model and Labrador is a blood and clinical model",
    "endpoint intervals are exploratory and not multiplicity adjusted",
    "secondary MLP families and the eye-alone family are new and were not prespecified in F1",
    "20-endpoint exclusion list follows the master outline and needs registry confirmation",
    "Amendment 1 was written before attempt 2 but after the tuned aggregate and the A3 native record were known, "
    "so its group macros and modality contrasts are a labelled secondary family and not a blind prespecification",
    "in the sealed tuned record the RETFound-Green, VisionFM last4 and DINOv3 generic PCA-64 + clinical + age "
    "readouts have higher macro AUROC point estimates than the tuned BRAN combined state, with paired intervals "
    "that include zero, and they are refit and compared with the native heads here",
    "all six endpoints removed from the 20-endpoint macro are cardiometabolic and vascular endpoints, so that group "
    "is also reported without them as a descriptive macro",
)
FLAGS = {"patient_level_output_emitted": False, "bootstrap_draws_emitted": False, "predictions_emitted": False,
         "encoder_training": False, "native_head_refit": False, "retinal_extraction": False,
         "upstream_label_exposure_matched": False, "f1_overwritten": False, "tuned_benchmark_overwritten": False,
         "a3_overwritten": False, "clinical_superiority_automatic_flag": False, "official_test_used": False,
         "candidate_promoted": False}


def require(ok: bool, code: str = "native_vs_fm_runner_failed") -> None:
    kernel.require(ok, code)


def canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _parameters() -> dict[str, Any]:
    spec = MLP_SPEC
    return {
        "analysis": "native_vs_fm",
        "question": "BRAN native condition heads versus per-arm tuned logistic and MLP readouts of the foundation-model comparators",
        "population": "F1 matched support with the same people, outer folds, endpoints and inner folds as F1 and the tuned benchmark, exact binding equality required",
        "arms": list(nvf_kernel.ALL_ARMS), "readout": nvf_kernel.READOUT,
        "logistic": {
            "arms": list(nvf_kernel.LOGISTIC_ARMS),
            "recipe": "tuned benchmark per-arm nested C selection through tb_kernel primitives, unchanged",
            "c_grid": list(LAYOUT.c_grid),
            "replay": "every endpoint and macro AUROC, interval, paired difference, family bound and selected-C summary must equal the sealed tuned aggregate exactly before anything new is scored",
        },
        "native": {
            "arms": {arm: route for arm, route in nvf_native.NATIVE_ROUTE.items()},
            "head": "frozen R7 screening joint head 192 to 26 with sigmoid from each outer fold's own checkpoint",
            "capture": "wrapper over the F1 adapter's own state_routes binding, applied to the authenticated checkpoint and its independent reload, which must agree exactly",
            "helper": "run_bran_r7_modality_atlas_a3._native_route_probabilities and _store_heldout_route_predictions",
            "refit": False,
            "replay": "A3 summary recomputed with bran_r7_modality_atlas_a3.summarize on A3's population with seed 98571 must equal the sealed A3 report exactly",
            "a3_point_check": "after scoring, A3's scoring rows are compared with F1 matched support for every endpoint and the native macro AUROC on F1 matched support is compared with the sealed A3 macro for the combined, clinical and retinal routes, and both results are reported without gating the run",
        },
        "mlp": {
            "arms": dict(nvf_kernel.MLP_SOURCES), "hidden_layers": 1, "activation": "relu",
            "widths": list(spec.widths), "alphas": list(spec.alphas),
            "penalty": "alpha over twice the endpoint training size times the squared Frobenius norms of both weight matrices",
            "optimizer": "Adam with the torch default constants", "learning_rate": spec.learning_rate,
            "batch_size": spec.batch_size, "max_epochs": spec.max_epochs, "patience": spec.patience,
            "min_delta": spec.min_delta, "seed": spec.seed,
            "initialization": "torch Linear default ranges from a numpy seed keyed by arm, fold, width and endpoint",
            "minibatch_order": "numpy permutation keyed by arm, fold, split and width",
            "standardization": "StandardScaler fit on the union of endpoint matched support inside each training split",
            "selection": "per arm, endpoint and outer fold, unweighted mean over the five authenticated inner folds of the best inner-validation log loss, ties within 1e-12 to the narrower and more penalised setting",
            "early_stopping": "inner validation split only, improvement must exceed min_delta, stop after patience epochs without improvement",
            "outer_refit": "all outer-training matched rows for the median of the five inner best epochs of the chosen setting",
            "precision": "float32 training, float64 losses and probabilities",
            "packing": "independent endpoint networks packed as lanes that share only the minibatch order",
        },
        "metric": "F1 fold-size-weighted AUROC with equal-endpoint macro",
        "bootstrap": {"draws": bench.BOOTSTRAP_DRAWS, "seed": bench.BOOTSTRAP_SEED,
                      "minimum_valid": bench.MINIMUM_VALID_DRAWS,
                      "helper": "F1 shared within-fold participant counts, one matrix for every arm and contrast"},
        "families": {name: {"reference": f["reference"], "comparators": list(f["comparators"]), "status": f["status"],
                            "adjustment": "one-sided Bonferroni within the family, alpha 0.05"}
                     for name, f in nvf_kernel.FAMILIES.items()},
        "descriptive_contrasts": {name: list(pair) for name, pair in nvf_kernel.DESCRIPTIVE.items()},
        "amendment_1": {
            "document": "AMENDMENT_1_GROUPS.md", "status": nvf_kernel.AMENDMENT_STATUS,
            "added_arms": {**{arm: "tuned_logistic, replayed exactly against the sealed tuned aggregate"
                              for arm in ("bran_clinical_state", "labrador_clinical_age") + nvf_kernel.FM_PCA_ARMS},
                           nvf_kernel.NATIVE_CLINICAL: "native clinical-route head, no refit"},
            "pca_arms": "tb_kernel extract_blocks, pca_scores at the larger PCA dimension on each inner and outer "
                        "training split's benchmark rows as in pca_bank, and arm_matrix, in the order of _fit_all",
            "condition_groups": nvf_groups.parameters(),
            "macros": list(nvf_kernel.AMENDMENT_MACROS),
            "contrasts": {name: list(pair) for name, pair in nvf_kernel.AMENDMENT_CONTRASTS.items()},
            "contrast_kind": dict(nvf_kernel.AMENDMENT_KIND),
            "holm": {"family": [list(item) for item in nvf_kernel.HOLM_FAMILY], "alpha": nvf_kernel.HOLM_ALPHA,
                     "alternative": "reference_above_comparator", "p_value": nvf_kernel.P_VALUE_RULE,
                     "decision": "reject when the Holm-adjusted p is at most alpha"},
            "panel_a": {"reference": nvf_kernel.NATIVE, "comparators": list(nvf_kernel.PANEL_A_COMPARATORS),
                        "intervals": "marginal paired 95% on the 26-endpoint, 20-endpoint, three group and "
                                     "descriptive group macros",
                        "bound": nvf_kernel.PANEL_A_BOUND_RULE, "alpha": nvf_kernel.PANEL_A_ALPHA},
            "unadjusted": "26-endpoint and 20-endpoint native route contrasts, every panel A contrast, every "
                          "foundation-model contrast and every descriptive group carry marginal paired 95% intervals "
                          "only, and panel A adds a supplementary one-sided Bonferroni bound over its 11 comparators "
                          "on the 26-endpoint and 20-endpoint macros",
            "unchanged": "primary, secondary and eye-alone families, their comparators and their one-sided Bonferroni bounds, and the descriptive contrasts",
            "draws": "the same F1 counts matrix as every other arm and contrast",
        },
        "secondary_macro": {"excluded_endpoints": list(kernel.SECONDARY_EXCLUDED)},
        "count_floor": kernel.COUNT_FLOOR,
        "threads": {"limit": 2, "logistic": "tuned benchmark rule, two workers for designs wider than 300 columns with one BLAS thread each",
                    "mlp": "two worker threads, one torch thread and one BLAS thread each",
                    "environment": {"VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                    "outer_threadpool_limits": 2, "torch_threads_outside_mlp": 2},
        "lock": str(LOCK),
        "preflight": {"external_volume": str(EXTERNAL_VOLUME), "source_protocols": list(EXTERNAL_SOURCE_PROTOCOLS),
                      "labrador_model_files": list(LABRADOR_MODEL_FILES),
                      "rule": "stop before the lock and before any attempt folder unless the volume is a mount point "
                              "and every external source path named in the source protocols exists, by existence "
                              "check only"},
        "outputs": list(OUTPUT_FILES),
        "disclosures": list(DISCLOSURES),
    }


PARAMETERS = canonical(_parameters())


# Stdout channel that survives descriptor silencing

class Channel:
    def __init__(self) -> None:
        sys.stdout.flush()
        self.fd = os.dup(1)
        self.start = time.monotonic()

    def line(self, text: str) -> None:
        os.write(self.fd, f"[native_vs_fm {time.monotonic() - self.start:8.1f}s] {text}\n".encode())

    def close(self) -> None:
        os.close(self.fd)


def progress_printer(channel) -> Callable[[dict], None]:
    def show(event: Mapping[str, Any]) -> None:
        if "done" in event:
            channel.line(f"progress stage={event['stage']} fold={event['fold']} split={event['split']} "
                         f"arm={event['arm']} done={event['done']}/{event['total']}")
        else:
            channel.line(f"progress stage={event['stage']}")
    return show


# Protocol and provenance

def own_code_hashes() -> dict[str, str]:
    return {f"native_vs_fm/{name}": sha(HERE / name) for name in OWN_CODE}


def runtime_versions() -> dict[str, str]:
    import torch
    return {**tb_run.runtime_versions(), "torch": torch.__version__}


def make_protocol(mode: str, layout: kernel.Layout, spec: nvf_mlp.MlpSpec,
                  extra_code: Mapping[str, str] | None = None) -> dict[str, Any]:
    require(mode in ("selftest", "execute"), "protocol_mode_invalid")
    code = {**tb_run.loaded_project_modules(), **(extra_code or {}), **tb_run.own_code_hashes(), **own_code_hashes()}
    return canonical({
        "schema": PROTOCOL_SCHEMA, "status": "frozen_before_computation", "mode": mode,
        "parameters": PARAMETERS, "layout": dataclasses.asdict(layout), "mlp_spec": dataclasses.asdict(spec),
        "references_expected": ({"f1": tb_run.F1_EXPECTED, "tuned": TUNED_EXPECTED, "a3": A3_EXPECTED}
                                if mode == "execute" else None),
        "code_sha256": code, "runtime": runtime_versions(),
        "condition_group_source": nvf_groups.source_record(),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ"), "privacy": FLAGS,
    })


def protocol_template() -> dict[str, Any]:
    return canonical({"schema": PROTOCOL_SCHEMA, "status": "template_filled_at_launch", "parameters": PARAMETERS,
                      "layout": dataclasses.asdict(kernel.PRODUCTION), "mlp_spec": dataclasses.asdict(nvf_mlp.PRODUCTION),
                      "references_expected": {"f1": tb_run.F1_EXPECTED, "tuned": TUNED_EXPECTED, "a3": A3_EXPECTED},
                      "code_sha256": "filled_at_launch", "runtime": "filled_at_launch",
                      "condition_group_source": "filled_at_launch",
                      "created_utc": "filled_at_launch", "privacy": FLAGS})


def f1_reference(retry) -> tuple[dict, dict, dict]:
    """The tuned benchmark's own check of the completed F1 run, unchanged."""
    return tb_run.f1_reference(retry)


def _project_path(key: str) -> Path:
    return OVERNIGHT / key if key.startswith("tuned_benchmark/") else ROOT / key


def tuned_reference() -> dict[str, Any]:
    """Check the sealed tuned run outputs and confirm that its code and runtime are unchanged.

    Reads only the tuned protocol and aggregate JSON, never patient rows.
    """
    require(TUNED_ATTEMPT.is_dir() and not TUNED_ATTEMPT.is_symlink()
            and {p.name for p in TUNED_ATTEMPT.iterdir()} == set(tb_run.OUTPUT_FILES), "tuned_terminal_files_invalid")
    pins = {"protocol_sha256": sha(TUNED_ATTEMPT / "protocol.json"), "aggregate_sha256": sha(TUNED_ATTEMPT / "aggregate.json")}
    require(pins == TUNED_EXPECTED, "tuned_reference_pins_changed")
    protocol = json.loads((TUNED_ATTEMPT / "protocol.json").read_text())
    aggregate = json.loads((TUNED_ATTEMPT / "aggregate.json").read_text())
    require(protocol.get("schema") == tb_run.PROTOCOL_SCHEMA and protocol.get("mode") == "execute"
            and protocol.get("status") == "frozen_before_computation"
            and aggregate.get("schema") == tb_run.AGGREGATE_SCHEMA and aggregate.get("status") == "completed"
            and aggregate.get("mode") == "execute" and aggregate.get("protocol_sha256") == pins["protocol_sha256"]
            and aggregate.get("layout") == canonical(dataclasses.asdict(kernel.PRODUCTION))
            and aggregate.get("f1_reference", {}).get("protocol_sha256") == tb_run.F1_EXPECTED["protocol_sha256"]
            and aggregate.get("f1_reference", {}).get("aggregate_sha256") == tb_run.F1_EXPECTED["aggregate_sha256"],
            "tuned_terminal_invalid")
    names = list(aggregate["results"]["primary"]["extended"]["endpoints"])
    kernel.validate_results(aggregate["results"], names, kernel.PRODUCTION)
    for key, value in protocol["code_sha256"].items():
        require(sha(_project_path(key)) == value, "tuned_code_changed_since_sealed_run")
    current = tb_run.runtime_versions()
    require(all(protocol["runtime"][k] == current[k] for k in RUNTIME_KEYS), "runtime_versions_changed_since_tuned_run")
    return {"pins": pins, "f1_reference": aggregate["f1_reference"], "results": aggregate["results"],
            "source_binding_sha256": aggregate["source_binding_sha256"]}


def a3_reference() -> dict[str, Any]:
    """Check the sealed A3 native run outputs and its independent replay record."""
    import run_bran_r7_modality_atlas_a3 as a3run
    names = {"protocol.json", "aggregate.json", "completed.json", "progress.json"}
    require(A3_ATTEMPT.is_dir() and not A3_ATTEMPT.is_symlink()
            and {p.name for p in A3_ATTEMPT.iterdir()} == names, "a3_terminal_files_invalid")
    pins = {"protocol_sha256": sha(A3_ATTEMPT / "protocol.json"), "aggregate_sha256": sha(A3_ATTEMPT / "aggregate.json")}
    require(pins == A3_EXPECTED, "a3_reference_pins_changed")
    flags = {"encoder_updated": False, "head_fitted": False, "patient_level_output_emitted": False}
    completed = json.loads((A3_ATTEMPT / "completed.json").read_text())
    receipt = json.loads(A3_REPLAY.read_text())
    require(completed == {"status": "authenticated_completed", **pins, **flags}
            and receipt == {"status": "aggregate_terminal_authenticated", **pins,
                            "independent_source_inference_replay": True, **flags}, "a3_receipts_invalid")
    protocol = json.loads((A3_ATTEMPT / "protocol.json").read_text())
    aggregate = json.loads((A3_ATTEMPT / "aggregate.json").read_text())
    a3run._validate_protocol(protocol)
    a3run.validate_aggregate(aggregate)
    require(aggregate["protocol_sha256"] == pins["protocol_sha256"], "a3_terminal_invalid")
    for name, value in protocol["binding"]["code_sha256"].items():
        require(sha(ROOT / name) == value, "a3_code_changed_since_sealed_run")
    return {"pins": {**pins, "replay_sha256": sha(A3_REPLAY)}, "report": aggregate["report"]}


# Shared pipeline

def run_adapter(f1_module, channel):
    """Call the F1 adapter unchanged while the native capture wrapper is installed."""
    with nvf_native.capture_native(f1_module) as capture:
        def adapter_progress(phase, fold=None, *rest, **kw):
            capture.progress(phase, fold, *rest, **kw)
            channel.line(f"progress stage=f1_adapter phase={phase} fold={fold}")
        adapter = f1_module.build_live_adapter(adapter_progress)
    return adapter, capture


def compute(capture, binding, context, counts_fn, base, tuned_results, a3_report, layout, spec, channel,
            state) -> tuple[dict[str, Any], dict[str, Any]]:
    show = progress_printer(channel)
    state["phase"] = "condition_groups"
    nvf_groups.validate_groups(binding["endpoint_names"])
    state["phase"] = "native_replay"
    route_predictions = nvf_native.finalize(capture, context, binding)
    capture.calls.clear()
    native_replay = nvf_native.replay_a3(route_predictions, context, binding, a3_report)
    native = nvf_native.native_arms(route_predictions, context, binding)
    populations_equal = nvf_native.same_population(route_predictions, context, binding)
    del route_predictions
    channel.line("progress stage=native_a3_replay_exact")
    state["phase"] = "tuned_logistic_refit"
    logistic = nvf_kernel.fit_logistic_subset(context, binding, nvf_kernel.LOGISTIC_ARMS, layout, show)
    state["phase"] = "tuned_replay"
    counts = counts_fn(context["folds"], draws=bench.BOOTSTRAP_DRAWS, seed=bench.BOOTSTRAP_SEED)
    tuned_replay = nvf_kernel.replay_tuned(logistic, context, binding, counts, base.fold_weighted_auc,
                                           base._weighted_auc_draws, tuned_results, layout)
    channel.line("progress stage=tuned_replay_exact")
    state["phase"] = "mlp_fitting"
    mlp = nvf_kernel.fit_mlp_arms(context, binding, nvf_kernel.MLP_ARMS, spec, show)
    state["phase"] = "contrasts"
    results = nvf_kernel.build_results(logistic, native, mlp, context, binding, counts, base.fold_weighted_auc,
                                       base._weighted_auc_draws)
    channel.line("progress stage=contrasts_done")
    a3_check = nvf_native.compare_with_a3(results, native_replay, populations_equal)
    return results, {"tuned": tuned_replay, "native_a3": native_replay, "native_f1_support_versus_a3": a3_check}


def write_failure(out: Path, state: Mapping[str, Any], exc: BaseException, pin: str | None) -> dict[str, Any]:
    failure = {"schema": AGGREGATE_SCHEMA, "status": "technical_failure", "phase": state.get("phase"),
               "reason_code": tb_run.reason_code(exc), "code_site": tb_run.code_site(exc), "protocol_sha256": pin,
               **FLAGS}
    staging = out / "aggregate.json.next"
    if staging.exists():
        staging.unlink()
    write_json(staging, failure)
    os.replace(staging, out / "aggregate.json")
    report = out / "report.md"
    if report.exists():
        report.unlink()
    report.write_text(nvf_report.render_failure(failure))
    for path in out.iterdir():
        if path.name not in OUTPUT_FILES:
            path.unlink()
    return failure


def summary_lines(channel, aggregate: Mapping[str, Any]) -> None:
    try:
        results = aggregate["results"]
        macro = results["absolute"]["macro"]["arms"]
        channel.line("summary macro AUROC over 26 endpoints")
        for arm in results["arms"]:
            channel.line(f"summary arm={arm} auroc={macro[arm]['auroc']:.4f} "
                         f"[{macro[arm]['ci95'][0]:.4f}, {macro[arm]['ci95'][1]:.4f}]")
        check = aggregate["replay"]["native_f1_support_versus_a3"]
        for arm, row in check["arms"].items():
            channel.line(f"summary native_vs_a3 arm={arm} populations_equal={check['populations_equal']} "
                         f"a3={row['a3_sealed_macro_auroc']:.4f} f1_support={row['f1_support_macro_auroc']:.4f} "
                         f"exactly_equal={row['exactly_equal']} abs_diff={row['absolute_difference']:.3e}")
        for name, family in results["families"].items():
            for arm in family["comparators"]:
                m = family["macro"]["paired_differences"][arm]
                bound = family["macro"]["one_sided_bonferroni_lower"][arm]
                channel.line(f"summary family={name} comparator={arm} delta={m['delta']:+.4f} "
                             f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] lower={bound:+.4f}")
        for group in nvf_groups.GROUP_NAMES:
            for arm in results["arms"]:
                m = results["absolute"]["groups"][group]["arms"][arm]
                channel.line(f"summary group={group} arm={arm} auroc={m['auroc']:.4f} "
                             f"[{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]")
        for group in nvf_groups.DESCRIPTIVE_GROUP_NAMES:
            for arm in results["arms"]:
                m = results["absolute"]["descriptive_groups"][group]["arms"][arm]
                channel.line(f"summary descriptive_group={group} arm={arm} auroc={m['auroc']:.4f} "
                             f"[{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]")
        amendment = results["amendment_1"]
        for name in nvf_kernel.AMENDMENT_CONTRASTS:
            row = amendment["contrasts"][name]
            for key in ("macro", "macro_secondary") + nvf_groups.GROUP_NAMES + nvf_groups.DESCRIPTIVE_GROUP_NAMES:
                m = (row[key] if key in ("macro", "macro_secondary") else row["groups"][key]
                     if key in nvf_groups.GROUP_NAMES else row["descriptive_groups"][key])
                channel.line(f"summary amendment_1 contrast={name} macro={key} delta={m['delta']:+.4f} "
                             f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]")
        for key, lowers in amendment["panel_a"]["bonferroni"]["one_sided_lower"].items():
            for name in nvf_kernel.AMENDMENT_PANEL_A:
                channel.line(f"summary amendment_1 panel_a_bound contrast={name} macro={key} lower={lowers[name]:+.4f}")
        for name in nvf_kernel.AMENDMENT_NATIVE:
            for group in nvf_groups.GROUP_NAMES:
                test = amendment["holm"]["tests"][name][group]
                channel.line(f"summary amendment_1 holm contrast={name} group={group} p={test['p_one_sided']:.4f} "
                             f"p_holm={test['p_holm']:.4f} rejected={test['rejected_at_alpha']}")
    except Exception:
        channel.line("summary unavailable, see aggregate.json")


def finish(out: Path, pin: str, results: dict, replay: dict, *, mode: str, layout: kernel.Layout,
           spec: nvf_mlp.MlpSpec, references: Mapping[str, Any] | None, binding_sha: str, started: float,
           n_rows: int, group_source: Mapping[str, Any]) -> dict[str, Any]:
    nvf_groups.check_record(group_source)
    aggregate = canonical({
        "schema": AGGREGATE_SCHEMA, "status": "completed", "mode": mode, "protocol_sha256": pin,
        "parameters": PARAMETERS, "layout": dataclasses.asdict(layout), "mlp_spec": dataclasses.asdict(spec),
        "references": references, "source_binding_sha256": binding_sha, "replay": replay, "results": results,
        "condition_group_source": group_source,
        "runtime_minutes": round((time.monotonic() - started) / 60, 2),
        "post_run_code_sha256": tb_run.loaded_project_modules(), "disclosures": list(DISCLOSURES), **FLAGS})
    nvf_kernel.validate_results(aggregate["results"])
    tb_run.scan_disclosure(aggregate, max_list=min(n_rows, 200))
    text = nvf_report.render(aggregate, mode=mode)
    write_json(out / "aggregate.json", aggregate)
    (out / "report.md").write_text(text)
    require({p.name for p in out.iterdir()} == set(OUTPUT_FILES), "output_file_set_invalid")
    return aggregate


# Preflight on the external volume, existence checks only

def _is_mount(path: Path) -> bool:
    return os.path.ismount(path)


def external_source_paths(root: Path = ROOT, volume: Path = EXTERNAL_VOLUME) -> tuple[Path, ...]:
    """Every path on the volume named in the source protocols, plus the Labrador model files.

    Only the protocol JSON files on the internal disk are read. The paths are
    the checkpoints, architecture file and Labrador model root that
    bran_named_fm_experiment_v1_attempt2.authenticate_artifacts hashes and the
    dataset root that the adapter checks, all as recorded in those
    protocols.
    """
    prefix = str(volume).rstrip("/") + "/"
    found: dict[str, None] = {}

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif isinstance(value, str) and value.startswith(prefix):
            found[value] = None
            if key == "model_root":
                for name in LABRADOR_MODEL_FILES:
                    found[str(Path(value) / name)] = None

    for name in EXTERNAL_SOURCE_PROTOCOLS:
        walk(json.loads((root / name).read_text()))
    return tuple(Path(p) for p in sorted(found))


def external_preflight() -> str | None:
    """None when the external sources are reachable, else a reason code. Nothing is created, opened or read."""
    if not _is_mount(EXTERNAL_VOLUME):
        return "external_volume_not_mounted"
    try:
        paths = external_source_paths()
    except Exception:
        return "external_source_protocols_unreadable"
    if not paths:
        return "external_source_paths_not_found"
    if not all(p.exists() for p in paths):
        return "external_source_missing"
    return None


# Execute mode

def execute(attempt: int) -> int:
    channel = Channel()
    started = time.monotonic()
    if type(attempt) is not int or not 1 <= attempt <= 99:
        channel.line("technical_failure reason=attempt_number_invalid"); channel.close(); return 1
    out = RUNS / f"execute_attempt{attempt}"
    if out.exists() or out.is_symlink():
        channel.line(f"technical_failure reason=output_folder_exists folder={out.name}"); channel.close(); return 1
    reason = external_preflight()
    if reason is not None:
        channel.line(f"technical_failure reason={reason} volume={EXTERNAL_VOLUME} nothing_created=True")
        channel.close(); return 1
    handle = LOCK.open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        channel.line("technical_failure reason=heavy_job_lock_busy"); channel.close(); return 1
    state: dict[str, Any] = {"phase": "protocol"}
    pin = None
    RUNS.mkdir(exist_ok=True)
    out.mkdir(mode=0o700)
    try:
        with quiet(), threadpool_limits(limits=2):
            import torch
            torch.set_num_threads(2)
            import run_bran_r7_information_matched_f1 as f1
            import run_bran_r7_information_matched_f1_attempt2 as retry
            protocol = make_protocol("execute", LAYOUT, MLP_SPEC, extra_code=retry.code_hashes())
            write_json(out / "protocol.json", protocol)
            pin = sha(out / "protocol.json")
            channel.line(f"progress stage=protocol_written sha256={pin}")
            state["phase"] = "reference_authentication"
            fp, fa, f1_pins = f1_reference(retry)
            tuned = tuned_reference()
            a3 = a3_reference()
            require(tuned["f1_reference"] == f1_pins, "tuned_f1_reference_mismatch")
            channel.line("progress stage=references_authenticated")
            state["phase"] = "f1_adapter"
            (binding, context, provenance, recheck, counts_fn, base), capture = run_adapter(f1, channel)
            require(binding == fp["source_binding"] and provenance == fp["provenance"], "f1_binding_mismatch")
            require(bench.canonical_sha256(binding) == tuned["source_binding_sha256"], "tuned_binding_mismatch")
            bench.validate_runtime_context(context, binding)
            channel.line("progress stage=f1_binding_equal")
            results, replay = compute(capture, binding, context, counts_fn, base, tuned["results"], a3["report"],
                                      LAYOUT, MLP_SPEC, channel, state)
            n_rows = len(context["folds"])
            state["phase"] = "post_authentication"
            recheck()
            require(f1_reference(retry) == (fp, fa, f1_pins), "f1_reference_changed_during_run")
            require(tuned_reference() == tuned and a3_reference() == a3, "reference_changed_during_run")
            require(sha(out / "protocol.json") == pin, "protocol_changed_during_run")
            current = {**tb_run.loaded_project_modules(), **retry.code_hashes(), **tb_run.own_code_hashes(),
                       **own_code_hashes()}
            require(all(current.get(k) == v for k, v in protocol["code_sha256"].items()), "code_changed_during_run")
            state["phase"] = "write_outputs"
            references = {"f1": f1_pins, "tuned": tuned["pins"], "a3": a3["pins"]}
            aggregate = finish(out, pin, results, replay, mode="execute", layout=LAYOUT, spec=MLP_SPEC,
                               references=references, binding_sha=bench.canonical_sha256(binding),
                               started=started, n_rows=n_rows, group_source=protocol["condition_group_source"])
        summary_lines(channel, aggregate)
        channel.line(f"completed folder={out.name}")
        return 0
    except BaseException as exc:
        failure = write_failure(out, state, exc, pin)
        channel.line(f"technical_failure phase={failure['phase']} reason={failure['reason_code']} "
                     f"site={failure['code_site']['file']}#{failure['code_site']['line']}")
        return 1
    finally:
        handle.close()
        channel.close()


# Selftest mode

def selftest(base_dir: Path = RUNS, layout: kernel.Layout | None = None, spec: nvf_mlp.MlpSpec | None = None) -> int:
    """Synthetic end-to-end run. The heavy-job lock is never taken here."""
    import nvf_fixtures as fixtures

    layout = layout or fixtures.SELFTEST_LAYOUT
    spec = spec or fixtures.SELFTEST_MLP
    channel = Channel()
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_dir.mkdir(exist_ok=True)
    out = base_dir / f"selftest_{stamp}_{os.getpid()}"
    out.mkdir(mode=0o700)
    state: dict[str, Any] = {"phase": "protocol"}
    pin = None
    try:
        with threadpool_limits(limits=2):
            protocol = make_protocol("selftest", layout, spec)
            write_json(out / "protocol.json", protocol)
            pin = sha(out / "protocol.json")
            channel.line(f"progress stage=protocol_written sha256={pin}")
            state["phase"] = "fixture"
            binding, context = fixtures.native_case(layout=layout)
            f1 = fixtures.fake_f1_module(binding, context)
            state["phase"] = "synthetic_references"
            tuned_results = fixtures.reference_tuned_results(context, binding, layout)
            a3_report = fixtures.reference_a3_report(context, binding)
            channel.line("progress stage=synthetic_references_built")
            state["phase"] = "f1_adapter"
            (binding, context, _provenance, recheck, counts_fn, base), capture = run_adapter(f1, channel)
            results, replay = compute(capture, binding, context, counts_fn, base, tuned_results, a3_report,
                                      layout, spec, channel, state)
            recheck()
            state["phase"] = "write_outputs"
            aggregate = finish(out, pin, results, replay, mode="selftest", layout=layout, spec=spec, references=None,
                               binding_sha=bench.canonical_sha256(binding), started=started,
                               n_rows=len(context["folds"]), group_source=protocol["condition_group_source"])
        summary_lines(channel, aggregate)
        channel.line(f"selftest_passed folder={out.name}")
        return 0
    except BaseException as exc:
        failure = write_failure(out, state, exc, pin)
        channel.line(f"selftest_failed phase={failure['phase']} reason={failure['reason_code']} "
                     f"site={failure['code_site']['file']}#{failure['code_site']['line']}")
        return 1
    finally:
        channel.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BRAN native heads versus tuned and nonlinear FM readouts")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--write-template", action="store_true")
    parser.add_argument("--attempt", type=int, default=None)
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.write_template:
        TEMPLATE.write_text(json.dumps(protocol_template(), sort_keys=True, indent=2) + "\n")
        return 0
    if args.attempt is None:
        print("[native_vs_fm] technical_failure reason=attempt_number_required")
        return 1
    return execute(args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
