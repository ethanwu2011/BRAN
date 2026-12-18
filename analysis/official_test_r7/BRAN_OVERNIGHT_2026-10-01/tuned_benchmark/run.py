#!/usr/bin/env python3
"""Runner for the BRAN tuned readout benchmark behind Figure 3.

Modes
  --selftest   Synthetic fixtures only. Runs the full kernel, writes
               protocol.json, aggregate.json and report.md into a new
               runs/selftest_<UTC stamp>/ folder inside this directory.
  --execute    Real data through the sealed F1 adapter. Writes protocol.json
               before any computation, holds the shared heavy-job lock, limits
               numerical threads to two and writes only protocol.json,
               aggregate.json and report.md into a new
               runs/execute_attempt<N>/ folder.

Stdout carries only progress lines and the final aggregate summary. Library
output is silenced at the descriptor level exactly as the project runners do.
"""
from __future__ import annotations

import os

# Accelerate BLAS ignores threadpoolctl, so its per-call threads are pinned to
# one before numpy loads. Two kernel pool threads then give at most two
# compute threads, matching the two-thread limit of the existing runners.
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import tb_paths

tb_paths.install()

import argparse
import dataclasses
import fcntl
import json
import platform
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from threadpoolctl import threadpool_limits

import bran_information_matched_fm_v2 as bench
import tb_kernel as kernel
import tb_report as report
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

HERE, ROOT = tb_paths.HERE, tb_paths.ROOT
RUNS = HERE / "runs"
TEMPLATE = HERE / "protocol_template.json"
OWN_CODE = ("run.py", "tb_kernel.py", "tb_report.py", "tb_fixtures.py", "tb_paths.py",
            "protocol_template.json", "README.md", "tests/test_kernel.py", "tests/test_report.py",
            "tests/test_runner.py", "tests/test_selftest.py")
PROTOCOL_SCHEMA = "bran-r7-tuned-benchmark-protocol-v1"
AGGREGATE_SCHEMA = "bran-r7-tuned-benchmark-aggregate-v1"
F1_ATTEMPT = "BRAN_R7_INFORMATION_MATCHED_F1_ATTEMPT2"
F1_REPLAY = "BRAN_R7_INFORMATION_MATCHED_F1_REPLAY.json"
F1_EXPECTED = {"attempt_directory": F1_ATTEMPT, "replay_receipt": F1_REPLAY,
               "protocol_sha256": "0c214737fdbd7cfa6f1b53576e0c867d4f860791f74eff999d33be68a54a066f",
               "aggregate_sha256": "1cd2b4859de5978b1cb9bab985dc10155a3f8f3aedd78b83251d4237899080bd"}
OUTPUT_FILES = ("protocol.json", "aggregate.json", "report.md")
DISCLOSURES = (
    "BRAN encoder saw the 26 condition labels in outer-fold training while the foundation models did not",
    "reused development data with five outer participant folds, not an external or untouched test",
    "RETFound-Green is not the original RETFound model and Labrador is a blood and clinical model",
    "comparison matches downstream readout and information budget only",
    "endpoint intervals are exploratory and not multiplicity adjusted",
    "supplementary all-arm Bonferroni family was not prespecified in F1",
    "20-endpoint exclusion list follows the master outline and needs registry confirmation",
)
FLAGS = {"patient_level_output_emitted": False, "bootstrap_draws_emitted": False, "predictions_emitted": False,
         "encoder_training": False, "retinal_extraction": False, "upstream_label_exposure_matched": False,
         "f1_overwritten": False, "clinical_superiority_automatic_flag": False, "official_test_used": False,
         "candidate_promoted": False}
CLOSED_CODE = re.compile(r"^[a-z0-9_]{3,80}$")


def require(ok: bool, code: str = "tuned_benchmark_runner_failed") -> None:
    kernel.require(ok, code)


PARAMETERS = {
    "analysis": "tuned_benchmark",
    "figure": "3",
    "reference_result": "sealed F1 attempt2 aggregate, read only and never overwritten",
    "population": "F1 matched support with the same people, outer folds, endpoints and features, exact binding equality required",
    "reference_arm": kernel.REFERENCE,
    "f1_arms": list(kernel.F1_ARMS),
    "pca_arms": list(kernel.pca_arms()),
    "hgb_arm": kernel.HGB_ARM,
    "arms": list(kernel.all_arms()),
    "logistic_readout": {
        "recipe": "StandardScaler fit on training rows then L2 LogisticRegression lbfgs, default class policy",
        "max_iter": kernel.MAX_ITER, "c_grid": list(kernel.C_GRID),
        "selection": "per arm, endpoint and outer fold, unweighted mean validation log loss over the five authenticated inner folds",
        "tie_rule": "smallest C whose mean loss is within 1e-12 of the best",
        "inner_partitions": "authenticated original inner-fold assignments from the F1 context",
        "inner_rows": "outer-training rows in the endpoint matched support",
        "inner_path": "warm start along ascending C from the previous solution",
        "convergence": "read from the lbfgs optimizer status of each fit in thread-local storage, status zero being exactly the sklearn condition for no ConvergenceWarning",
        "outer_refit": "cold start at the chosen C on outer-training matched rows",
        "nonconvergence": "an inner candidate with any convergence warning is ineligible, an outer refit that fails steps down to the next smaller eligible C and is counted",
        "log_loss_clip": kernel.LOG_LOSS_CLIP,
    },
    "pca": {
        "dims": list(kernel.PRODUCTION.pca_dims), "representations": [rep for rep, _ in kernel.PRODUCTION.rep_widths],
        "widths": kernel.PRODUCTION.widths, "standardize_before_pca": True, "svd_solver": "full",
        "fit_rows": "union of endpoint matched support inside each training split, inner and outer, never an outer test row",
        "smaller_dim": "first axes of the same fit",
        "design": "PCA scores plus F1 clinical values, clinical masks and typed age",
    },
    "hgb": {
        "params": kernel.HGB_PARAMS, "iteration_grid": list(kernel.PRODUCTION.hgb_iterations),
        "selection": "same inner rule as logistic, ties to fewer iterations",
        "inputs": "F1 clinical values with masked or ineligible entries set to NaN plus typed age",
    },
    "shared_c_sensitivity": {
        "source_arm": kernel.SHARED_C_SOURCE,
        "rule": "every logistic arm refit at the C used by the source arm outer refit in the same endpoint and outer fold",
        "nonconvergence": "sensitivity block withheld, primary result unaffected",
    },
    "metric": "F1 fold-size-weighted AUROC with equal-endpoint macro",
    "bootstrap": {"draws": bench.BOOTSTRAP_DRAWS, "seed": bench.BOOTSTRAP_SEED,
                  "minimum_valid": bench.MINIMUM_VALID_DRAWS, "helper": "F1 shared within-fold participant counts"},
    "families": {
        "primary": {"comparators": list(kernel.PRIMARY_FAMILY), "adjustment": "one-sided Bonferroni, alpha 0.05",
                    "status": "F1 prespecified and unchanged"},
        "extended_paired": "BRAN combined minus every arm, marginal 95 percent intervals",
        "supplementary_all_arm": "one-sided Bonferroni over all non-reference arms, not prespecified in F1",
    },
    "secondary_macro": {"excluded_endpoints": list(kernel.SECONDARY_EXCLUDED),
                        "source": "master outline revision 2 Figure 3b, registry confirmation pending"},
    "count_floor": kernel.COUNT_FLOOR,
    "threads": {"limit": 2, "kernel_workers": kernel.WORKERS, "blas_threads_per_worker": 1,
                "worker_rule": f"logistic designs wider than {kernel.THREAD_MIN_WIDTH} columns use two worker threads, everything else runs in the calling thread",
                "kernel_openmp_threads": 1,
                "environment": {"VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                "outer_threadpool_limits": 2, "torch_threads": 2},
    "lock": str(LOCK),
    "outputs": list(OUTPUT_FILES),
    "disclosures": list(DISCLOSURES),
}


# Stdout channel that survives descriptor silencing

class Channel:
    def __init__(self) -> None:
        sys.stdout.flush()
        self.fd = os.dup(1)
        self.start = time.monotonic()

    def line(self, text: str) -> None:
        stamp = time.monotonic() - self.start
        os.write(self.fd, f"[tuned_benchmark {stamp:8.1f}s] {text}\n".encode())

    def close(self) -> None:
        os.close(self.fd)


def progress_printer(channel: Channel) -> Callable[[dict], None]:
    def show(event: Mapping[str, Any]) -> None:
        if "done" in event:
            channel.line(f"progress stage={event['stage']} fold={event['fold']} split={event['split']} "
                         f"arm={event['arm']} done={event['done']}/{event['total']}")
        else:
            channel.line(f"progress stage={event['stage']}")
    return show


# Protocol and provenance

def canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def own_code_hashes() -> dict[str, str]:
    return {f"tuned_benchmark/{name}": sha(HERE / name) for name in OWN_CODE}


def loaded_project_modules() -> dict[str, str]:
    """SHA-256 of every project-local module file imported in this process."""
    out = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        # Some extension packages (torch.ops, torch.classes) carry a bare
        # relative file name, which must not be resolved against the cwd.
        if not isinstance(path, str) or not os.path.isabs(path):
            continue
        path = Path(path).resolve()
        if path.suffix == ".py" and ROOT in path.parents and path.is_file():
            out[str(path.relative_to(ROOT))] = sha(path)
    return dict(sorted(out.items()))


def runtime_versions() -> dict[str, str]:
    import scipy
    import sklearn
    import threadpoolctl
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "threadpoolctl": threadpoolctl.__version__,
            "executable": sys.executable, "platform": platform.platform()}


def make_protocol(mode: str, layout: kernel.Layout, extra_code: Mapping[str, str] | None = None) -> dict[str, Any]:
    require(mode in ("selftest", "execute"), "protocol_mode_invalid")
    code = {**loaded_project_modules(), **(extra_code or {}), **own_code_hashes()}
    return canonical({
        "schema": PROTOCOL_SCHEMA, "status": "frozen_before_computation", "mode": mode,
        "parameters": PARAMETERS, "layout": dataclasses.asdict(layout),
        "f1_expected": F1_EXPECTED if mode == "execute" else None,
        "code_sha256": code, "runtime": runtime_versions(),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ"),
        "privacy": FLAGS,
    })


def protocol_template() -> dict[str, Any]:
    return canonical({"schema": PROTOCOL_SCHEMA, "status": "template_filled_at_launch",
                      "parameters": PARAMETERS, "layout": dataclasses.asdict(kernel.PRODUCTION),
                      "f1_expected": F1_EXPECTED, "code_sha256": "filled_at_launch",
                      "runtime": "filled_at_launch", "created_utc": "filled_at_launch", "privacy": FLAGS})


def f1_reference(retry) -> tuple[dict, dict, dict]:
    """Check the sealed F1 run outputs and their independent replay record.

    Mirrors the L1 runner's reference check. Reads only the F1 protocol,
    aggregate and replay record JSON, never patient rows.
    """
    source = retry.paths(2)
    require(source.name == F1_ATTEMPT, "f1_attempt_directory_changed")
    p, a = retry.authenticate_terminal(source)
    pins = {"protocol_sha256": sha(source / "protocol.json"), "aggregate_sha256": sha(source / "aggregate.json")}
    receipt = json.loads((ROOT / F1_REPLAY).read_text())
    require(receipt == {"status": "aggregate_terminal_authenticated", **pins,
                        "independent_source_state_readout_bootstrap_replay": True,
                        "patient_level_output_emitted": False}, "f1_replay_receipt_invalid")
    require(pins["protocol_sha256"] == F1_EXPECTED["protocol_sha256"]
            and pins["aggregate_sha256"] == F1_EXPECTED["aggregate_sha256"], "f1_reference_pins_changed")
    pins["replay_sha256"] = sha(ROOT / F1_REPLAY)
    return p, a, pins


def code_site(exc: BaseException) -> dict[str, Any]:
    site = {"file": "unclassified", "line": None}
    for frame in traceback.extract_tb(exc.__traceback__):
        path = Path(frame.filename).resolve()
        if path.suffix == ".py" and (ROOT in path.parents):
            site = {"file": path.name, "line": frame.lineno}
    return site


def reason_code(exc: BaseException) -> str:
    text = str(exc)
    return text if CLOSED_CODE.match(text) else "unclassified_" + type(exc).__name__.lower()


def scan_disclosure(value: Any, max_list: int) -> None:
    """Reject any list long enough to be a per-person vector and any small count."""
    if isinstance(value, dict):
        for key, item in value.items():
            if "count" in str(key) and type(item) is int:
                require(item >= kernel.COUNT_FLOOR, "small_count_in_aggregate")
            scan_disclosure(item, max_list)
    elif isinstance(value, list):
        require(len(value) < max_list, "long_vector_in_aggregate")
        for item in value:
            scan_disclosure(item, max_list)


def write_failure(out: Path, state: Mapping[str, Any], exc: BaseException, pin: str | None) -> dict[str, Any]:
    failure = {"schema": AGGREGATE_SCHEMA, "status": "technical_failure", "phase": state.get("phase"),
               "reason_code": reason_code(exc), "code_site": code_site(exc), "protocol_sha256": pin, **FLAGS}
    # A failed attempt must never hold a completed aggregate. Both final
    # output files belong to this invocation and are replaced atomically.
    staging = out / "aggregate.json.next"
    if staging.exists():
        staging.unlink()
    write_json(staging, failure)
    os.replace(staging, out / "aggregate.json")
    (out / "report.md").write_text(report.render_failure(failure))
    for path in out.iterdir():
        if path.name not in OUTPUT_FILES:
            path.unlink()
    return failure


def summary_lines(channel: Channel, aggregate: Mapping[str, Any], layout: kernel.Layout) -> None:
    """Print the aggregate summary. A printing problem never alters the outputs."""
    try:
        _summary(channel, aggregate)
    except Exception:
        channel.line("summary unavailable, see aggregate.json")


def _summary(channel: Channel, aggregate: Mapping[str, Any]) -> None:
    results = aggregate["results"]
    macro = results["primary"]["extended"]["macro"]
    channel.line("summary macro AUROC over 26 endpoints, tuned readouts")
    for arm in results["arms"]:
        metric = macro["arms"][arm]
        paired = macro["paired_differences"].get(arm)
        tail = "reference" if paired is None else f"combined_minus_arm={paired['delta']:+.4f} [{paired['ci95'][0]:+.4f}, {paired['ci95'][1]:+.4f}]"
        channel.line(f"summary arm={arm} auroc={metric['auroc']:.4f} [{metric['ci95'][0]:.4f}, {metric['ci95'][1]:.4f}] {tail}")
    for arm, value in macro["primary_family_one_sided_bonferroni_lower"].items():
        channel.line(f"summary family_lower arm={arm} value={value:+.4f}")
    channel.line(f"summary shared_c_sensitivity={results['shared_c_sensitivity']['status']}")


def finish(out: Path, protocol_pin: str, results: dict, *, mode: str, layout: kernel.Layout, binding_sha: str,
           f1_pins: Mapping[str, Any] | None, untuned: Mapping[str, Any] | None, started: float,
           n_rows: int) -> dict[str, Any]:
    aggregate = canonical({
        "schema": AGGREGATE_SCHEMA, "status": "completed", "mode": mode, "protocol_sha256": protocol_pin,
        "parameters": PARAMETERS, "layout": dataclasses.asdict(layout), "f1_reference": f1_pins,
        "source_binding_sha256": binding_sha, "results": results,
        "untuned_f1": None if untuned is None else {"macro": untuned["macro"], "primary_family": untuned["primary_family"]},
        "runtime_minutes": round((time.monotonic() - started) / 60, 2),
        "post_run_code_sha256": loaded_project_modules(), "disclosures": list(DISCLOSURES), **FLAGS})
    kernel.validate_results(aggregate["results"], list(results["primary"]["extended"]["endpoints"]), layout)
    scan_disclosure(aggregate, max_list=min(n_rows, 200))
    text = report.render(aggregate, layout=layout, untuned=untuned, mode=mode)
    write_json(out / "aggregate.json", aggregate)
    (out / "report.md").write_text(text)
    require({p.name for p in out.iterdir()} == set(OUTPUT_FILES), "output_file_set_invalid")
    return aggregate


# Execute mode

def execute(attempt: int) -> int:
    channel = Channel()
    started = time.monotonic()
    out = RUNS / f"execute_attempt{attempt}"
    if type(attempt) is not int or not 1 <= attempt <= 99:
        channel.line("technical_failure reason=attempt_number_invalid"); channel.close(); return 1
    if out.exists() or out.is_symlink():
        channel.line(f"technical_failure reason=output_folder_exists folder={out.name}"); channel.close(); return 1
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
            layout = kernel.PRODUCTION
            protocol = make_protocol("execute", layout, extra_code=retry.code_hashes())
            write_json(out / "protocol.json", protocol)
            pin = sha(out / "protocol.json")
            channel.line(f"progress stage=protocol_written sha256={pin}")
            state["phase"] = "f1_authentication"
            fp, fa, pins = f1_reference(retry)
            channel.line("progress stage=f1_reference_authenticated")
            state["phase"] = "f1_adapter"

            def adapter_progress(phase, fold=None, *_rest, **_kw):
                channel.line(f"progress stage=f1_adapter phase={phase} fold={fold}")

            binding, context, provenance, recheck, counts_fn, base = f1.build_live_adapter(adapter_progress)
            require(binding == fp["source_binding"] and provenance == fp["provenance"], "f1_binding_mismatch")
            names = bench.validate_runtime_context(context, binding)
            channel.line("progress stage=f1_binding_equal")
            state["phase"] = "nested_fitting"
            fitted = kernel.fit_benchmark(context, binding, layout, progress_printer(channel))
            state["phase"] = "aggregate_bootstrap"
            counts = counts_fn(context["folds"], draws=bench.BOOTSTRAP_DRAWS, seed=bench.BOOTSTRAP_SEED)
            results = kernel.build_results(fitted, context, binding, counts, base.fold_weighted_auc,
                                           base._weighted_auc_draws, layout, progress_printer(channel))
            n_rows = len(context["folds"])
            del fitted, counts
            state["phase"] = "post_authentication"
            recheck()
            require(f1_reference(retry) == (fp, fa, pins), "f1_reference_changed_during_run")
            require(sha(out / "protocol.json") == pin, "protocol_changed_during_run")
            current = {**loaded_project_modules(), **retry.code_hashes(), **own_code_hashes()}
            require(all(current.get(k) == v for k, v in protocol["code_sha256"].items()), "code_changed_during_run")
            state["phase"] = "write_outputs"
            aggregate = finish(out, pin, results, mode="execute", layout=layout,
                               binding_sha=bench.canonical_sha256(binding), f1_pins=pins,
                               untuned=fa["results"], started=started, n_rows=n_rows)
        summary_lines(channel, aggregate, layout)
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

def selftest(base_dir: Path = RUNS) -> int:
    import bran_external_cbc_evaluation_v1 as ev
    import bran_r7_fixed_state_p1 as f1_probe
    import run_bran_overnight_diagnostic_v1 as base
    import tb_fixtures as fixtures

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
            layout = fixtures.SMALL
            protocol = make_protocol("selftest", layout)
            write_json(out / "protocol.json", protocol)
            pin = sha(out / "protocol.json")
            channel.line(f"progress stage=protocol_written sha256={pin}")
            state["phase"] = "fixture"
            binding, context = fixtures.synthetic_case()
            names = tuple(binding["endpoint_names"])
            folds = context["folds"]
            counts = ev.paired_counts(folds, draws=bench.BOOTSTRAP_DRAWS, seed=bench.BOOTSTRAP_SEED)
            state["phase"] = "untuned_f1_probe"
            untuned_predictions = bench.fit_all_readouts(context, binding, f1_probe.fixed_probe)
            untuned = bench.summarize(untuned_predictions, context["labels"], context["matched_support"], folds,
                                      counts, names, auc_fn=base.fold_weighted_auc,
                                      bootstrap_auc_fn=base._weighted_auc_draws)
            bench.validate_result(untuned, names)
            channel.line("progress stage=untuned_f1_probe_done")
            state["phase"] = "c1_equivalence"
            designs = context["design_factory"](0)
            train = folds != 0
            e = names[0]
            fit = train & context["matched_support"][e]
            x = np.asarray(designs["raw_clinical_age"], float)
            ours = kernel.fit_logistic(x[fit], context["labels"][e][fit], x[folds == 0], 1.0)
            theirs = f1_probe.fixed_probe(x[train], context["labels"][e][train], context["matched_support"][e][train],
                                          x[folds == 0])
            require(ours is not None and np.array_equal(ours, theirs), "c1_equivalence_failed")
            state["phase"] = "nested_fitting"
            fitted = kernel.fit_benchmark(context, binding, layout, progress_printer(channel))
            state["phase"] = "aggregate_bootstrap"
            results = kernel.build_results(fitted, context, binding, counts, base.fold_weighted_auc,
                                           base._weighted_auc_draws, layout, progress_printer(channel))
            state["phase"] = "write_outputs"
            aggregate = finish(out, pin, results, mode="selftest", layout=layout,
                               binding_sha=bench.canonical_sha256(binding), f1_pins=None, untuned=untuned,
                               started=started, n_rows=len(folds))
        summary_lines(channel, aggregate, layout)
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
    parser = argparse.ArgumentParser(description="BRAN tuned readout benchmark")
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
        print("[tuned_benchmark] technical_failure reason=attempt_number_required")
        return 1
    return execute(args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
