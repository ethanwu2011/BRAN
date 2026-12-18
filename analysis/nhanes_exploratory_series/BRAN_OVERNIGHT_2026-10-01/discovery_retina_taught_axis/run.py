"""Runner for the BRAN retina-taught blood axis analysis (design D2R).

Modes
  --selftest   fabricated fixtures end to end, writes into selftest_out/
  --execute    real data

Execute mode takes the machine-wide heavy-job lock used by every BRAN runner
(run_bran_multisource_retinal_features_v2.LOCK, non-blocking), limits BLAS,
OpenMP and torch to two threads, suppresses library output at the file
descriptor level with the shared ``quiet`` helper, writes protocol.json before
any computation, and writes only aggregate.json and report.md afterwards into
a fresh EXECUTE_ATTEMPT<N> folder. Standard output carries progress lines and
one final aggregate summary only.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "2"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import argparse
import copy
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("$BRAN_WORKSPACE")
sys.path.insert(0, str(HERE))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np  # noqa: E402

import d2r_kernel as K  # noqa: E402
import d2r_pipeline as PIPE  # noqa: E402
import d2r_report as REPORT  # noqa: E402

SCHEMA = "bran-d2r-retina-taught-axis-v1"
OWN_FILES = ("run.py", "d2r_kernel.py", "d2r_survey.py", "d2r_nhanes.py", "d2r_pipeline.py",
             "d2r_real_backend.py", "d2r_synthetic.py", "d2r_report.py", "protocol_template.json",
             "README.md", "run_execute_attempt1.sh", "tests/__init__.py", "tests/test_d2r_kernel.py",
             "tests/test_d2r_survey.py", "tests/test_d2r_nhanes.py", "tests/test_d2r_pipeline.py",
             "tests/test_d2r_real_backend_glue.py")
FLAGS = {"patient_level_output_emitted": False, "encoder_updated": False, "outcome_used_in_stage_a": False,
         "per_person_rows_written": False, "bootstrap_draws_written": False}

PARAMETERS = {
    "analysis": "discovery_retina_taught_axis",
    "figure_design": "Figure 6 shape 6-B design D2R, retina-taught direction applied without photographs",
    "model": {"checkpoint_family": "R7_attempt1_robust_R", "fold": 0, "frame": "fold 0 deployed frame",
              "state_width": 192, "encoder_updates": 0},
    "stage_a": {
        "population": "AI-READI paired cohort, outer fold 0 held-out participants with both the 19-field "
                      "clinical-only route and the retina-only route available",
        "blood_fields": list(K.BLOOD_FIELDS),
        "deferred_fields_masked": list(K.DEFERRED_FIELDS),
        "blood_block": {"route": "clinical", "state_slices": [list(s) for s in K.BLOOD_SLICES],
                        "width": 128, "typed_age": True, "adapter": "bran_broad_clinical_state_v1.infer"},
        "eye_block": {"route": "retinal", "state_slices": [list(s) for s in K.EYE_SLICES],
                      "width": 128, "typed_age": True},
        "age_spline": {"type": "natural_cubic", "boundary_knots": list(K.AGE_BOUNDARY),
                       "interior_knots": list(K.AGE_INTERIOR)},
        "blood_nuisance": ["intercept", "age_spline", "site"],
        "eye_nuisance": ["intercept", "age_spline", "site", "device_composition", "image_quality"],
        "n_pcs": 10,
        "whitening": "top principal components of each residualised block scaled to unit variance",
        "canonical_pair": "first",
        "orientation": "positive Spearman correlation with AI-READI study group ordinal (0 healthy, "
                       "1 prediabetes lifestyle controlled, 2 oral or insulin treated diabetes)",
        "frozen_application": "residual of the blood block on the AI-READI age spline with the site term set to "
                              "the AI-READI site mean, projected on the oriented canonical weights",
        "minimum_participants": 200,
        "minimum_per_site": 20,
        "crossfit": {"inner_folds": 5, "repeats": 5, "seed": 61001, "stratify": "site",
                     "statistic": "size-weighted mean held-out Pearson correlation of the canonical pair, "
                                  "averaged over repeats"},
        "null": {"type": "within site and five-year age band image swap", "age_band_width": 5.0,
                 "age_band_start": 40.0, "permutations": 1000, "seed": 61002, "alpha": 0.05,
                 "moves_with_eye_block": ["eye nuisance design", "device composition", "image covariates"]},
        "bootstrap": {"draws": 1000, "seed": 61003, "stratify": "site", "minimum_valid_fraction": 0.9,
                      "gate_median_min": 0.80,
                      "statistic": "absolute correlation between bootstrap and frozen blood scores on all fold 0 "
                                   "participants"},
        "spread": {"sd_ratio_range": [0.5, 2.0], "max_fraction_outside_aireadi_central98": 0.10,
                   "aireadi_iqr_over_sd_range": [0.5, 2.5]},
        "raw_comparator": "same pipeline with 19 log raw fields scaled by AI-READI fold 0 median and IQR "
                          "in place of the BRAN blood block",
        "robustness": ["leave one site out", "excluding recorded AMD, cataract, dry eye or glaucoma",
                       "age masked in both routes"],
    },
    "stage_b": {
        "cohorts": {
            "nhanes_2005_2008": "authenticated linked.npz cache from run_bran_nhanes_v5_subtype_admission, "
                                "encoder exposed, covariates from DEMO_D, DEMO_E, SMQ_D, SMQ_E joined by the "
                                "cache salted person token",
            "nhanes_2009_2018": "new reader for DEMO, CBC, BIOPRO and SMQ cycles F to J, encoder unseen, "
                                "MEC weights divided by five",
        },
        "age_minimum": 40,
        "state_route": "clinical-only, 19 fields plus typed age, R7 fold 0, exact checkpoint replay",
        "mortality": "NCHS 2019 public-use linked mortality files, ELIGSTAT 1 only",
        "time_scale": "months from MEC examination (PERMTH_EXM)",
        "cardiovascular_ucod": [1, 5],
        "injury_ucod": [4],
        "minimum_events": {"all_cause": 100, "cardiovascular": 50, "injury_negative_control": 40},
        "sparse_cell_rule": {"minimum_participants_in_level": 20, "minimum_events_in_level": 5,
                             "action": "binary covariate level merged into its reference level"},
        "cox": "Breslow weighted partial likelihood, baseline strata by survey cycle, Taylor linearised design "
               "variance with masked variance strata and PSUs, t reference with PSUs minus strata df",
        "adjustment_base": ["age natural spline", "age top-coded indicator", "female", "race and ethnicity "
                            "(RIDRETH1, reference non-Hispanic White)", "smoking never, former, current, missing",
                            "education below high school, high school, above, missing",
                            "poverty-income ratio below 1.3, 1.3 to 3.5, 3.5 or more, missing"],
        "sensitivity_models": ["base plus 19 standardised log raw labs and an any-missing indicator",
                               "raw comparator axis in place of the BRAN axis",
                               "BRAN axis beside the raw comparator axis"],
        "standardisation": "survey-weighted mean and SD of the score in the outcome-free domain of each cohort",
        "primary": {"cohort": "nhanes_2009_2018", "endpoint": "all_cause", "model": "base"},
        "key_secondary_holm_family": ["nhanes_2005_2008 all_cause base", "cardiovascular base in both cohorts",
                                      "OPXRET construct check"],
        "negative_control": "injury death (UCOD_LEADING 004), expected null",
        "construct_check": {"cohort": "nhanes_2005_2008", "minimum_grade": 2, "minimum_cases": 40,
                            "outcome": "OPDURL4 grade 2 or higher among graded",
                            "model": "survey-weighted logistic adjusted for age spline, top code, sex, race and "
                                     "ethnicity"},
        "run_outcomes_even_if_gates_fail": False,
    },
    "disclosure": {"count_rule": "counts below 20 suppressed, other counts floored to a multiple of 20",
                   "outputs": ["protocol.json", "aggregate.json", "report.md"]},
    "placeholders": ["outcome-trained flexible ceiling on the same raw inputs", "label-efficiency comparison",
                     "clinician interpretation", "public timestamped protocol"],
}

SELFTEST_OVERRIDES = {"stage_a": {"null": {"permutations": 199}, "bootstrap": {"draws": 199},
                                  "crossfit": {"repeats": 3}}}


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def own_hashes() -> dict:
    return {name: sha256_file(HERE / name) for name in OWN_FILES if (HERE / name).is_file()}


def write_json(path: Path, value) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def write_text(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        stream.write(text)


def runtime() -> dict:
    import scipy
    import sklearn
    info = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__}
    try:
        import torch
        info["torch"] = torch.__version__
    except Exception:
        info["torch"] = None
    return info


class Progress:
    """Writes progress lines to the real stdout even while library output is suppressed."""

    def __init__(self, fd: int | None = None):
        self.fd = os.dup(1) if fd is None else fd
        self.start = time.monotonic()

    def __call__(self, phase: str, detail: str = "") -> None:
        line = f"d2r progress elapsed={time.monotonic() - self.start:7.1f}s phase={phase}"
        if detail:
            line += f" detail={detail}"
        os.write(self.fd, (line + "\n").encode())

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


def safe_sites(error: BaseException) -> list:
    sites = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent in (HERE, PROJECT_ROOT):
            sites.append({"module": path.name, "line": frame.lineno})
    return sites[-6:]


def error_code(error: BaseException) -> str:
    """Return a fixed error code, or only the exception type name.

    Project and D2R validation errors carry fixed snake_case codes. Anything else
    could quote a value, so only its type name is kept.
    """
    text = str(error)
    if (isinstance(error, ValueError) and 3 <= len(text) <= 120 and "_" in text
            and any(ch.isalpha() for ch in text) and all(ch.isalnum() or ch in "_-" for ch in text)):
        return text
    return "unclassified_" + type(error).__name__


def summary_line(aggregate: dict, out: Path) -> dict:
    result = aggregate.get("result") or {}
    gates = result.get("gates") or {}
    outcomes = (result.get("stage_b") or {}).get("outcomes") or {}
    primary = outcomes.get("primary") or {}
    return {"status": aggregate.get("status"), "mode": aggregate.get("mode"), "output": str(out),
            "gates_all_passed": gates.get("all_passed"),
            "coupling_gate": (gates.get("coupling_above_image_swap_null") or {}).get("passed"),
            "stability_gate": (gates.get("bootstrap_stability") or {}).get("passed"),
            "spread_gate": (gates.get("spread") or {}).get("passed"),
            "outcomes_status": outcomes.get("status"),
            "primary_hr_per_sd": primary.get("ratio"), "primary_ci95": [primary.get("ci95_low"),
                                                                       primary.get("ci95_high")]
            if primary else None,
            "error_code": aggregate.get("error_code"), "patient_level_output_emitted": False}


def run_analysis(backend, parameters: dict, out: Path, mode: str, progress, code_hashes: dict) -> dict:
    """Verify inputs, write the protocol, run, verify inputs again and write outputs."""
    phase = {"name": "authentication"}

    def tracked(name, detail=""):
        phase["name"] = name
        progress(name, detail)

    tracked("authentication")
    receipt = backend.authenticate()
    if mode == "execute":
        closure = backend.code_closure()
        code_hashes = {**code_hashes, **{"project/" + n: sha256_file(PROJECT_ROOT / n) for n in closure}}
    protocol = {"schema": SCHEMA + "-protocol", "status": "frozen_before_any_computation", "mode": mode,
                "parameters": parameters, "code_sha256": code_hashes, "authentication_receipt": receipt,
                "runtime": runtime(), **FLAGS}
    out.mkdir(parents=False)
    write_json(out / "protocol.json", protocol)
    protocol_pin = sha256_file(out / "protocol.json")
    tracked("protocol_frozen")
    try:
        result = PIPE.run_pipeline(backend, parameters, tracked)
        tracked("post_authentication")
        post = backend.post_authenticate()
        K.require(json.dumps(post, sort_keys=True, default=str) == json.dumps(receipt, sort_keys=True, default=str),
                  "d2r_post_authentication_changed")
        recheck = {name: sha256_file(HERE / name) for name in OWN_FILES if (HERE / name).is_file()}
        K.require(all(code_hashes[k] == v for k, v in recheck.items()), "d2r_own_code_changed_during_run")
        if mode == "execute":
            for key, pin in code_hashes.items():
                if key.startswith("project/"):
                    K.require(sha256_file(PROJECT_ROOT / key[len("project/"):]) == pin,
                              "d2r_project_code_changed_during_run")
            K.require(sha256_file(out / "protocol.json") == protocol_pin, "d2r_protocol_changed")
        status = ("completed" if result["gates"]["all_passed"]
                  else "completed_gates_failed" if result["stage_b"]["outcomes"]["status"].startswith("not_run")
                  else "completed_gates_failed_outcomes_exploratory")
        aggregate = {"schema": SCHEMA + "-aggregate", "status": status, "mode": mode,
                     "protocol_sha256": protocol_pin, "result": result, **FLAGS}
        REPORT.validate_privacy(aggregate)
        report = REPORT.render_report(aggregate)
    except BaseException as error:  # noqa: BLE001
        aggregate = {"schema": SCHEMA + "-aggregate", "status": "technical_failure", "mode": mode,
                     "protocol_sha256": protocol_pin, "phase": phase["name"], "error_code": error_code(error),
                     "code_sites": safe_sites(error), **FLAGS}
        report = REPORT.render_report(aggregate)
        write_json(out / "aggregate.json", aggregate)
        write_text(out / "report.md", report)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        return aggregate
    write_json(out / "aggregate.json", aggregate)
    write_text(out / "report.md", report)
    tracked("completed")
    return aggregate


def selftest(args) -> int:
    from d2r_synthetic import SyntheticBackend
    import unittest
    root = HERE / "selftest_out"
    if root.exists():
        shutil.rmtree(root)  # only fabricated selftest outputs live here
    root.mkdir()
    progress = Progress()
    checks = {}
    try:
        params = merge(PARAMETERS, SELFTEST_OVERRIDES)
        hashes = own_hashes()
        coupled = run_analysis(SyntheticBackend(root / "fixtures_coupled", coupled=True), params,
                               root / "run_coupled_world", "selftest", progress, hashes)
        res = coupled.get("result", {})
        outcomes = res.get("stage_b", {}).get("outcomes", {})
        primary = outcomes.get("primary") or {}
        neg = (outcomes.get("cohorts", {}).get("nhanes_2009_2018", {}).get("endpoints", {})
               .get("injury_negative_control", {}).get("models", {}).get("base", {}).get("per_sd"))
        cc = outcomes.get("cohorts", {}).get("nhanes_2005_2008", {}).get("construct_check_opxret", {})
        checks["coupled_status_completed"] = coupled.get("status") == "completed"
        checks["coupled_gates_pass"] = bool(res.get("gates", {}).get("all_passed"))
        checks["coupled_primary_hr_above_one"] = bool(primary and primary["ci95_low"] > 1.0)
        checks["negative_control_fitted"] = neg is not None
        checks["negative_control_ci_includes_one"] = bool(neg and neg["ci95_low"] <= 1.0 <= neg["ci95_high"])
        run_dir = root / "run_coupled_world"
        checks["protocol_written_before_aggregate"] = (
            (run_dir / "protocol.json").stat().st_mtime_ns <= (run_dir / "aggregate.json").stat().st_mtime_ns)
        checks["construct_check_or_above_one"] = bool(cc.get("status") == "fitted" and cc["per_sd"]["ratio"] > 1.0)
        params_neg = merge(params, {"stage_a": {"null": {"permutations": 99}, "bootstrap": {"draws": 49}}})
        uncoupled = run_analysis(SyntheticBackend(root / "fixtures_uncoupled", coupled=False, seed=7), params_neg,
                                 root / "run_uncoupled_world", "selftest", progress, hashes)
        ures = uncoupled.get("result", {})
        checks["uncoupled_coupling_gate_fails"] = ures.get("gates", {}).get(
            "coupling_above_image_swap_null", {}).get("passed") is False
        checks["uncoupled_outcomes_not_opened"] = ures.get("stage_b", {}).get("outcomes", {}).get(
            "outcome_files_opened") is False
        failing = run_analysis(SyntheticBackend(root / "fixtures_technical", image_quality_mode="technical"),
                               params_neg, root / "run_technical_quality_mode", "selftest", progress, hashes)
        checks["technical_quality_mode_fails_closed"] = (
            failing.get("status") == "technical_failure"
            and failing.get("error_code") == "d2r_image_quality_technical_score_unbound")
        for name in ("run_coupled_world", "run_uncoupled_world", "run_technical_quality_mode"):
            files = sorted(p.name for p in (root / name).iterdir())
            checks[f"{name}_outputs_only_protocol_aggregate_report"] = files == ["aggregate.json", "protocol.json",
                                                                                 "report.md"]
        progress("selftest_unit_tests")
        suite = unittest.defaultTestLoader.discover(str(HERE / "tests"), top_level_dir=str(HERE))
        with open(os.devnull, "w") as sink:
            outcome = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
        checks["unit_tests_passed"] = outcome.wasSuccessful()
        checks["unit_tests_run"] = outcome.testsRun
    finally:
        progress.close()
    ok = all(v is True or (isinstance(v, int) and not isinstance(v, bool) and v > 0) for v in checks.values())
    print(json.dumps({"selftest_passed": ok, "checks": checks,
                      "coupled_summary": summary_line(coupled, root / "run_coupled_world")}, sort_keys=True))
    return 0 if ok else 1


def execute(args) -> int:
    from run_bran_multisource_retinal_features_v2 import LOCK, quiet
    from threadpoolctl import threadpool_limits
    from d2r_real_backend import RealBackend
    out = HERE / f"EXECUTE_ATTEMPT{args.attempt}"
    if out.exists() or out.is_symlink():
        print(json.dumps({"status": "refused_output_folder_exists", "output": str(out),
                          "patient_level_output_emitted": False}))
        return 1
    params = merge(PARAMETERS, {"stage_b": {"run_outcomes_even_if_gates_fail":
                                            bool(args.run_outcomes_even_if_gates_fail)}})
    progress = Progress()
    aggregate = {"status": "not_started", "mode": "execute"}
    try:
        with quiet():
            os.umask(0o022)
            try:
                with LOCK.open("a+b") as lock, threadpool_limits(limits=2):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    import torch
                    torch.set_num_threads(2)
                    backend = RealBackend(args.image_quality_mode)
                    progress("import_modules")
                    backend.import_modules()
                    aggregate = run_analysis(backend, params, out, "execute", progress, own_hashes())
            except BlockingIOError:
                aggregate = {"status": "refused_heavy_job_lock_held", "mode": "execute"}
            except BaseException as error:  # noqa: BLE001
                aggregate = {"status": "technical_failure_before_protocol", "mode": "execute",
                             "error_code": error_code(error), "code_sites": safe_sites(error)}
                if isinstance(error, KeyboardInterrupt):
                    raise
    finally:
        progress.close()
    print(json.dumps(summary_line(aggregate, out), sort_keys=True))
    return 0 if str(aggregate.get("status", "")).startswith("completed") else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--image-quality-mode", choices=("technical", "acquisition_proxy"))
    parser.add_argument("--run-outcomes-even-if-gates-fail", action="store_true")
    args = parser.parse_args()
    if args.execute:
        if args.attempt is None or not 1 <= args.attempt <= 99 or args.image_quality_mode is None:
            parser.error("--execute needs --attempt N (1 to 99) and an explicit --image-quality-mode")
        return execute(args)
    return selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())
