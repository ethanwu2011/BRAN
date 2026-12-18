"""Runner for the BRAN death replication in NHANES 1999 to 2004 (DR99), protocol REPLICATION_PROTOCOL.md.

Modes
  --preflight  header-only check of the public files and code pins. No row is decoded, no lock, no output folder
  --selftest   synthetic worlds end to end, writes into selftest_out/ only
  --execute    real data. Needs --attempt N. Part H also needs
               --confirm-knhanes-source-scope and the PH, PH_B and PH_C files

Execute mode takes the machine-wide heavy-job lock used by every BRAN runner
(run_bran_multisource_retinal_features_v2.LOCK, non-blocking), limits BLAS,
OpenMP and torch to two threads and keeps library output quiet. Before any
computation it binds D2R attempt 3, F6X attempts 1 and 2 and, for Part H,
knhanes_modalities attempt 1 by hash, checks the protocol document against its
recorded hash, checks that every imported and pinned module is byte-identical
to those runs, requires the input hashes to match before and after the run,
and writes protocol.json. It then writes only aggregate.json and report.md into
a new EXECUTE_ATTEMPT<N> folder beside this file.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "2"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import argparse  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dr99_paths as PATHS  # noqa: E402
import numpy as np  # noqa: E402
import f6x_bindings as FB  # noqa: E402
import f6x_protocol as FP  # noqa: E402
import dr99_bindings as DB  # noqa: E402
import dr99_pipeline as PL  # noqa: E402
import dr99_protocol as DP  # noqa: E402
import dr99_report as REPORT  # noqa: E402

SCHEMA = DP.SCHEMA
OWN_FILES = ("run_dr99.py", "dr99_paths.py", "dr99_protocol.py", "dr99_nhanes.py", "dr99_bindings.py",
             "dr99_readings.py", "dr99_pipeline.py", "dr99_backend.py", "dr99_synthetic.py", "dr99_report.py",
             "REPLICATION_PROTOCOL.md", "REPLICATION_PROTOCOL.receipt.json", "REPLICATION_PROTOCOL.r1.md.txt",
             "REPLICATION_PROTOCOL.receipt.r1.json.txt", "REPLICATION_PROTOCOL.r2.md.txt",
             "REPLICATION_PROTOCOL.receipt.r2.json.txt", "README.md", "tests_dr99/__init__.py",
             "tests_dr99/test_dr99_nhanes.py", "tests_dr99/test_dr99_readings.py",
             "tests_dr99/test_dr99_backend_glue.py")
DOC = HERE / "REPLICATION_PROTOCOL.md"
DOC_RECEIPT = HERE / "REPLICATION_PROTOCOL.receipt.json"
KNHANES_PRE_GATE_READ_NOTE = (
    "Part H rebuilds the frozen KNHANES transforms with the unchanged F6X code, which reads KNHANES 2022 handgrip "
    "values and refits the attempt 1 discovery regressions only to pass replay gate R-K. This happens before "
    "gates_evaluated is logged. No NHANES 1999 to 2004 mortality value is read before that phase.")


def output_flags(parts) -> dict:
    knhanes = "H" in parts
    flags = {"patient_level_output_emitted": False, "encoder_updated": False,
             "nhanes_1999_2004_outcome_used_before_gates": False,
             "discovery_era_mortality_files_parsed": False,
             "knhanes_discovery_outcome_read_before_gates": knhanes,
             "per_person_rows_written": False, "bootstrap_draws_written": False}
    if knhanes:
        flags["knhanes_discovery_outcome_read_before_gates_note"] = KNHANES_PRE_GATE_READ_NOTE
    return flags


def knhanes_scope_record(parts, confirmed: bool, mode: str) -> dict:
    if "H" not in parts:
        return {"required": False, "confirmed": None, "reason": "Part H was not requested, so no KNHANES row is read."}
    record = {"required": True, "confirmed": bool(confirmed), "confirmation_flag": "--confirm-knhanes-source-scope",
              "protocol_rule": "REPLICATION_PROTOCOL.md section 3 rule 8",
              "use": ("DR99 Part H re-reads KNHANES 2022 rows to rebuild the frozen distance-from-health transform, "
                      "replays F6X attempt 2 (gates R-K, T1 and H0) and applies the transform to NHANES 1999 to 2004."),
              "confirmation_recorded_utc": time.strftime("%Y-%m-%dT%H%M%SZ", time.gmtime()),
              "confirmation_date_meaning": ("UTC time at which the runner received the flag. The primary agent passes "
                                            "it only after the user confirms in chat that the KNHANES pledge covers "
                                            "this use."),
              "mode": mode}
    if mode != "execute":
        record["selftest_note"] = "Selftest reads fabricated KNHANES fixtures only. This is not a user confirmation."
    return record


def write_json(path: Path, value) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def write_text(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        stream.write(text)


def own_hashes() -> dict:
    return {name: FB.sha256_file(HERE / name) for name in OWN_FILES if (HERE / name).is_file()}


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

    def __init__(self):
        self.fd = os.dup(1)
        self.start = time.monotonic()

    def __call__(self, phase: str, detail: str = "") -> None:
        line = f"dr99 progress elapsed={time.monotonic() - self.start:7.1f}s phase={phase}"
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
        if path.parent in (HERE, PATHS.F6X_DIR, PATHS.D2R_DIR, PATHS.KNM_DIR, PATHS.PROJECT_ROOT):
            sites.append({"module": path.name, "line": frame.lineno})
    return sites[-6:]


def error_code(error: BaseException) -> str:
    """Short error code from a ValueError message, or the exception type name."""
    text = str(error)
    if (isinstance(error, ValueError) and 3 <= len(text) <= 120 and "_" in text
            and any(ch.isalpha() for ch in text) and all(ch.isalnum() or ch in "_-" for ch in text)):
        return text
    return "unclassified_" + type(error).__name__


def parse_parts(text: str) -> tuple:
    parts = tuple(p.strip().upper() for p in text.split(",") if p.strip())
    if not parts or len(set(parts)) != len(parts) or any(p not in DP.PARTS for p in parts):
        raise ValueError("dr99_parts_invalid")
    return tuple(p for p in DP.PARTS if p in parts)


def summary_line(aggregate: dict, out: Path) -> dict:
    res = aggregate.get("result") or {}
    fams = res.get("families") or {}
    line = {"status": aggregate.get("status"), "mode": aggregate.get("mode"), "output": str(out),
            "parts": res.get("parts_requested"), "result_status": res.get("status"),
            "error_code": aggregate.get("error_code"), "mortality_files_opened": res.get("mortality_files_opened"),
            "patient_level_output_emitted": False}
    for fam in ("primary", "key_secondary"):
        for code, m in ((fams.get(fam) or {}).get("members") or {}).items():
            est = m.get("per_sd")
            line[code] = {"hr": None if est is None else [est["ratio"], est["ci95_low"], est["ci95_high"]],
                          "holm_p": m.get("holm_p_value"), "category": m.get("category")}
    line["statements"] = {k: v.get("holds") for k, v in (res.get("statements") or {}).items()}
    line["exploratory_override_parts"] = (res.get("exploratory_override_families") or {}).get(
        "parts_run_through_override", [])
    return line


def run_analysis(backend, bound: DB.Bound, P: dict, parts: tuple, out: Path, mode: str, progress,
                 include_project: bool, override: bool, doc_paths=(DOC, DOC_RECEIPT),
                 knhanes_scope_confirmed: bool = False) -> dict:
    """Check input hashes, write the protocol, run, recheck input hashes and write the three outputs."""
    phase = {"name": "authentication"}
    flags = output_flags(parts)

    def tracked(name, detail=""):
        phase["name"] = name
        progress(name, detail)

    tracked("authentication")
    if mode == "execute" and "H" in parts:
        FB.require(bool(knhanes_scope_confirmed), "dr99_knhanes_source_scope_not_confirmed")
    scope = knhanes_scope_record(parts, knhanes_scope_confirmed, mode)
    doc = DB.protocol_document_binding(*doc_paths)
    identity = FB.check_d2r_code(bound.d2r, PATHS.D2R_DIR, PATHS.PROJECT_ROOT, include_project)
    if bound.knm is not None:
        identity.update(FB.check_knm_code(bound.knm, PATHS.KNM_DIR, PATHS.PROJECT_ROOT, include_project))
    identity.update(DB.check_f6x_code(bound.f6x2, include_project))
    receipt = backend.authenticate()
    f6x_receipt = receipt["f6x"]
    FB.require(FB.normalise(f6x_receipt["d2r"]) == FB.normalise(bound.d2r.receipt), "dr99_d2r_receipt_mismatch")
    if "H" in parts:
        kr = f6x_receipt.get("knhanes") or {}
        FB.require(FB.normalise(kr.get("source_receipt")) == FB.normalise(bound.knm.source_receipt),
                   "dr99_knhanes_source_receipt_mismatch")
        FB.require(FB.normalise(kr.get("c3_model_receipt")) == FB.normalise(bound.knm.model.get("c3_model_binding_receipt"))
                   and FB.normalise(kr.get("c3_model_binding_code_sha256"))
                   == FB.normalise(bound.knm.model.get("model_binding_code_sha256")), "dr99_knhanes_model_receipt_mismatch")
        mine = f6x_receipt.get("new_public_files") or {}
        theirs = bound.f6x2.receipt.get("new_public_files") or {}
        for label in FP.PART_FILES["D"]:
            FB.require(FB.normalise(mine.get(label)) == FB.normalise(theirs.get(label)),
                       "dr99_fastqx_receipt_differs_from_f6x_attempt2_" + label)
    hashes = own_hashes()
    hashes.update({"d2r/" + n: FB.sha256_file(PATHS.D2R_DIR / n) for n in FP.D2R_IMPORTED_CODE})
    hashes.update({"knm/" + n: FB.sha256_file(PATHS.KNM_DIR / n) for n in FP.KNM_IMPORTED_CODE})
    hashes.update({"f6x/" + n: FB.sha256_file(PATHS.F6X_DIR / n) for n in DP.F6X_IMPORTED_CODE})
    if mode == "execute":
        hashes.update({"project/" + n: FB.sha256_file(PATHS.PROJECT_ROOT / n) for n in backend.code_closure()})
    protocol = {"schema": SCHEMA + "-protocol", "status": "frozen_before_any_computation", "mode": mode,
                "parts": list(parts), "protocol_document": doc, "bindings": bound.summary(),
                "code_identity": identity, "parameters": {"dr99": P, "d2r_attempt3": bound.d2r.parameters},
                "override_run_outcomes_even_if_gates_fail": bool(override),
                "knhanes_source_scope_confirmation": scope, "code_sha256": hashes,
                "authentication_receipt": receipt, "runtime": runtime(), **flags}
    out.mkdir(parents=False)
    write_json(out / "protocol.json", protocol)
    pin = FB.sha256_file(out / "protocol.json")
    tracked("protocol_frozen")
    try:
        result = PL.run_replication(backend, bound, P, parts, tracked, override)
        tracked("post_authentication")
        post = backend.post_authenticate()
        FB.require(FB.normalise(post) == FB.normalise(receipt), "dr99_post_authentication_changed")
        for key, value in hashes.items():
            prefix, _, name = key.partition("/")
            path = {"d2r": PATHS.D2R_DIR, "knm": PATHS.KNM_DIR, "f6x": PATHS.F6X_DIR,
                    "project": PATHS.PROJECT_ROOT}.get(prefix)
            path = (path / name) if path is not None else (HERE / key)
            FB.require(FB.sha256_file(path) == value, "dr99_code_changed_during_run")
        FB.require(FB.sha256_file(out / "protocol.json") == pin, "dr99_protocol_changed")
        aggregate = {"schema": SCHEMA + "-aggregate", "status": result["status"], "mode": mode,
                     "protocol_sha256": pin, "result": result, **flags}
        REPORT.validate_privacy(aggregate)
        report = REPORT.render_report(aggregate)
    except BaseException as error:  # noqa: BLE001
        aggregate = {"schema": SCHEMA + "-aggregate", "status": "technical_failure", "mode": mode,
                     "protocol_sha256": pin, "phase": phase["name"], "error_code": error_code(error),
                     "code_sites": safe_sites(error), **flags}
        write_json(out / "aggregate.json", aggregate)
        write_text(out / "report.md", REPORT.render_report(aggregate))
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        return aggregate
    write_json(out / "aggregate.json", aggregate)
    write_text(out / "report.md", report)
    tracked("completed")
    return aggregate


# Preflight, header only
def preflight(args) -> int:
    from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
    from audit_bran_nhanes_subtype_headers_v1 import _header_types
    files = []
    for label, path, url, columns in DP.required_files(("R", "H")):
        item = {"label": label, "path": str(path), "present": path.is_file() and not path.is_symlink(),
                "source_url": url, "bytes_listed": DP.LISTED_BYTES.get(label)}
        if item["present"]:
            item["bytes_on_disk"] = path.stat().st_size
            if columns is not None:
                try:
                    with HeaderOnlyXportReader(path) as reader:
                        types = _header_types(reader)
                    item["missing_numeric_columns"] = [c for c in columns if types.get(c) != "numeric"]
                except Exception:
                    item["missing_numeric_columns"] = ["header_unreadable"]
        files.append(item)
    out = {"status": "preflight_header_only", "patient_rows_read": False, "files": files,
           "missing_for_part_r": [f for f in DP.missing_files(("R",))],
           "missing_for_part_h": [f for f in DP.missing_files(("R", "H")) if f not in DP.missing_files(("R",))]}
    try:
        paths, hashes = DB.execute_paths_and_hashes()
        bound = DB.bind_all(paths, hashes, ("R", "H"), check_sides=True)
        identity = FB.check_d2r_code(bound.d2r, PATHS.D2R_DIR, PATHS.PROJECT_ROOT, True)
        identity.update(FB.check_knm_code(bound.knm, PATHS.KNM_DIR, PATHS.PROJECT_ROOT, True))
        identity.update(DB.check_f6x_code(bound.f6x2, True))
        out["bindings_and_code_identity"] = {"status": "ok", **identity, "discovery_sides": bound.sides}
    except Exception as error:  # noqa: BLE001
        out["bindings_and_code_identity"] = {"status": "failed", "error_code": error_code(error)}
    print(json.dumps(out, sort_keys=True, indent=1))
    return 0


# Selftest
def _phases(agg):
    return [p["phase"] for p in ((agg.get("result") or {}).get("phase_log") or [])]


def _member(agg, fam, code):
    return (((agg.get("result") or {}).get("families") or {}).get(fam) or {}).get("members", {}).get(code) or {}


def selftest(args) -> int:
    import unittest
    from dr99_synthetic import SyntheticReplicationBackend, make_d2r_fixture_with_outcomes
    from f6x_synthetic import SyntheticDiscoveryBackend, make_knm_fixture
    d2r_run = PATHS.load_module_from(PATHS.D2R_DIR / "run.py", "dr99_d2r_run_module")
    f6x_run = PATHS.load_module_from(PATHS.F6X_DIR / "run_f6x.py", "dr99_f6x_run_module")
    root = HERE / "selftest_out"
    if root.exists():
        shutil.rmtree(root)  # only synthetic selftest outputs are written here
    root.mkdir()
    progress = Progress()
    checks = {}
    full = {}
    seed = 20261005
    try:
        def backend(name, **kw):
            return SyntheticReplicationBackend(root / name, seed=seed, **kw)

        d2p = json.loads(json.dumps(d2r_run.merge(d2r_run.PARAMETERS, d2r_run.SELFTEST_OVERRIDES)))
        progress("selftest_fixture_d2r")
        dfx = make_d2r_fixture_with_outcomes(backend("fixtures_d2r"), d2p, root / "d2r_attempt3_fixture")
        kfx = make_knm_fixture(backend("fixtures_knm"), root / "knm_attempt1_fixture")
        d2r = FB.bind_d2r(dfx["aggregate"], dfx["protocol"], dfx["aggregate_sha256"], dfx["frozen_sha256"])
        knm = FB.bind_knm(kfx["aggregate"], kfx["protocol"], kfx["aggregate_sha256"], kfx["protocol_sha256"])
        progress("selftest_fixture_f6x")
        f6x_out = root / "f6x_attempt_fixture"
        # The F6X runner needs the F6X input record layout, so its fixture uses the F6X synthetic backend on the same seed.
        f6x_agg = f6x_run.run_analysis(SyntheticDiscoveryBackend(root / "fixtures_f6x", seed=seed), d2r, knm,
                                       copy.deepcopy(FP.PARAMETERS), ("C", "D"),
                                       f6x_out, "selftest", progress, include_project=False, override=False,
                                       knhanes_scope_confirmed=True)
        checks["f6x_fixture_completed"] = f6x_agg.get("status") == "completed"
        fx = (f6x_out / "aggregate.json", f6x_out / "protocol.json")
        fx_hash = (FB.sha256_file(fx[0]), FB.sha256_file(fx[1]))
        paths = {"d2r": (dfx["aggregate"], dfx["protocol"]), "f6x1": fx, "f6x2": fx,
                 "knm": (kfx["aggregate"], kfx["protocol"])}
        hashes = {"d2r": (dfx["aggregate_sha256"], dfx["protocol_sha256"]), "d2r_frozen": dfx["frozen_sha256"],
                  "f6x1": fx_hash, "f6x2": fx_hash, "knm": (kfx["aggregate_sha256"], kfx["protocol_sha256"])}
        bound = DB.bind_all(paths, hashes, ("R", "H"), check_sides=False)
        bound_r = DB.bind_all(paths, hashes, ("R",), check_sides=False)
        checks["fixture_bindings_accepted"] = True
        try:
            DB.bind_all(paths, hashes, ("R", "H"), check_sides=True)
            checks["fabricated_bindings_refused_by_execute_checks"] = False
        except ValueError:
            checks["fabricated_bindings_refused_by_execute_checks"] = True
        P = copy.deepcopy(DP.PARAMETERS)
        kw = {"include_project": False}

        progress("selftest_coupled_world")
        out = root / "run_coupled_world"
        sb = backend("fixtures_run")
        full = run_analysis(sb, bound, P, ("R", "H"), out, "selftest", progress, override=False,
                            knhanes_scope_confirmed=True, **kw)
        res = full.get("result") or {}
        phases = _phases(full)
        checks["status_completed"] = full.get("status") == "completed"
        checks["d2r_direction_replayed"] = bool((res.get("d2r_replay") or {}).get("matches_attempt3_frozen_direction"))
        checks["d2r_stage_b_replayed"] = all(((res.get("d2r_replay") or {}).get(
            "attempt3_stage_b_projection_replay_identical") or {"x": False}).values())
        checks["h0_replay_against_f6x_code"] = bool((res.get("h0_replay") or {}).get("all_equal"))
        checks["unit_gate_passed"] = bool((res.get("unit_concordance_u1") or {}).get("passed"))
        checks["gates_before_mortality"] = ("gates_evaluated" in phases
                                            and "outcome_linkage_mortality_1999_2004" in phases
                                            and phases.index("gates_evaluated")
                                            < phases.index("outcome_linkage_mortality_1999_2004"))
        checks["fasting_read_before_mortality"] = bool(
            "fasting_9904" in sb.read_log and "mortality_9904" in sb.read_log
            and sb.read_log.index("fasting_9904") < sb.read_log.index("mortality_9904"))
        p1 = _member(full, "primary", "P1")
        p2 = _member(full, "primary", "P2")
        checks["p1_replicated_in_coupled_world"] = p1.get("category") == "replicated"
        checks["p2_fitted"] = p2.get("per_sd") is not None
        checks["p2_category_valid"] = p2.get("category") in ("replicated", "not_replicated", "contradicted",
                                                             "reference_missing")
        checks["secondary_family_size_eight"] = ((res.get("families") or {}).get("key_secondary") or {}).get(
            "family_size") == 8
        inj = (((res.get("outcomes") or {}).get("part_r") or {}).get("endpoints") or {}).get(
            "injury_negative_control") or {}
        inj_hr = ((inj.get("models") or {}).get("base") or {}).get(DP.RED + "_per_sd")
        checks["injury_negative_control_null"] = bool(inj_hr and inj_hr["ci95_low"] <= 1.0 <= inj_hr["ci95_high"])
        sens = res.get("sensitivity") or {}
        checks["sensitivities_fitted"] = all(((sens.get(k) or {}).get("P1") or {}).get("status") == "fitted"
                                             for k in ("truncated", "cycles_b_c"))
        protocol = json.loads((out / "protocol.json").read_text())
        checks["protocol_has_document_hash"] = protocol["protocol_document"]["sha256"] == FB.sha256_file(DOC)
        checks["protocol_written_before_aggregate"] = (
            (out / "protocol.json").stat().st_mtime_ns <= (out / "aggregate.json").stat().st_mtime_ns)
        checks["report_rendered"] = (out / "report.md").read_text().startswith("# BRAN death replication")

        progress("selftest_planted_distance_world")
        # Death also rises with the backend's own synthetic distance. The discovery side of P2 is set above 1 for
        # this world, so recovering it checks the alignment, exposure choice and standardization of Part H.
        bound_pd = dataclasses.replace(bound, sides=dict(bound.sides, P2="above"))
        pdw = run_analysis(backend("fixtures_planted_distance", planted_distance=0.5), bound_pd, P, ("R", "H"),
                           root / "run_planted_distance_world", "selftest", progress, override=False,
                           knhanes_scope_confirmed=True, **kw)
        q2 = _member(pdw, "primary", "P2")
        checks["planted_distance_recovered_p2_replicated"] = bool(
            q2.get("category") == "replicated" and (q2.get("per_sd") or {}).get("ratio", 0) > 1.2)

        progress("selftest_null_world")
        nul = run_analysis(backend("fixtures_null", null_world=True), bound_r, P, ("R",), root / "run_null_world",
                           "selftest", progress, override=False, **kw)
        n1 = _member(nul, "primary", "P1")
        n2 = _member(nul, "primary", "P2")
        checks["null_world_p1_not_replicated"] = n1.get("category") in ("not_replicated", "contradicted") and \
            n1.get("category") != "replicated"
        checks["part_r_only_p2_enters_at_one"] = (n2.get("p_value_entered") == 1.0 and n2.get("category") == "not_fitted"
                                                  and ((nul.get("result") or {}).get("outcomes") or {}).get(
                                                      "part_h", {}).get("status") == "not_requested")

        progress("selftest_spread_gate_failure")
        P_fail = copy.deepcopy(P)
        P_fail["part_r"]["spread_gate"]["sd_ratio_range"] = [5.0, 6.0]
        gf_backend = backend("fixtures_gate_fail")
        gf = run_analysis(gf_backend, bound_r, P_fail, ("R",), root / "run_spread_gate_fails", "selftest", progress,
                          override=False, **kw)
        gres = gf.get("result") or {}
        checks["spread_gate_failure_keeps_mortality_closed"] = bool(
            gres.get("mortality_files_opened") is False and "mortality_9904" not in gf_backend.read_log
            and ((gres.get("outcomes") or {}).get("part_r") or {}).get("status") == "not_run_transport_gate_failed"
            and _member(gf, "primary", "P1").get("p_value_entered") == 1.0)
        ov = run_analysis(backend("fixtures_gate_override"), bound_r, P_fail, ("R",), root / "run_spread_gate_override",
                          "selftest", progress, override=True, **kw)
        checks["override_labels_replication_exploratory"] = (
            _member(ov, "primary", "P1").get("category") == "replicated_exploratory_only")

        progress("selftest_override_r_with_h_passing")
        # Part R fails its spread gate and runs only through the override flag, while Part H passes its gates. Rule 7
        # (revision 3) enters every Part R member at p equal to 1 in both confirmatory families, so P2 is judged at
        # twice its raw p value exactly as in a run without Part R. The unplanted coupled world is used because its
        # P1 p value is smaller than its P2 p value, so the revision 2 rule would have judged P2 at its raw p value
        # and this world tells the two rules apart. P2 is read against an above-1 discovery side, as in the planted
        # distance world.
        orh = run_analysis(backend("fixtures_override_r_h_passing"), bound_pd, P_fail,
                           ("R", "H"), root / "run_override_r_with_h_passing", "selftest", progress, override=True,
                           knhanes_scope_confirmed=True, **kw)
        ores = orh.get("result") or {}
        oo = ores.get("outcomes") or {}
        o1, o2 = _member(orh, "primary", "P1"), _member(orh, "primary", "P2")
        exp = ores.get("exploratory_override_families") or {}
        e1 = (((exp.get("primary") or {}).get("members") or {}).get("P1")) or {}
        e2 = (((exp.get("primary") or {}).get("members") or {}).get("P2")) or {}
        raw2 = o2.get("p_value_entered")
        checks["override_r_h_passing_statuses"] = (
            (oo.get("part_r") or {}).get("status") == "completed_exploratory_gates_failed_flag_set"
            and (oo.get("part_h") or {}).get("status") == "completed")
        checks["override_r_enters_confirmatory_at_one"] = bool(
            o1.get("p_value_entered") == 1.0 and o1.get("per_sd") is not None
            and all(_member(orh, "key_secondary", c).get("p_value_entered") == 1.0 for c in ("S1", "S2", "S3", "S4")))
        checks["override_r_p2_holm_is_twice_raw"] = bool(
            isinstance(raw2, float) and raw2 == (o2.get("per_sd") or {}).get("p_value")
            and o2.get("holm_p_value") == float(f"{min(1.0, 2.0 * raw2):.3g}"))
        checks["override_r_world_separates_the_rules"] = bool(
            isinstance(raw2, float) and isinstance(e1.get("p_value_entered"), float)
            and 2.0 * e1["p_value_entered"] < raw2 < 0.5
            and e2.get("holm_p_value") == float(f"{raw2:.3g}") and o2.get("holm_p_value") != e2.get("holm_p_value"))
        checks["override_r_p2_confirmatory_reading"] = o2.get("category") == "replicated"
        checks["override_r_exploratory_family_reported"] = bool(
            exp.get("parts_run_through_override") == ["R"]
            and e1.get("p_value_entered") == (o1.get("per_sd") or {}).get("p_value")
            and o1.get("category") == e1.get("category")
            and o1.get("category") in ("replicated_exploratory_only", "contradicted_exploratory_only",
                                       "not_replicated_exploratory_only"))
        checks["override_r_red_cell_statements_do_not_hold"] = not any(
            ((ores.get("statements") or {}).get(name) or {}).get("holds")
            for name in ("red_cell_axis_tracks_death_in_unseen_era",
                         "red_cell_heart_disease_beyond_raw_labs_in_unseen_era"))

        progress("selftest_unit_error_world")
        ue_backend = backend("fixtures_unit_error", unit_error=True)
        ue = run_analysis(ue_backend, bound_r, P, ("R",), root / "run_unit_error", "selftest", progress,
                          override=False, **kw)
        checks["unit_error_stops_before_states_and_outcomes"] = (
            (ue.get("result") or {}).get("status") == "refused_unit_concordance_gate_failed"
            and (ue.get("result") or {}).get("mortality_files_opened") is False
            and "mortality_9904" not in ue_backend.read_log
            and "nhanes_1999_2004_state_inference" not in _phases(ue))

        progress("selftest_frozen_mismatch")
        bad = dataclasses.replace(bound_r, d2r=dataclasses.replace(bound_r.d2r, frozen_sha256="0" * 64))
        fm_backend = backend("fixtures_frozen_mismatch")
        fm = run_analysis(fm_backend, bad, P, ("R",), root / "run_frozen_mismatch", "selftest", progress,
                          override=False, **kw)
        checks["frozen_mismatch_stops_before_nhanes"] = (
            (fm.get("result") or {}).get("status") == "refused_d2r_frozen_direction_mismatch"
            and "stage_b_inputs_outcome_free" not in _phases(fm) and not fm_backend.read_log)

        progress("selftest_h0_mismatch")
        tampered = copy.deepcopy(bound.f6x2.result)
        tampered["transport_t2"]["part_d_40_79"]["participants_floor20"] = 20
        bad_h = dataclasses.replace(bound, f6x2=dataclasses.replace(bound.f6x2, result=tampered))
        hm_backend = backend("fixtures_h0_mismatch")
        hm = run_analysis(hm_backend, bad_h, P, ("R", "H"), root / "run_h0_mismatch", "selftest", progress,
                          override=False, knhanes_scope_confirmed=True, **kw)
        hres = hm.get("result") or {}
        checks["h0_mismatch_stops_part_h_only"] = (
            ((hres.get("outcomes") or {}).get("part_h") or {}).get("status") == "refused_h0_replay_mismatch"
            and "fasting_9904" not in hm_backend.read_log
            and _member(hm, "primary", "P2").get("p_value_entered") == 1.0
            and ((hres.get("outcomes") or {}).get("part_r") or {}).get("status") == "completed")

        for name in ("run_coupled_world", "run_planted_distance_world", "run_null_world", "run_spread_gate_fails",
                     "run_spread_gate_override", "run_override_r_with_h_passing", "run_unit_error",
                     "run_frozen_mismatch", "run_h0_mismatch"):
            files = sorted(p.name for p in (root / name).iterdir())
            checks[f"{name}_outputs_only_protocol_aggregate_report"] = files == ["aggregate.json", "protocol.json",
                                                                                 "report.md"]
        progress("selftest_unit_tests")
        suite = unittest.defaultTestLoader.discover(str(HERE / "tests_dr99"), top_level_dir=str(HERE))
        with open(os.devnull, "w") as sink:
            outcome = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
        checks["unit_tests_passed"] = outcome.wasSuccessful()
        checks["unit_tests_run"] = outcome.testsRun
    finally:
        progress.close()
    ok = all(v is True or (isinstance(v, int) and not isinstance(v, bool) and v > 0) for v in checks.values())
    print(json.dumps({"selftest_passed": ok, "checks": checks,
                      "summary": summary_line(full, root / "run_coupled_world")}, sort_keys=True))
    return 0 if ok else 1


# Execute
def execute(args) -> int:
    out = HERE / f"EXECUTE_ATTEMPT{args.attempt}"
    parts = args.parts
    if out.exists() or out.is_symlink():
        print(json.dumps({"status": "refused_output_folder_exists", "output": str(out),
                          "patient_level_output_emitted": False}))
        return 1
    if "H" in parts and not args.confirm_knhanes_source_scope:
        print(json.dumps({"status": "refused_knhanes_source_scope_not_confirmed", "parts": list(parts),
                          "note": "Part H re-reads KNHANES 2022 rows to rebuild the frozen distance transform. Confirm "
                                  "with the user that the KNHANES pledge covers this use, then pass "
                                  "--confirm-knhanes-source-scope.", "patient_level_output_emitted": False}))
        return 1
    missing = DP.missing_files(parts)
    if missing:
        print(json.dumps({"status": "refused_public_files_missing", "parts": list(parts), "missing": missing,
                          "patient_level_output_emitted": False}, sort_keys=True))
        return 1
    from run_bran_multisource_retinal_features_v2 import LOCK, quiet
    from threadpoolctl import threadpool_limits
    from dr99_backend import ReplicationBackend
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
                    progress("bindings")
                    paths, hashes = DB.execute_paths_and_hashes()
                    bound = DB.bind_all(paths, hashes, parts, check_sides=True)
                    backend = ReplicationBackend(bound.d2r.image_quality_mode, parts)
                    progress("import_modules")
                    backend.import_modules()
                    aggregate = run_analysis(backend, bound, DP.PARAMETERS, parts, out, "execute", progress,
                                             include_project=True, override=bool(args.run_outcomes_even_if_gates_fail),
                                             knhanes_scope_confirmed=bool(args.confirm_knhanes_source_scope))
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
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--parts", default="R,H", help="comma-separated subset of R and H")
    parser.add_argument("--confirm-knhanes-source-scope", action="store_true")
    parser.add_argument("--run-outcomes-even-if-gates-fail", action="store_true")
    args = parser.parse_args()
    try:
        args.parts = parse_parts(args.parts)
    except ValueError:
        parser.error("--parts must be a comma-separated subset of R and H")
    if args.preflight:
        return preflight(args)
    if args.execute:
        if args.attempt is None or not 1 <= args.attempt <= 99:
            parser.error("--execute needs --attempt N (1 to 99)")
        return execute(args)
    return selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())
