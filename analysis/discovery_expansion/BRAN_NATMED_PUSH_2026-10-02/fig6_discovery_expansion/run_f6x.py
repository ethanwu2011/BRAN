"""Runner for the BRAN Figure 6 discovery expansion (F6X), protocol DISCOVERY_PROTOCOL.md.

Modes
  --selftest   synthetic worlds end to end, writes into selftest_out/ only
  --execute    real data. Needs --attempt N. Parts A and D also need
               --confirm-knhanes-source-scope and the public NHANES files listed in README.md

Execute mode takes the machine-wide heavy-job lock used by every BRAN runner
(run_bran_multisource_retinal_features_v2.LOCK, non-blocking), limits BLAS,
OpenMP and torch to two threads and keeps library output quiet. Before any
computation it binds D2R execute attempt 3 and, for Parts A and D,
knhanes_modalities execute attempt 1 by hash, checks the protocol document
against its recorded hash, checks that every imported and pinned module is
byte-identical to those runs, requires the input hashes to match before and
after the run, and writes protocol.json. It then writes only aggregate.json and
report.md into a new EXECUTE_ATTEMPT<N> folder beside this file.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "2"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import argparse  # noqa: E402
import copy  # noqa: E402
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

import f6x_paths as PATHS  # noqa: E402
import numpy as np  # noqa: E402
import f6x_bindings as FB  # noqa: E402
import f6x_pipeline as PL  # noqa: E402
import f6x_protocol as FP  # noqa: E402
import f6x_report as REPORT  # noqa: E402

SCHEMA = FP.SCHEMA
OWN_FILES = ("run_f6x.py", "f6x_paths.py", "f6x_protocol.py", "f6x_kernel.py", "f6x_sources.py", "f6x_bindings.py",
             "f6x_stage_a.py", "f6x_knhanes.py", "f6x_outcomes.py", "f6x_pipeline.py", "f6x_backend.py",
             "f6x_synthetic.py", "f6x_report.py", "DISCOVERY_PROTOCOL.md", "DISCOVERY_PROTOCOL.receipt.json",
             "README.md", "tests_f6x/__init__.py", "tests_f6x/test_f6x_kernel.py", "tests_f6x/test_f6x_sources.py",
             "tests_f6x/test_f6x_knhanes.py", "tests_f6x/test_f6x_backend_glue.py",
             "tests_f6x/test_f6x_readings.py")
KNHANES_PARTS = {"A", "D"}
KNHANES_PRE_GATE_READ_NOTE = (
    "DISCOVERY_PROTOCOL.md section 3 rule 2 and section 5. When Part A or D is requested, KNHANES 2022 handgrip "
    "values are read in the outcome-free stage and the eight attempt 1 handgrip discovery regressions are refitted, "
    "only to pass replay gate R-K and to freeze the exposure standardisation. This happens before gates_evaluated "
    "is logged. No NHANES grip or mortality value is read before that phase.")


def output_flags(parts) -> dict:
    """Run-level output and ordering flags written into protocol.json and aggregate.json."""
    knhanes = bool(set(parts) & KNHANES_PARTS)
    flags = {"patient_level_output_emitted": False, "encoder_updated": False,
             "nhanes_outcome_used_before_gates": False,
             "knhanes_discovery_outcome_read_before_gates": knhanes,
             "per_person_rows_written": False, "bootstrap_draws_written": False}
    if knhanes:
        flags["knhanes_discovery_outcome_read_before_gates_note"] = KNHANES_PRE_GATE_READ_NOTE
    return flags


def knhanes_scope_record(parts, confirmed: bool, mode: str) -> dict:
    """protocol.json record of the user confirmation that the KNHANES pledge covers this F6X use."""
    used = sorted(set(parts) & KNHANES_PARTS)
    if not used:
        return {"required": False, "confirmed": None,
                "reason": "Parts A and D were not requested, so no KNHANES row is read."}
    record = {
        "required": True, "confirmed": bool(confirmed), "confirmation_flag": "--confirm-knhanes-source-scope",
        "protocol_rule": "DISCOVERY_PROTOCOL.md section 3 rule 8",
        "parts_using_knhanes": used,
        "use": ("F6X Part" + ("s " if len(used) > 1 else " ") + " and ".join(used) + " re-read KNHANES 2022 rows "
                "to rebuild the frozen exposure transforms and replay attempt 1 (gate R-K, protocol section 5) and "
                "to compute gate T1 (section 6)."
                + (" Part A also recomputes the KNHANES 2022 handgrip discovery betas with the 11-field route in "
                   "the outcome stage (section 7, secondary analysis 12)." if "A" in used else "")),
        "confirmation_recorded_utc": time.strftime("%Y-%m-%dT%H%M%SZ", time.gmtime()),
        "confirmation_date_meaning": ("UTC time at which the runner received the confirmation flag. The primary "
                                      "agent passes the flag only after the user confirms in chat that the KNHANES "
                                      "pledge covers this use."),
        "authentication_receipt_source_scope_note": (
            "authentication_receipt.knhanes.source_receipt.source_scope is written by the unchanged "
            "knm_sources.bind_sources, which must stay byte-equal to knhanes_modalities attempt 1. That string "
            "names the knhanes_modalities association study and does not describe this F6X use. This block is "
            "the F6X record of scope."),
        "mode": mode,
    }
    if mode != "execute":
        record["selftest_note"] = ("Selftest reads fabricated KNHANES fixtures only. The confirmed value here "
                                   "exercises the record and is not a user confirmation.")
    return record


DOC = HERE / "DISCOVERY_PROTOCOL.md"
DOC_RECEIPT = HERE / "DISCOVERY_PROTOCOL.receipt.json"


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
        line = f"f6x progress elapsed={time.monotonic() - self.start:7.1f}s phase={phase}"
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
        if path.parent in (HERE, PATHS.D2R_DIR, PATHS.KNM_DIR, PATHS.PROJECT_ROOT):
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
    if not parts or len(set(parts)) != len(parts) or any(p not in FP.PARTS for p in parts):
        raise ValueError("f6x_parts_invalid")
    return tuple(p for p in FP.PARTS if p in parts)


def missing_public_files(parts) -> list:
    out = []
    for part in parts:
        for label in FP.PART_FILES[part]:
            path = FP.new_file_path(label)
            if not path.is_file() and label not in [m["label"] for m in out]:
                out.append({"label": label, "path": str(path), "source_url": FP.new_file_url(label),
                            "cdc_listed_size": FP.NEW_FILES[label][2]})
    return out


def summary_line(aggregate: dict, out: Path) -> dict:
    res = aggregate.get("result") or {}
    o = res.get("outcomes") or {}
    a = (o.get("part_a") or {}).get("estimands") or {}
    line = {"status": aggregate.get("status"), "mode": aggregate.get("mode"), "output": str(out),
            "parts": res.get("parts_requested"), "error_code": aggregate.get("error_code"),
            "part_status": {k: (v or {}).get("status") for k, v in o.items()},
            "grip_files_opened": res.get("grip_files_opened"),
            "mortality_files_opened": res.get("mortality_files_opened"),
            "patient_level_output_emitted": False}
    for code in ("A1", "A2"):
        e = a.get(code) or {}
        if e.get("status") == "fitted":
            s = e["per_sd"][0]
            line[f"part_a_{code}"] = [s["estimate"], s["ci95_low"], s["ci95_high"], e.get("holm_p_value")]
        elif e:
            line[f"part_a_{code}"] = e.get("status")
        r = e.get("reading")
        if r:
            # The raw-lab comparisons are reported next to the verdict, including adverse readings.
            line[f"part_a_{code}_reading"] = {
                "bran_specific_us_finding": r["bran_specific_us_finding"], "category": r["category"],
                "replicated_in_us_adults": r["replicated_in_us_adults"],
                "plus_19_raw_labs_per_sd": r["plus_19_raw_labs_per_sd"],
                "raw_analog_alone_per_sd": r["raw_analog_alone_per_sd"],
                "bran_beside_raw_analog_per_sd": r["bran_beside_raw_analog_per_sd"]}
    b = (o.get("part_b") or {}).get("holm_adjusted_p")
    if b:
        line["part_b_holm_p"] = b
    d = (o.get("part_d") or {}).get("holm_adjusted_p")
    if d:
        line["part_d_holm_p"] = d
    return line


def run_analysis(backend, d2r: FB.D2RBinding, knm, P: dict, parts: tuple, out: Path, mode: str, progress,
                 include_project: bool, override: bool, doc_paths=(DOC, DOC_RECEIPT),
                 knhanes_scope_confirmed: bool = False) -> dict:
    """Check input hashes, write the protocol, run, recheck input hashes and write the three outputs."""
    phase = {"name": "authentication"}
    flags = output_flags(parts)

    def tracked(name, detail=""):
        phase["name"] = name
        progress(name, detail)

    tracked("authentication")
    if mode == "execute" and set(parts) & KNHANES_PARTS:
        FB.require(bool(knhanes_scope_confirmed), "f6x_knhanes_source_scope_not_confirmed")
    scope = knhanes_scope_record(parts, knhanes_scope_confirmed, mode)
    doc = FB.protocol_document_binding(*doc_paths)
    identity = FB.check_d2r_code(d2r, PATHS.D2R_DIR, PATHS.PROJECT_ROOT, include_project)
    if knm is not None:
        identity.update(FB.check_knm_code(knm, PATHS.KNM_DIR, PATHS.PROJECT_ROOT, include_project))
    receipt = backend.authenticate()
    FB.require(FB.normalise(receipt["d2r"]) == FB.normalise(d2r.receipt), "f6x_d2r_receipt_mismatch")
    if knm is not None:
        kr = receipt.get("knhanes") or {}
        FB.require(FB.normalise(kr.get("source_receipt")) == FB.normalise(knm.source_receipt),
                   "f6x_knhanes_source_receipt_mismatch")
        FB.require(FB.normalise(kr.get("c3_model_receipt")) == FB.normalise(knm.model.get("c3_model_binding_receipt"))
                   and FB.normalise(kr.get("c3_model_binding_code_sha256"))
                   == FB.normalise(knm.model.get("model_binding_code_sha256")), "f6x_knhanes_model_receipt_mismatch")
    hashes = own_hashes()
    hashes.update({"d2r/" + n: FB.sha256_file(PATHS.D2R_DIR / n) for n in FP.D2R_IMPORTED_CODE})
    hashes.update({"knm/" + n: FB.sha256_file(PATHS.KNM_DIR / n) for n in FP.KNM_IMPORTED_CODE})
    if mode == "execute":
        hashes.update({"project/" + n: FB.sha256_file(PATHS.PROJECT_ROOT / n) for n in backend.code_closure()})
    protocol = {"schema": SCHEMA + "-protocol", "status": "frozen_before_any_computation", "mode": mode,
                "parts": list(parts), "protocol_document": doc, "d2r_attempt3_binding": d2r.summary(),
                "knhanes_attempt1_binding": None if knm is None else knm.summary(), "code_identity": identity,
                "parameters": {"f6x": P, "d2r_attempt3": d2r.parameters},
                "override_run_outcomes_even_if_gates_fail": bool(override),
                "knhanes_source_scope_confirmation": scope,
                "code_sha256": hashes, "authentication_receipt": receipt, "runtime": runtime(), **flags}
    out.mkdir(parents=False)
    write_json(out / "protocol.json", protocol)
    pin = FB.sha256_file(out / "protocol.json")
    tracked("protocol_frozen")
    try:
        result = PL.run_discovery(backend, d2r, knm, P, parts, tracked, override)
        tracked("post_authentication")
        post = backend.post_authenticate()
        FB.require(FB.normalise(post) == FB.normalise(receipt), "f6x_post_authentication_changed")
        for key, value in hashes.items():
            if key.startswith("d2r/"):
                path = PATHS.D2R_DIR / key[4:]
            elif key.startswith("knm/"):
                path = PATHS.KNM_DIR / key[4:]
            elif key.startswith("project/"):
                path = PATHS.PROJECT_ROOT / key[8:]
            else:
                path = HERE / key
            FB.require(FB.sha256_file(path) == value, "f6x_code_changed_during_run")
        FB.require(FB.sha256_file(out / "protocol.json") == pin, "f6x_protocol_changed")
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


# Selftest
def _phases(agg):
    return [p["phase"] for p in ((agg.get("result") or {}).get("phase_log") or [])]


def _reading_consistent(part_a: dict) -> bool:
    """Recompute the section 7 reading from the aggregate Part A values and compare with the stored reading."""
    est = part_a.get("estimands") or {}
    if set(est) != {"A1", "A2"}:
        return False

    def first(model):
        if not model or model.get("status") != "fitted" or not model.get("per_sd"):
            return None
        return model["per_sd"][0]

    for code, entry in est.items():
        r = entry.get("reading")
        if not isinstance(r, dict):
            return False
        sec = (part_a.get("secondary") or {}).get(entry["exposure"]) or {}
        prim, labs, raw, beside = (first(entry), first(sec.get("plus_19_raw_labs")),
                                   first(sec.get("raw_analog_alone")), first(sec.get("bran_beside_raw_analog")))
        neg = prim is not None and prim["estimate"] < 0

        def same_side(s):
            return s is not None and prim is not None and (s["ci95_high"] < 0 if neg else s["ci95_low"] > 0)

        replicated = bool(entry.get("status") == "fitted" and entry.get("holm_p_value") is not None
                          and entry["holm_p_value"] < 0.05 and neg)
        raw_null = raw is not None and raw["ci95_low"] <= 0 <= raw["ci95_high"]
        expect = replicated and same_side(labs) and (raw_null or same_side(beside))
        if (r.get("bran_specific_us_finding") is not bool(expect) or r.get("replicated_in_us_adults") is not replicated
                or r.get("beyond_19_raw_labs") is not bool(same_side(labs))):
            return False
        if r.get("category") != ("bran_specific_us_finding" if expect else
                                 "shared_laboratory_signal" if replicated else "not_replicated"):
            return False
    return True


def selftest(args) -> int:
    import unittest
    from f6x_synthetic import SyntheticDiscoveryBackend, make_d2r_fixture, make_knm_fixture
    d2r_run = PATHS.load_d2r_run()
    root = HERE / "selftest_out"
    if root.exists():
        shutil.rmtree(root)  # only synthetic selftest outputs are written here
    root.mkdir()
    progress = Progress()
    checks = {}
    full = {}
    try:
        d2p = d2r_run.merge(d2r_run.PARAMETERS, d2r_run.SELFTEST_OVERRIDES)
        d2p = json.loads(json.dumps(d2p))
        kw = {"seed": 20261002}
        dfx = make_d2r_fixture(SyntheticDiscoveryBackend(root / "fixtures_d2r", **kw), d2p, root / "d2r_attempt3_fixture")
        kfx = make_knm_fixture(SyntheticDiscoveryBackend(root / "fixtures_knm", **kw), root / "knm_attempt1_fixture")
        d2r = FB.bind_d2r(dfx["aggregate"], dfx["protocol"], dfx["aggregate_sha256"], dfx["frozen_sha256"])
        knm = FB.bind_knm(kfx["aggregate"], kfx["protocol"], kfx["aggregate_sha256"], kfx["protocol_sha256"])
        checks["fixture_bindings_accepted"] = True
        try:
            FB.bind_d2r(dfx["aggregate"], dfx["protocol"], FP.D2R_ATTEMPT3_AGGREGATE_SHA256, dfx["frozen_sha256"])
            checks["wrong_d2r_hash_refused"] = False
        except ValueError as error:
            checks["wrong_d2r_hash_refused"] = str(error) == "f6x_d2r_attempt3_aggregate_hash_mismatch"
        P = copy.deepcopy(FP.PARAMETERS)
        hashes_kw = {"include_project": False, "doc_paths": (DOC, DOC_RECEIPT)}

        out = root / "run_all_parts"
        full = run_analysis(SyntheticDiscoveryBackend(root / "fixtures_run", **kw), d2r, knm, P, FP.PARTS, out,
                            "selftest", progress, override=False, knhanes_scope_confirmed=True, **hashes_kw)
        res = full.get("result") or {}
        o = res.get("outcomes") or {}
        phases = _phases(full)
        checks["status_completed"] = full.get("status") == "completed"
        checks["d2r_direction_replayed"] = bool(res.get("d2r_replay", {}).get("matches_attempt3_frozen_direction"))
        checks["d2r_stage_b_replayed"] = all((res.get("d2r_replay", {}).get(
            "attempt3_stage_b_projection_replay_identical") or {"x": False}).values())
        checks["pair1_statistics_replayed_against_d2r_code"] = bool(
            (res.get("d2r_replay", {}).get("pair1_statistics") or {}).get("all_equal"))
        checks["knhanes_replay_against_knm_evaluate"] = bool((res.get("knhanes_transform") or {}).get("all_equal"))
        checks["gates_before_grip_and_mortality"] = (
            "gates_evaluated" in phases and "outcome_linkage_grip" in phases and "outcome_linkage_mortality" in phases
            and phases.index("gates_evaluated") < phases.index("outcome_linkage_grip")
            and phases.index("gates_evaluated") < phases.index("outcome_linkage_mortality"))
        a1 = ((o.get("part_a") or {}).get("estimands") or {}).get("A1") or {}
        s1 = (a1.get("per_sd") or [{}])[0]
        checks["part_a_planted_grip_signal_recovered"] = bool(a1.get("status") == "fitted" and s1.get("ci95_high", 1) < 0)
        checks["part_a_section7_reading_matches_independent_recomputation"] = _reading_consistent(o.get("part_a") or {})
        sline = summary_line(full, out)
        checks["summary_line_shows_part_a_reading_and_19_lab_interval"] = all(
            isinstance(sline.get(f"part_a_{c}_reading"), dict)
            and "plus_19_raw_labs_per_sd" in sline[f"part_a_{c}_reading"]
            and "bran_specific_us_finding" in sline[f"part_a_{c}_reading"] for c in ("A1", "A2"))
        gates = res.get("part_b_gates") or {}
        checks["part_b_pair2_gates_pass"] = bool(gates.get("pair_2", {}).get("all_passed"))
        noise = [gates.get(f"pair_{k}", {}).get("coupling_above_image_swap_null") for k in (3, 4, 5)]
        checks["part_b_noise_pair_fails_coupling_gate"] = any(v is False for v in noise)
        pb = o.get("part_b") or {}
        failed = [f"pair_{k}" for k in (3, 4, 5) if not gates.get(f"pair_{k}", {}).get("all_passed")]
        checks["part_b_gate_failed_pairs_not_fitted_and_p_one"] = bool(failed) and all(
            pb["pairs"][lab].get("status") == "not_run_stage_a_gates_failed" for lab in failed)
        checks["part_b_family_size_four"] = pb.get("family_size") == 4
        checks["part_b_pair2_tracks_death"] = bool(((pb.get("pairs") or {}).get("pair_2") or {}).get(
            "reading", {}).get("tracks_death"))
        pc = ((o.get("part_c") or {}).get("cohorts") or {}).get("nhanes_2009_2018", {}).get("causes", {})
        bases = {k: (((v.get("models") or {}).get("base") or {}).get("red_cell_axis_per_sd") or {})
                 for k, v in pc.items()}
        planted = [b for k, b in bases.items() if k != "ucod_004" and b and (b["ci95_low"] > 1 or b["ci95_high"] < 1)]
        injury = bases.get("ucod_004") or {}
        checks["part_c_planted_cause_recovered_and_injury_null"] = bool(
            planted and injury and injury["ci95_low"] <= 1.0 <= injury["ci95_high"])
        checks["part_c_small_causes_screened"] = any(
            v.get("status") == "not_fitted_stage0_insufficient_events" for v in pc.values())
        pd_ = o.get("part_d") or {}
        checks["part_d_all_cause_fitted"] = (pd_.get("exposures", {}).get("bran_shared_pc2", {}).get("endpoints", {})
                                             .get("all_cause", {}).get("status") == "fitted")
        protocol = json.loads((out / "protocol.json").read_text())
        checks["protocol_has_document_hash"] = protocol["protocol_document"]["sha256"] == FB.sha256_file(DOC)
        checks["protocol_written_before_aggregate"] = (
            (out / "protocol.json").stat().st_mtime_ns <= (out / "aggregate.json").stat().st_mtime_ns)
        scope = protocol.get("knhanes_source_scope_confirmation") or {}
        checks["protocol_records_knhanes_scope_confirmation"] = bool(
            scope.get("required") is True and scope.get("confirmed") is True
            and scope.get("parts_using_knhanes") == ["A", "D"] and scope.get("authentication_receipt_source_scope_note"))
        agg_full = json.loads((out / "aggregate.json").read_text())
        checks["outcome_order_flags_split_nhanes_and_knhanes"] = all(
            doc.get("nhanes_outcome_used_before_gates") is False
            and doc.get("knhanes_discovery_outcome_read_before_gates") is True
            and "outcome_used_before_gates" not in doc for doc in (protocol, agg_full))

        # Worlds where the run is refused or a check fails.
        bad_targets = copy.deepcopy(knm.targets)
        bad_targets["discovery_beta_std"]["bran_shared_pc2"] += 0.01
        bad_knm = FB.KnmBinding(knm.aggregate_sha256, knm.protocol_sha256, knm.code_sha256, knm.source_receipt,
                                knm.model, bad_targets)
        r1 = run_analysis(SyntheticDiscoveryBackend(root / "fixtures_knm_mismatch", **kw), d2r, bad_knm, P, ("A",),
                          root / "run_knhanes_replay_mismatch", "selftest", progress, override=False,
                          knhanes_scope_confirmed=True, **hashes_kw)
        oa = ((r1.get("result") or {}).get("outcomes") or {}).get("part_a") or {}
        checks["knhanes_replay_mismatch_stops_part_a_before_grip"] = (
            oa.get("status") == "refused_knhanes_transform_replay_mismatch"
            and (r1.get("result") or {}).get("grip_files_opened") is False)
        P2 = copy.deepcopy(P)
        P2["transport"]["t1_min_weighted_corr"] = 1.01
        r2 = run_analysis(SyntheticDiscoveryBackend(root / "fixtures_t1_fail", **kw), d2r, knm, P2, ("A", "D"),
                          root / "run_transport_gate_fails", "selftest", progress, override=False,
                          knhanes_scope_confirmed=True, **hashes_kw)
        res2 = r2.get("result") or {}
        checks["transport_gate_failure_opens_no_outcome_file"] = (
            res2.get("grip_files_opened") is False and res2.get("mortality_files_opened") is False
            and (res2.get("outcomes") or {}).get("part_a", {}).get("status") == "not_run_transport_gates_failed")
        import dataclasses
        bad_d2r = dataclasses.replace(d2r, frozen_sha256="0" * 64)
        r3 = run_analysis(SyntheticDiscoveryBackend(root / "fixtures_frozen_mismatch", **kw), bad_d2r, None, P, ("C",),
                          root / "run_frozen_mismatch", "selftest", progress, override=False, **hashes_kw)
        checks["frozen_direction_mismatch_stops_before_nhanes"] = (
            r3.get("status") == "refused_d2r_frozen_direction_mismatch"
            and "stage_b_inputs_outcome_free" not in _phases(r3)
            and (r3.get("result") or {}).get("mortality_files_opened") is False)
        p3 = json.loads((root / "run_frozen_mismatch" / "protocol.json").read_text())
        checks["part_c_only_run_records_no_knhanes_read"] = bool(
            p3.get("knhanes_discovery_outcome_read_before_gates") is False
            and p3.get("nhanes_outcome_used_before_gates") is False
            and (p3.get("knhanes_source_scope_confirmation") or {}).get("required") is False)
        # Every Part B pair fails Stage A (stability threshold above 1). Part B alone must not open the mortality files.
        d2p_fail = copy.deepcopy(d2r.parameters)
        d2p_fail["stage_a"]["bootstrap"]["gate_median_min"] = 1.01
        r4 = run_analysis(SyntheticDiscoveryBackend(root / "fixtures_part_b_all_fail", **kw),
                          dataclasses.replace(d2r, parameters=d2p_fail), None, P, ("B",),
                          root / "run_part_b_all_gates_fail", "selftest", progress, override=False, **hashes_kw)
        res4 = r4.get("result") or {}
        pb4 = (res4.get("outcomes") or {}).get("part_b") or {}
        checks["part_b_all_gates_fail_keeps_mortality_closed"] = bool(
            r4.get("status") == "completed"
            and res4.get("mortality_files_opened") is False
            and "outcome_linkage_mortality" not in _phases(r4)
            and not any(g.get("all_passed") for g in (res4.get("part_b_gates") or {}).values())
            and pb4.get("status") == "not_run_stage_a_gates_failed" and pb4.get("family_size") == 4
            and sorted(pb4.get("holm_adjusted_p") or {}) == ["pair_2", "pair_3", "pair_4", "pair_5"]
            and all(v == 1.0 for v in (pb4.get("holm_adjusted_p") or {}).values())
            and all(e.get("status") == "not_run_stage_a_gates_failed" for e in (pb4.get("pairs") or {}).values()))
        for name in ("run_all_parts", "run_knhanes_replay_mismatch", "run_transport_gate_fails", "run_frozen_mismatch",
                     "run_part_b_all_gates_fail"):
            files = sorted(p.name for p in (root / name).iterdir())
            checks[f"{name}_outputs_only_protocol_aggregate_report"] = files == ["aggregate.json", "protocol.json",
                                                                                 "report.md"]
        progress("selftest_unit_tests")
        suite = unittest.defaultTestLoader.discover(str(HERE / "tests_f6x"), top_level_dir=str(HERE))
        with open(os.devnull, "w") as sink:
            outcome = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
        checks["unit_tests_passed"] = outcome.wasSuccessful()
        checks["unit_tests_run"] = outcome.testsRun
    finally:
        progress.close()
    ok = all(v is True or (isinstance(v, int) and not isinstance(v, bool) and v > 0) for v in checks.values())
    print(json.dumps({"selftest_passed": ok, "checks": checks,
                      "summary": summary_line(full, root / "run_all_parts")}, sort_keys=True))
    return 0 if ok else 1


# Execute
def execute(args) -> int:
    out = HERE / f"EXECUTE_ATTEMPT{args.attempt}"
    parts = args.parts
    if out.exists() or out.is_symlink():
        print(json.dumps({"status": "refused_output_folder_exists", "output": str(out),
                          "patient_level_output_emitted": False}))
        return 1
    if set(parts) & {"A", "D"} and not args.confirm_knhanes_source_scope:
        print(json.dumps({"status": "refused_knhanes_source_scope_not_confirmed", "parts": list(parts),
                          "note": "Parts A and D read KNHANES 2022 rows again to rebuild the frozen transforms. "
                                  "Confirm with the user that the KNHANES pledge covers this use, then pass "
                                  "--confirm-knhanes-source-scope.", "patient_level_output_emitted": False}))
        return 1
    missing = missing_public_files(parts)
    if missing:
        print(json.dumps({"status": "refused_public_files_missing", "parts": list(parts), "missing": missing,
                          "patient_level_output_emitted": False}, sort_keys=True))
        return 1
    from run_bran_multisource_retinal_features_v2 import LOCK, quiet
    from threadpoolctl import threadpool_limits
    from f6x_backend import DiscoveryBackend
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
                    d2r = FB.bind_d2r(PATHS.D2R_ATTEMPT3_DIR / "aggregate.json", PATHS.D2R_ATTEMPT3_DIR / "protocol.json",
                                      FP.D2R_ATTEMPT3_AGGREGATE_SHA256, FP.D2R_ATTEMPT3_FROZEN_SHA256)
                    knm = None
                    if set(parts) & {"A", "D"}:
                        knm = FB.bind_knm(PATHS.KNM_ATTEMPT1_DIR / "aggregate.json",
                                          PATHS.KNM_ATTEMPT1_DIR / "protocol.json",
                                          FP.KNM_ATTEMPT1_AGGREGATE_SHA256, FP.KNM_ATTEMPT1_PROTOCOL_SHA256)
                    backend = DiscoveryBackend(d2r.image_quality_mode, parts)
                    progress("import_modules")
                    backend.import_modules()
                    aggregate = run_analysis(backend, d2r, knm, FP.PARAMETERS, parts, out, "execute", progress,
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
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--parts", default="A,B,C,D", help="comma-separated subset of A, B, C and D")
    parser.add_argument("--confirm-knhanes-source-scope", action="store_true")
    parser.add_argument("--run-outcomes-even-if-gates-fail", action="store_true")
    args = parser.parse_args()
    try:
        args.parts = parse_parts(args.parts)
    except ValueError:
        parser.error("--parts must be a comma-separated subset of A, B, C and D")
    if args.execute:
        if args.attempt is None or not 1 <= args.attempt <= 99:
            parser.error("--execute needs --attempt N (1 to 99)")
        return execute(args)
    return selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())
