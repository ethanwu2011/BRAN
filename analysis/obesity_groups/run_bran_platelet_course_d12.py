"""Runner for the D12 platelet effect analysis, with a separate full replay.

No patient-level object is written.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import bran_platelet_course_d12 as kernel
import run_bran_platelet_course_d11_preflight as d11
import run_bran_r7_clinical_s4 as s4
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_PLATELET_COURSE_D12_ATTEMPT1"
ERROR = "bran_platelet_course_d12_closed_failure"
SCHEMA = "bran-platelet-course-d12-execution-v1"
D11_PROTOCOL_PIN = "af4b2a9c5db18a728419484c1d64526c4b7fb9aa6a7b7d44a82c539b495b01b1"
D11_AGGREGATE_PIN = "3fd197b0c9d2722b65f01b73d5cbb6c863fc96fcbd3ddf89f3ec0efe38026acd"
CODE = ("bran_platelet_course_d12.py", "test_bran_platelet_course_d12.py",
        "run_bran_platelet_course_d12.py", "test_run_bran_platelet_course_d12.py",
        "BRAN_CLINICAL_DISCOVERY_2026-09-30/D12_PLATELET_CLINICAL_PROPOSAL.txt")
FLAGS = {"patient_level_output_emitted": False, "private_state_output_emitted": False,
         "encoder_fitted": False, "treatment_effect_claim": False,
         "independent_replication_claim": False}
PHASES = ("binding", "source_projection", "state_replay", "readout",
          "pending_independent_replay", "full_independent_replay", "completed")
SUMMARY_DAYS = (2, 3, 5, 6)
SUMMARY_GROUPS = ("overall", "role0", "role1", "role2")


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _closed(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    result = json.loads(path.read_text(encoding="utf-8"))
    require(type(result) is dict)
    return result


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _progress(out, phase):
    require(phase in PHASES)
    temporary = out / "progress.next.json"
    require(not temporary.exists() and not temporary.is_symlink())
    _write(temporary, {"phase": phase, **FLAGS})
    os.replace(temporary, out / "progress.json")


def _d11_receipt():
    require(d11.OUT.is_dir() and not d11.OUT.is_symlink()
            and {p.name for p in d11.OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", "completed.json"})
    require(sha(d11.OUT / "protocol.json") == D11_PROTOCOL_PIN
            and sha(d11.OUT / "aggregate.json") == D11_AGGREGATE_PIN)
    source_binding = d11.bindings()
    require(_closed(d11.OUT / "protocol.json") == d11.protocol(source_binding))
    aggregate = _closed(d11.OUT / "aggregate.json")
    d11.validate_aggregate(aggregate)
    require(aggregate["support"]["status"] == "released"
            and aggregate["support"]["all_roles_complete"] is True
            and all(aggregate["support"]["baseline_eligible"][name] is True
                    and aggregate["support"]["complete_primary"][name] is True
                    for name in d11.ROLE_NAMES))
    progress = _closed(d11.OUT / "progress.json")
    d11.validate_progress(progress)
    require(progress["phase"] == "terminal")
    require(_closed(d11.OUT / "completed.json") == {
        "status": "authenticated_completed", "protocol_sha256": D11_PROTOCOL_PIN,
        "aggregate_sha256": D11_AGGREGATE_PIN,
        "patient_level_output_emitted": False})
    return {"protocol_sha256": D11_PROTOCOL_PIN,
            "aggregate_sha256": D11_AGGREGATE_PIN,
            "completed_sha256": sha(d11.OUT / "completed.json"),
            "source_binding": source_binding, "support": aggregate["support"]}


def _s4_receipt(d11_receipt):
    aggregate, terminal = s4.authenticate()
    bound = s4.bindings()
    require(bound["sources"]["mimic"]["source"] ==
            d11_receipt["source_binding"]["m1_source"]
            and terminal["status"] == "authenticated_completed"
            and aggregate["private_state_sha256"] == sha(s4.PRIVATE / "state.npz"))
    return {"protocol_sha256": sha(s4.OUT / "protocol.json"),
            "aggregate_sha256": sha(s4.OUT / "aggregate.json"),
            "completed_sha256": sha(s4.OUT / "completed.json"),
            "private_state_sha256": aggregate["private_state_sha256"],
            "binding": bound}


def binding():
    source = _d11_receipt()
    return {"d11": source, "s4": _s4_receipt(source),
            "code_sha256": {name: sha(ROOT / name) for name in CODE}}


def protocol(receipts):
    return {"schema": "bran-platelet-course-d12-protocol-v1",
            "status": "frozen_before_source_rows_state_replay_and_effect",
            "binding": receipts, "source": "M1_original_selected_person_admission_roles",
            "state": "S4_R7_attempt1_fold0_exact_MIMIC_slice",
            "target": "D11_last_day5_day6_mean_minus_last_day2_day3_mean",
            "clinical_design": "D12_code_only_primary_baseline_age_timing_secondary_fullraw49",
            "source_summary": "role_counts_floor20_and_day2_3_5_6_last_specimen_earliest_qualified_store_mean_relative_minutes",
            "execution_scope": "prespecified_clinical_association_with_independent_replay",
            **FLAGS}


def _state_for_m1(cohort, receipts):
    """Verify M1 order in S1 and reproduce the archived R7 MIMIC slice."""
    bound = receipts["s4"]["binding"]
    frame = s4.old.load_frame(bound["sources"])
    n = len(cohort["person"])
    require(n > 0 and len(frame["state"]) > n
            and np.array_equal(frame["source"][:n], np.zeros(n, np.uint8))
            and np.array_equal(frame["source"][n:],
                               np.ones(len(frame["state"])-n, np.uint8))
            and np.array_equal(frame["values"][:n], cohort["values"], equal_nan=True)
            and np.array_equal(frame["observed"][:n], cohort["observed"])
            and np.array_equal(frame["roles"][:n], cohort["roles"])
            and np.array_equal(frame["membership"][:n], cohort["membership"]))
    ages = s4.old.inputs._mimic_age(cohort)
    for name, values in ages.items():
        require(np.array_equal(frame[name][:n], values, equal_nan=True))
    path = s4.PRIVATE / "state.npz"
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_mode & 0o777 == 0o600
            and sha(path) == receipts["s4"]["private_state_sha256"])
    with np.load(path, allow_pickle=False) as packed:
        require(packed.files == ["state"])
        state = np.array(packed["state"][:n], copy=True)
    require(sha(path) == receipts["s4"]["private_state_sha256"]
            and state.shape == (n, 192) and state.dtype == np.float32)
    model, transform = s4.checkpoint("R7", bound)
    fresh = s4.bridge.infer(cohort["values"], cohort["observed"], **ages,
        model=model, transform=transform,
        expected_transform_sha256=bound["R7"]["binding"]["transform_sha256"],
        batch_size=256)
    require(fresh.available.all() and np.array_equal(state, fresh.state))
    return state, ages


def _target_projection(cohort, receipts):
    """Reconstruct the D11 selected case and four named original-unit days."""
    source = receipts["d11"]["source_binding"]
    meta = d11.admission_metadata(cohort, d11.m1._read_rows(
        "admissions", d11.m1.source.OUTCOME_COLUMNS, d11.m1.LIMITS["admissions"]))
    selected = d11.eligible_baselines(cohort, meta)
    mapping = d11.m1.parent.mapping()
    require(d11.m1._json_digest(sorted(mapping.items())) == source["mapping_sha256"])
    events = d11.scan(d11.m1._read_rows(
        "labs", d11.m1.source.LAB_COLUMNS, d11.m1.LIMITS["labs"]),
        selected, mapping)
    support = d11.support_panel(*d11.private_support(cohort, selected, events))
    require(support == receipts["d11"]["support"]
            and support["status"] == "released"
            and support["all_roles_complete"] is True)
    order = sorted(selected, key=lambda ep: selected[ep][0])
    indices = np.asarray([selected[ep][0] for ep in order], dtype=np.int64)
    require(len(indices) > 0 and np.all(np.diff(indices) > 0))
    courses = []
    timelines = []
    available = np.full((len(order), len(SUMMARY_DAYS)), np.nan)
    for j, ep in enumerate(order):
        _, _, _, end, baseline = selected[ep]
        timeline = d11.l09.summarize(baseline, end, events[ep])
        timelines.append(timeline)
        courses.append(d11.d11.derive(timeline))
        for k, day_number in enumerate(SUMMARY_DAYS):
            day = timeline.days[day_number-2]
            if day.status != "observed":
                continue
            candidates = [stored for value, specimen, stored in events[ep]
                          if specimen == day.last_specimen_minutes and value == day.last
                          and stored <= min(day_number*1440, end)]
            require(bool(candidates))
            available[j, k] = min(candidates)
    complete = np.asarray([course.primary_observed for course in courses], dtype=bool)
    return indices, complete, courses, timelines, available


def _source_summary(roles, complete, timelines, available):
    """Fixed-schema counts and mean relative minutes from the existing projection."""
    n = len(roles)
    require(type(roles) is np.ndarray and roles.shape == (n,)
            and roles.dtype == np.uint8 and np.isin(roles, (0, 1, 2)).all()
            and type(complete) is np.ndarray and complete.shape == (n,)
            and complete.dtype == bool and len(timelines) == n
            and type(available) is np.ndarray and available.shape == (n, 4)
            and available.dtype.kind == "f")
    role_base = np.bincount(roles, minlength=3)
    role_complete = np.bincount(roles[complete], minlength=3)
    complement = role_base-role_complete
    cells = np.concatenate((role_base, role_complete, complement))
    if np.any((cells > 0) & (cells < 20)) or np.any(role_complete < 20):
        return {"status": "suppressed_small_cell_or_complement",
                "baseline_eligible_floor20": None,
                "complete_primary_floor20": None,
                "required_day_means_minutes": None}
    floor = lambda value: int(value//20*20)
    counts = []
    for group in (np.ones(n, bool), *(roles == role for role in range(3))):
        counts.append((floor(int(group.sum())), floor(int((group & complete).sum()))))
    base_report = {name: counts[j][0] for j, name in enumerate(SUMMARY_GROUPS)}
    complete_report = {name: counts[j][1] for j, name in enumerate(SUMMARY_GROUPS)}
    days = {}
    for k, day_number in enumerate(SUMMARY_DAYS):
        specimen = np.full(n, np.nan)
        for j, timeline in enumerate(timelines):
            require(type(timeline) is d11.l09.PlateletTimeline)
            if complete[j]:
                day = timeline.days[day_number-2]
                require(day.status == "observed" and day.last_specimen_minutes is not None)
                specimen[j] = day.last_specimen_minutes
        require(np.isfinite(specimen[complete]).all()
                and np.isfinite(available[complete, k]).all()
                and np.all(specimen[complete] <= available[complete, k])
                and np.all(available[complete, k] <= day_number*1440))
        reported = {}
        for name, group in zip(SUMMARY_GROUPS,
                               (np.ones(n, bool), *(roles == role for role in range(3)))):
            selected = group & complete
            require(int(selected.sum()) >= 20)
            reported[name] = {
                "last_specimen_mean_minutes": float(np.mean(specimen[selected])),
                "last_available_mean_minutes": float(np.mean(available[selected, k]))}
        days[f"day{day_number}"] = reported
    result = {"status": "released", "baseline_eligible_floor20": base_report,
              "complete_primary_floor20": complete_report,
              "required_day_means_minutes": days}
    _validate_source_summary(result)
    return result


def _validate_source_summary(summary):
    require(type(summary) is dict and set(summary) ==
            {"status", "baseline_eligible_floor20", "complete_primary_floor20",
             "required_day_means_minutes"})
    if summary["status"] == "suppressed_small_cell_or_complement":
        require(all(summary[name] is None for name in
            ("baseline_eligible_floor20", "complete_primary_floor20",
             "required_day_means_minutes")))
        return
    require(summary["status"] == "released")
    for name in ("baseline_eligible_floor20", "complete_primary_floor20"):
        report = summary[name]
        require(type(report) is dict and set(report) == set(SUMMARY_GROUPS)
                and all(type(value) is int and value >= 20 and value % 20 == 0
                        for value in report.values()))
    require(all(summary["complete_primary_floor20"][name] <=
                summary["baseline_eligible_floor20"][name] for name in SUMMARY_GROUPS))
    require(all(summary["complete_primary_floor20"][f"role{role}"] >= floor
                for role, floor in enumerate(d11.ROLE_FLOORS)))
    for name in ("baseline_eligible_floor20", "complete_primary_floor20"):
        group = summary[name]
        subtotal = sum(group[f"role{role}"] for role in range(3))
        require(subtotal <= group["overall"] <= subtotal+40)
    days = summary["required_day_means_minutes"]
    require(type(days) is dict and set(days) == {f"day{day}" for day in SUMMARY_DAYS})
    for day_number in SUMMARY_DAYS:
        day = days[f"day{day_number}"]
        require(type(day) is dict and set(day) == set(SUMMARY_GROUPS))
        for group in day.values():
            require(type(group) is dict and set(group) ==
                    {"last_specimen_mean_minutes", "last_available_mean_minutes"})
            specimen = group["last_specimen_mean_minutes"]
            available = group["last_available_mean_minutes"]
            require(type(specimen) is float and type(available) is float
                    and np.isfinite(specimen) and np.isfinite(available)
                    and (day_number-1)*1440 < specimen <= available <= day_number*1440)


def _compute(receipts, progress=None):
    source = receipts["d11"]["source_binding"]
    cohort = d11.load_cohort(source)
    if progress is not None:
        progress("source_projection")
    indices, complete, courses, timelines, availability = _target_projection(cohort, receipts)
    source_summary = _source_summary(cohort["roles"][indices], complete,
                                     timelines, availability)
    if progress is not None:
        progress("state_replay")
    state, ages = _state_for_m1(cohort, receipts)
    roles = cohort["roles"][indices]
    role0_target = np.full(len(indices), np.nan)
    for j, course in enumerate(courses):
        if roles[j] == 0 and complete[j]:
            role0_target[j] = course.late_minus_early
    if progress is not None:
        progress("readout")
    prepared = kernel.prepare(cohort["values"][indices], cohort["observed"][indices],
        *(ages[name][indices] for name in
          ("age_value", "age_lower", "age_upper", "age_kind")),
        state[indices], roles, cohort["specimen_minutes"][indices, kernel.PLATELET],
        cohort["available_minutes"][indices, kernel.PLATELET], complete, role0_target)
    target = np.full(len(indices), np.nan)
    early = np.full(len(indices), np.nan)
    late = np.full(len(indices), np.nan)
    if prepared.status == "supported":
        for j, course in enumerate(courses):
            if roles[j] == 2 and complete[j]:
                target[j] = course.late_minus_early
                early[j] = course.early_mean
                late[j] = course.late_mean
    result = kernel.analyze(prepared, target, early, late)
    kernel.validate_report(result)
    require(binding() == receipts)
    return result, source_summary


def _aggregate(protocol_path, result, source_summary):
    kernel.validate_report(result)
    _validate_source_summary(source_summary)
    return {"schema": SCHEMA,
            "status": "readout_supported" if result["status"] == "supported"
                      else "readout_unsupported",
            "protocol_sha256": sha(protocol_path), "result": result,
            "source_summary": source_summary, **FLAGS}


def _validate_aggregate(value, protocol_path):
    require(type(value) is dict and set(value) ==
            {"schema", "status", "protocol_sha256", "result", "source_summary", *FLAGS})
    require(value == _aggregate(protocol_path, value["result"], value["source_summary"]))


def _run_locked(out, owner):
    require(not out.exists() and not out.is_symlink())
    receipts = binding()
    frozen = protocol(receipts)
    out.mkdir(mode=0o700)
    owner["owned"] = True
    _progress(out, "binding")
    _write(out / "protocol.json", frozen)
    require(protocol(binding()) == frozen)
    result, source_summary = _compute(receipts, progress=lambda name: _progress(out, name))
    require(protocol(binding()) == frozen)
    _progress(out, "pending_independent_replay")
    aggregate = _aggregate(out / "protocol.json", result, source_summary)
    _validate_aggregate(aggregate, out / "protocol.json")
    _write(out / "aggregate.json", aggregate)
    _write(out / "pending.json", {"status": "pending_independent_replay",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"), **FLAGS})
    return {"status": "pending_independent_replay", **FLAGS}


def _audit_locked(out, owner):
    require(out.is_dir() and not out.is_symlink())
    pending_names = {"protocol.json", "aggregate.json", "pending.json", "progress.json"}
    completed_names = pending_names | {"audit.json", "completed.json"}
    names = {p.name for p in out.iterdir()}
    if names == completed_names:
        _authenticate_completed(out)
        return {"status": "independent_replay_passed", **FLAGS}
    require(names == pending_names)
    owner["audit_started"] = True
    frozen = _closed(out / "protocol.json")
    receipts = binding()
    require(frozen == protocol(receipts))
    aggregate = _closed(out / "aggregate.json")
    _validate_aggregate(aggregate, out / "protocol.json")
    require(_closed(out / "pending.json") == {"status": "pending_independent_replay",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"), **FLAGS})
    _progress(out, "full_independent_replay")
    replay, replay_summary = _compute(receipts)
    require(aggregate == _aggregate(out / "protocol.json", replay, replay_summary)
            and frozen == protocol(binding()))
    _write(out / "audit.json", {
        "status": "independent_source_state_readout_bootstrap_replay_passed",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"), **FLAGS})
    _progress(out, "completed")
    _write(out / "completed.json", {"status": "authenticated_completed",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"),
        "audit_sha256": sha(out / "audit.json"), **FLAGS})
    _authenticate_completed(out)
    return {"status": "independent_replay_passed", **FLAGS}


def _authenticate_completed(out):
    require(out.is_dir() and not out.is_symlink()
            and {p.name for p in out.iterdir()} ==
            {"protocol.json", "aggregate.json", "pending.json", "progress.json",
             "audit.json", "completed.json"})
    frozen = _closed(out / "protocol.json")
    require(frozen == protocol(binding()))
    aggregate = _closed(out / "aggregate.json")
    _validate_aggregate(aggregate, out / "protocol.json")
    require(_closed(out / "pending.json") == {"status": "pending_independent_replay",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"), **FLAGS})
    require(_closed(out / "audit.json") == {
        "status": "independent_source_state_readout_bootstrap_replay_passed",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"), **FLAGS})
    require(_closed(out / "progress.json") == {"phase": "completed", **FLAGS})
    require(_closed(out / "completed.json") == {"status": "authenticated_completed",
        "protocol_sha256": sha(out / "protocol.json"),
        "aggregate_sha256": sha(out / "aggregate.json"),
        "audit_sha256": sha(out / "audit.json"), **FLAGS})


def run(root=ROOT, *, audit_mode=False):
    out = root / OUT.name
    owner = {"owned": False, "audit_started": False}
    try:
        with quiet():
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                torch.set_num_threads(1)
                with threadpool_limits(limits=2):
                    if audit_mode:
                        return _audit_locked(out, owner)
                    return _run_locked(out, owner)
    except BaseException:
        if owner["owned"] and out.is_dir() and not (out / "completed.json").exists():
            try:
                _write(out / "failure.json", {"status": "technical_failure",
                    "error": ERROR, **FLAGS})
            except Exception:
                pass
        if owner["audit_started"] and out.is_dir():
            try:
                if (out / "completed.json").is_file():
                    os.replace(out / "completed.json", out / "rejected_completed.json")
                _write(out / "audit_failure.json", {"status": "independent_replay_failed",
                    "error": ERROR, **FLAGS})
            except Exception:
                pass
        return {"status": "closed_failure_or_busy", **FLAGS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    result = run(audit_mode=args.audit)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in ("pending_independent_replay",
                                     "independent_replay_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
