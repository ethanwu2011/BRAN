"""D12 SCAR case-episode source check and fresh inference with the frozen R7 model.

No model is fitted, no organ outcome is read, and no patient array is written.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import bran_mimic_selected_state_v3 as mimic_age
import bran_scar_candidate_d10 as candidate
import bran_scar_case_episode_d12 as kernel
import run_bran_mimic_broad_admission_m1 as m1
import run_bran_r7_clinical_s4 as s4
import run_bran_scar_m1_intersection_d11 as d11
import run_bran_scar_source_d10 as d10
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_SCAR_CASE_SOURCE_D12_ATTEMPT1"
SPEC = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-09-30/D12_SCAR_CASE_EPISODE_PROTOCOL.txt"
D11_PROTOCOL_SHA256 = "89014a7d1223d00e5cb3376ed9a38c4983ccb202a6293fb4c5455c8aab3c3f22"
D11_AGGREGATE_SHA256 = "77c9fc029a8519b52cf0138bf3241ba0479d67d94304d8c8ded8069561518999"
CODE = ("bran_scar_case_episode_d12.py", "test_bran_scar_case_episode_d12.py",
        "run_bran_scar_case_source_d12.py", "test_run_bran_scar_case_source_d12.py",
        "run_bran_scar_m1_intersection_d11.py", "bran_scar_candidate_d10.py",
        "run_bran_scar_source_d10.py", "run_bran_mimic_broad_admission_m1.py",
        "bran_mimic_landmark_source_v1.py", "bran_mimic_broad_snapshot_m1.py",
        "bran_mimic_landmark_join_v3.py", "bran_mimic_retrospective_membership_v2.py",
        "bran_mimic_selected_state_v3.py", "run_bran_r7_clinical_s4.py",
        "bran_broad_clinical_state_v1.py")
ERROR = "bran_scar_case_source_d12_closed_failure"
FLAGS = {"patient_level_output_emitted": False, "small_cells_emitted": False,
         "private_state_written": False, "model_fitted": False,
         "clustering_refitted": False, "organ_outcome_accessed": False,
         "clinical_effect_estimated": False, "regiscar_reconstructed": False,
         "reaction_onset_established": False}
PHASES = ("authentication", "case_source", "source_gate", "fresh_inference",
          "independent_replay", "completed")


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _progress(state: dict[str, object], phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    write_json(OUT / "progress.next.json", {"phase": phase, **FLAGS})
    os.replace(OUT / "progress.next.json", OUT / "progress.json")
    state["phase"] = phase


def _read(path: Path) -> dict:
    return d10._read(path)


def _lineage() -> tuple[dict, dict, dict, dict[str, int]]:
    require(d11.OUT.is_dir() and not d11.OUT.is_symlink()
            and {item.name for item in d11.OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", "completed.json", "audit.json"})
    require(sha(d11.OUT / "protocol.json") == D11_PROTOCOL_SHA256
            and sha(d11.OUT / "aggregate.json") == D11_AGGREGATE_SHA256)
    d11_binding = d11._binding()
    saved_protocol = _read(d11.OUT / "protocol.json")
    saved_aggregate = _read(d11.OUT / "aggregate.json")
    require(saved_protocol == d11._protocol(d11_binding))
    require(saved_aggregate == d11._aggregate(saved_aggregate["support"], D11_PROTOCOL_SHA256))
    require(_read(d11.OUT / "progress.json") == {"phase": "completed", **d11.FLAGS})
    require(_read(d11.OUT / "completed.json") == {
        "status": "completed_source_intersection_only",
        "protocol_sha256": D11_PROTOCOL_SHA256,
        "aggregate_sha256": D11_AGGREGATE_SHA256, **d11.FLAGS})
    require(_read(d11.OUT / "audit.json") == {
        "status": "independent_source_intersection_replay_passed",
        "protocol_sha256": D11_PROTOCOL_SHA256,
        "aggregate_sha256": D11_AGGREGATE_SHA256, **d11.FLAGS})
    d10_binding, dictionary, prior = d11._d10_receipt()
    selected = d11._selected(d11_binding)
    roles = {person: int(role) for person, role in
             zip(selected["person"].tolist(), selected["roles"].tolist())}
    require(len(roles) == len(selected["person"]))
    return d10_binding, dictionary, prior, roles


def _binding() -> dict:
    d10_binding, _dictionary, _prior, _roles = _lineage()
    full = m1.dependency_binding()
    saved_m1 = m1._read_json(m1.OUT / "protocol.json")
    require(m1._public(full) == saved_m1["dependency_binding"])
    s4_protocol = s4.old.read(s4.OUT / "protocol.json")
    require(s4_protocol["schema"] == "bran-r7-clinical-s4-protocol"
            and s4_protocol["frame"] == "R7_attempt1_fold0"
            and s4_protocol["binding"]["R7"]["fold"] == 0)
    r7 = s4_protocol["binding"]["R7"]
    return {"d10_protocol_sha256": d11.D10_PROTOCOL_SHA256,
            "d10_aggregate_sha256": d11.D10_AGGREGATE_SHA256,
            "d11_protocol_sha256": D11_PROTOCOL_SHA256,
            "d11_aggregate_sha256": D11_AGGREGATE_SHA256,
            "d11_audit_sha256": sha(d11.OUT / "audit.json"),
            "m1_source_binding": d10_binding,
            "m1_private_sha256": d11._binding()["m1_private_sha256"],
            "s4_protocol_sha256": sha(s4.OUT / "protocol.json"),
            "s4_r7_fold0_checkpoint_sha256": r7["checkpoint_sha256"],
            "s4_r7_transform_sha256": r7["binding"]["transform_sha256"],
            "spec_sha256": sha(SPEC),
            "code_sha256": {name: sha(ROOT / name) for name in CODE}}


def _candidate_projection(dictionary: dict, prior: dict) -> candidate.PrivateCandidates:
    book = candidate.bind_codebook(d10._dictionary_rows(), d10._definitions(dictionary))
    paths = d10._source_paths()
    admissions = m1._read_rows("admissions", ("subject_id", "hadm_id", "admittime"),
                               m1.LIMITS["admissions"])
    diagnoses = m1._read_rows("diagnoses", ("subject_id", "hadm_id", "icd_code", "icd_version"),
                              m1.LIMITS["diagnoses"])
    require(paths["admissions"] == Path(m1.SOURCE_INPUTS["admissions"])
            and paths["diagnoses"] == Path(m1.SOURCE_INPUTS["diagnoses"]))
    private = candidate.project_candidates(admissions, diagnoses, book)
    require(private.closed_support() == prior["support"])
    return private


def _case_projection(dictionary: dict, prior: dict, roles: dict[str, int]):
    private = _candidate_projection(dictionary, prior)
    wanted = set(private.category_by_admission)
    require(bool(wanted))
    full = m1.dependency_binding()
    saved = m1._read_json(m1.OUT / "protocol.json")
    require(m1._public(full) == saved["dependency_binding"])
    mapping = full["_mapping"]
    code_binding = m1.authenticate_code_binding("mimic", mapping)
    metadata = m1.source.predictor_metadata(
        m1._read_rows("patients", m1.source.PATIENT_COLUMNS, m1.LIMITS["patients"]),
        m1._read_rows("admissions", m1.source.ADMISSION_COLUMNS, m1.LIMITS["admissions"]))
    accumulator = m1.BroadSnapshotAccumulator(metadata)

    def case_lab_rows():
        for row in m1._read_rows("labs", m1.source.LAB_COLUMNS, m1.LIMITS["labs"]):
            if row["itemid"] not in code_binding.code_to_field:
                continue
            episode = m1.source_reader._event_numeric_key(row, "hadm_id")
            if episode in wanted:
                yield row

    for event in m1.source.available_events(case_lab_rows(), metadata, code_binding):
        require(event.event.episode_key in wanted)
        accumulator.add(event)
    snapshots = {item.episode: item for item in accumulator.private_snapshots()}
    require(set(snapshots) <= wanted)

    outcome_rows = []
    for row in m1._read_rows("admissions", m1.source.OUTCOME_COLUMNS,
                             m1.LIMITS["admissions"]):
        episode = m1.source_reader._numeric_key(row["hadm_id"])
        if episode in wanted:
            outcome_rows.append(row)
    require(len(outcome_rows) == len(wanted))
    salt = m1.SALT_PATH.read_bytes()
    require(len(salt) == 32)
    target_episodes = sorted(set(snapshots))
    targets = [(private.admission_to_person[episode], episode,
                m1._row_binding(salt, private.admission_to_person[episode], episode))
               for episode in target_episodes]
    outcomes = (m1.landmark_join._materialize_outcomes(outcome_rows, targets)
                if targets else {})
    admitted = m1.membership.prior._materialize_admissions(
        [{key: row[key] for key in ("subject_id", "hadm_id", "admittime", "dischtime")}
         for row in outcome_rows])
    facts = []
    for episode in sorted(wanted):
        person = private.admission_to_person[episode]
        require(episode in metadata.ages and episode in admitted
                and admitted[episode][0] == person)
        admit, discharge = admitted[episode][1:]
        if episode in snapshots:
            require(episode in outcomes)
            start, _status, end = outcomes[episode]
        else:
            start, end = math.nan, math.nan
        facts.append({"person": person, "episode": episode,
            "admission_epoch_minutes": start,
            "snapshot_observed": episode in snapshots,
            "known_minor_excluded": m1._age_is_known_minor(metadata.ages[episode]),
            "administratively_eligible": (admit is not None and discharge is not None
                and discharge >= admit),
            "landmark_end_minutes": end if math.isfinite(end) else math.nan})
    selected = kernel.select_case_episodes(private, facts, roles)
    return selected, snapshots, selected.closed_support()


def _supported_pairs(selection: kernel.PrivateCaseEpisodes, report: dict) -> tuple[tuple[str, str], ...]:
    names = [name for name in candidate.CATEGORIES
             if report["per_category_people_at_least_20"][name] is True
             and report["per_category_role2_people_at_least_20"][name] is True]
    return tuple(sorted({pair for name in names for pair in selection.by_category[name]}))


def _snapshot_pin(person: str, episode: str, snapshot) -> str:
    digest = hashlib.sha256()
    digest.update(person.encode("ascii") + b"\0" + episode.encode("ascii") + b"\0")
    for value in (snapshot.values, snapshot.observed, snapshot.specimen_minutes,
                  snapshot.available_minutes):
        digest.update(np.ascontiguousarray(value).tobytes())
    digest.update(repr(m1._age_triplet(snapshot.age)).encode("ascii"))
    digest.update(snapshot.age.kind.encode("ascii"))
    return digest.hexdigest()


def _infer(selection: kernel.PrivateCaseEpisodes, snapshots: dict,
           report: dict, checkpoint_binding: dict):
    pairs = _supported_pairs(selection, report)
    if not pairs:
        return None
    torch.set_num_threads(1)
    require(all(episode in snapshots and snapshots[episode].person == person
                and snapshots[episode].episode == episode
                for person, episode in pairs))
    rows = [snapshots[episode] for _person, episode in pairs]
    values = np.stack([row.values for row in rows]).astype(np.float64, copy=False)
    observed = np.stack([row.observed for row in rows]).astype(bool, copy=False)
    packed = {"age_triplet": np.asarray([m1._age_triplet(row.age) for row in rows], np.float64),
              "age_kind": np.asarray([m1.AGE_KINDS.index(row.age.kind) for row in rows], np.uint8)}
    typed = mimic_age._typed_age_arrays(packed)
    model, transform = s4.checkpoint("R7", checkpoint_binding)
    result = s4.bridge.infer(values, observed, **typed, model=model,
        transform=transform,
        expected_transform_sha256=checkpoint_binding["R7"]["binding"]["transform_sha256"],
        batch_size=256)
    state = result.state
    require(result.available.all() and state.shape == (len(pairs), 192)
            and state.dtype == np.float32 and np.isfinite(state).all())
    checkpoint_sha = checkpoint_binding["R7"]["checkpoint_sha256"]
    receipts = [{"person": person, "episode": episode,
                 "snapshot_sha256": _snapshot_pin(person, episode, snapshots[episode]),
                 "checkpoint_sha256": checkpoint_sha}
                for person, episode in pairs]
    scoped = kernel.PrivateCaseEpisodes(
        {name: tuple(pair for pair in selection.by_category[name] if pair in set(pairs))
         for name in selection.assessed_categories},
        selection.role_by_person, selection.assessed_categories)
    kernel.verify_fresh_state_bindings(scoped, receipts, receipts, checkpoint_sha)
    return pairs, state, receipts


def _protocol(binding: dict) -> dict:
    return {"schema": "bran-scar-case-source-d12-protocol-v1",
        "status": "frozen_before_case_source_rows", "binding": binding,
        "index": "hospital_admission_plus_1440_minutes",
        "selection": "earliest_eligible_code_positive_admission_per_person_per_category",
        "roles": "authenticated_M1_full_universe_original_MIMIC_hash_ranking",
        "state": "fresh_selected_admission_R7_fold0_only",
        "admitted_category_threshold": 20,
        "state_inference_gate": "category_and_role2_people_at_least_20",
        "categories": list(candidate.CATEGORIES), **FLAGS}


def _aggregate(report: dict, inferred: bool, protocol_sha256: str) -> dict:
    kernel.validate_support(report)
    require(type(inferred) is bool)
    expected = any(report["per_category_people_at_least_20"][name] is True
                   and report["per_category_role2_people_at_least_20"][name] is True
                   for name in candidate.CATEGORIES)
    require(inferred is expected)
    return {"schema": "bran-scar-case-source-d12-aggregate-v1",
            "protocol_sha256": protocol_sha256, "support": report,
            "fresh_state_inferred_for_supported_categories": inferred,
            "exact_private_inference_replay": inferred,
            **FLAGS}


def _source_and_state(dictionary: dict, prior: dict, roles: dict[str, int],
                      checkpoint_binding: dict | None):
    selection, snapshots, report = _case_projection(dictionary, prior, roles)
    if not _supported_pairs(selection, report):
        return report, None
    require(checkpoint_binding is not None)
    return report, _infer(selection, snapshots, report, checkpoint_binding)


def run(state: dict[str, object]) -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    binding = _binding()
    frozen = _protocol(binding)
    _source, dictionary, prior, roles = _lineage()
    OUT.mkdir(mode=0o700)
    state["owned"] = True
    write_json(OUT / "protocol.json", frozen)
    _progress(state, "case_source")
    selection, snapshots, report = _case_projection(dictionary, prior, roles)
    _progress(state, "source_gate")
    supported = bool(_supported_pairs(selection, report))
    checkpoint_binding = None
    if supported:
        s4.authenticate()
        checkpoint_binding = s4.bindings()
        require(s4.old.read(s4.OUT / "protocol.json") == s4.protocol(checkpoint_binding))
        _progress(state, "fresh_inference")
        first = _infer(selection, snapshots, report, checkpoint_binding)
        require(first is not None)
    require(_binding() == binding)
    _progress(state, "independent_replay")
    second_report, second = _source_and_state(dictionary, prior, roles, checkpoint_binding)
    require(second_report == report)
    if supported:
        require(second is not None and first[0] == second[0]
                and np.array_equal(first[1], second[1]) and first[2] == second[2])
    else:
        require(second is None)
    require(_binding() == binding and frozen == _protocol(binding))
    aggregate = _aggregate(report, supported, sha(OUT / "protocol.json"))
    write_json(OUT / "aggregate.json", aggregate)
    _progress(state, "completed")
    terminal = {"status": "completed_case_source_and_fresh_state_only",
                "protocol_sha256": sha(OUT / "protocol.json"),
                "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "completed.json", terminal)
    return terminal


def audit(state: dict[str, object]) -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {item.name for item in OUT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", "completed.json"})
    binding = _binding()
    protocol, aggregate = _read(OUT / "protocol.json"), _read(OUT / "aggregate.json")
    require(protocol == _protocol(binding)
            and _read(OUT / "progress.json") == {"phase": "completed", **FLAGS})
    require(aggregate == _aggregate(aggregate["support"],
        aggregate["fresh_state_inferred_for_supported_categories"], sha(OUT / "protocol.json")))
    require(_read(OUT / "completed.json") == {
        "status": "completed_case_source_and_fresh_state_only",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    state["audit_preflight"] = True
    _source, dictionary, prior, roles = _lineage()
    checkpoint_binding = None
    if aggregate["fresh_state_inferred_for_supported_categories"]:
        s4.authenticate()
        checkpoint_binding = s4.bindings()
    report, replay = _source_and_state(dictionary, prior, roles, checkpoint_binding)
    require(report == aggregate["support"]
            and (replay is not None) == aggregate["fresh_state_inferred_for_supported_categories"]
            and _binding() == binding)
    receipt = {"status": "independent_case_source_replay_passed",
               "protocol_sha256": sha(OUT / "protocol.json"),
               "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}
    write_json(OUT / "audit.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    state = {"owned": False, "locked": False, "audit_preflight": False,
             "phase": "authentication"}
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state["locked"] = True
                with threadpool_limits(limits=2):
                    result = run(state) if args.run else audit(state)
        except kernel.RoleCoverageFailure:
            result = {"status": "closed_role_coverage_failure", **FLAGS}
            if state["owned"] and OUT.is_dir() and not (OUT / "completed.json").exists():
                write_json(OUT / "failure.json", result)
            elif (args.audit and state["locked"] and state["audit_preflight"]
                  and OUT.is_dir() and not (OUT / "audit.json").exists()
                  and not (OUT / "audit_failure.json").exists()):
                write_json(OUT / "audit_failure.json", result)
        except BaseException:
            result = {"status": "technical_failure", "error": ERROR,
                      "phase": state["phase"], **FLAGS}
            if state["owned"] and OUT.is_dir() and not (OUT / "completed.json").exists():
                write_json(OUT / "failure.json", result)
            elif (args.audit and state["locked"] and state["audit_preflight"]
                  and OUT.is_dir() and not (OUT / "audit.json").exists()
                  and not (OUT / "audit_failure.json").exists()):
                write_json(OUT / "audit_failure.json", result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in {"completed_case_source_and_fresh_state_only",
                                      "independent_case_source_replay_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
