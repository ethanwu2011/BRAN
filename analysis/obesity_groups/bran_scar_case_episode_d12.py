"""Episode selection for the fixed retrospective SCAR code candidates (D12).

The caller must replay M1 snapshot and landmark rules for every code-positive admission.
This module never loads a checkpoint, patient file, outcome, or state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import re

import bran_clinical_discovery_landmark_v3 as discovery
import bran_scar_candidate_d10 as d10


ERROR = "bran_scar_case_episode_d12_contract_failed"
ROLE_COVERAGE_ERROR = "bran_scar_case_episode_d12_role_coverage_failed"
EPISODE_FIELDS = frozenset({"person", "episode", "admission_epoch_minutes",
    "snapshot_observed", "known_minor_excluded", "administratively_eligible",
    "landmark_end_minutes"})
STATE_FIELDS = frozenset({"person", "episode", "snapshot_sha256", "checkpoint_sha256"})
MIN_CELL = 20


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


class RoleCoverageFailure(ValueError):
    def __init__(self) -> None:
        super().__init__(ROLE_COVERAGE_ERROR)


def _hex(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _key(value: object) -> str:
    require(type(value) is str and 0 < len(value) <= 64 and value.isascii()
            and value.isdecimal() and (value == "0" or value[0] != "0"))
    return value


def _episode_fact(value: object) -> dict[str, object]:
    require(isinstance(value, Mapping) and set(value) == EPISODE_FIELDS)
    row = dict(value)
    _key(row["person"])
    _key(row["episode"])
    for name in ("snapshot_observed", "known_minor_excluded", "administratively_eligible"):
        require(type(row[name]) is bool)
    for name in ("admission_epoch_minutes", "landmark_end_minutes"):
        require(type(row[name]) in (int, float) and not isinstance(row[name], bool))
    require(math.isfinite(row["admission_epoch_minutes"])
            or (not row["snapshot_observed"] and math.isnan(row["admission_epoch_minutes"])))
    require(math.isnan(row["landmark_end_minutes"])
            or (math.isfinite(row["landmark_end_minutes"])
                and row["landmark_end_minutes"] >= 0))
    return row


@dataclass(frozen=True, repr=False)
class PrivateCaseEpisodes:
    by_category: dict[str, tuple[tuple[str, str], ...]]
    role_by_person: dict[str, int]
    assessed_categories: frozenset[str]

    def __repr__(self) -> str:
        return "<PrivateScarCaseEpisodes>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)

    def distinct_pairs(self) -> frozenset[tuple[str, str]]:
        return frozenset(pair for rows in self.by_category.values() for pair in rows)

    def closed_support(self) -> dict[str, object]:
        report = {"schema": "bran-scar-case-episode-d12-support-v1",
            "status": "retrospective_code_positive_episode_selection_only",
            "assessed_categories": sorted(self.assessed_categories),
            "per_category_people_at_least_20": {
                category: (len(self.by_category[category]) >= MIN_CELL
                    if category in self.assessed_categories else None)
                for category in d10.CATEGORIES},
            "per_category_role2_people_at_least_20": {
                category: (sum(self.role_by_person[person] == 2
                    for person, _episode in self.by_category[category]) >= MIN_CELL
                    if category in self.assessed_categories else None)
                for category in d10.CATEGORIES},
            "patient_level_output_emitted": False,
            "reaction_onset_established": False,
            "regiscar_reconstructed": False,
            "state_inferred": False}
        validate_support(report)
        return report


def validate_support(value: object) -> None:
    require(type(value) is dict and set(value) == {"schema", "status", "assessed_categories",
        "per_category_people_at_least_20", "per_category_role2_people_at_least_20",
        "patient_level_output_emitted", "reaction_onset_established",
        "regiscar_reconstructed", "state_inferred"})
    require(value["schema"] == "bran-scar-case-episode-d12-support-v1"
            and value["status"] == "retrospective_code_positive_episode_selection_only")
    assessed = value["assessed_categories"]
    require(type(assessed) is list and assessed == sorted(set(assessed))
            and set(assessed) <= set(d10.CATEGORIES))
    for name in ("per_category_people_at_least_20", "per_category_role2_people_at_least_20"):
        support = value[name]
        require(type(support) is dict and set(support) == set(d10.CATEGORIES))
        require(all(type(support[category]) is bool if category in assessed
                    else support[category] is None for category in d10.CATEGORIES))
    require(all(value[name] is False for name in ("patient_level_output_emitted",
        "reaction_onset_established", "regiscar_reconstructed", "state_inferred")))


def select_case_episodes(candidates: d10.PrivateCandidates,
                         episode_facts: Iterable[Mapping[str, object]],
                         authenticated_m1_roles: Mapping[str, int]) -> PrivateCaseEpisodes:
    """Choose the earliest eligible code-positive admission per category and person.

    A person keeps one verified M1 role across all categories. Different
    selected admissions remain distinct even when they belong to one person.
    """
    require(type(candidates) is d10.PrivateCandidates)
    require(type(candidates.assessed_categories) is frozenset
            and candidates.assessed_categories <= set(d10.CATEGORIES)
            and set(candidates.category_by_admission) <= set(candidates.admission_to_person)
            and all(bool(labels) and labels <= candidates.assessed_categories
                    for labels in candidates.category_by_admission.values()))
    require(isinstance(authenticated_m1_roles, Mapping))
    legacy = dict(authenticated_m1_roles)
    require(all(_key(person) == person and type(role) is int and role in (0, 1, 2)
                for person, role in legacy.items()))
    require(bool(legacy))
    roles = {person: int(role) for person, role in
             discovery._person_roles(set(legacy)).items()}
    require(roles == legacy)
    facts: dict[str, dict[str, object]] = {}
    for item in episode_facts:
        row = _episode_fact(item)
        episode = row["episode"]
        require(episode not in facts
                and candidates.admission_to_person.get(episode) == row["person"])
        facts[episode] = row
    require(set(facts) == set(candidates.category_by_admission))
    chosen: dict[str, dict[str, tuple[tuple[float, str], tuple[str, str]]]] = {
        category: {} for category in candidates.assessed_categories}
    for episode, row in facts.items():
        eligible = (row["snapshot_observed"] and not row["known_minor_excluded"]
                    and row["administratively_eligible"]
                    and row["landmark_end_minutes"] > 1440.0)
        if not eligible:
            continue
        person = row["person"]
        for category in candidates.category_by_admission.get(episode, frozenset()):
            require(category in candidates.assessed_categories)
            rank = (float(row["admission_epoch_minutes"]), episode)
            prior = chosen[category].get(person)
            if prior is None or rank < prior[0]:
                chosen[category][person] = (rank, (person, episode))
    for entries in chosen.values():
        if any(person not in roles for person in entries):
            raise RoleCoverageFailure() from None
    by_category = {category: tuple(chosen[category][person][1]
                   for person in sorted(chosen[category]))
                   for category in candidates.assessed_categories}
    result = PrivateCaseEpisodes(by_category, roles, candidates.assessed_categories)
    return result


def verify_fresh_state_bindings(selection: PrivateCaseEpisodes,
                                snapshot_receipts: Iterable[Mapping[str, object]],
                                inference_receipts: Iterable[Mapping[str, object]],
                                frozen_checkpoint_sha256: str) -> None:
    """Require one same-episode fold-0 inference record for every snapshot.

    These records are private. Their hashes must never enter an aggregate output.
    The runner must independently prove that the snapshot came from pre-24-hour
    observed fields and that inference used the pinned frozen R7 checkpoint.
    """
    require(type(selection) is PrivateCaseEpisodes and _hex(frozen_checkpoint_sha256))
    wanted = selection.distinct_pairs()
    def materialize(rows):
        found = {}
        for item in rows:
            require(isinstance(item, Mapping) and set(item) == STATE_FIELDS)
            person, episode = _key(item["person"]), _key(item["episode"])
            pair = (person, episode)
            require(pair in wanted and pair not in found
                    and _hex(item["snapshot_sha256"])
                    and _hex(item["checkpoint_sha256"])
                    and item["checkpoint_sha256"] == frozen_checkpoint_sha256)
            found[pair] = item["snapshot_sha256"]
        require(set(found) == wanted)
        return found
    require(materialize(snapshot_receipts) == materialize(inference_receipts))


__all__ = ["ERROR", "ROLE_COVERAGE_ERROR", "RoleCoverageFailure",
           "EPISODE_FIELDS", "STATE_FIELDS", "PrivateCaseEpisodes",
           "select_case_episodes", "verify_fresh_state_bindings", "validate_support"]
