"""D11 support flags for D10 SCAR code candidates in MIMIC admissions selected for M1.

support takes the D10 candidates and one selected admission per person with its fold
role, and reports whether at least 20 people have any candidate code, each category or
more than one category, overall and in role 2. Candidates are diagnosis codes only and
have not been adjudicated.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

import bran_scar_candidate_d10 as d10


ERROR = "bran_scar_m1_intersection_d11_contract_failed"
SCHEMA = "bran-scar-m1-intersection-d11-support-v1"


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def selected_frame(value: object) -> dict[str, np.ndarray]:
    require(isinstance(value, Mapping) and set(value) == {"person", "episode", "roles"})
    n = len(value["person"])
    require(n > 0)
    for key in ("person", "episode"):
        array = value[key]
        require(type(array) is np.ndarray and array.dtype == np.dtype("U64")
                and array.shape == (n,) and all(type(item) is str and item for item in array.tolist())
                and len(set(array.tolist())) == n)
    roles = value["roles"]
    require(type(roles) is np.ndarray and roles.dtype == np.uint8 and roles.shape == (n,)
            and np.isin(roles, (0, 1, 2)).all())
    return {key: value[key] for key in ("person", "episode", "roles")}


def support(candidates: d10.PrivateCandidates, selected: object) -> dict[str, object]:
    require(type(candidates) is d10.PrivateCandidates)
    frame = selected_frame(selected)
    selected_people = frame["person"].tolist()
    selected_episodes = frame["episode"].tolist()
    roles = frame["roles"].tolist()
    for person, episode in zip(selected_people, selected_episodes):
        require(candidates.admission_to_person.get(episode) == person)
    assessed = candidates.assessed_categories
    require(type(assessed) is frozenset and assessed <= set(d10.CATEGORIES))
    labels = [candidates.category_by_admission.get(episode, frozenset())
              for episode in selected_episodes]
    any_label = [bool(item) for item in labels]
    multiple = [len(item) > 1 for item in labels]
    report = {
        "schema": SCHEMA,
        "status": "selected_admission_code_candidates_not_adjudicated",
        "assessed_categories": sorted(assessed),
        "selected_m1_people_at_least_20": len(selected_people) >= 20,
        "selected_any_candidate_people_at_least_20": sum(any_label) >= 20,
        "selected_role2_any_candidate_people_at_least_20": sum(
            role == 2 and present for role, present in zip(roles, any_label)) >= 20,
        "selected_per_category_people_at_least_20": {
            category: (sum(category in item for item in labels) >= 20
                       if category in assessed else None)
            for category in d10.CATEGORIES},
        "selected_role2_per_category_people_at_least_20": {
            category: (sum(role == 2 and category in item
                           for role, item in zip(roles, labels)) >= 20
                       if category in assessed else None)
            for category in d10.CATEGORIES},
        "selected_multiple_category_people_at_least_20": (
            sum(multiple) >= 20 if len(assessed) >= 2 else None),
        "patient_level_output_emitted": False,
        "clinical_adjudication_claimed": False,
        "reaction_onset_established": False,
        "regiscar_reconstructed": False,
        "model_inference_performed": False,
        "independent_organ_course_accessed": False,
    }
    validate_support(report)
    return report


def validate_support(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "assessed_categories", "selected_m1_people_at_least_20",
        "selected_any_candidate_people_at_least_20",
        "selected_role2_any_candidate_people_at_least_20",
        "selected_per_category_people_at_least_20",
        "selected_role2_per_category_people_at_least_20",
        "selected_multiple_category_people_at_least_20",
        "patient_level_output_emitted", "clinical_adjudication_claimed",
        "reaction_onset_established", "regiscar_reconstructed",
        "model_inference_performed", "independent_organ_course_accessed"})
    require(value["schema"] == SCHEMA
            and value["status"] == "selected_admission_code_candidates_not_adjudicated")
    assessed = value["assessed_categories"]
    require(type(assessed) is list and assessed == sorted(set(assessed))
            and set(assessed) <= set(d10.CATEGORIES))
    for name in ("selected_per_category_people_at_least_20",
                 "selected_role2_per_category_people_at_least_20"):
        item = value[name]
        require(type(item) is dict and set(item) == set(d10.CATEGORIES))
        for category in d10.CATEGORIES:
            require(type(item[category]) is bool if category in assessed else item[category] is None)
    for name in ("selected_m1_people_at_least_20",
                 "selected_any_candidate_people_at_least_20",
                 "selected_role2_any_candidate_people_at_least_20"):
        require(type(value[name]) is bool)
    overlap = value["selected_multiple_category_people_at_least_20"]
    require(type(overlap) is bool if len(assessed) >= 2 else overlap is None)
    for name in ("patient_level_output_emitted", "clinical_adjudication_claimed",
                 "reaction_onset_established", "regiscar_reconstructed",
                 "model_inference_performed", "independent_organ_course_accessed"):
        require(value[name] is False)


__all__ = ["ERROR", "SCHEMA", "selected_frame", "support", "validate_support"]
