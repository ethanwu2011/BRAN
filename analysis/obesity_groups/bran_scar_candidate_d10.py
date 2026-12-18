"""Source-only projection of MIMIC diagnosis candidates for the D10 SCAR scan.

No syndrome codes are embedded. A caller must supply a publicly verified code
manifest and a source dictionary projection. This module does no file access,
model inference, clinical adjudication, or patient-level serialization.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from bran_cbc_event_adapter_v1 import _naive_iso_datetime
from bran_clinical_source_reader_v1 import _numeric_key
from bran_mimic_prior_disease_v1 import canonical_icd


ERROR = "bran_scar_candidate_d10_contract_failed"
DICTIONARY_COLUMNS = frozenset(("icd_code", "icd_version", "long_title"))
DIAGNOSIS_COLUMNS = frozenset(("subject_id", "hadm_id", "icd_code", "icd_version"))
ADMISSION_COLUMNS = frozenset(("subject_id", "hadm_id", "admittime"))
DEFINITION_COLUMNS = frozenset(("icd_code", "icd_version", "long_title", "category", "public_reference"))
CATEGORIES = (
    "dress", "sjs", "ten", "sjs_ten_overlap", "agep",
    "unclassified_drug_eruption",
)
MIN_DISCLOSURE_CELL = 20


def _fail() -> None:
    raise ValueError(ERROR) from None


def _row(value: object, columns: frozenset[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != columns:
        _fail()
    return value


def _text(value: object) -> str:
    if type(value) is not str or not value.strip() or any(ord(c) < 32 for c in value):
        _fail()
    return value


def _close(iterator: object) -> None:
    close = getattr(iterator, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            _fail()


def _iterator(rows: object) -> object:
    if isinstance(rows, (str, bytes, Mapping)):
        _fail()
    try:
        return iter(rows)
    except Exception:
        _fail()


@dataclass(frozen=True, repr=False)
class PrivateCodebook:
    categories: dict[tuple[str, str], str]
    assessed_categories: frozenset[str]

    def __repr__(self) -> str:
        return "<PrivateScarCodebook>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, repr=False)
class PrivateCandidates:
    admission_to_person: dict[str, str]
    category_by_admission: dict[str, frozenset[str]]
    assessed_categories: frozenset[str]

    def __repr__(self) -> str:
        return "<PrivateScarCandidates>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)

    def closed_support(self) -> dict[str, object]:
        """Return only distinct-person threshold Booleans, never counts or IDs."""
        return {
            "schema": "bran-scar-candidate-d10-support-v1",
            "status": "code_candidates_only_not_adjudicated",
            "per_category_people_at_least_20": {
                category: (len({self.admission_to_person[episode]
                    for episode, labels in self.category_by_admission.items()
                    if category in labels}) >= MIN_DISCLOSURE_CELL
                    if category in self.assessed_categories else None)
                for category in CATEGORIES
            },
            "multiple_category_people_at_least_20": (len({
                self.admission_to_person[episode]
                for episode, labels in self.category_by_admission.items()
                if len(labels) > 1
            }) >= MIN_DISCLOSURE_CELL if len(self.assessed_categories) >= 2 else None),
            "assessed_categories": sorted(self.assessed_categories),
            "patient_level_output_emitted": False,
            "reaction_onset_established": False,
            "regiscar_reconstructed": False,
        }


def bind_codebook(dictionary_rows: Iterable[Mapping[str, object]],
                  verified_definitions: Iterable[Mapping[str, object]]) -> PrivateCodebook:
    """Require an exact public code, version, title, category and citation map."""
    definitions = {}
    iterator = _iterator(verified_definitions)
    try:
        for item in iterator:
            row = _row(item, DEFINITION_COLUMNS)
            key = canonical_icd(row["icd_version"], row["icd_code"])
            if key is None or key != (row["icd_version"], row["icd_code"]):
                _fail()
            category = row["category"]
            if category not in CATEGORIES or key in definitions:
                _fail()
            definitions[key] = (_text(row["long_title"]), category,
                                _text(row["public_reference"]))
    finally:
        _close(iterator)
    seen = set()
    matched = {}
    iterator = _iterator(dictionary_rows)
    try:
        for item in iterator:
            row = _row(item, DICTIONARY_COLUMNS)
            key = canonical_icd(row["icd_version"], row["icd_code"])
            if key is None or key in seen:
                _fail()
            seen.add(key)
            if key in definitions:
                title, category, _reference = definitions[key]
                if row["long_title"] != title:
                    _fail()
                matched[key] = category
    finally:
        _close(iterator)
    if set(matched) != set(definitions):
        _fail()
    return PrivateCodebook(matched, frozenset(matched.values()))


def project_candidates(admission_rows: Iterable[Mapping[str, object]],
                       diagnosis_rows: Iterable[Mapping[str, object]],
                       codebook: PrivateCodebook) -> PrivateCandidates:
    """Attach only same-person diagnosis codes to the verified admissions."""
    if type(codebook) is not PrivateCodebook:
        _fail()
    admissions = {}
    iterator = _iterator(admission_rows)
    try:
        for item in iterator:
            row = _row(item, ADMISSION_COLUMNS)
            try:
                person = _numeric_key(row["subject_id"])
                episode = _numeric_key(row["hadm_id"])
                _naive_iso_datetime(row["admittime"])
            except Exception:
                _fail()
            if episode in admissions:
                _fail()
            admissions[episode] = person
    finally:
        _close(iterator)
    if not admissions:
        _fail()
    categories: dict[str, set[str]] = {}
    iterator = _iterator(diagnosis_rows)
    try:
        for item in iterator:
            row = _row(item, DIAGNOSIS_COLUMNS)
            try:
                person = _numeric_key(row["subject_id"])
                episode = _numeric_key(row["hadm_id"])
            except Exception:
                _fail()
            if episode not in admissions or admissions[episode] != person:
                _fail()
            key = canonical_icd(row["icd_version"], row["icd_code"])
            if key in codebook.categories:
                categories.setdefault(episode, set()).add(codebook.categories[key])
    finally:
        _close(iterator)
    return PrivateCandidates(admissions,
        {episode: frozenset(labels) for episode, labels in categories.items()},
        codebook.assessed_categories)


def validate_support(value: object) -> None:
    if type(value) is not dict or set(value) != {
        "schema", "status", "per_category_people_at_least_20",
        "multiple_category_people_at_least_20", "assessed_categories",
        "patient_level_output_emitted", "reaction_onset_established",
        "regiscar_reconstructed",
    }:
        _fail()
    if value["schema"] != "bran-scar-candidate-d10-support-v1" or value["status"] != "code_candidates_only_not_adjudicated":
        _fail()
    assessed = value["assessed_categories"]
    if type(assessed) not in (tuple, list) or list(assessed) != sorted(set(assessed)) or not set(assessed) <= set(CATEGORIES):
        _fail()
    per_category = value["per_category_people_at_least_20"]
    if type(per_category) is not dict or set(per_category) != set(CATEGORIES):
        _fail()
    if any((type(per_category[category]) is not bool)
           if category in assessed else (per_category[category] is not None)
           for category in CATEGORIES):
        _fail()
    overlap = value["multiple_category_people_at_least_20"]
    if ((type(overlap) is not bool) if len(assessed) >= 2 else (overlap is not None)):
        _fail()
    if any(value[key] is not False for key in
           ("patient_level_output_emitted", "reaction_onset_established", "regiscar_reconstructed")):
        _fail()


__all__ = ["ADMISSION_COLUMNS", "CATEGORIES", "DEFINITION_COLUMNS", "DIAGNOSIS_COLUMNS",
           "DICTIONARY_COLUMNS", "PrivateCandidates", "PrivateCodebook", "bind_codebook",
           "project_candidates", "validate_support"]
