"""Test-path loaders and exact replicas of sealed development constructions.

Every loader here calls the sealed AI-READI functions unchanged. The only new
code is the choice of identities and a few array constructions that the sealed
development path performs inline. Each such replica is applied to development
check people during every rehearsal and execute run and must reproduce the
sealed development arrays before any official test output is used.

This module does not print, log or write. Identifiers stay in local variables.
"""
from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import numpy as np

PARTICIPANT_COLUMNS = ("person_id", "clinical_site", "age", "study_visit_date", "recommended_split")
EYE_EMBEDDING = ("data", "local_emb", "aireadi_emb_ours.npy")
DEVELOPMENT_SPLITS = frozenset({"train", "val"})
OFFICIAL_TEST_SPLITS = frozenset({"test"})
DEVICE_SLOTS = 5
CONTINUOUS_SLOTS = 48


class InputContractError(ValueError):
    """Raised when an input check fails. The message is a fixed code with no data."""


def require(ok: bool, code: str) -> None:
    if not ok:
        raise InputContractError(code)


# Participants

def read_participants_table(dataset_root: Path):
    """The participants table without study group, which is not an R7 input."""
    import pandas as pd
    frame = pd.read_csv(Path(dataset_root) / "participants.tsv", sep="\t", usecols=PARTICIPANT_COLUMNS)
    frame["person_id"] = frame["person_id"].astype(str)
    require(bool(frame["person_id"].is_unique), "participant_ids_not_unique")
    return frame


def ids_in_splits(frame, splits: frozenset) -> list:
    """Identities whose recommended split is in splits, in file order.

    Rehearsal and execute runs both call this. The rehearsal asks for the
    development splits and requires the R7 development identities back. The
    execute run asks for the official test split as well.
    """
    require(isinstance(splits, frozenset) and splits in (DEVELOPMENT_SPLITS, OFFICIAL_TEST_SPLITS),
            "split_set_not_registered")
    normalized = frame["recommended_split"].astype(str).str.strip().str.lower()
    return list(frame.loc[normalized.isin(splits), "person_id"])


def official_test_ids(frame) -> list:
    return ids_in_splits(frame, OFFICIAL_TEST_SPLITS)


def select_participants(frame, allowed_split_by_id: Mapping[str, frozenset]):
    """Rows for the wanted identities in file order, the order the sealed loader keeps.

    Every wanted identity must be present and its recommended split must be in
    its allowed set. Age and visit date are parsed exactly as the sealed
    loader parses them and must be valid.
    """
    import pandas as pd
    wanted = set(allowed_split_by_id)
    require(len(wanted) > 0, "no_participants_requested")
    selected = frame.loc[frame["person_id"].isin(wanted)].copy()
    require(len(selected) == len(wanted), "wanted_identity_missing")
    splits = selected["recommended_split"].astype(str).str.strip().str.lower()
    ok = [split in allowed_split_by_id[pid] for pid, split in zip(selected["person_id"], splits)]
    require(all(ok), "participant_split_outside_allowed_set")
    selected["study_visit_date"] = pd.to_datetime(selected["study_visit_date"], errors="coerce", format="mixed")
    selected["age"] = pd.to_numeric(selected["age"], errors="coerce")
    require(bool(selected["age"].notna().all() and np.isfinite(selected["age"]).all()
                 and (selected["age"] >= 0).all() and selected["study_visit_date"].notna().all()),
            "participant_age_or_date_invalid")
    return selected.reset_index(drop=True)


# Inputs

def pool_eye(eye: np.ndarray, eye_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Identical arithmetic to run_bran_anchor_ablation_v2._actual_arrays."""
    eye = np.asarray(eye)
    mask = np.asarray(eye_mask, bool) & np.isfinite(eye).all(axis=2)
    clean = np.zeros_like(eye)
    clean[mask] = eye[mask]
    pooled = np.zeros((len(eye), eye.shape[2]), dtype=np.float64)
    present = mask.any(1)
    pooled[present] = clean[present].sum(1) / mask[present].sum(1, keepdims=True)
    return pooled, present


def eligible_matrix(policy_mask: np.ndarray, n: int) -> np.ndarray:
    """The prospective policy mask with every binary slot switched off, as in load_context."""
    mask = np.asarray(policy_mask, bool)
    require(mask.shape == (59,), "policy_mask_shape_invalid")
    eligible = np.broadcast_to(mask[None, :], (n, 59)).copy()
    eligible[:, CONTINUOUS_SLOTS:] = False
    return eligible


def build_inputs(project_root: Path, dataset_root: Path, clinical_project_root: Path, selected) -> dict:
    """R7 inputs for the selected people through the sealed AI-READI loaders.

    Condition fields and study group are never loaded. They are not R7 inputs,
    and the 26 labels are decoded later, after every prediction is fixed.
    """
    from patient_atlas_prospective_policy import load_prospective_policy_mask
    from patient_atlas_real_data import (_assemble_continuous, _assemble_eye, _load_registry, _load_visits,
                                         _read_policy, _verify_source_hashes)
    project_root, dataset_root = Path(project_root), Path(dataset_root)
    clinical_project_root = Path(clinical_project_root)
    policy, policy_sha = _read_policy(project_root)
    source_hashes = _verify_source_hashes(policy, dataset_root=dataset_root, clinical_project_root=clinical_project_root)
    names, types = _load_registry(project_root)
    visits = _load_visits(dataset_root)
    values, observed = _assemble_continuous(dataset_root=dataset_root, participants=selected, visits=visits,
                                            feature_names=names)
    require(not observed[:, CONTINUOUS_SLOTS:].any(), "binary_slot_unexpectedly_observed")
    eye, eye_mask, devices, lateralities, _quality = _assemble_eye(
        dataset_root=dataset_root, embedding_path=clinical_project_root.joinpath(*EYE_EMBEDDING),
        participants=selected, policy=policy)
    mask59, bindings = load_prospective_policy_mask(project_root)
    n = len(selected)
    pooled, present = pool_eye(eye, eye_mask)
    return {
        "ids": list(selected["person_id"]),
        "sites": np.asarray([str(s) for s in selected["clinical_site"]]),
        "ages": selected["age"].to_numpy(dtype=np.float64),
        "c0": values, "cm0": observed, "eligible": eligible_matrix(mask59, n),
        "r0": pooled, "rm": present, "eye_mask": np.asarray(eye_mask, bool),
        "devices": np.asarray(devices), "lateralities": np.asarray(lateralities),
        "names": tuple(names), "source_policy_sha256": policy_sha, "source_hashes": dict(source_hashes),
        "policy_bindings": dict(bindings),
    }


def take(inputs: dict, rows: np.ndarray) -> dict:
    out = {}
    for key, value in inputs.items():
        if key == "ids":
            out[key] = [value[i] for i in rows]
        elif isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == len(inputs["ids"]):
            out[key] = value[rows]
        else:
            out[key] = value
    return out


def paired_like(inputs: dict, eligible_indices: Sequence[int]):
    """The attributes the sealed R7 inference reads from a paired source."""
    n = len(inputs["ids"])
    return SimpleNamespace(c=np.asarray(inputs["c0"]), cm=np.asarray(inputs["cm0"], bool),
                           r=np.asarray(inputs["r0"]), rm=np.asarray(inputs["rm"], bool),
                           age_value=np.asarray(inputs["ages"], np.float64), age_kind=np.zeros(n, np.int64),
                           names=tuple(inputs["names"]), eligible_indices=tuple(int(i) for i in eligible_indices),
                           folds=np.zeros(n, np.int64))


def compare_inputs(mine: dict, dev: dict) -> dict:
    """Exact comparison on the slots R7 can see. Returns booleans only."""
    cm_mine = np.asarray(mine["cm0"], bool)[:, :CONTINUOUS_SLOTS]
    cm_dev = np.asarray(dev["cm0"], bool)[:, :CONTINUOUS_SLOTS]
    values_equal = (cm_mine.shape == cm_dev.shape and np.array_equal(cm_mine, cm_dev)
                    and np.array_equal(np.asarray(mine["c0"])[:, :CONTINUOUS_SLOTS][cm_mine],
                                       np.asarray(dev["c0"])[:, :CONTINUOUS_SLOTS][cm_dev]))
    return {
        "continuous_values_and_masks_equal": bool(values_equal),
        "eligible_equal": bool(np.array_equal(mine["eligible"], dev["eligible"])),
        "retinal_presence_equal": bool(np.array_equal(mine["rm"], dev["rm"])),
        "retinal_features_equal": bool(np.array_equal(np.asarray(mine["r0"])[mine["rm"]], np.asarray(dev["r0"])[dev["rm"]])),
        "ages_equal": bool(np.array_equal(mine["ages"], dev["ages"])),
    }


# Blood count cohort and red-cell axis covariates

def cbc_cohort(c, cm, rm, slots, eligible_indices) -> dict:
    """The U1 cohort rule exactly as ebc_kernel.cohort_arrays forms it."""
    import bran_v5_completion_utility_readout_u1 as readout
    values = np.asarray(c).astype(float, copy=False)
    cm = np.asarray(cm, bool)
    eligible = tuple(int(x) for x in eligible_indices)
    erased_c, erased_cm = readout.erase_cbc(values, cm, slots, eligible)
    noncbc = tuple(s for s in eligible if s not in set(slots))
    observed = cm[:, slots] & np.isfinite(values[:, slots])
    target = np.where(observed, values[:, slots], np.nan)
    some_noncbc = erased_cm[:, noncbc].any(axis=1)
    cohort = observed.all(axis=1) & some_noncbc
    return {"cohort": cohort, "cohort_with_retina": cohort & np.asarray(rm, bool), "target": target}


def eye_extras(devices, eye_mask, lateralities, rows) -> np.ndarray:
    """Device composition and acquisition proxies exactly as the D2R Stage A assembly builds them."""
    dev = np.asarray(devices)[rows]
    mask = np.asarray(eye_mask, bool)[rows]
    require(dev.max(initial=0) < DEVICE_SLOTS and dev.min(initial=0) >= 0, "device_codes_out_of_range")
    counts = mask.sum(axis=1)
    require(bool(np.all(counts > 0)), "eye_image_metadata_missing")
    composition = np.stack([((dev == d) & mask).sum(axis=1) / counts for d in range(DEVICE_SLOTS)], axis=1)
    laterality = np.asarray(lateralities)[rows]
    bilateral = (((laterality == 0) & mask).any(axis=1) & ((laterality == 1) & mask).any(axis=1))
    return np.column_stack([composition[:, 1:], np.log1p(counts.astype(np.float64)), bilateral.astype(np.float64)])


# Comparator designs

def fit_pca_projection(block: np.ndarray, rows: np.ndarray, k: int) -> SimpleNamespace:
    """The fit half of tb_kernel.pca_scores, with the same calls and arguments.

    tb_kernel.pca_scores standardizes and fits a full-SVD PCA on the training
    rows and then transforms every row of the same block. Splitting the fit
    from the transform lets the fitted projection be applied to new people.
    The development run requires apply_pca_projection on the development block
    to equal the sealed scores exactly.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    block = np.asarray(block, float)
    rows = np.asarray(rows, bool)
    require(block.ndim == 2 and rows.shape == (len(block),) and int(rows.sum()) > k and block.shape[1] > k,
            "pca_support_invalid")
    scaler = StandardScaler().fit(block[rows])
    pca = PCA(n_components=int(k), svd_solver="full").fit(scaler.transform(block[rows]))
    return SimpleNamespace(scaler=scaler, pca=pca, k=int(k), width=int(block.shape[1]))


def apply_pca_projection(projection: SimpleNamespace, block: np.ndarray) -> np.ndarray:
    """The transform half of tb_kernel.pca_scores."""
    block = np.asarray(block, float)
    require(block.ndim == 2 and block.shape[1] == projection.width, "pca_block_width_invalid")
    scores = projection.pca.transform(projection.scaler.transform(block))
    require(scores.shape == (len(block), projection.k) and np.isfinite(scores).all(), "pca_scores_invalid")
    return scores


def pca_arm_parts(arm: str) -> tuple[str, int] | None:
    """(foundation model, kept axes) for a PCA arm such as retfound_green_pca64_clinical_age, else None."""
    if "_pca" not in arm or not arm.endswith("_clinical_age"):
        return None
    base, rest = arm.split("_pca", 1)
    digits = rest[: -len("_clinical_age")]
    require(digits.isdigit() and int(digits) > 0, "pca_arm_name_invalid")
    return base, int(digits)


def designs(f1_module, transform0, c0, cm0, eligible, r0, rm, ages, fm: Mapping[str, np.ndarray],
            labrador: np.ndarray, states: Mapping[str, np.ndarray], arms: Sequence[str],
            pca: Mapping[str, np.ndarray] | None = None) -> dict:
    """The F1 design factory rebuilt for any people with one fold's development transform.

    PCA arms take the fitted projection scores of the same people and keep
    their leading axes in front of the raw clinical design, the layout of
    tb_kernel.arm_matrix.
    """
    c, cm, r, age_value = transform0.apply(c0, cm0, eligible, r0, rm, ages)
    c, cm, r = f1_module.sanitize_inputs(c, cm, eligible, r, rm)
    out = {}
    for arm in arms:
        parts = pca_arm_parts(arm)
        if parts is not None:
            base, kept = parts
            require(pca is not None and base in pca, "design_pca_scores_missing")
            scores = np.asarray(pca[base], float)
            require(scores.ndim == 2 and len(scores) == len(c) and scores.shape[1] >= kept, "design_pca_scores_invalid")
            out[arm] = np.c_[scores[:, :kept], c, cm, age_value]
        elif arm == "bran_combined_state":
            out[arm] = states["both"]
        elif arm == "bran_retinal_state":
            out[arm] = states["retinal"]
        elif arm == "raw_clinical_age":
            out[arm] = np.c_[c, cm, age_value]
        elif arm == "labrador_clinical_retinal_age":
            out[arm] = np.c_[labrador, c, cm, r, rm, age_value]
        elif arm.endswith("_clinical_age"):
            out[arm] = np.c_[fm[arm[: -len("_clinical_age")]], c, cm, age_value]
        elif arm.endswith("_age"):
            out[arm] = np.c_[fm[arm[: -len("_age")]], age_value]
        else:
            raise InputContractError("design_arm_unknown")
    return out


def frozen_frame(f1_module, transform0, c0, cm0, eligible, r0, rm, ages):
    c, cm, r, age_value = transform0.apply(c0, cm0, eligible, r0, rm, ages)
    c, cm, r = f1_module.sanitize_inputs(c, cm, eligible, r, rm)
    return c, cm, r, age_value


# Labels

def label_participants(dataset_root: Path, allowed_split_by_id: Mapping[str, frozenset], order: Sequence[str]):
    """Index-visit metadata for the wanted identities, read with the sealed CSV helpers."""
    from patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer import (
        CANONICAL_DATASET_SOURCES, _DatasetParticipant, _csv_fieldnames, _normalize_iso_date, _text)
    path = Path(dataset_root) / str(CANONICAL_DATASET_SOURCES["participants_tsv"]["path"])
    found = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        _csv_fieldnames(reader, required=frozenset({"person_id", "study_visit_date", "recommended_split"}),
                        label="participants")
        for row in reader:
            pid = str(row.get("person_id", "")).strip()
            if pid not in allowed_split_by_id:
                continue
            require(pid not in found, "participant_identity_duplicated")
            split = _text(row.get("recommended_split"), label="participant split").lower()
            split = "val" if split == "validation" else split
            require(split in allowed_split_by_id[pid], "participant_split_outside_allowed_set")
            found[pid] = _DatasetParticipant(participant_id=pid, split=split, outer_fold=-1,
                                             study_visit_date=_normalize_iso_date(row.get("study_visit_date"),
                                                                                  label="study_visit_date"))
    require(set(found) == set(allowed_split_by_id), "participant_identity_missing")
    return tuple(found[pid] for pid in order)


def label_arrays(observations: Mapping, order: Sequence[str], endpoint_names: Sequence[str]):
    position = {pid: i for i, pid in enumerate(order)}
    column = {name: j for j, name in enumerate(endpoint_names)}
    labels = np.zeros((len(order), len(endpoint_names)), dtype=np.float64)
    observed = np.zeros_like(labels, dtype=bool)
    for (pid, source), value in observations.items():
        require(pid in position, "observation_outside_requested_identities")
        if source not in column:
            continue
        number = float(value)
        require(number in (0.0, 1.0), "label_not_binary")
        labels[position[pid], column[source]] = number
        observed[position[pid], column[source]] = True
    return labels, observed


def load_labels(dataset_root: Path, allowed_split_by_id: Mapping[str, frozenset], order: Sequence[str],
                endpoint_names: Sequence[str]):
    """The 26 index-visit labels through the sealed observation rule."""
    from patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer import (
        _load_dataset_observations, _load_dataset_visit_dates, authenticate_canonical_dataset_sources)
    from patient_atlas_v6_2_expanded_endpoint_evaluation import _validate_explicit_binary_labels
    hashes = authenticate_canonical_dataset_sources(dataset_root)
    participants = label_participants(dataset_root, allowed_split_by_id, order)
    observations = _load_dataset_observations(Path(dataset_root), participants=participants,
                                              visit_dates=_load_dataset_visit_dates(Path(dataset_root)))
    labels, observed = label_arrays(observations, order, endpoint_names)
    for j, name in enumerate(endpoint_names):
        _validate_explicit_binary_labels(labels[:, j], observed[:, j], name)
    return labels, observed, dict(hashes)
