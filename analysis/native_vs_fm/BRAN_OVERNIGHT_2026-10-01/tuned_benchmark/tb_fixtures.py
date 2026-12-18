"""Synthetic fixtures for the tuned benchmark. No real data is used.

The synthetic context has the exact key schema, fold structure and fourteen
F1 design arms that the sealed F1 adapter returns, so the kernel and the
runner can be exercised end to end. Every value is drawn from a seeded random
generator. Endpoint names are the public F1 endpoint codes, which carry no
patient information.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

import bran_information_matched_fm_v2 as bench
from tb_kernel import Layout

ENDPOINT_NAMES = (
    "mh_a1c", "mhoccur_amd", "mhoccur_ca", "mhoccur_circ", "mhoccur_clsh", "mhoccur_cns",
    "mhoccur_cogn", "mhoccur_crt", "mhoccur_cvdot", "mhoccur_ded", "mhoccur_ear", "mhoccur_fall",
    "mhoccur_gi", "mhoccur_glc", "mhoccur_hbp", "mhoccur_lbp", "mhoccur_mi", "mhoccur_oa",
    "mhoccur_obs", "mhoccur_plm", "mhoccur_ra", "mhoccur_rnl", "mhoccur_strk", "mhoccur_ua",
    "mhterm_dm2", "mhterm_predm")

SMALL = Layout(clinical_width=8,
               rep_widths=(("retfound_green", 24), ("visionfm_last4", 40), ("dinov3_generic", 24),
                           ("labrador", 32), ("raw_retinal", 24)),
               pca_dims=(12, 6), hgb_iterations=(5, 10, 20))


def _digest(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(np.ascontiguousarray(np.asarray(part)).tobytes() if not isinstance(part, str) else part.encode())
    return h.hexdigest()


def synthetic_binding(names: tuple[str, ...], folds: np.ndarray, seed: int) -> dict[str, Any]:
    """A row-free source binding that satisfies bench.validate_source_binding."""
    tag = f"synthetic-{seed}"
    shared = _digest(tag, "shared")
    binding = {
        "schema": "bran-information-matched-fm-source-binding-v2", "endpoint_names": list(names),
        "outer_fold_sha256": _digest(folds), "inner_fold_sha256": [_digest(tag, str(f)) for f in range(5)],
        "row_order_sha256": _digest(tag, "rows"), "shared_clinical_values_sha256": _digest(tag, "c"),
        "shared_clinical_masks_sha256": _digest(tag, "cm"), "shared_eligible_masks_sha256": _digest(tag, "el"),
        "shared_age_sha256": _digest(tag, "age"), "shared_input_sha256": shared,
        "labrador_input_sha256": _digest(tag, "lab"), "bran_checkpoints_sha256": _digest(tag, "ckpt"),
        "fm_cache_manifest_sha256": _digest(tag, "cache"),
        "representation_sha256": {a: _digest(tag, a) for a in bench.ARMS},
        "arm_input_sha256": {a: shared for a in bench.ARMS},
        "arm_provenance": {a: {"upstream_supervision": "synthetic fixture", "training_exposure": "synthetic fixture"}
                           for a in bench.ARMS},
        "source_files_sha256": {"synthetic": _digest(tag, "files")},
        "transitive_code_sha256": {"synthetic.py": _digest(tag, "code")},
        "canonical_source_sha256": {"synthetic": _digest(tag, "canonical")},
        "parent_receipts_sha256": {"synthetic": _digest(tag, "parent")},
        "all_source_bytes_authenticated": True, "retinal_encoders_frozen": True,
        "retinal_extraction_performed": False, "historical_score_equality_required": False,
    }
    bench.validate_source_binding(binding)
    return binding


def synthetic_case(n: int = 300, layout: Layout = SMALL, seed: int = 20261001, state_width: int = 12):
    """Return (binding, context) with F1's context schema on synthetic rows."""
    rng = np.random.default_rng(seed)
    names = ENDPOINT_NAMES
    folds = np.arange(n) % 5
    rng.shuffle(folds)
    folds = folds.astype(np.int64)
    latent = rng.normal(size=(n, 6))
    cw, widths = layout.clinical_width, layout.widths
    eligible = np.ones(cw, bool)
    eligible[-1] = False  # one never-eligible slot, as in the sealed frame
    visible = (rng.random((n, cw)) > 0.15) & eligible
    clinical = np.where(visible, latent @ rng.normal(size=(6, cw)) + rng.normal(size=(n, cw)), 0.0)
    age = rng.normal(size=n)
    retinal_seen = rng.random(n) > 0.03
    def rep(width, noise=1.0):
        return (latent @ rng.normal(size=(6, width)) + noise * rng.normal(size=(n, width))).astype(np.float32)
    arrays = {base: rep(widths[base]) for base in bench.FM_BASES}
    arrays["labrador"] = rep(widths["labrador"])
    retinal = np.where(retinal_seen[:, None], rep(widths["raw_retinal"]).astype(float), 0.0)
    blood = np.arange(max(1, cw // 2))
    labels, observed = {}, {}
    for index, name in enumerate(names):
        beta = rng.normal(size=6) * 0.9
        offset = -1.6 + 0.9 * (index % 4) / 3
        p = 1 / (1 + np.exp(-(latent @ beta + 0.4 * age + offset)))
        labels[name] = (rng.random(n) < p).astype(float)
        observed[name] = rng.random(n) > 0.05
    common = retinal_seen & visible.any(axis=1)
    matched = {name: observed[name] & common for name in names}
    inner = []
    for fold in range(5):
        size = int(np.sum(folds != fold))
        assignment = np.arange(size) % 5
        rng.shuffle(assignment)
        inner.append(assignment.astype(np.int64))
    states = {fold: {route: (latent @ rng.normal(size=(6, state_width))
                             + 0.5 * rng.normal(size=(n, state_width))).astype(np.float32)
                     for route in ("both", "clinical", "retinal")} for fold in range(5)}

    def design_factory(fold: int) -> dict[str, np.ndarray]:
        if type(fold) is not int or fold not in range(5):
            raise ValueError("synthetic_fold_invalid")
        c, cm, r, rm, a = clinical, visible, retinal, retinal_seen, age
        designs = {"bran_combined_state": states[fold]["both"], "bran_clinical_state": states[fold]["clinical"],
                   "bran_retinal_state": states[fold]["retinal"],
                   "blood_age": np.c_[np.where(cm[:, blood], c[:, blood], 0.0), cm[:, blood].astype(float), a],
                   "raw_clinical_age": np.c_[c, cm, a], "raw_clinical_retinal_age": np.c_[c, cm, r, rm, a]}
        for base in bench.FM_BASES:
            designs[base + "_age"] = np.c_[arrays[base], a]
            designs[base + "_clinical_age"] = np.c_[arrays[base], c, cm, a]
        designs["labrador_clinical_age"] = np.c_[arrays["labrador"], a]
        designs["labrador_clinical_retinal_age"] = np.c_[arrays["labrador"], c, cm, r, rm, a]
        return designs

    binding = synthetic_binding(names, folds, seed)
    context = {"folds": folds, "labels": labels, "observed": observed, "matched_support": matched,
               "inner_folds": inner, "design_factory": design_factory,
               "input_sha256": binding["shared_input_sha256"], "outer_fold_sha256": binding["outer_fold_sha256"],
               "row_order_sha256": binding["row_order_sha256"]}
    bench.validate_runtime_context(context, binding)
    return binding, context
