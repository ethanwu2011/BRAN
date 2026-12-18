"""Synthetic fixtures for the self-test. No real participant data is read.

The synthetic paired object uses the project's own PairedSourceV2 container and
fit_fold_transform, so every downstream reused function sees the same array
shapes and types as with the real source. The synthetic BRAN model is a
randomly initialized R7 class instance, never a checkpoint.
"""
from __future__ import annotations

import numpy as np

from bran_clinical_semantics_v1 import CBC_FIELDS

# Container positions from the row-free R7 input specification (43 continuous slots).
ELIGIBLE = tuple(list(range(0, 8)) + list(range(10, 20)) + list(range(21, 35)) + list(range(37, 48)))
CBC_POSITIONS = {'hct': 17, 'hemoglobin': 19, 'mch': 22, 'mchc': 23, 'mcv': 24,
                 'plt': 26, 'rbc': 29, 'rdw': 30, 'wbc': 37}


def synthetic_names():
    names = [f'synthetic_field_{i:02d}' for i in range(59)]
    for field, index in CBC_POSITIONS.items():
        names[index] = field
    assert tuple(names[CBC_POSITIONS[f]] for f in CBC_FIELDS) == CBC_FIELDS
    return tuple(names)


def synthetic_paired(n=300, seed=20261001):
    from run_bran_multisource_paired_binding_v2 import PairedSourceV2
    from bran_multisource_data_v2 import fit_fold_transform
    rng = np.random.default_rng(seed)
    folds = rng.permutation(np.arange(n) % 5).astype(np.int64)
    latent = rng.normal(size=(n, 4))
    c = np.full((n, 59), np.nan)
    loc = rng.uniform(1, 100, 59); scale = rng.uniform(0.5, 20, 59)
    weights = rng.normal(size=(4, 59))
    raw = latent @ weights + rng.normal(scale=1.0, size=(n, 59))
    skewed = rng.random(59) < 0.3
    raw[:, skewed] = np.exp(raw[:, skewed] / 2)
    values = loc + scale * raw
    cm = rng.random((n, 59)) < 0.75
    cbc = list(CBC_POSITIONS.values())
    no_cbc = rng.random(n) < 0.10
    cm[np.ix_(no_cbc, cbc)] = False
    rm = rng.random(n) < 0.85
    empty = rng.random(n) < 0.03
    cm[empty] = False; rm[empty] = False
    c[cm] = values[cm]
    r = np.full((n, 384), np.nan)
    rw = rng.normal(size=(4, 384))
    r[rm] = (latent[rm] @ rw + rng.normal(scale=2.0, size=(int(rm.sum()), 384)))
    age_value = np.clip(60 + 8 * latent[:, 0] + rng.normal(scale=6, size=n), 20, 95)
    age_kind = np.zeros(n, np.int64)
    unknown = rng.random(n) < 0.05
    age_kind[unknown] = 3; age_value[unknown] = np.nan
    logits = (latent @ rng.normal(scale=0.8, size=(4, 26))
              + np.nan_to_num((age_value[:, None] - 60) / 15) * rng.normal(scale=0.5, size=26)
              + rng.uniform(-2.0, -0.5, 26))
    labels = (rng.random((n, 26)) < 1 / (1 + np.exp(-logits))).astype(np.float64)
    labelmask = rng.random((n, 26)) < 0.95
    labels[~labelmask] = np.nan
    endpoints = tuple(f'synthetic_condition_{j:02d}' for j in range(26))
    transforms = tuple(fit_fold_transform(c, cm, r, rm, age_value, age_kind, folds, fold, ELIGIBLE)
                       for fold in range(5))
    receipt = {'synthetic_fixture': True, 'inner_fold_sha256': ['synthetic'] * 5}
    return PairedSourceV2(c, cm, r, rm, age_value, age_kind, folds, synthetic_names(), ELIGIBLE,
                          labels, labelmask, endpoints, transforms, receipt)


def synthetic_inner_folds(paired, seed=7):
    rng = np.random.default_rng(seed)
    folds = np.asarray(paired.folds)
    return {fold: rng.permutation(np.arange(int((folds != fold).sum())) % 5).astype(np.int64)
            for fold in range(5)}


def synthetic_provider(paired, seed=95101):
    """Fresh randomly initialized R7-class models, identical across reloads per fold."""
    from bran_robust_clinical_r7 import BRANRobustClinicalR7
    slots = tuple(paired.names.index(field) for field in CBC_FIELDS)

    def provider(fold):
        model = BRANRobustClinicalR7('mlp', paired.eligible_indices, slots, seed=seed + fold)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, paired.transforms[fold]
    return provider


def m2_reference_from_m2_code(paired, provider):
    """Build a sealed-style native result with the unchanged M2 code path.

    Uses bran_source_pattern_evaluation_v6._infer_fold for BRAN stress
    predictions, then bran_source_pattern_metrics_v6.stress_summary and
    bran_multisource_outcome_metrics_v2.screening with the M2 bootstrap seed.
    All three M2 roles carry the same synthetic model.
    """
    import bran_missingness_stress_v1 as masking
    import bran_multisource_outcome_metrics_v2 as metrics
    import bran_source_pattern_metrics_v6 as gate
    from bran_external_cbc_evaluation_v1 import paired_counts
    from bran_source_pattern_evaluation_v6 import _infer_fold
    folds = np.asarray(paired.folds); n = len(folds)
    slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
    stress = {p: np.full((n, 26), np.nan) for p in masking.PATTERNS}
    for fold in range(5):
        rows = np.flatnonzero(folds == fold)
        model, transform = provider(fold)
        value = _infer_fold(model, transform, paired, rows, slots)
        for p in masking.PATTERNS:
            stress[p][rows] = value['stress'][p]
    counts = paired_counts(folds, draws=1000, seed=98551)
    roles = {p: {r: stress[p] for r in gate.ROLES} for p in masking.PATTERNS}
    primary = gate.stress_summary({p: roles[p] for p in gate.PATTERNS}, paired.labels, paired.labelmask,
                                  folds, paired.endpoint_names, counts)
    profiles = {p: metrics.screening(roles[p], paired.labels, paired.labelmask, folds,
                                     paired.endpoint_names, counts, gate.CONTRASTS) for p in masking.PATTERNS}
    return {'stress_primary': primary, 'stress_profiles': profiles}, stress
