"""Array kernel for the Figure 5b mask-trained missing-data baselines.

This module does no file, network or console I/O. Arrays, design matrices,
predictions and fitted estimators stay in memory. The caller handles source
hash checks, the heavy-job lock and thread limits.

Reused project code (imported unchanged)
  bran_missingness_stress_v1          M2 evaluation mask builder (remove_inputs)
  bran_multisource_protocol_v2        BRAN screening route cycle
  bran_multisource_training_v2        BRAN clinical field hiding rates
  bran_multisource_age_v2             canonical typed-age helpers
  bran_multisource_outcomes_v2        original_age, subset_age
  bran_robust_clinical_r7             R7 scaled-asinh clinical input map
  bran_matched_screening_kernel_v1    tuned logistic (inner-fold C grid) and late fusion
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import torch

import bran_missingness_stress_v1 as masking
import bran_matched_screening_kernel_v1 as readout
from bran_multisource_age_v2 import AgeBatch, augment_reported_age, normalize_age, validate_age
from bran_multisource_protocol_v2 import PARAMETERS as BRAN_PARAMETERS
from bran_multisource_training_v2 import _RATES as BRAN_RATES
from bran_robust_clinical_r7 import INPUT_MAP as R7_INPUT_MAP

ERROR = 'missingness_baselines_kernel_contract_failed'

# Evaluation masks are exactly the M2 builder's eight profiles and five-pattern primary.
PATTERNS = tuple(masking.PATTERNS)
PRIMARY_PATTERNS = ('clinical_drop25', 'clinical_drop50', 'clinical_drop75', 'no_retina',
                    'all_clinical_hidden')
REFERENCE_PATTERN = 'available'

# BRAN's paired screening objective uses route = routes[step % 5] and hide rate = rates[step % 3].
BRAN_ROUTES = tuple(BRAN_PARAMETERS['screening_routes'])
EXPECTED_ROUTES = ('both', 'both', 'both', 'clinical', 'retinal')
EXPECTED_RATES = (0.25, 0.50, 0.75)

ARMS = ('BRAN', 'GBM', 'MICE_LR', 'MEDIAN_LR', 'LATE_FUSION')
COMPARATORS = ARMS[1:]
CONTRASTS = {f'BRAN_minus_{arm}': ('BRAN', arm) for arm in COMPARATORS}
PRIMARY_CONTRAST = 'BRAN_minus_GBM'

GBM_PARAMETERS = {'loss': 'log_loss', 'max_iter': 200, 'learning_rate': 0.05,
                  'max_leaf_nodes': 15, 'min_samples_leaf': 20, 'l2_regularization': 1.0,
                  'max_depth': None, 'max_features': 1.0, 'max_bins': 255,
                  'early_stopping': False, 'class_weight': None}
MICE_PARAMETERS = {'imputations': 5, 'estimator': 'BayesianRidge_default', 'sample_posterior': True,
                   'max_iter': 10, 'tol': 1e-3, 'initial_strategy': 'median',
                   'imputation_order': 'ascending', 'keep_empty_features': True,
                   'fit_rows': 'natural_outer_training_rows_with_any_physiology',
                   'tuning': 'C_selected_on_imputation_0_then_refit_each_imputation_and_average_probabilities'}
PCA_COMPONENTS = 64
SEEDS = {'augmentation': 97301, 'age_augmentation': 97331, 'mice': 97401, 'gbm': 97501,
         'logistic': 0, 'bootstrap_m2': 98551, 'mask_m2': masking.MASK_SEED}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def check_bran_recipe():
    """Raise if the BRAN training recipe this kernel mirrors has changed."""
    require(BRAN_ROUTES == EXPECTED_ROUTES and tuple(BRAN_RATES) == EXPECTED_RATES)
    require(R7_INPUT_MAP['name'] == 'scaled_asinh' and float(R7_INPUT_MAP['scale']) == 3.0)
    require(PATTERNS == ('available', 'no_retina', 'clinical_drop25', 'clinical_drop50',
                         'clinical_drop75', 'whole_cbc_hidden', 'whole_cbc_no_retina',
                         'all_clinical_hidden'))


def compress(z):
    """R7 clinical input map 3 * asinh(z / 3) on fold-standardized values."""
    scale = float(R7_INPUT_MAP['scale'])
    return scale * np.arcsinh(np.asarray(z, dtype=np.float64) / scale)


# Evaluation masks

def pattern_masks(c, cm, r, rm, slots):
    """M2 masks for one fold frame. Returns {pattern: MaskedInputs} after the leak check."""
    out = {}
    for pattern in PATTERNS:
        hidden = masking.remove_inputs(c, cm, r, rm, slots, pattern)
        masking.assert_no_input_leak(hidden, cm, rm, slots, pattern)
        out[pattern] = hidden
    return out


# Training augmentation

@dataclass(frozen=True, repr=False)
class AugmentedCopies:
    src: np.ndarray            # row index into the full paired arrays
    visible_c: np.ndarray      # (m, 59) bool
    visible_r: np.ndarray      # (m,) bool
    age: AgeBatch              # typed, original-year age after BRAN's reported-age augmentation
    route: np.ndarray          # (m,) int index into BRAN_ROUTES positions
    rate: np.ndarray           # (m,) float hide rate actually applied (nan for retinal route)


def augment_training(cm, rm, train, age, seed):
    """Sample BRAN's screening-mask distribution for every outer-training row.

    Each training participant gets one copy per position of BRAN's five-step
    route cycle (both, both, both, clinical, retinal).  The three 'both' copies
    receive the three hide rates once each in a random rotation, and the
    'clinical' copy receives a uniformly drawn rate, so route and rate are
    independent and uniform exactly as in BRAN's step schedule.  Copies with no
    visible physiology are dropped, as BRAN drops abstained rows from its loss.
    Masks depend only on shapes, the observed flags and the seed.
    """
    check_bran_recipe()
    require(cm.dtype == np.bool_ and cm.ndim == 2 and cm.shape[1] == 59 and rm.dtype == np.bool_
            and rm.shape == (len(cm),))
    train = np.asarray(train, dtype=np.int64)
    require(train.ndim == 1 and len(train) >= 20 and len(np.unique(train)) == len(train))
    validate_age(age)
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, len(EXPECTED_RATES), size=len(train))
    srcs, vcs, vrs, routes, rates, ages = [], [], [], [], [], []
    for k, route in enumerate(BRAN_ROUTES):
        rate_index = (k + offsets) % len(EXPECTED_RATES)
        rate = np.asarray(EXPECTED_RATES)[rate_index]
        draw = rng.random((len(train), cm.shape[1]))
        vc = cm[train] & (draw >= rate[:, None])
        vr = rm[train].copy()
        if route == 'clinical':
            vr[:] = False
        elif route == 'retinal':
            vc[:] = False
            rate = np.full(len(train), np.nan)
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(seed) * 7 + 1000003 * k + SEEDS['age_augmentation'])
        sub = AgeBatch(*(getattr(age, key)[torch.as_tensor(train)] for key in ('value', 'lower', 'upper', 'kind')))
        aug = augment_reported_age(sub, generator)
        keep = vc.any(1) | vr
        srcs.append(train[keep]); vcs.append(vc[keep]); vrs.append(vr[keep])
        routes.append(np.full(int(keep.sum()), k, np.int64)); rates.append(rate[keep])
        index = torch.as_tensor(np.flatnonzero(keep))
        ages.append(AgeBatch(*(getattr(aug, key)[index] for key in ('value', 'lower', 'upper', 'kind'))))
    age_all = AgeBatch(*(torch.cat([getattr(a, key) for a in ages]) for key in ('value', 'lower', 'upper', 'kind')))
    validate_age(age_all)
    out = AugmentedCopies(np.concatenate(srcs), np.concatenate(vcs), np.concatenate(vrs), age_all,
                          np.concatenate(routes), np.concatenate(rates))
    require(not np.any(out.visible_c & ~cm[out.src]) and not np.any(out.visible_r & ~rm[out.src]))
    require(np.all(out.visible_c.any(1) | out.visible_r))
    return out


# Designs

@dataclass(frozen=True, repr=False)
class Blocks:
    clin: np.ndarray    # (m, 43) compressed z, nan where not visible
    flags: np.ndarray   # (m, 43) float 0/1 visibility
    age: np.ndarray     # (m, 7) canonical typed age
    pca: np.ndarray     # (m, 64) retinal PCA scores, nan where not visible
    rflag: np.ndarray   # (m, 1) float 0/1 retina visible


class FoldPCA:
    """Retinal PCA-64 fitted on outer-training participants with a retinal input."""

    def __init__(self, r, rm, train):
        from sklearn.decomposition import PCA
        rows = np.asarray(train)[rm[np.asarray(train)]]
        require(len(rows) > PCA_COMPONENTS)
        self.model = PCA(n_components=PCA_COMPONENTS, svd_solver='full')
        self.model.fit(np.asarray(r[rows], dtype=np.float64))

    def scores(self, r, visible):
        out = np.full((len(r), PCA_COMPONENTS), np.nan)
        if visible.any():
            out[visible] = self.model.transform(np.asarray(r[visible], dtype=np.float64))
        return out


def blocks(c, visible_c, r, visible_r, age7, eligible, pca):
    """Feature blocks from fold-standardized values and a separate visibility mask."""
    eligible = np.asarray(eligible, dtype=np.int64)
    require(len(eligible) == 43 and c.shape[1] == 59 and visible_c.shape == c.shape
            and visible_r.shape == (len(c),) and age7.shape == (len(c), 7))
    vis = visible_c[:, eligible]
    clin = np.where(vis, compress(c[:, eligible]), np.nan)
    require(np.isfinite(clin[vis]).all())
    return Blocks(clin, vis.astype(np.float64), np.asarray(age7, dtype=np.float64),
                  pca.scores(r, visible_r), visible_r.astype(np.float64)[:, None])


def age7(age, transform):
    return normalize_age(age, transform.age_mean, transform.age_scale).numpy().astype(np.float64)


def gbm_design(b):
    return np.hstack([b.clin, b.flags, b.age, b.pca, b.rflag])


class MedianImputer:
    """Training-fold median imputation for clinical values and retinal PCA scores."""

    def __init__(self, natural):
        from sklearn.impute import SimpleImputer
        self.clin = SimpleImputer(strategy='median', keep_empty_features=True).fit(natural.clin)
        self.pca = SimpleImputer(strategy='median', keep_empty_features=True).fit(natural.pca)

    def full(self, b):
        return np.hstack([self.clin.transform(b.clin), b.flags, b.age, self.pca.transform(b.pca), b.rflag])

    def clinical(self, b):
        return np.hstack([self.clin.transform(b.clin), b.flags, b.age])

    def retinal(self, b):
        return np.hstack([self.pca.transform(b.pca), b.age])


class MiceImputer:
    """IterativeImputer with posterior sampling, one fitted imputer per imputation."""

    def __init__(self, natural, seed, imputations=MICE_PARAMETERS['imputations']):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import BayesianRidge
        x = np.hstack([natural.clin, natural.pca, natural.age])
        self.models, self.max_iter_reached = [], 0
        for m in range(imputations):
            model = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True,
                                     max_iter=MICE_PARAMETERS['max_iter'], tol=MICE_PARAMETERS['tol'],
                                     initial_strategy=MICE_PARAMETERS['initial_strategy'],
                                     imputation_order=MICE_PARAMETERS['imputation_order'],
                                     keep_empty_features=True, random_state=int(seed) + m)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model.fit(x)
            self.max_iter_reached += int(any('Early stopping criterion not reached' in str(w.message)
                                             for w in caught))
            self.models.append(model)

    def full(self, b, m):
        x = np.hstack([b.clin, b.pca, b.age])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            filled = self.models[m].transform(x)
        require(filled.shape == x.shape and np.isfinite(filled).all())
        clin, pca = filled[:, :43], filled[:, 43:43 + PCA_COMPONENTS]
        # Visible values are never altered by imputation.
        require(np.array_equal(clin[b.flags == 1], b.clin[b.flags == 1]))
        return np.hstack([clin, b.flags, b.age, pca, b.rflag])


# Fitting

def fit_gbm(x, y, fit_rows, x_test, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    require(set(np.unique(y[fit_rows])) == {0.0, 1.0})
    model = HistGradientBoostingClassifier(**GBM_PARAMETERS, random_state=int(seed))
    model.fit(x[fit_rows], y[fit_rows])
    p = model.predict_proba(x_test)[:, 1]
    require(p.shape == (len(x_test),) and np.isfinite(p).all())
    return p


FALLBACK_C = 1.0  # the project's fixed-probe strength (bran_r7_fixed_state_p1.fixed_probe)
TUNING_OUTCOMES = ('all_inner_folds', 'complete_inner_folds_only', 'fixed_C_1')


def tuned_logistic(x_train, y_train, obs_train, inner_train, x_test, seed=SEEDS['logistic']):
    """Inner-fold tuned logistic from bran_matched_screening_kernel_v1 on a stacked design.

    Prespecified handling of degenerate tuning, recorded in diagnostics. The
    kernel rejects every C when an inner fold lacks one class. Then C is
    selected by the same kernel over only the inner folds whose validation part
    holds both classes (at least two such folds). If fewer than two exist, or
    every candidate still fails, C is fixed at 1.0. The final model is always
    fitted on all observed outer-training copies.
    Returns (probabilities, selected C, tuning outcome).
    """
    m, t = len(x_train), len(x_test)
    x = np.vstack([x_train, x_test])
    y = np.concatenate([np.where(obs_train, y_train, np.nan), np.full(t, np.nan)])
    observed = np.concatenate([obs_train, np.zeros(t, bool)])
    inner = np.concatenate([np.asarray(inner_train, np.int64), np.full(t, -1, np.int64)])
    train, test = np.arange(m), np.arange(m, m + t)
    try:
        p, diag = readout.fit_predict(x, y, observed, train, test, inner, 'logistic', seed)
        return np.asarray(p, dtype=np.float64), diag['selected_C'], TUNING_OUTCOMES[0]
    except ValueError as exc:
        if str(exc) != readout._FAMILY_FAILURE:
            raise
    fit = train[observed[train]]
    require(len(fit) >= 2 and set(np.unique(y[fit])) == {0.0, 1.0})
    good = [f for f in np.unique(inner[train])
            if set(np.unique(y[fit[inner[fit] == f]])) == {0.0, 1.0}]
    chosen, outcome = FALLBACK_C, TUNING_OUTCOMES[2]
    if len(good) >= 2:
        subset = train[np.isin(inner[train], good)]
        try:
            chosen, _, _ = readout._select_logistic_c(x, y, observed, subset, inner, seed)
            outcome = TUNING_OUTCOMES[1]
        except ValueError as exc:
            if str(exc) != readout._FAMILY_FAILURE:
                raise
    model = readout._fit_logistic(x, y, fit, chosen, seed)
    require(model is not None)
    p = np.asarray(model.predict_proba(x[test])[:, 1], dtype=np.float64)
    require(p.shape == (t,) and np.isfinite(p).all())
    return p, chosen, outcome


def refit_logistic(x_train, y_train, obs_train, x_test, c, seed=SEEDS['logistic']):
    """Refit the tuned family at an already selected C (MICE imputations 1 to 4)."""
    fit = np.flatnonzero(obs_train)
    model = readout._fit_logistic(np.asarray(x_train, float), np.asarray(y_train, float), fit, c, seed)
    require(model is not None)
    p = model.predict_proba(np.asarray(x_test, float))[:, 1]
    require(np.isfinite(p).all())
    return p


def late_fusion(p_clin, p_ret, clin_present, ret_present):
    """Average tuned clinical and retinal models over the modalities that are present."""
    require(p_clin.shape == p_ret.shape == clin_present.shape == ret_present.shape)
    require(np.all(clin_present | ret_present))
    out = np.where(clin_present, p_clin, p_ret)
    both = clin_present & ret_present
    if both.any():
        out[both] = readout.late_fusion_average(p_clin[both], p_ret[both])
    return out
