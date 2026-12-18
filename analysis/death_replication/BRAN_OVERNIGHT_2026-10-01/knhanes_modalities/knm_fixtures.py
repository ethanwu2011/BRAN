"""Synthetic KNHANES-shaped fixtures and a stand-in encoder for the self-test.

Every value comes from a seeded random number generator. No real participant
data, file or checkpoint is used. Column names, code books and year-specific
examination windows follow the KDCA guides, so the same assembly and kernel
code paths run as in execute mode.

Planted signals (known truth for the tests)
- eye visual acuity worsens with a glycemic factor that moves glucose and ALT
- audiometry worsens with a kidney factor that moves BUN and creatinine
- grip strength falls with an anemia factor that moves hemoglobin, HCT, RBC
- phase angle has no latent signal and is the null control
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np

import knm_protocol as P
from knm_sources import required_for

PHASE5_YEARS = (2010, 2011, 2012)
PHASE9_YEARS = (2022, 2023)


def _codes_from_logmar(logmar, rng):
    table = sorted((v, k) for k, v in P.VA_LOGMAR.items() if k <= 12)
    values = np.asarray([v for v, _ in table]); codes = np.asarray([k for _, k in table])
    idx = np.abs(logmar[:, None] - values[None, :]).argmin(1)
    out = codes[idx].astype(float)
    worse = rng.random(len(out)) < 0.01
    out[worse] = rng.choice([13, 14, 15, 16], size=int(worse.sum()))
    return out


def make_year(year: int, n: int, rng: np.random.Generator, *, phase5: bool):
    psus_per_stratum, n_strata = 4, 12
    stratum = rng.integers(1, n_strata + 1, size=n)
    psu_in = rng.integers(0, psus_per_stratum, size=n)
    psu = np.asarray([f'P{year % 100:02d}{s:02d}{p}' for s, p in zip(stratum, psu_in)], dtype='U')
    household = np.asarray([f'{p}H{i // 3:04d}' for i, p in enumerate(psu)], dtype='U')
    pid = np.asarray([f'{h}M{i % 3}' for i, h in enumerate(household)], dtype='U')
    age = np.where(rng.random(n) < 0.72, rng.integers(40, 81, size=n), rng.integers(5, 40, size=n)).astype(float)
    sex = rng.integers(1, 3, size=n).astype(float)
    female = sex == 2
    g, k, a, i, l = (rng.standard_normal(n) for _ in range(5))
    noise = lambda s: rng.standard_normal(n) * s
    hb = 14.6 - 1.4 * female - 0.8 * a + noise(0.6)
    labs = {
        'HE_HB': hb,
        'HE_HCT': 3.0 * hb + noise(1.0),
        'HE_RBC': hb / 3.0 + noise(0.15),
        'HE_MCV': 90.0 + noise(3.0),
        'HE_MCH': 30.0 + noise(1.0),
        'HE_MCHC': 33.0 + noise(0.8),
        'HE_WBC': np.exp(np.log(6.0) + 0.25 * i + noise(0.15)),
        'HE_Bplt': 250.0 + 20.0 * i + noise(45.0),
        'HE_alt': np.exp(np.log(20.0) + 0.4 * l + 0.25 * g + noise(0.3)),
        'HE_ast': np.exp(np.log(22.0) + 0.3 * l + noise(0.25)),
        'HE_BUN': 15.0 + 3.0 * k + 0.05 * (age - 50) + noise(2.0),
        'HE_crea': np.exp(np.log(0.9) - 0.15 * female + 0.2 * k + 0.004 * (age - 50) + noise(0.08)),
        'HE_glu': np.exp(np.log(95.0) + 0.15 * g + 0.002 * (age - 50) + noise(0.06)),
    }
    for name in labs:
        labs[name] = np.where(rng.random(n) < 0.03, np.nan, np.round(labs[name], 2))
    no_blood = rng.random(n) < 0.05
    for name in labs:
        labs[name][no_blood] = np.nan
    fasting = np.where(rng.random(n) < 0.8, rng.integers(8, 15, size=n), rng.integers(1, 8, size=n)).astype(float)
    bmi = np.round(23.5 + 3.0 * rng.standard_normal(n) + 1.0 * g, 1)
    height = np.round(np.where(female, 157.0, 170.0) + 6.0 * rng.standard_normal(n), 1)
    prg = np.where(female & (age < 45), np.where(rng.random(n) < 0.03, 1.0, 0.0), np.where(female, 0.0, 8.0))
    weight = np.round(np.exp(np.log(1000.0) + 0.5 * rng.standard_normal(n)), 2)
    weight[rng.random(n) < 0.05] = np.nan

    def diag(prob):
        yes = rng.random(n) < prob
        unknown = rng.random(n) < 0.01
        if phase5:
            no_code = np.where(rng.random(n) < 0.5, 8.0, 0.0)
        else:
            no_code = np.where(age < 19, 8.0, 0.0)
        return np.where(unknown, 9.0, np.where(yes, 1.0, no_code))
    logistic = lambda z: 1.0 / (1.0 + np.exp(-z))
    cols = {
        'ID': pid, 'ID_fam': household, 'year': np.full(n, float(year)), 'age': age, 'sex': sex,
        'psu': psu, 'kstrata': stratum.astype(float), 'wt_itvex': weight, 'HE_prg': prg,
        'HE_fst': fasting, 'HE_ht': height, 'HE_BMI': bmi,
        'DI1_dg': diag(logistic(-3.0 + 0.06 * (age - 40) + 0.5 * g)),
        'DI2_dg': diag(logistic(-2.5 + 0.03 * (age - 40))),
        'DE1_dg': diag(logistic(-3.5 + 0.04 * (age - 40) + 1.2 * g)),
        'DN1_dg': diag(logistic(-4.5 + 0.8 * k)),
        **labs,
    }
    # Eye examination, presenting visual acuity.
    logmar = np.clip(0.05 + 0.006 * (age - 40) + 0.09 * g + noise(0.12), -0.1, 1.7)
    right = _codes_from_logmar(logmar + noise(0.05), rng)
    left = _codes_from_logmar(logmar + noise(0.05), rng)
    right[rng.random(n) < 0.02] = 99.0
    e_ex = np.where(rng.random(n) < 0.95, 1.0, np.nan)
    eye = {'E_ex': e_ex, 'E_Cr_1': right, 'E_Cl_1': left}
    if not phase5:
        window = (age >= 60) if year == 2022 else ((age >= 40) & (age <= 59))
        for name in ('E_Cr_1', 'E_Cl_1'):
            eye[name] = np.where(window, eye[name], 88.0)
        cols.update(eye)
        alt = cols['HE_alt']
        cols['HE_alt_etc'] = np.asarray(['<5' if (np.isfinite(v) and v < 6) else '' for v in alt], dtype='U')
        # Audiometry (12 and over in both years).
        pta = 8.0 + 0.45 * np.maximum(age - 40, 0) + 4.0 * k + noise(5.0)
        cols['T_ex'] = np.where(age >= 12, 1.0, np.nan)
        for side in ('R', 'L'):
            cols[f'T_HR_EX_{side}'] = np.where(age >= 12, np.where(rng.random(n) < 0.97, 1.0, 0.0), np.nan)
        for f in P.AUDIO_FREQUENCIES:
            cols[f'T_HR{f}_pass'] = np.where(rng.random(n) < 0.96, 0.0, 1.0)
            for side in ('RT', 'LT'):
                v = np.round(pta + (int(f) / 1000.0) * 2.0 + noise(3.0) / 1.0)
                v = np.where(rng.random(n) < 0.01, np.nan, v)        # no response
                cols[f'T_HR{f}_{side}'] = np.where(age >= 12, np.clip(v, -10, 110), np.nan)
        # Grip strength (2022 age 10 and over, 2023 age 65 and over).
        grip_ok = (age >= 10) if year == 2022 else (age >= 65)
        grip = 40.0 - 14.0 * female - 0.35 * (age - 65) + 0.15 * (height - 165) - 2.5 * a + noise(3.5)
        for name in P.GRIP_HEADERS:
            vals = np.round(grip + noise(1.2), 1)
            vals = np.where(rng.random(n) < 0.02, np.nan, vals)
            cols[name] = np.where(grip_ok, vals, np.nan)
        # Body composition phase angle, null control.
        cols['BIA_ex'] = np.where(prg == 1, 2.0, np.where(rng.random(n) < 0.92, 1.0, 3.0))
        cols['BIA_WBPA50'] = np.round(5.5 - 0.6 * female - 0.03 * (age - 50) + noise(0.6), 1)
        if year == 2022:
            psu_keep = np.asarray([int(hashlib.sha256(p.encode()).hexdigest(), 16) % 10 < 7 for p in psu])
            cols['wt_bia'] = np.where(psu_keep, weight * 1.3, np.nan)
        return cols, None
    eye_rows = np.flatnonzero(age >= 5)
    eye_cols = {'ID': pid[eye_rows], 'ID_fam': household[eye_rows], 'year': np.full(len(eye_rows), float(year)),
                'age': age[eye_rows], 'sex': sex[eye_rows], 'psu': psu[eye_rows],
                'kstrata': stratum[eye_rows].astype(float),
                **{k: v[eye_rows] for k, v in eye.items()}}
    return cols, eye_cols


def make_fixture(seed: int = 7, n_phase5: int = 2000, n_phase9: int = 2600):
    rng = np.random.default_rng(seed)
    all_cols, eye_cols = {}, {}
    for year in PHASE5_YEARS:
        all_cols[year], eye_cols[year] = make_year(year, n_phase5, rng, phase5=True)
    for year in PHASE9_YEARS:
        all_cols[year], _ = make_year(year, n_phase9, rng, phase5=False)
    for year, cols in all_cols.items():
        names = set(cols)
        missing = [n for n in required_for(year, 'all') if n not in names]
        assert not missing, missing
    return all_cols, eye_cols


def synthetic_metadata(all_cols, eye_cols):
    """Row-free header metadata shaped like BRAN_KNHANES_METADATA_V1 tables."""
    tables = []
    def describe(cols):
        out = []
        for name, value in cols.items():
            kind = 'text' if np.asarray(value).dtype.kind in 'SU' else 'numeric'
            out.append({'name': name, 'label': name, 'type': kind})
        return out
    for year, cols in all_cols.items():
        tables.append({'year': year, 'module': 'all', 'member': None, 'columns': describe(cols),
                       'schema_sha256': f'synthetic-{year}-all'})
    for year, cols in eye_cols.items():
        tables.append({'year': year, 'module': 'eye', 'member': None, 'columns': describe(cols),
                       'schema_sha256': f'synthetic-{year}-eye'})
    return {'schema': 'bran-knhanes-metadata-v1', 'patient_rows_decoded': False, 'tables': tables}


class FakeEncoder:
    """Deterministic nonlinear map from the 21-field labs plus typed age to 192 dims."""

    def __init__(self, seed: int = 11):
        rng = np.random.default_rng(seed)
        self.w1 = rng.standard_normal((22, 96)) / np.sqrt(22)
        self.b1 = rng.standard_normal(96) * 0.1
        self.w2 = rng.standard_normal((96, P.STATE_DIM)) / np.sqrt(96)
        self.center = None

    def infer(self, physiological):
        values = np.asarray(physiological['values'], float)
        observed = np.asarray(physiological['observed'], bool)
        x = np.where(observed, np.log(np.maximum(np.abs(values), 1e-3)), 0.0)
        if self.center is None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # unmapped registry fields are all missing
                mu = np.nanmean(np.where(observed, x, np.nan), 0)
                sd = np.nanstd(np.where(observed, x, np.nan), 0)
            self.center = (np.where(np.isfinite(mu), mu, 0.0), np.where(np.isfinite(sd) & (sd > 0), sd, 1.0))
        mu, sd = self.center
        z = np.where(observed, (x - mu) / sd, 0.0)
        age = np.where(physiological['age_kind'] == 0, physiological['age_value'], 80.0)
        feats = np.column_stack((z, ((age - 50.0) / 20.0)[:, None]))
        state = np.tanh(feats @ self.w1 + self.b1) @ self.w2
        available = observed.any(1)
        state[~available] = 0.0
        return state.astype(np.float32), available
