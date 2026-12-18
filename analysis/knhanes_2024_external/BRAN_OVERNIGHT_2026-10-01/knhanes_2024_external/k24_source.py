"""Cohort assembly from hash-checked KNHANES tables. Writes no files.

2022 to 2023 reuse the phase-9 adapter unchanged. The adapter is
locked to those two years, so 2024 runs the same per-year body through
``prepare_year``, which tests prove equal to the adapter for 2022 and 2023.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from k24_common import ENDPOINTS, MAPPED_FIELDS, Private, adult, readonly, require, CANONICAL_INDEX
import bran_knhanes_phase9_adapter as adapter
import bran_knhanes_phase9_source as phase9_source
from bran_knhanes_input_kernel_v1 import prepare_inputs
from bran_knhanes_screening_inputs_v1 import labels as endpoint_labels
from bran_knhanes_target_v1 import prepare_target

LABEL_COLUMNS = tuple(spec[0] for spec in ENDPOINTS.values())
CODE_VARIABLES = ('sex', 'HE_prg') + LABEL_COLUMNS


@dataclass(frozen=True, repr=False)
class Cohort(Private):
    name: str
    values: np.ndarray
    observed: np.ndarray
    age: np.ndarray
    input_eligible: np.ndarray
    sex: np.ndarray
    pregnant: np.ndarray
    hb: np.ndarray
    hb_eligible: np.ndarray
    anaemia: np.ndarray
    anaemia_domain: np.ndarray
    labels: object
    weight: np.ndarray
    stratum: np.ndarray
    psu: np.ndarray
    folds: object
    years: np.ndarray
    code_sets: object

    @property
    def n(self):
        return len(self.age)

    def sex_domain(self, domain):
        require(domain in ('all', 'men', 'women'), 'domain_invalid')
        if domain == 'all':
            return np.ones(self.n, dtype=bool)
        return self.sex == (1.0 if domain == 'men' else 2.0)


def build_table(columns, required, measurements):
    """Mirror of the screening loader table shape for the phase-9 adapter."""
    n = len(columns['age'])
    return MappingProxyType({
        'columns': MappingProxyType({k: columns[k] for k in required}),
        'exact_observed': MappingProxyType({k: readonly(np.isfinite(columns[k])) for k in measurements}),
        'imputed': MappingProxyType({k: readonly(np.zeros(n, bool)) for k in measurements}),
        'target_original_observed': readonly(np.ones(n, bool)), 'target_observation_contract': True})


def decode_columns(frame, headers, mapping_row):
    """Select required columns from a decoded frame with the phase-9 helpers."""
    required, measurements = phase9_source._needed(mapping_row, headers)
    require(all(k.casefold() in headers and headers[k.casefold()]['type'] == 'numeric' for k in LABEL_COLUMNS),
            'label_columns_not_numeric')
    columns = phase9_source._frame_columns(frame, required + list(LABEL_COLUMNS), headers)
    return columns, required, measurements


def prepare_year(table, binding, year):
    """The per-year body of ``bran_knhanes_phase9_adapter.prepare`` for one year."""
    columns, lookup, _ = adapter._headers(table)
    candidate_rows, rules = adapter._rules(binding, lookup)
    numeric = {name: columns[lookup[name.casefold()]].astype(np.float64, copy=False) for name in adapter._NUMERIC}
    keep = np.isfinite(numeric['wt_itvex']) & (numeric['wt_itvex'] > 0.0)
    require(bool(keep.any()), 'year_no_positive_weight')
    require(bool(np.isfinite(numeric['year'][keep]).all()) and bool((numeric['year'][keep] == year).all())
            and bool(np.isfinite(numeric['kstrata'][keep]).all())
            and bool((numeric['kstrata'][keep] == np.floor(numeric['kstrata'][keep])).all()), 'year_design_invalid')
    identifiers = {name: adapter._text(columns[lookup[name.casefold()]][keep]) for name in adapter._TEXT}
    source_names = [rule.source_column for rule in rules]
    require(all(columns[name].dtype.kind in 'fiu' for name in source_names), 'input_not_numeric')
    raw = np.column_stack([columns[name][keep].astype(np.float64, copy=False) for name in source_names])
    require(all(name in table['exact_observed'] and name in table['imputed'] for name in source_names),
            'observation_flags_missing')
    exact = np.column_stack([table['exact_observed'][name][keep] for name in source_names])
    imputed = np.column_stack([table['imputed'][name][keep] for name in source_names])
    for index, row in enumerate(candidate_rows):
        companion = row.get('companion_column')
        if companion is not None:
            key = lookup.get(companion.casefold())
            require(key is not None and columns[key].dtype.kind in 'SU', 'companion_invalid')
            nonempty = np.asarray([bool((item.decode('utf-8') if isinstance(item, bytes) else item).strip())
                                   for item in columns[key][keep]], bool)
            exact[nonempty, index] = False
    inputs = prepare_inputs(raw, tuple(source_names), exact, imputed, numeric['age'][keep], rules,
                            mask_pattern='whole_cbc')
    targets = prepare_target(numeric['HE_HB'][keep], numeric['age'][keep], numeric['sex'][keep],
                             numeric['HE_prg'][keep], table['target_original_observed'][keep])
    return inputs, targets, numeric, identifiers, keep


def _side(columns_by_year, years):
    """Sex, pregnancy, endpoint labels and raw code sets for positive-weight rows."""
    sex, prg, labs, codes = [], [], {e: [] for e in ENDPOINTS}, {v: set() for v in CODE_VARIABLES}
    for year in years:
        c = columns_by_year[year]
        keep = np.isfinite(c['wt_itvex']) & (c['wt_itvex'] > 0)
        for v in CODE_VARIABLES:
            x = np.asarray(c[v][keep], dtype=np.float64)
            codes[v].update(float(u) for u in np.unique(x[np.isfinite(x)]))
        # The 2022 to 2023 label kernel accepts only 0, 1, 8 and 9. Fail with a
        # named code before it raises a generic error.
        for column in LABEL_COLUMNS:
            require(codes[column] <= {0.0, 1.0, 8.0, 9.0}, 'value_domain_endpoint_codes')
        sex.append(np.asarray(c['sex'][keep], dtype=np.float64))
        prg.append(np.asarray(c['HE_prg'][keep], dtype=np.float64))
        for e, spec in ENDPOINTS.items():
            labs[e].append(endpoint_labels(np.asarray(c[spec[0]][keep], dtype=np.float64),
                                           np.asarray(c['age'][keep], dtype=np.float64), e))
    return (np.concatenate(sex), np.concatenate(prg),
            MappingProxyType({e: readonly(np.concatenate(v)) for e, v in labs.items()}),
            MappingProxyType({v: frozenset(s) for v, s in codes.items()}))


def _cohort(name, inputs, targets, hb, weight, stratum, psu, folds, years, sex, prg, labels, codes):
    n = len(inputs.ages)
    require(all(len(a) == n for a in (hb, weight, stratum, psu, years, sex, prg)), 'cohort_length')
    require(all(len(v) == n for v in labels.values()), 'cohort_label_length')
    require(bool(np.all(weight > 0)) and bool(np.isfinite(weight).all()), 'cohort_weight')
    pregnant = (sex == 2.0) & (prg == 1.0)
    return Cohort(name, readonly(inputs.clinical_values), readonly(inputs.clinical_mask), readonly(inputs.ages),
                  readonly(inputs.eligible), readonly(sex), readonly(pregnant), readonly(hb),
                  readonly(targets.eligible), readonly(targets.low),
                  readonly(targets.low_definition_available & ~pregnant), labels, readonly(weight),
                  readonly(np.asarray(stratum, dtype=np.int64)), readonly(np.asarray(psu, dtype=np.int64)),
                  None if folds is None else readonly(np.asarray(folds, dtype=np.int64)),
                  readonly(np.asarray(years, dtype=np.int64)), codes)


def train_cohort(tables, columns_by_year, binding):
    """2022 and 2023 through the unchanged phase-9 adapter (pooled weight wt_itvex/2)."""
    prepared = adapter.prepare(phase9_source.PrivatePhase9SourceTables(MappingProxyType(dict(tables))), binding)
    sex, prg, labels, codes = _side(columns_by_year, (2022, 2023))
    return _cohort('train_2022_2023', prepared.inputs, prepared.target_masks, prepared.hemoglobin,
                   prepared.design_weights, prepared.stratum_groups, prepared.psu_groups, prepared.folds,
                   prepared.years, sex, prg, labels, codes)


def design_codes(year, psu_strings, strata):
    """Integer survey design codes for one year. No singleton-stratum repair."""
    keys = np.asarray([f'{year}:{p}' for p in psu_strings])
    _, psu = np.unique(keys, return_inverse=True)
    strata = np.asarray(strata, dtype=np.int64)
    for code in np.unique(psu):
        require(np.unique(strata[psu == code]).size == 1, 'test_design_psu_crosses_strata')
    for s in np.unique(strata):
        require(np.unique(psu[strata == s]).size >= 2, 'test_design_singleton_stratum')
    return strata, psu.astype(np.int64)


def test_cohort(table, columns, binding, year=2024):
    inputs, targets, numeric, identifiers, keep = prepare_year(table, binding, year)
    strata, psu = design_codes(year, identifiers['psu'], numeric['kstrata'][keep])
    sex, prg, labels, codes = _side({year: columns}, (year,))
    return _cohort(f'test_{year}', inputs, targets, numeric['HE_HB'][keep], numeric['wt_itvex'][keep],
                   strata, psu, None, numeric['year'][keep].astype(np.int64), sex, prg, labels, codes)


def value_domain_gate(train, test):
    """2024 categorical codes must be a subset of the 2022 to 2023 codes. Pass or fail only."""
    out = {}
    for v in CODE_VARIABLES:
        out[v] = 'pass' if test.code_sets[v] <= train.code_sets[v] else 'fail'
    ages = test.age[np.isfinite(test.age)]
    out['age_integer_1_to_80'] = 'pass' if bool(np.all((ages == np.floor(ages)) & (ages >= 1) & (ages <= 80))) else 'fail'
    out['year_single_value'] = 'pass' if bool(np.all(test.years == test.years[0])) else 'fail'
    out['status'] = 'pass' if all(x == 'pass' for x in out.values()) else 'fail'
    return out


def unit_gate(train, test, bounds):
    """Median ratio of each mapped input and of the target among adults. Pass or fail only."""
    lo, hi = bounds
    out = {}
    for field in MAPPED_FIELDS + ('hemoglobin',):
        if field == 'hemoglobin':
            a = train.hb[train.hb_eligible]
            b = test.hb[test.hb_eligible]
        else:
            slot = CANONICAL_INDEX[field]
            a = train.values[adult(train.age) & train.observed[:, slot], slot]
            b = test.values[adult(test.age) & test.observed[:, slot], slot]
        if len(a) < 20 or len(b) < 20:
            out[field] = 'not_checkable_lt20_observed'
            continue
        ma, mb = float(np.median(a)), float(np.median(b))
        if ma <= 0:
            out[field] = 'pass' if mb <= 0 else 'fail'
            continue
        out[field] = 'pass' if lo <= mb / ma <= hi else 'fail'
    out['status'] = 'fail' if any(v == 'fail' for v in out.values()) else 'pass'
    return out
