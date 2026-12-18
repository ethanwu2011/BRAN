"""Source checks, hash-checked readers and frame assembly for knhanes_modalities.

The module has two parts.

1. Execute-only readers (``bind_sources``, ``load_columns``). They reuse the
   existing KNHANES readers without modification.
   ``run_bran_community_bp_preflight_c2.authenticate`` and its source
   path for the phase-5 SAS tables, ``bran_knhanes_phase9_source`` for the
   phase-9 archives, ``audit_knhanes_metadata_v1.read_metadata`` for the
   header replay that precedes every row decode, and
   ``bran_community_bp_contract_c1.validate_all_eye_linkage`` for the exact
   ALL to EYE join. The self-test never calls them.

2. Frame assembly (``check_header_contract``, ``assemble_block``). These take
   numeric and text vectors keyed by exact requested header names and return
   in-memory frames. The self-test drives them with synthetic columns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

import bran_knhanes_phase5_labs_v1 as labs
import knm_protocol as P

ROOT = Path('$BRAN_WORKSPACE')
ADMISSION = ROOT / 'BRAN_KNHANES_SOURCE_ADMISSION_2026-09-20.json'
METADATA = ROOT / 'BRAN_KNHANES_METADATA_V1' / 'metadata.json'


class SourceContractError(ValueError):
    """Raised with a fixed error code. The message never holds row values."""


def fail(message: str) -> None:
    raise SourceContractError(message)


TEXT = frozenset({'ID', 'ID_fam', 'psu', 'HE_alt_etc'})
CORE = ('ID', 'ID_fam', 'year', 'age', 'sex', 'psu', 'kstrata', 'wt_itvex', 'HE_prg',
        'HE_fst', 'HE_ht', 'HE_BMI', *P.HEALTHY_REFERENCE['diagnosis_headers'], *P.LAB_SOURCES)
EYE_OUTCOME = ('E_ex', 'E_Cr_1', 'E_Cl_1')
AUDIO = ('T_ex', 'T_HR_EX_R', 'T_HR_EX_L',
         *(f'T_HR{f}_pass' for f in P.AUDIO_FREQUENCIES),
         *(f'T_HR{f}_{s}' for s in ('RT', 'LT') for f in P.AUDIO_FREQUENCIES))
PHASE9_EXTRA = ('HE_alt_etc', *EYE_OUTCOME, *AUDIO, *P.GRIP_HEADERS, 'BIA_ex', 'BIA_WBPA50')

REQUIRED = {
    ('phase5', 'all'): CORE,
    ('phase5', 'eye'): ('ID', 'ID_fam', 'year', 'age', 'sex', 'psu', 'kstrata', *EYE_OUTCOME),
    (2022, 'all'): CORE + PHASE9_EXTRA + ('wt_bia',),
    (2023, 'all'): CORE + PHASE9_EXTRA,
}


def required_for(year: int, module: str) -> tuple[str, ...]:
    key = ('phase5', module) if year in P.YEAR_BLOCKS['phase5_2010_2012'] else (year, module)
    if key not in REQUIRED:
        fail(f'no_header_contract_for_{year}_{module}')
    return REQUIRED[key]


def check_header_contract(columns_meta: list[Mapping[str, Any]], year: int, module: str) -> None:
    """Raise unless every required header exists exactly once with its type."""
    lookup: dict[str, Mapping[str, Any]] = {}
    for column in columns_meta:
        key = str(column['name']).casefold()
        if key in lookup:
            fail(f'duplicate_header_in_{year}_{module}')
        lookup[key] = column
    for name in required_for(year, module):
        column = lookup.get(name.casefold())
        if column is None:
            fail(f'missing_required_header_{name}_in_{year}_{module}')
        expected = 'text' if name in TEXT else 'numeric'
        if column['type'] != expected:
            fail(f'header_type_mismatch_{name}_in_{year}_{module}')


def metadata_contract(metadata: Mapping[str, Any]) -> dict:
    """Header-only check for every bound year and module. No rows are read."""
    if metadata.get('schema') != 'bran-knhanes-metadata-v1' or metadata.get('patient_rows_decoded') is not False:
        fail('metadata_schema_or_row_flag_mismatch')
    checked = []
    for year in (2010, 2011, 2012):
        for module in ('all', 'eye'):
            rows = [t for t in metadata['tables'] if t.get('year') == year and t.get('module') == module
                    and t.get('member') is None]
            if len(rows) != 1:
                fail(f'phase5_table_not_unique_{year}_{module}')
            check_header_contract(rows[0]['columns'], year, module)
            checked.append([year, module, rows[0]['schema_sha256']])
    for year in (2022, 2023):
        rows = [t for t in metadata['tables'] if t.get('year') == year and t.get('module') == 'all']
        if len(rows) != 1:
            fail(f'phase9_table_not_unique_{year}')
        check_header_contract(rows[0]['columns'], year, 'all')
        checked.append([year, 'all', rows[0]['schema_sha256']])
    return {'checked_tables': checked}


def require_2024_binding(metadata: Mapping[str, Any]) -> None:
    """The 2024 replication is not available. This function always raises."""
    rows = [t for t in metadata.get('tables', []) if t.get('year') == 2024]
    if not rows:
        fail('blocked_2024_not_in_authenticated_metadata_inventory. '
             + P.BLOCKED_PIECES['year_2024_replication'])
    fail('blocked_2024_has_metadata_but_no_source_binding_admission_or_author_decision. '
         + P.BLOCKED_PIECES['year_2024_replication'])


# Execute-only readers (reused project readers).

def bind_sources() -> dict:
    """Check the hashes of metadata, guides and source files. No row is decoded."""
    import json
    import run_bran_community_bp_preflight_c2 as c2
    import bran_knhanes_phase9_source as phase9
    from run_bran_multisource_retinal_features_v2 import sha

    phase5_tables = c2.authenticate()                 # metadata, phase-5 guide and six source hashes
    admitted = phase9.authenticate_sources(ADMISSION)  # source admission file, binding, phase-9 guide and archives
    if sha(METADATA) != P.METADATA_SHA256:
        fail('metadata_sha256_mismatch')
    metadata = json.loads(METADATA.read_text(encoding='utf-8'))
    contract = metadata_contract(metadata)
    receipt = {
        'metadata_sha256': sha(METADATA),
        'phase5_guide_sha256': c2.GUIDE_SHA,
        'phase5_sources': [{k: t[k] for k in ('year', 'module', 'source_file', 'source_sha256', 'schema_sha256')}
                           for t in phase5_tables],
        'phase9_authentication': {k: (list(v) if isinstance(v, tuple) else v)
                                  for k, v in dict(admitted.receipt).items()},
        'header_contract': contract,
        'source_scope': 'knhanes_modalities_association_study_2026_10_01_primary_agent_confirmed_user_scope',
    }
    if receipt['phase5_guide_sha256'] != P.PHASE5_GUIDE_SHA256:
        fail('phase5_guide_pin_mismatch')
    if receipt['phase9_authentication'].get('guide_sha256') != P.PHASE9_GUIDE_SHA256:
        fail('phase9_guide_pin_mismatch')
    return {'phase5_tables': phase5_tables, 'phase9': admitted, 'metadata': metadata, 'receipt': receipt}


def _read_phase5(table: Mapping[str, Any], names: tuple[str, ...], reader_factory: Callable) -> dict:
    import run_bran_community_bp_preflight_c2 as c2
    import audit_knhanes_metadata_v1 as metadata
    import bran_knhanes_phase9_source as boundary
    from run_bran_multisource_retinal_features_v2 import sha

    path = c2._safe_source_path(table['source_file'])
    if sha(path) != table['source_sha256']:
        fail('phase5_source_sha256_mismatch')
    check_header_contract(table['columns'], int(table['year']), table['module'])
    headers = boundary._header_lookup(table['columns'])
    with path.open('rb') as stream:            # header replay precedes any row decode
        if metadata.read_metadata(stream, reader_factory) != table['columns']:
            fail('phase5_header_replay_mismatch')
    with path.open('rb') as stream:
        reader = reader_factory(stream, convert_header_text=False, blank_missing=False)
        try:
            if getattr(reader, '_current_row_in_file_index', None) != 0:
                fail('phase5_reader_not_at_row_zero')
            frame = reader.read()
        finally:
            reader.close()
    columns = dict(boundary._frame_columns(frame, list(names), headers))
    del frame
    if not np.all(columns['year'] == table['year']):
        fail('phase5_year_column_mismatch')
    return columns


def _read_phase9(admitted: Any, year: int, names: tuple[str, ...], reader_factory: Callable) -> dict:
    import bran_knhanes_phase9_source as boundary
    rows = boundary._source_rows(admitted.binding, admitted.metadata)
    meta = [t for t in admitted.metadata['tables'] if t['year'] == year and t['module'] == 'all']
    if len(meta) != 1:
        fail(f'phase9_metadata_not_unique_{year}')
    check_header_contract(meta[0]['columns'], year, 'all')
    headers = boundary._header_lookup(meta[0]['columns'])
    frame = boundary._read_frame(admitted.source_paths[year], rows[year], meta[0]['columns'], reader_factory)
    columns = dict(boundary._frame_columns(frame, list(names), headers))
    del frame
    if not np.all(columns['year'] == year):
        fail('phase9_year_column_mismatch')
    return columns


def load_columns(bound: Mapping[str, Any], *, fd_quiet: bool, exclusive_lock_held: bool) -> dict:
    """Decode only the required headers. Must run inside quiet() and the lock."""
    from pandas.io.sas.sas7bdat import SAS7BDATReader
    if fd_quiet is not True or exclusive_lock_held is not True:
        fail('reader_requires_quiet_and_exclusive_lock')
    out: dict[Any, dict] = {}
    for table in bound['phase5_tables']:
        year, module = int(table['year']), table['module']
        out[(year, module)] = _read_phase5(table, required_for(year, module), SAS7BDATReader)
    for year in (2022, 2023):
        out[(year, 'all')] = _read_phase9(bound['phase9'], year, required_for(year, 'all'), SAS7BDATReader)
    return out


# Frame assembly.

@dataclass(frozen=True, repr=False)
class BlockFrame:
    """Per-block fit and design frame. Kept in memory only."""
    name: str
    year: np.ndarray
    age: np.ndarray
    female: np.ndarray
    weight_itvex: np.ndarray
    stratum: np.ndarray
    psu: np.ndarray
    healthy: np.ndarray
    height: np.ndarray
    bmi: np.ndarray
    labs13: np.ndarray
    physiological: Mapping[str, np.ndarray]
    outcomes: Mapping[str, tuple]
    extra_weights: Mapping[str, np.ndarray]

    def __repr__(self):
        return '<BlockFrame>'

    def __reduce__(self):
        raise TypeError('private_frame')

    @property
    def n(self) -> int:
        return int(self.year.shape[0])


def _text_values(value: np.ndarray) -> np.ndarray:
    out = []
    for item in np.asarray(value):
        if isinstance(item, (bytes, np.bytes_)):
            try:
                item = bytes(item).decode('utf-8')
            except UnicodeDecodeError:
                item = bytes(item).decode('cp949')
        out.append(str(item).strip())
    return np.asarray(out, dtype='U')


def prepare_physiology(columns: Mapping[str, np.ndarray]) -> dict:
    """Canonical phase-5 lab preparation plus the fasting and ALT report-limit rules."""
    lab_columns = {'age': np.asarray(columns['age'], dtype=np.float64)}
    for name in P.LAB_SOURCES:
        lab_columns[name] = np.asarray(columns[name], dtype=np.float64)
    prepared = labs.prepare(lab_columns)       # canonical typed-age helper (kinds 0, 2, 3)
    values = np.asarray(prepared['values'], dtype=np.float64).copy()
    observed = np.asarray(prepared['observed'], dtype=bool).copy()
    glucose = labs.FIELD_INDEX[P.GLUCOSE_FIELD]
    fasting = np.asarray(columns['HE_fst'], dtype=np.float64)
    observed[:, glucose] &= np.isfinite(fasting) & (fasting >= P.GLUCOSE_FASTING_MINIMUM_HOURS)
    if 'HE_alt_etc' in columns:
        companion = _text_values(columns['HE_alt_etc'])
        observed[:, labs.FIELD_INDEX[P.ALT_FIELD]] &= np.asarray([c == '' for c in companion], dtype=bool)
    values[~observed] = np.nan
    return {'values': values, 'observed': observed,
            'age_value': np.asarray(prepared['age_value']).copy(),
            'age_lower': np.asarray(prepared['age_lower']).copy(),
            'age_upper': np.asarray(prepared['age_upper']).copy(),
            'age_kind': np.asarray(prepared['age_kind']).copy()}


def fit_frame_mask(columns: Mapping[str, np.ndarray], physiology: Mapping[str, np.ndarray]) -> np.ndarray:
    lo, hi = P.FIT_FRAME['age_exact_years']
    age = physiology['age_value']
    sex = np.asarray(columns['sex'], dtype=np.float64)
    prg = np.asarray(columns['HE_prg'], dtype=np.float64)
    weight = np.asarray(columns['wt_itvex'], dtype=np.float64)
    kstrata = np.asarray(columns['kstrata'], dtype=np.float64)
    psu = _text_values(columns['psu'])
    mask = (physiology['age_kind'] == P.FIT_FRAME['age_kind_required']) & np.isfinite(age) \
        & (age >= lo) & (age <= hi)
    mask &= np.isfinite(sex) & np.isin(sex, P.FIT_FRAME['sex_codes'])
    mask &= ~(np.isfinite(prg) & (prg == P.FIT_FRAME['pregnant_code_excluded']))
    mask &= np.isfinite(weight) & (weight > 0)
    mask &= np.isfinite(kstrata) & (kstrata == np.floor(kstrata)) & (kstrata > 0)
    mask &= np.asarray([p != '' for p in psu], dtype=bool)
    mask &= physiology['observed'][:, list(P.LAB_SLOTS)].any(1)
    return mask


def _take(columns, mask):
    return {k: np.asarray(v)[mask] for k, v in columns.items()}


def harmonize_assay(cols: Mapping[str, np.ndarray], year: int) -> dict:
    """Apply the guide's 2022 onward AST and ALT researcher formulas."""
    if year not in P.ASSAY_HARMONIZATION['years']:
        fail(f'assay_harmonization_not_defined_for_{year}')
    out = dict(cols)
    for name, (slope, intercept) in P.ASSAY_HARMONIZATION['formulas'].items():
        raw = np.asarray(cols[name], dtype=np.float64)
        out[name] = np.where(np.isfinite(raw), slope * raw + intercept, np.nan)
    return out


def assemble_block(name: str, by_year: Mapping[int, Mapping[str, np.ndarray]],
                   eye_by_year: Mapping[int, Mapping[str, np.ndarray]] | None = None,
                   *, assay_harmonized: bool = False) -> BlockFrame:
    """Build the outcome-blind fit frame of one block and attach its outcomes.

    ``by_year`` maps each year to ALL-table columns.  ``eye_by_year`` maps
    phase-5 years to EYE-module columns that are joined by exact key only.
    ``assay_harmonized`` applies the phase-9 AST and ALT formulas first.
    """
    years = P.YEAR_BLOCKS[name]
    if set(by_year) != set(years):
        fail(f'block_{name}_year_set_mismatch')
    pieces = []
    for year in years:
        cols = harmonize_assay(by_year[year], year) if assay_harmonized else by_year[year]
        phys = prepare_physiology(cols)
        mask = fit_frame_mask(cols, phys)
        outcome_cols = dict(cols)
        if year in P.YEAR_BLOCKS['phase5_2010_2012']:
            if eye_by_year is None or year not in eye_by_year:
                fail('phase5_eye_columns_missing')
            outcome_cols.update(_linked_eye(cols, eye_by_year[year]))
        pieces.append((year, cols, phys, mask, outcome_cols))
    def cat(fn):
        return np.concatenate([fn(*p) for p in pieces])
    year = cat(lambda y, c, ph, m, o: np.full(int(m.sum()), y, dtype=np.int64))
    age = cat(lambda y, c, ph, m, o: ph['age_value'][m])
    female = cat(lambda y, c, ph, m, o: (np.asarray(c['sex'], float)[m] == 2).astype(float))
    w = cat(lambda y, c, ph, m, o: np.asarray(c['wt_itvex'], float)[m])
    strata = cat(lambda y, c, ph, m, o: np.asarray([f'{y}:{int(k)}' for k in np.asarray(c['kstrata'], float)[m]], dtype='U'))
    psu = cat(lambda y, c, ph, m, o: np.asarray([f'{y}:{p}' for p in _text_values(c['psu'])[m]], dtype='U'))
    healthy = cat(lambda y, c, ph, m, o: P.healthy_reference(c)[m])
    height = cat(lambda y, c, ph, m, o: np.asarray(c['HE_ht'], float)[m])
    bmi = cat(lambda y, c, ph, m, o: np.asarray(c['HE_BMI'], float)[m])
    physiological = {k: cat(lambda y, c, ph, m, o, k=k: ph[k][m]) for k in
                     ('values', 'observed', 'age_value', 'age_lower', 'age_upper', 'age_kind')}
    labs13 = np.where(physiological['observed'][:, list(P.LAB_SLOTS)],
                      physiological['values'][:, list(P.LAB_SLOTS)], np.nan)
    outcomes = {}
    for modality, spec in P.MODALITIES.items():
        blocks = spec['discovery_blocks'] + spec['replication_blocks']
        if name not in blocks:
            continue
        rule = P.OUTCOME_RULES[spec['outcome']]
        value = []; avail = []; weight = []
        for y, c, ph, m, o in pieces:
            v, a = rule(o)
            lo, hi = spec['age_range'][name]
            agev = ph['age_value']
            a = a & np.isfinite(agev) & (agev >= lo) & (agev <= hi)
            wname = spec['weight'][name]
            wv = np.asarray(c[wname], dtype=np.float64)
            a = a & np.isfinite(wv) & (wv > 0)
            value.append(v[m]); avail.append(a[m]); weight.append(np.where(a, wv, 0.0)[m])
        outcomes[modality] = (np.concatenate(value), np.concatenate(avail), np.concatenate(weight))
    extra = {}
    frame = BlockFrame(name, year, age, female, w, strata, psu, healthy, height, bmi, labs13,
                       physiological, outcomes, extra)
    _validate_frame(frame)
    return frame


def _linked_eye(all_cols: Mapping[str, np.ndarray], eye_cols: Mapping[str, np.ndarray]) -> dict:
    """Exact ALL to EYE join through the reused C1 linkage validator."""
    from bran_community_bp_contract_c1 import validate_all_eye_linkage
    link = validate_all_eye_linkage(
        all_id=np.asarray(all_cols['ID']), all_year=np.asarray(all_cols['year'], float),
        all_age=np.asarray(all_cols['age'], float), all_sex=np.asarray(all_cols['sex'], float),
        all_id_fam=np.asarray(all_cols['ID_fam']),
        eye_id=np.asarray(eye_cols['ID']), eye_year=np.asarray(eye_cols['year'], float),
        eye_age=np.asarray(eye_cols['age'], float), eye_sex=np.asarray(eye_cols['sex'], float),
        eye_id_fam=np.asarray(eye_cols['ID_fam']))
    n_all = np.asarray(all_cols['year']).shape[0]
    target = link.all_index_for_eye[link.linked]
    if len(np.unique(target)) != len(target):
        fail('eye_linkage_not_one_to_one')
    out = {}
    for name in EYE_OUTCOME:
        column = np.full(n_all, np.nan)
        column[target] = np.asarray(eye_cols[name], dtype=np.float64)[link.linked]
        out[name] = column
    return out


def _validate_frame(f: BlockFrame) -> None:
    n = f.n
    for item in (f.age, f.female, f.weight_itvex, f.stratum, f.psu, f.healthy, f.height, f.bmi):
        if item.shape != (n,):
            fail('frame_vector_shape_mismatch')
    if f.labs13.shape != (n, len(P.LAB_SOURCES)):
        fail('frame_lab_shape_mismatch')
    if not (np.all(f.weight_itvex > 0) and np.all(np.isfinite(f.age))):
        fail('frame_weight_or_age_invalid')
    for value, avail, weight in f.outcomes.values():
        if value.shape != (n,) or avail.shape != (n,) or weight.shape != (n,):
            fail('frame_outcome_shape_mismatch')
        if not (np.isfinite(value[avail]).all() and (weight[avail] > 0).all()):
            fail('frame_outcome_value_invalid')


__all__ = ['BlockFrame', 'assemble_block', 'bind_sources', 'load_columns', 'metadata_contract',
           'check_header_contract', 'require_2024_binding', 'prepare_physiology', 'SourceContractError']
