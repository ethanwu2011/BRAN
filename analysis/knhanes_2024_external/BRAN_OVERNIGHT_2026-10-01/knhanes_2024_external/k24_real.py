"""Execute-mode providers. Verify the KNHANES source files and the R7 checkpoint binding.

Constructors read only run records, hashes, zip directories and JSON specifications.
SAS headers are read in ``stage0`` and SAS rows only in ``load_train`` and
``load_test``, which the pipeline calls after protocol.json exists.
"""
from __future__ import annotations

import json
from pathlib import Path

from pandas.io.sas.sas7bdat import SAS7BDATReader

from k24_common import (ADMISSION_2022_2023, DEFAULT_ARCHIVE_2024, GUIDE_SHA256, KNHANES_SOURCE_ROOT, ROOT,
                        R7_FOLD0_CHECKPOINT_SHA256, R7_FOLD0_TRANSFORM_SHA256, SCOPE_2024, ContractError, canonical,
                        file_sha, require)
import k24_schema
import k24_source
from audit_knhanes_metadata_v1 import json_sha as metadata_json_sha

ADMISSION_2024_SCHEMA = 'bran-knhanes-2024-source-admission-v1'
HEAD_ORDER_SHA256 = '8a1d8e483478a636d607c439e51eaf265eb26b240df353e45e865bc850877297'
ADMISSION_2024_KEYS = {'schema', 'archive_path', 'archive_sha256', 'member_basename', 'guide_path', 'guide_sha256',
                       'permission_confirmed', 'pledge_covers_2024', 'never_opened_by_bran_before_protocol',
                       'scope', 'confirmed_by', 'confirmed_on'}


def _read_json(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 5_000_000, 'json_contract_unreadable')
    return json.loads(path.read_text(encoding='utf-8'))


def authenticate_2024(admission_path):
    """Read the 2024 permission file. Raises unless the user confirmed that the data-use pledge covers 2024."""
    path = Path(admission_path) if admission_path is not None else None
    require(path is not None and path.is_file() and not path.is_symlink(), 'knhanes_2024_admission_missing')
    a = _read_json(path)
    require(isinstance(a, dict) and set(a) == ADMISSION_2024_KEYS and a['schema'] == ADMISSION_2024_SCHEMA,
            'knhanes_2024_admission_schema')
    require(a['permission_confirmed'] is True and a['pledge_covers_2024'] is True
            and a['never_opened_by_bran_before_protocol'] is True, 'knhanes_2024_permission_not_confirmed')
    require(a['scope'] == SCOPE_2024, 'knhanes_2024_scope_mismatch')
    require(isinstance(a['confirmed_by'], str) and a['confirmed_by'].strip()
            and isinstance(a['confirmed_on'], str) and a['confirmed_on'].strip(), 'knhanes_2024_confirmation_missing')
    archive = Path(a['archive_path'])
    require(archive == DEFAULT_ARCHIVE_2024 and archive.is_file() and not archive.is_symlink()
            and archive.resolve().is_relative_to(KNHANES_SOURCE_ROOT.resolve()), 'knhanes_2024_archive_path')
    guide = Path(a['guide_path'])
    require(a['guide_sha256'] == GUIDE_SHA256 and guide.is_file() and file_sha(guide) == GUIDE_SHA256,
            'knhanes_2024_guide_mismatch')
    require(isinstance(a['archive_sha256'], str) and len(a['archive_sha256']) == 64, 'knhanes_2024_archive_pin')
    require(file_sha(archive) == a['archive_sha256'], 'knhanes_2024_archive_hash_mismatch')
    require(a['member_basename'].casefold() == k24_schema.MEMBER_2024, 'knhanes_2024_member_basename')
    member, listing = k24_schema.zip_member(archive, a['member_basename'])
    receipt = {'schema': 'bran-knhanes-2024-source-authentication-v1', 'admission_sha256': file_sha(path),
               'archive_sha256': a['archive_sha256'], 'archive_relative': str(archive.relative_to(KNHANES_SOURCE_ROOT)),
               'member': member, 'zip_listing': listing, 'guide_sha256': GUIDE_SHA256,
               'permission_confirmed': True, 'pledge_covers_2024': True, 'scope': SCOPE_2024,
               'confirmed_on': a['confirmed_on']}
    return {'archive': archive, 'member': member, 'path': path, 'receipt': canonical(receipt)}


def _authenticate_train():
    import bran_knhanes_phase9_source as source
    import run_bran_knhanes_v5_external as prior
    try:
        admitted = source.authenticate_sources(ADMISSION_2022_2023)
        return admitted, prior.source_binding(admitted)
    except ValueError:
        raise ContractError('knhanes_2022_2023_source_authentication_failed') from None


class RealSource:
    def __init__(self, admission_2024_path):
        import bran_knhanes_phase9_source as source
        self.source = source
        self.admission_2024_path = admission_2024_path
        # The 2024 permission file is checked first so that a missing or unconfirmed
        # pledge stops the run before any archive byte is hashed.
        self.adm24 = authenticate_2024(admission_2024_path)
        self.admitted, self.receipt_train = _authenticate_train()
        self.rows = source._source_rows(self.admitted.binding, self.admitted.metadata)
        self.columns_2024 = None

    def receipts(self):
        return {'train_2022_2023': self.receipt_train, 'test_2024': self.adm24['receipt']}

    def reauthenticate(self):
        """Re-hash every source file and specification after scoring."""
        _, train = _authenticate_train()
        return {'train_2022_2023': train, 'test_2024': authenticate_2024(self.admission_2024_path)['receipt']}

    def contract_files(self):
        a = _read_json(ADMISSION_2022_2023)
        names = {'admission_2022_2023': ADMISSION_2022_2023, 'admission_2024': self.adm24['path'],
                 'binding': Path(a['binding_path']), 'metadata': Path(a['metadata_path']),
                 'units': Path(a['unit_path']), 'guide': Path(a['guide_path']),
                 'joint_head_order': ROOT / 'BRAN_JOINT_LAB_COMPARISON_PROTOCOL_V1.json'}
        out = {k: file_sha(v) for k, v in sorted(names.items())}
        # The native hypertension transfer reads head index 4. Bind it to the
        # same head-order file the 2022 to 2023 screening study pinned.
        require(out['joint_head_order'] == HEAD_ORDER_SHA256
                and _read_json(names['joint_head_order'])['endpoint_names'][4] == 'mhoccur_hbp', 'native_head_order')
        return out

    def stage0(self):
        reference, basic = {}, {}
        for year in (2022, 2023):
            row = self.rows[year]
            b, described, _ = k24_schema.describe_member(self.admitted.source_paths[year], row['member'])
            basic[year], reference[year] = b, described
        k24_schema.check_pinned_basic(basic, self.admitted.metadata)
        b24, d24, rows = k24_schema.describe_member(self.adm24['archive'], self.adm24['member'])
        self.columns_2024 = b24
        result = k24_schema.compare(reference, d24, row_count=rows, member=Path(self.adm24['member']).name)
        result['units'] = {'guide_sha256': GUIDE_SHA256, 'guide_covers': '2022 to 2024 phase 9',
                           'mapping': 'phase 9 binding units reused unchanged for 2024'}
        result['schema_sha256_2024'] = metadata_json_sha(b24)
        return result

    def load_train(self):
        tables, columns_by_year = {}, {}
        for year in (2022, 2023):
            item = self.rows[year]
            meta = [t for t in self.admitted.metadata['tables'] if t['year'] == year and t['module'] == 'all'][0]
            headers = self.source._header_lookup(meta['columns'])
            frame = self.source._read_frame(self.admitted.source_paths[year], item, meta['columns'], SAS7BDATReader)
            columns, required, measurements = k24_source.decode_columns(frame, headers, item)
            del frame
            tables[year] = k24_source.build_table(columns, required, measurements)
            columns_by_year[year] = columns
        return k24_source.train_cohort(tables, columns_by_year, self.admitted.binding)

    def load_test(self):
        require(self.columns_2024 is not None, 'stage0_not_run')
        headers = self.source._header_lookup(self.columns_2024)
        item = {'source_sha256': self.adm24['receipt']['archive_sha256'], 'member': self.adm24['member'],
                'schema_sha256': metadata_json_sha(self.columns_2024),
                'mapping_candidates': self.rows[2023]['mapping_candidates']}
        frame = self.source._read_frame(self.adm24['archive'], item, self.columns_2024, SAS7BDATReader)
        columns, required, measurements = k24_source.decode_columns(frame, headers, item)
        del frame
        table = k24_source.build_table(columns, required, measurements)
        return k24_source.test_cohort(table, columns, self.admitted.binding, 2024)


class RealModel:
    """R7 fold-0 binding, verified the same way as in the C3 community runner."""

    def __init__(self):
        self._receipt, self.binding = self._authenticate()

    def reauthenticate(self):
        return self._authenticate()[0]

    def _authenticate(self):
        import run_bran_r7_fixed_state_p1 as p1
        import run_bran_r7_clinical_s4 as s4
        # Imported now so that protocol.json hashes the checkpoint loader closure.
        import run_bran_robust_clinical_r7  # noqa: F401
        import bran_robust_clinical_r7  # noqa: F401
        import run_bran_multisource_fit_v3  # noqa: F401
        import bran_multisource_protocol_v2  # noqa: F401
        self.s4 = s4
        try:
            receipt = p1.authenticate(1)
        except ValueError:
            raise ContractError('r7_p1_terminal_authentication_failed') from None
        pp = p1._read(p1.paths() / 'protocol.json')
        sp = p1._read(s4.OUT / 'protocol.json')
        st = p1._read(s4.OUT / 'completed.json')
        require(not (s4.OUT / 'failure.json').exists() and st['status'] == 'authenticated_completed'
                and st['protocol_sha256'] == file_sha(s4.OUT / 'protocol.json')
                and st['aggregate_sha256'] == file_sha(s4.OUT / 'aggregate.json'), 'r7_s4_terminal')
        b = sp['binding']
        entry = pp['r7_checkpoint_manifest']['folds'][0]
        require(entry == b['R7'] and entry['fold'] == 0 and entry['binding']['fold'] == 0
                and entry['checkpoint_sha256'] == R7_FOLD0_CHECKPOINT_SHA256
                and entry['binding']['transform_sha256'] == R7_FOLD0_TRANSFORM_SHA256, 'r7_binding_mismatch')
        for name, pin in b['code_sha256'].items():
            require(file_sha(ROOT / name) == pin, 'r7_code_pin_mismatch')
        return canonical({'p1_receipt': receipt, 's4_terminal': st, 'checkpoint': entry}), b

    def receipt(self):
        return self._receipt

    def load(self):
        import torch
        torch.set_num_threads(2)
        model, transform = self.s4.checkpoint('R7', self.binding)
        return model, transform, self.binding['R7']['binding']['transform_sha256']
