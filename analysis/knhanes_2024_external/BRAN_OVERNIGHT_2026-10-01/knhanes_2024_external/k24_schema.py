"""Stage 0. Header-only comparison of the 2024 ALL table with the 2022 and 2023 tables.

Only SAS column metadata (name, label, type, format, length) and the header row
count are read. No row values are decoded here. A mismatch on any required
variable stops the run and names only the variable and the attribute. The one
allowed exception is the set of endpoint labels not measured in 2024, which must
be absent exactly.
"""
from __future__ import annotations

from pathlib import PurePosixPath
import zipfile

from pandas.io.sas.sas7bdat import SAS7BDATReader

from k24_common import (ENDPOINTS, ENDPOINTS_LOCKED_2022_2023, ENDPOINTS_NOT_MEASURED_2024, PHASE9_MAPPINGS,
                        floor_count, require)
from audit_knhanes_metadata_v1 import IDENTIFIER, decode, read_metadata
import bran_knhanes_phase9_source as phase9_source

CORE_NUMERIC = tuple(phase9_source._CORE_NUMERIC)
CORE_TEXT = tuple(phase9_source._CORE_TEXT)
COMPANIONS = tuple(phase9_source._COMPANIONS.values())
INPUTS = tuple(PHASE9_MAPPINGS)
# All ten locked labels stay required in the 2022 and 2023 reference headers.
ENDPOINT_LABELS = tuple(spec[0] for spec in ENDPOINTS_LOCKED_2022_2023.values())
# Endpoints not measured in 2024 (see ATTEMPT2_TECHNICAL_CORRECTION.txt). The first
# run read the 2024 SAS header only and found exactly these three physician-diagnosis
# labels absent, DJ6_dg sinusitis, DH4_dg otitis media and BP17_dg sleep apnea. The
# phase 9 guide (GUIDE_SHA256) documents the cause. Footnote 1 on PDF pages 123 to 125,
# the guide_page entries of the endpoint spec, limits these items to 2022 and 2023, and
# section 4-1 records their deletion from the 2024 questionnaire when the 2019 to 2023
# otorhinolaryngology joint survey ended. Stage 0 passes only if the set of absent
# endpoint labels equals this set exactly. A listed label that is present, or any other
# absent label, stops the run. Editing this set changes this file's hash, which
# protocol.json records.
REVIEWED_ABSENT_ENDPOINT_LABELS_2024 = frozenset({'DJ6_dg', 'DH4_dg', 'BP17_dg'})
require(REVIEWED_ABSENT_ENDPOINT_LABELS_2024 == frozenset(s[0] for s in ENDPOINTS_NOT_MEASURED_2024.values())
        and REVIEWED_ABSENT_ENDPOINT_LABELS_2024 <= set(ENDPOINT_LABELS)
        and not REVIEWED_ABSENT_ENDPOINT_LABELS_2024 & {s[0] for s in ENDPOINTS.values()},
        'stage0_reviewed_set_disagrees_with_analysis_drop')
LABEL_TO_ENDPOINT = {spec[0]: e for e, spec in ENDPOINTS_LOCKED_2022_2023.items()}
# HE_HB (the target) is a core numeric field. The other blood count columns are
# never decoded because the whole count is hidden, so they are not required.
REQUIRED = {**{n: 'core_numeric' for n in CORE_NUMERIC}, **{n: 'core_text' for n in CORE_TEXT},
            **{n: 'input' for n in INPUTS}, **{n: 'companion' for n in COMPANIONS},
            **{n: 'endpoint_label' for n in ENDPOINT_LABELS}}
ATTRIBUTES = ('name', 'type', 'label', 'format', 'length')
DIAGNOSIS_TOKEN = '의사진단'
# Allowed exceptions. Each entry must cite the phase-9 guide page that documents
# the 2024 wording, and adding one changes this file's hash, which protocol.json
# records. The default is empty.
ACCEPTED_VARIANTS: dict = {}
MEMBER_2024 = 'hn24_all.sas7bdat'
MAX_MEMBER_BYTES = 2 * 1024 ** 3


def describe_stream(stream, reader_factory=SAS7BDATReader):
    """Return DESCRIBE-style column metadata and the header row count."""
    reader = reader_factory(stream, convert_header_text=False)
    try:
        require(reader._current_row_in_file_index == 0, 'stage0_reader_not_at_header')
        out = []
        for column in reader.columns:
            name = decode(column.name)
            require(IDENTIFIER.fullmatch(name) is not None, 'stage0_column_name_invalid')
            kind = decode(column.ctype)
            require(kind in ('d', 's'), 'stage0_column_type_invalid')
            fmt = column.format
            fmt = decode(fmt) if isinstance(fmt, (bytes, str)) else ''
            out.append({'name': name, 'label': decode(column.label),
                        'type': 'numeric' if kind == 'd' else 'text',
                        'format': fmt.strip(), 'length': int(column.length)})
        require(0 < len(out) <= 5000 and len({c['name'].casefold() for c in out}) == len(out),
                'stage0_column_set_invalid')
        rows = int(getattr(reader, 'row_count'))
        require(rows >= 0 and reader._current_row_in_file_index == 0, 'stage0_reader_moved')
        return out, rows
    finally:
        reader.close()


def zip_member(archive_path, expected_basename, *, exact=None):
    """Return the single SAS member name of a zip archive without opening it."""
    with zipfile.ZipFile(archive_path) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()
                 and PurePosixPath(i.filename.replace('\\', '/')).name.casefold() == expected_basename.casefold()]
        require(len(infos) == 1, 'stage0_member_not_unique')
        info = infos[0]
        if exact is not None:
            require(info.filename == exact, 'stage0_member_name_changed')
        parts = PurePosixPath(info.filename.replace('\\', '/')).parts
        require('..' not in parts and not info.filename.startswith('/'), 'stage0_member_path_invalid')
        require(not info.flag_bits & 1 and 0 < info.file_size <= MAX_MEMBER_BYTES and info.compress_size > 0
                and info.file_size / info.compress_size < 2500, 'stage0_member_size_invalid')
        names = sorted(PurePosixPath(i.filename.replace('\\', '/')).name for i in archive.infolist() if not i.is_dir())
        return info.filename, {'member_count': len(names), 'member_basenames': names[:50]}


def describe_member(archive_path, member, reader_factory=SAS7BDATReader):
    """Header reads only. Returns (basic columns, describe columns, row count)."""
    with zipfile.ZipFile(archive_path) as archive:
        info = [i for i in archive.infolist() if i.filename == member]
        require(len(info) == 1, 'stage0_member_missing')
        with archive.open(info[0]) as stream:
            basic = read_metadata(stream, reader_factory)
        with archive.open(info[0]) as stream:
            described, rows = describe_stream(stream, reader_factory)
    require([{k: c[k] for k in ('name', 'label', 'type')} for c in described] == basic, 'stage0_reader_disagreement')
    return basic, described, rows


def _lookup(columns):
    out = {}
    for c in columns:
        key = c['name'].casefold()
        require(key not in out, 'stage0_duplicate_column')
        out[key] = c
    return out


def compare(reference, current, *, accepted=None, reviewed_absent=None, row_count=None, member=None):
    """Compare 2024 header metadata against the union of the 2022 and 2023 values.

    ``reference`` maps year to DESCRIBE column lists. Returns a dictionary with no
    row values. Its ``status`` is ``match`` only when every required variable
    agrees on every attribute and the absent endpoint labels equal the expected
    set exactly. An absent endpoint label outside the expected set is a
    ``presence`` mismatch. An expected-absent label that is present is a
    ``reviewed_absence`` mismatch. ``endpoints_not_measured_2024`` names the
    endpoints whose labels were observed absent and is empty unless the expected
    absence was observed exactly. ``reviewed_endpoints_expected_absent_2024``
    always names the expected set.
    """
    accepted = ACCEPTED_VARIANTS if accepted is None else accepted
    reviewed = REVIEWED_ABSENT_ENDPOINT_LABELS_2024 if reviewed_absent is None else frozenset(reviewed_absent)
    require(reviewed <= set(ENDPOINT_LABELS), 'stage0_reviewed_set_not_endpoint_labels')
    require(set(reference) == {2022, 2023}, 'stage0_reference_years')
    refs = {year: _lookup(cols) for year, cols in reference.items()}
    now = _lookup(current)
    mismatches = []
    absent_endpoint_labels = []
    for variable, role in REQUIRED.items():
        key = variable.casefold()
        require(all(key in refs[y] for y in refs), 'stage0_reference_incomplete')
        prior = [refs[y][key] for y in (2022, 2023)]
        require(prior[0]['type'] == prior[1]['type'], 'stage0_reference_type_disagreement')
        if key not in now:
            if role == 'endpoint_label':
                absent_endpoint_labels.append(variable)
                if variable in reviewed:
                    continue
            mismatches.append({'variable': variable, 'role': role, 'attribute': 'presence',
                               'expected': 'present', 'observed': 'absent'})
            continue
        if role == 'endpoint_label' and variable in reviewed:
            mismatches.append({'variable': variable, 'role': role, 'attribute': 'reviewed_absence',
                               'expected': 'absent', 'observed': 'present'})
            continue
        item = now[key]
        for attribute in ATTRIBUTES:
            allowed = []
            for c in prior:
                if c.get(attribute) not in allowed:
                    allowed.append(c.get(attribute))
            for extra in accepted.get((variable, attribute), ()):
                if extra not in allowed:
                    allowed.append(extra)
            if item.get(attribute) not in allowed:
                mismatches.append({'variable': variable, 'role': role, 'attribute': attribute,
                                   'expected': allowed, 'observed': item.get(attribute)})
        if role == 'endpoint_label' and DIAGNOSIS_TOKEN not in str(item.get('label')):
            mismatches.append({'variable': variable, 'role': role, 'attribute': 'diagnosis_label_token',
                               'expected': DIAGNOSIS_TOKEN, 'observed': item.get('label')})
        expected_type = 'text' if role in ('core_text', 'companion') else 'numeric'
        if item.get('type') != expected_type:
            mismatches.append({'variable': variable, 'role': role, 'attribute': 'contract_type',
                               'expected': expected_type, 'observed': item.get('type')})
    exact = set(absent_endpoint_labels) == set(reviewed)
    # Equivalent by construction. Kept as a second check.
    require(exact or mismatches, 'stage0_reviewed_absence_guard')
    prior_names = {c['name'].casefold() for c in reference[2023]}
    current_names = set(now)
    result = {'status': 'match' if not mismatches else 'mismatch',
              'required_variables': len(REQUIRED), 'attributes_compared': list(ATTRIBUTES),
              'mismatches': mismatches[:200], 'mismatch_count': len(mismatches),
              'columns_2024': len(current), 'columns_added_vs_2023': len(current_names - prior_names),
              'columns_removed_vs_2023': len(prior_names - current_names),
              'accepted_variants_used': sorted(f'{v}.{a}' for v, a in accepted),
              'reviewed_absent_endpoint_labels_2024': sorted(reviewed),
              'absent_endpoint_labels_2024': sorted(absent_endpoint_labels),
              'reviewed_absence_exact': bool(exact),
              'required_variables_present_2024': sum(1 for v in REQUIRED if v.casefold() in now),
              'reviewed_endpoints_expected_absent_2024': sorted(LABEL_TO_ENDPOINT[v] for v in reviewed),
              # Observed, not expected. Filled only when the expected absence was seen exactly.
              'endpoints_not_measured_2024': (sorted(LABEL_TO_ENDPOINT[v] for v in absent_endpoint_labels)
                                              if exact else [])}
    if row_count is not None:
        result['header_participants_2024'] = floor_count(row_count)
    if member is not None:
        result['member'] = member
    return result


def check_pinned_basic(basic_by_year, pinned_metadata):
    """Header reads of the bound 2022 and 2023 members must equal the pinned metadata."""
    for year, basic in basic_by_year.items():
        tables = [t for t in pinned_metadata['tables'] if t['year'] == year and t['module'] == 'all']
        require(len(tables) == 1 and tables[0]['columns'] == basic, 'stage0_pinned_metadata_disagreement')
    return True
