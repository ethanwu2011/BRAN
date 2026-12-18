"""KNHANES 2024 prespecified temporal external test of the BRAN R7 model.

--selftest runs the synthetic unit tests and six fabricated end-to-end cases.
--execute runs on the real KNHANES sources under the machine-wide heavy-job
lock with two threads. Only protocol.json, aggregate.json and report.md are
written, into a fresh folder. Stdout carries progress lines and one summary.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from k24_common import (ENDPOINTS, ENDPOINTS_NOT_MEASURED_2024, PARAMETERS, ContractError, canonical,  # noqa: E402
                        merged_parameters, require)
import k24_pipeline  # noqa: E402

MESSAGES = {
    'knhanes_2024_admission_missing': 'The KNHANES 2024 admission file is absent. Copy admission_2024_TEMPLATE.json, '
                                      'fill it only after the user confirms the download pledge covers 2024, and pass it '
                                      'with --admission-2024.',
    'knhanes_2024_permission_not_confirmed': 'The 2024 admission does not confirm permission, pledge coverage and '
                                             'no prior BRAN opening. Nothing was decoded.',
    'knhanes_2024_archive_hash_mismatch': 'The 2024 archive bytes differ from the pinned SHA-256 in the admission.',
    'knhanes_2024_archive_path': 'The 2024 archive is not the expected regular file under the KNHANES source root.',
    'knhanes_2024_guide_mismatch': 'The phase 9 guide hash differs from the bound 2022 to 2024 guide.',
    'stage0_member_not_unique': 'The 2024 zip does not contain exactly one hn24_all.sas7bdat member.',
    'stage0_reviewed_set_disagrees_with_analysis_drop': 'The reviewed Stage 0 absence set differs from the endpoints '
                                                        'dropped from the analysis. Nothing was decoded.',
    'stage0_reviewed_absence_not_confirmed': 'Stage 0 matched without confirming the reviewed absence of the three '
                                             'endpoint labels. Nothing was decoded.',
    'heavy_job_lock_busy': 'Another heavy BRAN job holds the machine-wide lock. Nothing was started.',
    'output_folder_exists': 'The output folder for this attempt already exists. Use a new attempt number.',
    'r7_binding_mismatch': 'The R7 fold 0 checkpoint binding does not match the pinned checkpoint or transform.',
}


def emitter():
    fd = os.dup(1)

    def emit(line):
        os.write(fd, (line + '\n').encode('utf-8'))
    return emit, fd


def prose_violations(markdown):
    bad = []
    for i, line in enumerate(markdown.splitlines(), 1):
        if line.startswith('|'):
            continue
        if any(ch in line for ch in (';', ':', '—')):
            bad.append(i)
    return bad


def write_protocol_template():
    template = {'schema': k24_pipeline.PROTOCOL_SCHEMA, 'status': 'frozen_before_stage0_and_any_row_decode',
                'mode': 'execute', 'parameters': canonical(PARAMETERS),
                'receipts': 'PLACEHOLDER filled at execute time from the 2022 to 2023 phase 9 authentication, the '
                            '2024 admission and the R7 P1 and S4 terminals',
                'code_sha256': 'PLACEHOLDER SHA-256 of every project module loaded before the freeze',
                'contract_files_sha256': 'PLACEHOLDER admissions, binding, metadata, units, guide, head order',
                'runtime': 'PLACEHOLDER versions', 'privacy': 'k24_common.FLAGS',
                'created_utc': 'PLACEHOLDER'}
    path = HERE / 'protocol_template.json'
    path.write_text(json.dumps(template, sort_keys=True, indent=2, ensure_ascii=False) + '\n')
    return path


def selftest(emit):
    import torch
    from threadpoolctl import threadpool_limits
    import k24_synthetic as syn
    results = {}
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        suite = unittest.defaultTestLoader.discover(str(HERE / 'tests'), top_level_dir=str(HERE / 'tests'))
        outcome = unittest.TextTestRunner(stream=open(os.devnull, 'w'), verbosity=0).run(suite)
        results['unit_tests'] = {'run': outcome.testsRun, 'failures': len(outcome.failures),
                                 'errors': len(outcome.errors), 'ok': outcome.wasSuccessful()}
        emit(json.dumps({'progress': 'selftest_unit_tests', **results['unit_tests']}))
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        base = HERE / 'selftest_runs' / stamp
        base.mkdir(parents=True, exist_ok=False)
        params = merged_parameters(syn.SELFTEST_OVERRIDES)

        # Completed case. The fabricated 2024 header lacks only the three expected labels, as
        # the real 2024 release does, and the run completes with seven diagnoses.
        out = base / 'completed_case'
        source = syn.SyntheticSource()
        a = k24_pipeline.run_pipeline(source, syn.SyntheticModel(), out, params, emit, mode='selftest')
        report = (out / 'report.md').read_text()
        res = a.get('results', {})
        endpoints = res.get('screening', {}).get('endpoints', {})
        dropped = sorted(ENDPOINTS_NOT_MEASURED_2024)
        calibrated = [e for e, entry in endpoints.items() if entry.get('status') == 'released'
                      and all('calibration' in entry['patterns'][p][d] for p in entry['patterns']
                              for d in entry['patterns'][p] if entry['patterns'][p][d].get('status') != 'suppressed')]
        hb_cal = all('calibration' in cell for block in res.get('hemoglobin', {}).get('patterns', {}).values()
                     for cell in block.values() if cell.get('status') == 'released')
        results['completed_case'] = {
            'status': a.get('status'), 'failure_code': a.get('failure_code'), 'stage': a.get('stage'),
            'files': sorted(p.name for p in out.iterdir()),
            'prose_violations': prose_violations(report),
            'stage0_reviewed_absence_exact': a.get('stage0', {}).get('reviewed_absence_exact'),
            'diagnoses_analysed': sorted(endpoints), 'diagnoses_released': sorted(
                e for e, entry in endpoints.items() if entry.get('status') == 'released'),
            'not_measured_2024': sorted(res.get('screening', {}).get('not_measured_2024', {})),
            'train_tasks': sorted(a.get('lock', {}).get('train_supported', {})),
            'fitted_tasks': sorted(set(a.get('lock', {}).get('object_sha256', {}).get('arms', {}))
                                   | set(a.get('lock', {}).get('object_sha256', {}).get('label_efficiency', {}))),
            'screening_calibration_endpoints': sorted(calibrated), 'hemoglobin_calibration_present': hb_cal,
            'primary_decision': res.get('screening', {}).get('primary', {}).get('decision')}
        cc = results['completed_case']
        cc['label_efficiency_panel'] = res.get('label_efficiency', {}).get('panel')
        cc['report_cites_guide_deletion'] = all(t in report for t in ('PDF pages 123, 124 and 125', 'section 4-1'))
        cc['report_placeholder_lines'] = [i for i, line in enumerate(report.splitlines(), 1) if 'PLACEHOLDER' in line]
        ok_completed = (a.get('status') == 'completed' and cc['files'] == ['aggregate.json', 'protocol.json', 'report.md']
                        and not cc['prose_violations'] and cc['stage0_reviewed_absence_exact'] is True
                        and cc['report_cites_guide_deletion'] and not cc['report_placeholder_lines']
                        and cc['label_efficiency_panel'] == res.get('screening', {}).get('primary', {}).get('panel')
                        and not set(dropped) & set(cc['label_efficiency_panel'] or [])
                        and cc['diagnoses_analysed'] == sorted(ENDPOINTS) and len(cc['diagnoses_analysed']) == 7
                        and cc['not_measured_2024'] == dropped
                        and not set(dropped) & (set(cc['fitted_tasks']) | set(cc['train_tasks']))
                        and set(cc['train_tasks']) == set(ENDPOINTS) | {'hemoglobin'}
                        and cc['screening_calibration_endpoints'] == cc['diagnoses_released']
                        and bool(cc['diagnoses_released']) and hb_cal and source.decoded == [2022, 2023, 2024])

        # Stage 0 cases. Each has the expected absences plus one other change,
        # or breaks the exact-absence rule, and must stop before any row decode or fit.
        def relabel(header):
            for c in header:
                if c['name'] == 'HE_glu':
                    c['label'] = '공복혈당(변경)'

        def drop_diabetes_label(header):
            header[:] = [c for c in header if c['name'] != 'DE1_dg']

        def relabel_endpoint(header):
            for c in header:
                if c['name'] == 'DI1_dg':
                    c['label'] = '고혈압 진단 여부(변경)'
        stage0_cases = (('stage0_mismatch_case', dict(mutate_header=relabel), 1),
                        ('stage0_unreviewed_endpoint_absent_case', dict(mutate_header=drop_diabetes_label), 1),
                        ('stage0_unreviewed_endpoint_label_changed_case', dict(mutate_header=relabel_endpoint), 2),
                        ('stage0_reviewed_labels_present_case', dict(drop_reviewed_2024=False), 3))
        ok_mismatch = True
        for name, kwargs, expected in stage0_cases:
            out = base / name
            source = syn.SyntheticSource(**kwargs)
            b = k24_pipeline.run_pipeline(source, syn.SyntheticModel(), out, params, emit, mode='selftest')
            s0 = b.get('stage0', {})
            results[name] = {'status': b.get('status'), 'stage': b.get('stage'), 'has_lock': 'lock' in b,
                             'rows_decoded': list(source.decoded), 'mismatch_count': s0.get('mismatch_count'),
                             'mismatch_attributes': sorted({f'{m["variable"]}.{m["attribute"]}'
                                                            for m in s0.get('mismatches', [])}),
                             'reviewed_absence_exact': s0.get('reviewed_absence_exact'),
                             'endpoints_not_measured_2024': s0.get('endpoints_not_measured_2024'),
                             'prose_violations': prose_violations((out / 'report.md').read_text())}
            # Endpoints count as not measured in 2024 only when their labels were observed absent exactly.
            observed_ok = (s0.get('endpoints_not_measured_2024') == dropped if s0.get('reviewed_absence_exact') is True
                           else s0.get('endpoints_not_measured_2024') == [])
            ok_mismatch = ok_mismatch and (b.get('status') == 'stage0_schema_mismatch'
                                           and b.get('stage') == 'stage0_header_contract' and 'lock' not in b
                                           and 'results' not in b and source.decoded == []
                                           and s0.get('mismatch_count') == expected and observed_ok
                                           and not results[name]['prose_violations'])

        def new_code(columns):
            columns['sex'][:5] = 3.0
        out = base / 'value_domain_case'
        c = k24_pipeline.run_pipeline(syn.SyntheticSource(mutate_columns=new_code), syn.SyntheticModel(), out, params,
                                      emit, mode='selftest')
        results['value_domain_case'] = {'status': c.get('status'), 'failure_code': c.get('failure_code'),
                                        'lock_before_test_decode': 'lock' in c}
        ok_domain = (c.get('status') == 'technical_failure' and c.get('failure_code') == 'test_value_domain_gate_failed'
                     and 'lock' in c and 'results' not in c)
    passed = results['unit_tests']['ok'] and ok_completed and ok_mismatch and ok_domain
    return passed, results, base


def execute(emit, admission, attempt):
    import torch
    from threadpoolctl import threadpool_limits
    from run_bran_multisource_retinal_features_v2 import LOCK, quiet
    import k24_real
    require(type(attempt) is int and 1 <= attempt <= 99, 'attempt_invalid')
    out = HERE / f'execute_attempt{attempt}'
    require(not out.exists() and not out.is_symlink(), 'output_folder_exists')
    with quiet():
        with LOCK.open('a+b') as handle, threadpool_limits(limits=2):
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ContractError('heavy_job_lock_busy') from None
            torch.set_num_threads(2)
            emit(json.dumps({'progress': 'authentication'}))
            source = k24_real.RealSource(admission)
            model = k24_real.RealModel()
            aggregate = k24_pipeline.run_pipeline(source, model, out, canonical(PARAMETERS), emit, mode='execute')
    return aggregate, out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selftest', action='store_true')
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--write-protocol-template', action='store_true')
    parser.add_argument('--admission-2024', type=Path, default=None)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args(argv)
    emit, _ = emitter()
    if args.write_protocol_template:
        emit(json.dumps({'written': str(write_protocol_template())}))
        return 0
    if args.selftest:
        passed, results, base = selftest(emit)
        emit(json.dumps({'selftest_passed': passed, 'output': str(base), **results}, sort_keys=True, default=str))
        return 0 if passed else 1
    try:
        aggregate, out = execute(emit, args.admission_2024, args.attempt)
        item = k24_pipeline.summary(aggregate, out)
        emit(json.dumps(item, sort_keys=True))
        return 0 if aggregate.get('status') == 'completed' else 1
    except ContractError as exc:
        emit(json.dumps({'status': 'not_started_technical_failure', 'failure_code': exc.code,
                         'message': MESSAGES.get(exc.code, 'An input contract did not match. Nothing was decoded.'),
                         'patient_level_output_emitted': False}, sort_keys=True))
        return 1
    except Exception as exc:  # noqa: BLE001
        emit(json.dumps({'status': 'not_started_technical_failure', 'failure_code': 'unexpected_' + type(exc).__name__,
                         'message': 'Authentication raised before any output folder was created.',
                         'patient_level_output_emitted': False}, sort_keys=True))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
