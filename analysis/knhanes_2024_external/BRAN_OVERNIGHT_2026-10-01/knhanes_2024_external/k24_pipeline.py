"""Shared selftest and execute orchestration. Writes protocol.json, aggregate.json and report.md only."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from k24_common import (ENDPOINTS_NOT_MEASURED_2024, ERROR, FLAGS, HERE, ROOT, ContractError, canonical, file_sha,
                        require)
import k24_infer
import k24_metrics
import k24_readouts
import k24_report
import k24_source

PROTOCOL_SCHEMA = 'bran-knhanes-2024-external-protocol-v1'
AGGREGATE_SCHEMA = 'bran-knhanes-2024-external-aggregate-v1'
COUNT_KEYS = {'n', 'positives', 'negatives', 'anaemic', 'not_anaemic', 'positive_weight_participants',
              'adults_19_to_79', 'header_participants_2024', 'hb_target_eligible', 'support'}
STAGES = ('authentication', 'protocol_freeze', 'stage0_header_contract', 'train_decode', 'train_inference',
          'train_checkpoint_replay', 'fit_and_lock', 'test_decode', 'test_gates', 'test_inference',
          'test_checkpoint_replay', 'scoring', 'aggregation', 'post_authentication', 'completed')


def code_closure():
    """SHA-256 of every project Python module loaded in this process."""
    files = {}
    for module in list(sys.modules.values()):
        f = getattr(module, '__file__', None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.suffix != '.py' or not p.is_file():
            continue
        if p.parent == ROOT or p.is_relative_to(HERE):
            files[str(p.relative_to(ROOT))] = file_sha(p)
    for extra in ('README.md', 'protocol_template.json', 'ATTEMPT2_TECHNICAL_CORRECTION.txt'):
        q = HERE / extra
        if q.is_file():
            files[str(q.relative_to(ROOT))] = file_sha(q)
    return dict(sorted(files.items()))


def runtime():
    import pandas
    import scipy
    import sklearn
    import torch
    return {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pandas.__version__,
            'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'torch': torch.__version__}


def write_new(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)


def write_json_new(path, value):
    write_new(path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + '\n')


def safe_site(exc):
    sites = []
    for frame in traceback.extract_tb(exc.__traceback__):
        p = Path(frame.filename)
        if p.parent == ROOT or str(p).startswith(str(HERE)):
            sites.append({'module': p.name, 'line': frame.lineno})
    return sites[-3:]


def validate_aggregate(value):
    """Output checks. Raises on any per-person-shaped field or any count that skipped the small-cell rule."""
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    require(len(text) < 8_000_000, 'aggregate_too_large')

    def walk(node, key=None):
        if isinstance(node, dict):
            for k, v in node.items():
                require(isinstance(k, str), 'aggregate_key_type')
                if k in COUNT_KEYS:
                    check_count(v)
                walk(v, k)
        elif isinstance(node, list):
            require(len(node) <= 200, 'aggregate_list_too_long')
            for v in node:
                walk(v, key)
        else:
            require(node is None or isinstance(node, (str, bool, int, float)), 'aggregate_leaf_type')

    def check_count(v):
        if isinstance(v, dict):
            for x in v.values():
                if not isinstance(x, dict):
                    check_count(x)
            return
        require(v == '<20' or (isinstance(v, int) and not isinstance(v, bool) and v >= 20 and v % 10 == 0),
                'aggregate_count_not_floored')

    walk(value)
    return True


class Progress:
    def __init__(self, emit):
        self.emit = emit
        self.start = time.monotonic()
        self.stage = 'authentication'

    def __call__(self, stage, **extra):
        if stage in STAGES:
            self.stage = stage
        item = {'progress': stage, 'elapsed_s': round(time.monotonic() - self.start, 1), **extra}
        self.emit(json.dumps(item, sort_keys=True))


def run_pipeline(source, model_provider, out: Path, params, emit, *, mode):
    require(mode in ('execute', 'selftest'), 'mode_invalid')
    progress = Progress(emit)
    require(not out.exists() and not out.is_symlink(), 'output_folder_exists')
    receipts = canonical({'source': source.receipts(), 'model': model_provider.receipt()})
    closure = code_closure()
    contracts = source.contract_files()
    out.mkdir(mode=0o700)
    progress('protocol_freeze')
    protocol = canonical({'schema': PROTOCOL_SCHEMA, 'status': 'frozen_before_stage0_and_any_row_decode',
                          'mode': mode, 'parameters': params, 'receipts': receipts, 'code_sha256': closure,
                          'contract_files_sha256': contracts, 'runtime': runtime(), 'privacy': FLAGS,
                          'created_utc': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')})
    write_json_new(out / 'protocol.json', protocol)
    pin = file_sha(out / 'protocol.json')
    aggregate = {'schema': AGGREGATE_SCHEMA, 'protocol_sha256': pin, 'mode': mode, **FLAGS, '_closure': closure}
    try:
        progress('stage0_header_contract')
        stage0 = source.stage0()
        aggregate['stage0'] = stage0
        if stage0['status'] != 'match':
            aggregate['status'] = 'stage0_schema_mismatch'
            aggregate['stage'] = 'stage0_header_contract'
            return finish(out, aggregate, progress)
        # A Stage 0 match must also confirm that the absent endpoint labels were exactly
        # the expected set and must name the endpoints dropped from the analysis.
        require(stage0.get('reviewed_absence_exact') is True
                and stage0.get('endpoints_not_measured_2024') == sorted(ENDPOINTS_NOT_MEASURED_2024),
                'stage0_reviewed_absence_not_confirmed')
        progress('train_decode')
        train = source.load_train()
        progress('train_inference')
        model, transform, tsha = model_provider.load()
        train_states = k24_infer.infer_cohort(train.values, train.observed, train.age, model, transform, tsha)
        progress('train_checkpoint_replay')
        model2, transform2, tsha2 = model_provider.load()
        require(tsha2 == tsha, 'transform_changed_on_reload')
        replay = k24_infer.infer_cohort(train.values, train.observed, train.age, model2, transform2, tsha2)
        require(k24_infer.same_states(train_states, replay), 'train_checkpoint_replay_mismatch')
        del replay, model2, transform2
        progress('fit_and_lock')
        fitted = k24_readouts.fit_all(train, train_states, params,
                                      progress=lambda name: progress(name))
        aggregate['lock'] = {'fit_lock_sha256': fitted.lock_sha256, 'object_sha256': fitted.hashes,
                             'label_efficiency_selection_sha256': fitted.selection_sha256,
                             'tuning': fitted.tuning, 'train_supported': fitted.supported,
                             'logistic_fits': fitted.log['logistic_fits'],
                             'logistic_nonconverged': fitted.log['logistic_nonconverged'],
                             'locked_before_test_decode': True,
                             'locked_utc': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}
        progress('fit_lock_recorded', fit_lock_sha256=fitted.lock_sha256)
        del train_states
        progress('test_decode')
        test = source.load_test()
        progress('test_gates')
        gates = {'value_domain': k24_source.value_domain_gate(train, test),
                 'units': k24_source.unit_gate(train, test, params['gates']['unit_median_ratio_bounds'])}
        aggregate['gates'] = gates
        require(gates['value_domain']['status'] == 'pass', 'test_value_domain_gate_failed')
        require(gates['units']['status'] == 'pass', 'test_unit_gate_failed')
        progress('test_inference')
        test_states = k24_infer.infer_cohort(test.values, test.observed, test.age, model, transform, tsha)
        progress('test_checkpoint_replay')
        model2, transform2, tsha2 = model_provider.load()
        replay = k24_infer.infer_cohort(test.values, test.observed, test.age, model2, transform2, tsha2)
        require(k24_infer.same_states(test_states, replay), 'test_checkpoint_replay_mismatch')
        del replay, model2, transform2
        progress('scoring')
        predictions = k24_readouts.score_all(fitted, test, test_states)
        progress('aggregation')
        boots = k24_metrics.bootstrap_matrix(test, params)
        hb = k24_metrics.hemoglobin(predictions, test, boots, params)
        screen, _ = k24_metrics.screening(predictions, test, boots, params, fitted.supported)
        le, le_key = k24_metrics.label_efficiency(predictions, test, boots, params, screen['primary']['panel'])
        secondaries = k24_metrics.key_secondaries(hb, le_key, params)
        rescored = k24_readouts.score_all(fitted, test, test_states)
        require(all(np.array_equal(predictions.scores[t][p][arm], rescored.scores[t][p][arm], equal_nan=True)
                    for t in predictions.scores for p in predictions.scores[t] for arm in predictions.scores[t][p]),
                'scoring_replay_mismatch')
        progress('post_authentication')
        require(canonical({'source': source.reauthenticate(), 'model': model_provider.reauthenticate()}) == receipts,
                'post_authentication_receipts_changed')
        require(code_closure_subset(closure), 'post_authentication_code_changed')
        require(file_sha(out / 'protocol.json') == pin, 'protocol_changed')
        aggregate['results'] = {'populations': k24_metrics.populations(train, test, fitted),
                                'hemoglobin': hb, 'screening': screen, 'label_efficiency': le,
                                'key_secondaries': secondaries}
        aggregate['replay'] = {'checkpoint_reload_exact_train': True, 'checkpoint_reload_exact_test': True,
                               'fitted_objects_unchanged_after_scoring': True, 'scoring_replay_exact': True}
        aggregate['status'] = 'completed'
        aggregate['stage'] = 'completed'
        return finish(out, aggregate, progress)
    except ContractError as exc:
        aggregate.update(status='technical_failure', stage=progress.stage, failure_code=exc.code,
                         code_sites=safe_site(exc))
        return finish(out, aggregate, progress)
    except Exception as exc:  # noqa: BLE001 - value-free failure record
        aggregate.update(status='technical_failure', stage=progress.stage,
                         failure_code='unexpected_' + type(exc).__name__, code_sites=safe_site(exc))
        return finish(out, aggregate, progress)


def code_closure_subset(closure):
    now = code_closure()
    return all(now.get(k) == v for k, v in closure.items())


def finish(out, aggregate, progress):
    added = {k: v for k, v in code_closure().items() if k not in aggregate.get('_closure', {})}
    closure = aggregate.pop('_closure', None)
    if closure is not None:
        aggregate['code_sha256_loaded_after_protocol'] = added
    try:
        aggregate = canonical(aggregate)
        validate_aggregate(aggregate)
    except (ContractError, ValueError, TypeError) as exc:
        code = exc.code if isinstance(exc, ContractError) else 'aggregate_not_serializable'
        aggregate = canonical({k: aggregate[k] for k in ('schema', 'protocol_sha256', 'mode') if k in aggregate}
                              | {'status': 'technical_failure', 'stage': 'aggregate_validation',
                                 'failure_code': code, **FLAGS})
    write_json_new(out / 'aggregate.json', aggregate)
    write_new(out / 'report.md', k24_report.render(aggregate))
    if aggregate['status'] == 'completed':
        progress('completed')
    return aggregate


def summary(aggregate, out):
    item = {'status': aggregate.get('status'), 'stage': aggregate.get('stage'), 'output': str(out),
            'failure_code': aggregate.get('failure_code'), 'patient_level_output_emitted': False}
    s0 = aggregate.get('stage0') or {}
    if 'reviewed_absence_exact' in s0:
        item['stage0_reviewed_absence_exact'] = s0['reviewed_absence_exact']
        item['endpoints_not_measured_2024'] = s0.get('endpoints_not_measured_2024')
    if aggregate.get('status') == 'completed':
        r = aggregate['results']
        p = r['screening']['primary']
        item['primary'] = {'decision': p.get('decision'), 'result': p.get('result')}
        k = r['key_secondaries']
        item['hb_key_secondary'] = {'decision': k['hb'].get('decision'), 'estimate': k['hb'].get('estimate'),
                                    'ci95': k['hb'].get('ci95')}
        item['label_efficiency_key_secondary'] = {'decision': k['label_efficiency'].get('decision'),
                                                  'point': k['label_efficiency'].get('point'),
                                                  'ci95': k['label_efficiency'].get('ci95')}
        item['fit_lock_sha256'] = aggregate['lock']['fit_lock_sha256']
    elif aggregate.get('status') == 'stage0_schema_mismatch':
        item['stage0_mismatch_count'] = aggregate['stage0'].get('mismatch_count')
    return item
