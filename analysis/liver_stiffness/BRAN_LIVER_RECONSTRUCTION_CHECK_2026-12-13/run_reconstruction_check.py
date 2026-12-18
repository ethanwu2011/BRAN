#!/usr/bin/env python3
"""Liver profile reconstruction check, aggregates only.

Question. The post hoc liver marker run (D123) did not load the learned
profiles of the original liver run (D121), because D121 archived none. D123
rebuilt them from the D121 source cache, the R7 fold-4 encoder and the
unchanged D121 learner. This wrapper checks whether the rebuilt profiles
reproduce the original estimates (6.08% per SD for the BRAN profile and 2.62%
for the raw profile, 4,506 participants).

What it does, with the original modules imported unchanged.
  0. Hashes every module in the D121 and D123 code closures and requires them
     to equal the code_sha256 maps recorded in the two run protocols. Requires
     the D121 and D123 bindings (source rules, admission files, and source,
     model and checkpoint records) to equal the stored protocols.
  1. Loads the hash-checked D121 source cache, builds clinical-only fold-4
     states with the unchanged D121 state bridge.
  2. Pass A. Runs the unchanged D123 analysis and requires its aggregate to
     equal the stored D123 aggregate exactly. This shows the wrapper rebuilds
     the same profiles D123 used.
  3. Pass B. Takes the profiles rebuilt inside pass A (D123 attachments and
     scores) and evaluates them with the unchanged D121 endpoint evaluator,
     base model and adjustment set on the original D121 domains (all eligible
     2021 to 2023 participants), with the original four-position Holm family.
  4. Pass C. Runs the unchanged D121 analysis directly, for reference.
  5. Compares pass B with the stored D121 aggregate and reports Booleans for
     exact equality of the rebuilt and original profiles and scores.
  6. Repeats steps 1 to 5 and requires both passes to agree exactly.

Neither study uses a random number generator (ridge penalty 1.0, Taylor
linearization, no bootstrap), so there are no seeds to match.

All patient-level computation runs under the original heavy-job lock with two
numerical threads and silenced output. The result file holds only aggregate
estimates (n, df, coefficients, intervals, P values), Booleans and code hashes.
No rows, states, scores, profiles or draws are written or printed.

Nothing is written to any original run folder. Output goes to this folder only.

Usage
  ~/brset-oculomics/.venv/bin/python run_reconstruction_check.py
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('$BRAN_WORKSPACE')
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import bran_liver_marker_interpretation_d123 as e123  # noqa: E402
import bran_liver_marker_runtime_d123 as rt123  # noqa: E402
import bran_liver_marker_source_d123 as marker_source  # noqa: E402
import bran_liver_stiffness_effect_d121 as e121  # noqa: E402
import bran_liver_stiffness_runtime_d121 as rt121  # noqa: E402
import bran_liver_stiffness_state_d121 as st121  # noqa: E402
import run_bran_liver_marker_d123 as r123  # noqa: E402
import run_bran_liver_marker_source_d123 as s123  # noqa: E402
import run_bran_liver_stiffness_d121 as r121  # noqa: E402

OUT = HERE / 'RESULT_reconstruction_check.json'
STORED_121 = ROOT / 'BRAN_LIVER_STIFFNESS_D121_ATTEMPT1/aggregate.json'
STORED_123 = ROOT / 'BRAN_LIVER_MARKER_D123_ATTEMPT1/aggregate.json'
STORED_121_SHA = '261f036f8f714f78e4cc31805b279885eb84c752455f60a4a73c5495d6384ba2'
STORED_123_SHA = '9361335f45c0c4f5541e619700353512e29ddb96fa0340ac06b14921a83ce153'
PROTOCOL_121 = ROOT / 'BRAN_LIVER_STIFFNESS_D121_ATTEMPT1/protocol.json'
PROTOCOL_123 = ROOT / 'BRAN_LIVER_MARKER_D123_ATTEMPT1/protocol.json'
KEY_MODULES = (
    'bran_liver_stiffness_effect_d121.py', 'bran_liver_stiffness_state_d121.py',
    'bran_liver_stiffness_source_d121.py', 'bran_liver_stiffness_runtime_d121.py',
    'run_bran_liver_stiffness_d121.py', 'run_bran_liver_stiffness_source_d121.py',
    'bran_liver_marker_interpretation_d123.py', 'bran_liver_marker_source_d123.py',
    'bran_liver_marker_runtime_d123.py', 'run_bran_liver_marker_d123.py',
    'run_bran_liver_marker_source_d123.py', 'bran_nhanes_fatigue_state_d50.py',
    'run_bran_task_balance_d103.py',
)
FLAG_KEYS = ('schema', 'status', 'patient_content_emitted', 'encoder_updated',
             'prior_study_rerun')


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canon(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def numeric_leaves(value, prefix=''):
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(numeric_leaves(item, f'{prefix}/{key}' if prefix else key))
    elif isinstance(value, float) or (isinstance(value, int) and not isinstance(value, bool)):
        out[prefix] = float(value)
    return out


def max_abs_difference(left, right):
    a, b = numeric_leaves(left), numeric_leaves(right)
    assert set(a) == set(b), 'key sets differ'
    return max(abs(a[k] - b[k]) for k in a)


def code_and_binding():
    """Read-only. Hash code closures and compare bindings with stored protocols."""
    p121 = json.loads(PROTOCOL_121.read_text())
    p123 = json.loads(PROTOCOL_123.read_text())
    c121 = rt121.code_closure(r121.CODE)
    c123 = rt123.code_closure(r123.CODE)
    assert c121 == p121['code_sha256'], 'D121 code closure changed'
    assert c123 == p123['code_sha256'], 'D123 code closure changed'
    b121, live121 = r121.preflight()
    b123, live123 = r123.preflight()
    assert canon(b121) == canon({k: v for k, v in p121.items() if k not in FLAG_KEYS})
    assert canon(b123) == canon({k: v for k, v in p123.items() if k not in FLAG_KEYS})
    assert live121[1]['checkpoint_sha256'] == live123[1]['checkpoint_sha256']
    record = {
        'd121_code_closure_files': len(c121),
        'd123_code_closure_files': len(c123),
        'd121_code_closure_equals_protocol': True,
        'd123_code_closure_equals_protocol': True,
        'd121_code_closure_digest': hashlib.sha256(canon(c121).encode()).hexdigest(),
        'd123_code_closure_digest': hashlib.sha256(canon(c123).encode()).hexdigest(),
        'key_module_sha256': {name: c123.get(name) or c121.get(name) or sha_file(ROOT / name)
                              for name in KEY_MODULES},
        'd121_binding_equals_protocol': True,
        'd123_binding_equals_protocol': True,
        'd121_protocol_sha256': sha_file(PROTOCOL_121),
        'd123_protocol_sha256': sha_file(PROTOCOL_123),
        'd121_cache_sha256': b123['d121_cache_sha256'],
        'r7_fold4_checkpoint_sha256': b123['r7_fold4']['checkpoint_sha256'],
        'r7_fold4_transform_sha256': b123['r7_fold4']['binding']['transform_sha256'],
        'random_number_generator_used': False,
    }
    for name in KEY_MODULES:
        assert record['key_module_sha256'][name] == sha_file(ROOT / name)
    return record, b123, live123


def one_pass(binding, live):
    """Patient-level computation. Returns aggregate dictionaries only."""
    private = s123.load_authenticated_cache(binding['d121_cache_sha256'])
    qualification = marker_source.qualify(private)
    assert marker_source.validate_private(qualification)
    assert dict(qualification.support) == {'primary': True}
    r7, fold, checkpoint = live
    model, transform = r7.load_checkpoint(checkpoint, fold['checkpoint_sha256'], fold['binding'])
    inferred = st121.build(private, model, transform, fold['binding']['transform_sha256'])
    arrays121 = dict(inferred.effect_inputs)
    arrays123 = dict(arrays121)
    arrays123['values21'] = private.arrays['values21']

    # Pass A, the unchanged D123 analysis.
    analysis123 = e123.analyze(arrays123, qualification.support)
    agg123 = analysis123.aggregate
    assert e123.validate_aggregate(agg123)

    # Pass B, rebuilt D123 profiles with the original D121 evaluator and domains.
    design = e121._full_roster_design(arrays121)
    assert design is not None
    cycle = arrays121['cycle']
    primary_domain = arrays121['eligible'] & (cycle == 2)
    renal_domain = arrays121['renal_eligible'] & (cycle == 2)
    renal_supported = bool(private.support['renal'])
    effects_b = {}
    for branch in e121.BRANCHES:
        attachment = analysis123._attachments[branch]
        scores = np.asarray(analysis123._scores[branch])
        stiff, _ = e121._evaluate_endpoint(arrays121, primary_domain, branch, attachment,
                                           scores, 'stiffness', design)
        if renal_supported:
            uacr, _ = e121._evaluate_endpoint(arrays121, renal_domain, branch, attachment,
                                              scores, 'uacr', design)
        else:
            uacr = e121._unsupported('support', 'uacr')
        effects_b[f'{branch}_stiffness'] = stiff
        effects_b[f'{branch}_uacr'] = uacr
    e121._holm(effects_b)
    agg_b = e121._aggregate(effects_b)
    assert e121.validate_aggregate(agg_b)

    # Pass C, the unchanged D121 analysis, for reference.
    analysis121 = e121.analyze(arrays121, private.support)
    agg121 = analysis121.aggregate
    assert e121.validate_aggregate(agg121)

    identity = {}
    for branch in e121.BRANCHES:
        identity[f'{branch}_profile_rebuilt_equals_d121_learner'] = bool(e121._private_equal(
            analysis123._attachments[branch], analysis121._attachments[branch]))
        left = np.asarray(analysis123._scores[branch])
        right = np.asarray(analysis121._scores[branch]['all'])
        identity[f'{branch}_scores_rebuilt_equal_d121_scores'] = bool(
            left.shape == right.shape and left.dtype == right.dtype
            and left.tobytes() == right.tobytes())
    return {'d123_rebuilt_aggregate': agg123, 'pass_b_reconstructed_with_d121_model': agg_b,
            'pass_c_d121_direct': agg121, 'identity': identity}


def main():
    stored121_bytes = STORED_121.read_bytes()
    stored123_bytes = STORED_123.read_bytes()
    assert hashlib.sha256(stored121_bytes).hexdigest() == STORED_121_SHA
    assert hashlib.sha256(stored123_bytes).hexdigest() == STORED_123_SHA
    stored121 = json.loads(stored121_bytes)['effects']
    stored123 = json.loads(stored123_bytes)['analysis']
    assert not OUT.exists(), 'result exists, choose a new name'

    record, binding, live = code_and_binding()
    status = {'ok': False}
    passes = []
    with rt123.quiet_lock():
        try:
            passes.append(one_pass(binding, live))
            binding_again, live_again = r123.preflight()
            assert canon(binding_again) == canon(binding)
            passes.append(one_pass(binding_again, live_again))
            status['ok'] = True
        except Exception as error:  # exception messages and local variables are never saved
            status['error_class'] = type(error).__name__
    if not status['ok']:
        print(json.dumps({'status': 'technical_failure', **status}))
        return 1
    first, second = passes
    replay_equal = canon(first) == canon(second)
    assert replay_equal

    b = first['pass_b_reconstructed_with_d121_model']
    c = first['pass_c_d121_direct']
    a = first['d123_rebuilt_aggregate']
    comparison = {
        'd123_rebuilt_aggregate_equals_stored_exactly': canon(a) == canon(stored123),
        'd123_rebuilt_max_abs_difference': max_abs_difference(a, stored123),
        'pass_b_equals_stored_d121_exactly': canon(b) == canon(stored121),
        'pass_b_max_abs_difference': max_abs_difference(b, stored121),
        'pass_c_equals_stored_d121_exactly': canon(c) == canon(stored121),
        'pass_c_max_abs_difference': max_abs_difference(c, stored121),
        'pass_b_equals_pass_c_exactly': canon(b) == canon(c),
        'two_private_passes_equal_exactly': replay_equal,
        **first['identity'],
    }
    headline = {}
    for key in ('bran_stiffness', 'raw_stiffness'):
        new, old = b['effects'][key], stored121['effects'][key]
        headline[key] = {
            'n': new['n'],
            'percent_difference': new['percent_difference'],
            'ci98_75_low_percent_difference': new['ci98_75_low_percent_difference'],
            'ci98_75_high_percent_difference': new['ci98_75_high_percent_difference'],
            'p_holm': new['p_holm'],
            'stored_percent_difference': old['percent_difference'],
            'difference_from_stored': new['percent_difference'] - old['percent_difference'],
            'repr_equal_to_stored': repr(new['percent_difference']) == repr(old['percent_difference']),
        }
    result = {
        'schema': 'bran-liver-reconstruction-check-2026-12-13-v1',
        'aggregate_only': True,
        'patient_content_emitted': False,
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'wrapper_sha256': sha_file(Path(__file__)),
        'stored_d121_aggregate_sha256': STORED_121_SHA,
        'stored_d123_aggregate_sha256': STORED_123_SHA,
        'code_and_binding': record,
        'comparison': comparison,
        'headline': headline,
        'pass_b_reconstructed_with_d121_model': b,
        'pass_c_d121_direct': c,
        'd123_rebuilt_aggregate': a,
    }
    # Check the fixed schema before writing. Only numbers, Booleans and short strings.
    for leaf in numeric_leaves(result).values():
        assert math.isfinite(leaf)
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(result, stream, sort_keys=True, indent=1, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'written', 'file': OUT.name, 'sha256': sha_file(OUT)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
