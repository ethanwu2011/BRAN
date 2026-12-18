"""Check the completed U1 run folder, its hashes and status before its aggregate results are used."""
import json
from pathlib import Path

from run_bran_multisource_retinal_features_v2 import sha
import run_bran_v5_completion_utility_u1 as runner


def authenticate(attempt=1):
    import run_bran_v5_cbc_uncertainty as parent
    from bran_v5_completion_utility_metrics_u1 import validate_aggregate
    out = runner.paths(attempt)
    runner.require(out.is_dir() and not out.is_symlink())
    runner.require((out/'completed.json').is_file() and not (out/'failure.json').exists())
    for name in ('protocol.json', 'aggregate.json', 'audit.json', 'completed.json'):
        runner.require(not (out/name).is_symlink())
    protocol = json.loads((out/'protocol.json').read_text())
    aggregate = json.loads((out/'aggregate.json').read_text())
    audit = json.loads((out/'audit.json').read_text())
    terminal = json.loads((out/'completed.json').read_text())
    runner.require(terminal['status'] == 'authenticated_completed' and audit['status'] == 'authenticated')
    runner.require(terminal['protocol_sha256'] == audit['protocol_sha256'] == sha(out/'protocol.json'))
    runner.require(terminal['aggregate_sha256'] == audit['aggregate_sha256'] == sha(out/'aggregate.json'))
    runner.require(terminal['audit_sha256'] == sha(out/'audit.json'))
    runner.require(protocol['code_sha256'] == runner.code_hashes(parent))
    runner.require(protocol['baseline_record_sha256'] == sha(parent.BASELINE))
    runner.require(protocol['design_sha256'] == sha(runner.PLAN))
    runner.require(protocol['network_training_steps'] == 0 and protocol['readout_selection'] is False)
    runner.require(protocol['patient_level_output_permitted'] is False)
    runner.require(terminal['patient_level_output_emitted'] is False and audit['patient_level_output_emitted'] is False)
    runner.require(all(audit[key] is True for key in ('five_checkpoint_bindings_authenticated',
        'source_reauthenticated', 'checkpoint_inference_replayed', 'readout_fit_replayed', 'aggregate_schema_validated')))
    runner.require(set(protocol['checkpoint_binding']) == {str(i) for i in range(5)})
    base, fit, _, components = parent.small_authentication()
    runner.require(protocol['source_binding'] == fit['source_binding'])
    for f in range(5):
        item = protocol['checkpoint_binding'][str(f)]
        runner.require(item['checkpoint_sha256'] == components[('M', f)]['checkpoint_sha256'])
        runner.require(item['binding'] == components[('M', f)]['binding'])
    validate_aggregate(aggregate, protocol['endpoint_names'])
    return out, aggregate, {'status': 'authenticated', 'protocol_sha256': terminal['protocol_sha256'],
                            'aggregate_sha256': terminal['aggregate_sha256'], 'patient_level_output_emitted': False}


if __name__ == '__main__':
    from run_bran_multisource_retinal_features_v2 import quiet
    ok = False
    with quiet():
        try:
            receipt = authenticate()[2]
            ok = True
        except Exception:
            receipt = {'status': 'not_authenticated', 'patient_level_output_emitted': False}
    print(json.dumps(receipt))
    raise SystemExit(0 if ok else 1)
