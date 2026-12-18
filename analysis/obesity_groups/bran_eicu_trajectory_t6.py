"""Transport of the fixed T2 readouts to eICU (T6). No fitting, calibration or source I/O."""
import numpy as np
import bran_clinical_trajectory_t2 as t2

ERROR = 'bran_eicu_trajectory_t6_contract_failed'


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def matrices(context, state, roles, known, groups, objects):
    require(context.ndim == state.ndim == 2 and len(context) == len(state) == len(roles)
            and np.isfinite(context).all() and np.isfinite(state).all()
            and np.isin(roles, (0, 1, 2)).all())
    require({'context', 'context_state'} <= set(objects)
            <= {'context', 'context_state', 'context_bran', 'context_raw', 'context_state_bran'})
    data = {'context': context, 'context_state': np.column_stack((context, state))}
    statuses = {}
    test = (roles == 2) & known
    for branch in ('bran', 'raw'):
        item = groups.get(branch)
        if item is None:
            statuses[branch] = 'not_run_original_structure_gate_failed'; continue
        if 'context_' + branch not in objects:
            statuses[branch] = 'not_run_original_T2_arm_unavailable'; continue
        labels, k = item
        require(labels.shape == roles.shape and labels.dtype.kind in 'iu'
                and type(k) is int and 2 <= k <= 6 and ((labels >= 0) & (labels < k)).all())
        if np.bincount(labels[test], minlength=k).min() < 20:
            statuses[branch] = 'not_run_endpoint_group_support'; continue
        one = np.eye(k)[labels][:, 1:]
        data['context_' + branch] = np.column_stack((context, one))
        if branch == 'bran' and 'context_state_bran' in objects:
            data['context_state_bran'] = np.column_stack((context, state, one))
        statuses[branch] = 'admitted'
    return data, statuses


def analyze(context, state, roles, groups, baseline, target, counts, full_window,
            objects, seed, draws=1000):
    n = len(roles)
    require(all(np.asarray(a).shape == (n,) for a in (baseline, target, counts, full_window))
            and full_window.dtype == bool and np.isfinite(counts).all() and (counts >= 0).all())
    known = np.isfinite(baseline) & np.isfinite(target) & (counts > 0)
    test = (roles == 2) & known
    if not objects:
        return {'status': 'original_readout_unavailable', 'patient_level_output_emitted': False}, {}
    if known.sum() < 400 or test.sum() < 40:
        return {'status': 'unsupported_endpoint', 'patient_level_output_emitted': False}, {}
    data, statuses = matrices(context, state, roles, known, groups, objects)
    predictions = {}; arms = {}
    for name, x in data.items():
        obj = objects[name]
        p = np.asarray(obj['model'].predict(obj['scaler'].transform(x[test])), dtype=float)
        require(p.shape == (int(test.sum()),) and np.isfinite(p).all())
        predictions[name] = p; arms[name] = t2.summary(target[test], p)
    names = list(arms)
    errors = np.column_stack([np.abs(predictions[name] - target[test]) for name in names])
    boot = t2.bootstrap_means(errors, seed, draws)
    for j, name in enumerate(names):
        arms[name]['mae_ci95'] = np.quantile(boot[:, j], [.025, .975]).tolist()
    contrasts = {}
    for name, (added, control) in t2.CONTRASTS.items():
        if added not in arms or control not in arms:
            contrasts[name] = {'status': 'not_available'}; continue
        i, j = names.index(added), names.index(control)
        contrasts[name] = t2.contrast(errors[:, j] - errors[:, i], boot[:, j] - boot[:, i])
    residual = np.full(n, np.nan); residual[test] = target[test] - predictions['context']
    profiles = t2.group_profiles(groups, statuses, roles, known, baseline, target,
                                 residual, counts, seed + 100, draws)
    full = full_window[test]
    sensitivity = ({'status': 'released', 'people_lower_bound_20': t2.coarse(full.sum()),
        'arms': {name: t2.summary(target[test][full], p[full]) for name, p in predictions.items()}}
        if full.sum() >= 40 else {'status': 'suppressed_full_window_support'})
    report = {'status': 'evaluated', 'patient_level_output_emitted': False,
        'support': {'known_lower_bound_20': t2.coarse(known.sum()),
                    'test_lower_bound_20': t2.coarse(test.sum())},
        'group_status': statuses, 'arms': arms, 'contrasts': contrasts,
        'profiles': profiles, 'full_window_sensitivity': sensitivity}
    return report, {'test_mask': test.copy(), 'predictions': predictions}
