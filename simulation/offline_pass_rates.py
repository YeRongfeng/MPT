"""Offline candidate/task pass rates at the strict and diagnostic curvature caps."""
import numpy as np


def curvature_pass(max_curvature, limit, epsilon=1e-6):
    # Match the production float32 relu(kappa-limit) <= epsilon predicate.
    values = np.asarray(max_curvature, dtype=np.float32)
    return np.isfinite(values) & (
        np.maximum(values-np.float32(limit), np.float32(0)) <= np.float32(epsilon)
    )


def summarize_pass_rates(records, epsilon=1e-6):
    """Every attempted candidate stays in the denominator; source0 defines @1."""
    if not records:
        raise ValueError('No offline evaluation records')
    generated = np.asarray([r['found'] for r in records], dtype=bool)
    finite = np.asarray([r['finite_ok'] for r in records], dtype=bool)
    usable = generated & finite
    basic = {key: usable & np.asarray([r[field] for r in records], dtype=bool)
             for key, field in (
                 ('forbidden_ok', 'forbidden_region_ok'),
                 ('stability_ok', 'stability_ok'),
                 ('yaw_ok', 'endpoint_yaw_ok'))}
    keys = [(r['environment'], r['path_id'], r['source_index']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate task/source in offline evaluation')
    conditions = {(env, path) for env, path, source in keys}
    first = np.asarray([r['source_index'] == 0 for r in records], dtype=bool)
    if int(first.sum()) != len(conditions):
        raise ValueError('Each task must include source_index0 for Safe@1')
    n = len(records)
    metrics = dict(trajectory_count=n, conditions=len(conditions),
                   found_count=int(generated.sum()), found_rate=float(generated.mean()))
    for key, flags in basic.items():
        metrics[key+'_count'] = int(flags.sum())
        metrics[key+'_rate'] = float(flags.mean())
    other = usable & basic['forbidden_ok'] & basic['stability_ok'] & basic['yaw_ok']
    maxima = [r['max_curvature'] for r in records]
    for limit, suffix in ((1.6, '1p6'), (2.1, '2p1')):
        curvature = usable & curvature_pass(maxima, limit, epsilon)
        joint = other & curvature
        safe_conditions = {(r['environment'], r['path_id'])
                           for r, passed in zip(records, joint) if passed}
        metrics.update({
            'curvature_ok_count_'+suffix: int(curvature.sum()),
            'curvature_ok_rate_'+suffix: float(curvature.mean()),
            'joint_ok_count_'+suffix: int(joint.sum()),
            'joint_ok_rate_'+suffix: float(joint.mean()),
            'safe_at_1_count_'+suffix: int((joint & first).sum()),
            'safe_at_1_'+suffix: float((joint & first).sum()/len(conditions)),
            'safe_at_k_count_'+suffix: len(safe_conditions),
            'safe_at_k_'+suffix: len(safe_conditions)/len(conditions),
        })
    return metrics
