"""Explicit EGFR/HER2 score semantics and reproducible experiment identity."""
import hashlib
import json
import math

TARGET_ORDER = ['EGFR', 'HER2']


def validate_targets(config):
    targets = config.get('targets')
    if not isinstance(targets, list) or [t.get('name') for t in targets] != TARGET_ORDER:
        raise ValueError('targets must contain EGFR then HER2, with explicit receptor/pocket files')
    for target in targets:
        for key in ('receptor_file', 'pocket_file', 'pdb_id'):
            if not isinstance(target.get(key), str) or not target[key]:
                raise ValueError('Missing target field: ' + key)
    if config.get('dual_docking_aggregation') != 'mean_raw_then_transform':
        raise ValueError('Use mean_raw_then_transform for all integrated docking quantities')
    if config.get('docking_budget_unit') != 'actual_vina_processes_total':
        raise ValueError('docking_budget is the total number of actual molecule-target Vina starts')
    cap = config.get('docking_budget_per_target')
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
        raise ValueError('docking_budget_per_target must be a positive integer or null')
    attempts = config.get('max_evaluation_attempts_per_molecule', 2)
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError('max_evaluation_attempts_per_molecule must be positive')


def dual_scores(record):
    if record.get('target_order') != TARGET_ORDER:
        raise ValueError('Record must explicitly identify raw_docking order as EGFR, HER2')
    scores = record.get('raw_docking')
    if not isinstance(scores, (list, tuple)) or len(scores) != 2:
        raise ValueError('A complete EGFR/HER2 pair is required')
    if any(x is None or not math.isfinite(float(x)) for x in scores):
        raise ValueError('Both target scores must be finite; never average a partial pair')
    scores = [float(x) for x in scores]
    named = record.get('raw_docking_by_target')
    if named is not None and any(named.get(name) != scores[i] for i, name in enumerate(TARGET_ORDER)):
        raise ValueError('Named and ordered target scores disagree')
    return scores


def experiment_identity(manifest):
    """Within-method identity; only the planned random seeds/location may vary."""
    required = ('config', 'targets', 'source_sha256', 'model_manifest',
                'evaluation_assets_sha256', 'executable_sha256', 'versions', 'algorithm_version')
    if any(key not in manifest for key in required):
        raise ValueError('Incomplete run manifest; cannot certify experiment identity')
    config = dict(manifest['config'])
    for key in ('randomSeed', 'vina_seed', 'whereisRNNmodelDir',
                'vina_executable', 'obabel_executable'):
        config.pop(key, None)
    targets = [{key: row[key] for key in ('name', 'pdb_id', 'receptor_sha256', 'pocket_sha256')}
               for row in manifest['targets']]
    identity = dict(config=config, targets=targets,
        algorithm_version=manifest['algorithm_version'], source_sha256=manifest['source_sha256'],
        model_sha256=manifest['model_manifest']['model_sha256'],
        vocab_sha256=manifest['model_manifest']['vocab_sha256'],
        evaluation_assets_sha256=manifest['evaluation_assets_sha256'],
        executable_sha256=manifest['executable_sha256'], versions=manifest['versions'])
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest(), identity
