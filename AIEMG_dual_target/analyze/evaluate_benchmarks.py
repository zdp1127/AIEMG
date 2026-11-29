"""Filter/deduplicate/rank each run before computing top-K and cross-seed statistics."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ligand_design.chemistry import canonicalize, final_eligible, fingerprint, similarity
from ligand_design.dual_protocol import dual_scores, experiment_identity, TARGET_ORDER


def select_candidates(records, config, canonical_fn=None, sa_fn=None):
    canonical_fn = canonical_fn or canonicalize
    if sa_fn is None:
        from rdkit import Chem
        from ligand_design import sascorer
        sa_fn = lambda s: sascorer.calculateScore(Chem.MolFromSmiles(s))
    selected, seen, rejected = [], set(), {}
    for source in records:
        reason = None
        row = dict(source)
        if row.get('status') != 'ok':
            reason = row.get('status', 'missing_status')
        else:
            try:
                pair = dual_scores(row)
            except (TypeError, ValueError):
                rejected['incomplete_or_mislabeled_target_pair'] = rejected.get('incomplete_or_mislabeled_target_pair', 0) + 1
                continue
            smiles = canonical_fn(row.get('smiles'))
            if smiles is None:
                reason = 'invalid_smiles'
            elif smiles in seen:
                reason = 'duplicate'
            else:
                row['smiles'] = smiles
                row['sa'] = float(sa_fn(smiles))  # Same official fragment scorer.
                if not final_eligible(row, config):
                    reason = 'final_filter'
                else:
                    seen.add(smiles)
                    row['ranking_docking'] = statistics.mean(row['raw_docking'])
                    row['docking_EGFR'], row['docking_HER2'] = pair
                    row['mean_raw_docking'] = row['ranking_docking']
                    selected.append(row)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
    selected.sort(key=lambda r: (r['ranking_docking'], r['smiles']))
    return selected, rejected


def chemical_metrics(rows, training_set=None):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    n = len(rows)
    fps = [fingerprint(r['smiles']) for r in rows]
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(r['smiles']), includeChirality=True) for r in rows]
    return dict(docking_mean=statistics.mean(r['ranking_docking'] for r in rows) if n else None,
                docking_EGFR_mean=statistics.mean(r['docking_EGFR'] for r in rows) if n else None,
                docking_HER2_mean=statistics.mean(r['docking_HER2'] for r in rows) if n else None,
                qed_mean=statistics.mean(r['qed'] for r in rows) if n else None,
                sa_mean=statistics.mean(r['sa'] for r in rows) if n else None,
                intdiv=(sum(1 - similarity(fps[i], fps[j]) for i in range(n) for j in range(i)) * 2 / (n * (n - 1))) if n > 1 else None,
                unique_scaffolds=len(set(s for s in scaffolds if s)),
                acyclic_count=sum(not s for s in scaffolds),
                training_novelty=(sum(r['smiles'] not in training_set for r in rows) / n) if training_set is not None and n else None)


def evaluate_run(run_dir, config=None, training_set=None, top_ks=(48, 96, 384), method='AIEMG-dual'):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    if config is None:
        config = manifest['config']
    elif config != manifest['config']:
        raise ValueError('Postprocessing config must equal the recorded run config')
    signature, identity = experiment_identity(manifest)
    with open(str(run_dir / 'evaluations.jsonl'), encoding='utf-8') as f:
        records = [json.loads(line) for line in f if line.strip()]
    selected, rejected = select_candidates(records, config)
    seed = config.get('randomSeed', 42)
    top_results = []
    for k in top_ks:
        subset = selected[:k]
        stats = dict(method=method, seed=seed, k=k, available=len(selected), selected=len(subset),
                     complete=len(subset) == k, **chemical_metrics(subset, training_set))
        top_results.append(stats)
        with open(str(run_dir / ('top_' + str(k) + '.csv')), 'w', encoding='utf-8', newline='') as f:
            fields = ['smiles', 'docking_EGFR', 'docking_HER2', 'mean_raw_docking',
                      'ranking_docking', 'qed', 'sa', 'toxicity', 'max_ring_size', 'molecule_id']
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(subset)
    report = dict(protocol='canonical-isomeric-no-tautomer-or-salt-change; official-SA; Morgan-r2-2048-no-added-H; exclude-empty-scaffold',
                  filters=dict(sa_max=config.get('saThreshold', 6), tox_lt=config.get('toxThreshold', .7),
                               toxicity_enabled=config.get('isUseeToxPred', True), ring_max=config.get('max_ring_size', 8)),
                  novelty_reference='provided_canonical_training_set' if training_set is not None else None,
                  training_reference_sha256=hashlib.sha256('\n'.join(sorted(training_set)).encode('utf-8')).hexdigest() if training_set is not None else None,
                  target_order=TARGET_ORDER, ranking='ascending_mean_raw_EGFR_HER2',
                  experiment_signature=signature, experiment_identity=identity,
                  rejected=rejected, top_k=top_results)
    (run_dir / 'benchmark.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def aggregate_seed_results(reports):
    if any(not r.get('experiment_signature') for r in reports):
        raise ValueError('Missing experiment signature; refusing unverifiable run aggregation')
    per_method = {}
    for report in reports:
        for row in report['top_k']:
            per_method.setdefault(row['method'], set()).add(report['experiment_signature'])
    if any(len(values) != 1 for values in per_method.values()):
        raise ValueError('Target, budget, algorithm or model protocol differs within method')
    signatures = {json.dumps({k: r.get(k) for k in ('protocol', 'filters', 'training_reference_sha256')}, sort_keys=True)
                  for r in reports}
    if len(signatures) > 1:
        raise ValueError('Cannot aggregate runs evaluated under different filter/fingerprint/novelty protocols')
    groups = {}
    for report in reports:
        for row in report['top_k']:
            key = (row['method'], row['k'])
            group = groups.setdefault(key, [])
            if any(r['seed'] == row['seed'] for r in group):
                raise ValueError('Duplicate seed in the same method/top-K group')
            group.append(row)
    result = []
    for (method, k), rows in sorted(groups.items()):
        eligible = [r for r in rows if r['complete']]
        out = dict(method=method, k=k, total_runs=len(rows), complete_runs=len(eligible),
                   incomplete_seeds=[r['seed'] for r in rows if not r['complete']])
        out['experiment_signature'] = next(iter(per_method[method]))
        for metric in ('docking_mean', 'docking_EGFR_mean', 'docking_HER2_mean',
                       'qed_mean', 'sa_mean', 'intdiv', 'unique_scaffolds', 'training_novelty'):
            values = [r[metric] for r in eligible if r[metric] is not None]
            out[metric] = dict(n=len(values), mean=statistics.mean(values) if values else None,
                               sample_std=statistics.stdev(values) if len(values) > 1 else None)
        result.append(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--training-corpus')
    parser.add_argument('--method', default='AIEMG-dual')
    parser.add_argument('--summary', required=True)
    args = parser.parse_args()
    training = None
    if args.training_corpus:
        from ligand_design.make_smile import zinc_data_with_bracket_original
        training = {canonicalize(s) for s in zinc_data_with_bracket_original(args.training_corpus)}
        training.discard(None)
    reports = [evaluate_run(p, training_set=training, method=args.method) for p in args.runs]
    Path(args.summary).write_text(json.dumps(aggregate_seed_results(reports), indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
