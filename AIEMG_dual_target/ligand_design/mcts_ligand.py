"""AIEMG EGFR/HER2 dual-target MCTS. Run: python -m ligand_design.mcts_ligand --help."""
import argparse
import csv
import datetime
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ligand_design.search_core import Node, ParetoArchive, docking_objective, sa_objective
from ligand_design.activity_cliff import ActivityCliffDetector
from ligand_design.ier_evaluator import IEREvaluator
from ligand_design.chemistry import final_eligible, fingerprint, similarity
from ligand_design.make_smile import sha256
from ligand_design.dual_protocol import TARGET_ORDER, VERSION, validate_targets, dual_scores

ROOT = Path(__file__).resolve().parents[1]
pareto = ParetoArchive  # Retained class spelling; no parameter/class shadowing.


def validate_config(config):
    if config.get('isLoadTree', False):
        raise ValueError('Legacy isLoadTree restores only Pareto and is unsafe. Full crash-resume is not supported; start a new run.')
    validate_targets(config)
    if config.get('reward', 'normal') not in ('normal', 'linear'):
        raise ValueError('reward must be normal or linear')
    if config.get('sa_normalization', 'native') not in ('native', 'unit_interval'):
        raise ValueError('sa_normalization must be native or unit_interval')
    if config.get('comparison_profile') != 'shared_qed_sa_vina_dual_v1':
        raise ValueError('This package requires the explicit shared dual-target profile')
    if config.get('comparison_profile') == 'shared_qed_sa_vina_dual_v1':
        if config.get('reward') != 'linear' or config.get('sa_normalization') != 'unit_interval':
            raise ValueError('The shared SOTA comparison requires linear docking and unit-interval SA')
    for key, default in [('docking_budget', 2000), ('max_iterations', 200000),
                         ('max_no_progress', 1000), ('max_ring_size', 8), ('metrics_interval', 100),
                         ('vina_exhaustiveness', 8), ('vina_num_modes', 9), ('vina_cpu', 1)]:
        value = config.get(key, default)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(key + ' must be a positive integer')
    for key, default in [('time_budget_seconds', 84600), ('docking_timeout_sec', 600),
                         ('cvt_timeout_sec', 300), ('ucb_exploration_constant', 1.2),
                         ('visit_penalty_coefficient', .01)]:
        value = config.get(key, default)
        if not math.isfinite(value) or value < 0 or ((key.endswith('seconds') or key.endswith('_sec')) and value == 0):
            raise ValueError('Invalid nonnegative time/UCT parameter: ' + key)
    if not 1 <= config.get('saThreshold', 6) <= 10 or not 0 <= config.get('toxThreshold', .7) <= 1:
        raise ValueError('Invalid SA/toxicity threshold')
    weights = [config.get('acs_docking_weight', .8), config.get('acs_acr_weight', .2)]
    if any(not math.isfinite(x) or x < 0 for x in weights) or not math.isclose(sum(weights), 1.0):
        raise ValueError('ACS weights must be nonnegative and sum to 1')
    return config


class ScoringContext:
    """Score against old pools, update archive, then synchronize memories."""
    def __init__(self, config, archive=None, cliff=None, ier=None):
        self.config = validate_config(dict(config))
        self.archive = archive if archive is not None else ParetoArchive()
        self.cliff = None
        self.ier = None
        # False switches override even injected evaluator objects.
        if config.get('enable_activity_cliff', True):
            self.cliff = cliff or ActivityCliffDetector(
                alpha1=config.get('activity_cliff_alpha1', .5),
                alpha2=config.get('activity_cliff_alpha2', 2.0),
                max_memory_size=config.get('cliff_memory_size', 1000))
        if config.get('enable_ier', True):
            self.ier = ier or IEREvaluator(
                alpha=config.get('ier_alpha', .5), gamma=config.get('ier_gamma', .3),
                k_neighbors=config.get('ier_k_neighbors', 5), h_max=config.get('ier_h_max', 100),
                tau_rep=config.get('ier_tau_rep', .85))
            self.ier.update_pools(pareto_pool=self.archive.compounds)
        self.seen = set(self.archive.compounds)
        self.names = ['docking_EGFR', 'docking_HER2', 'QED']
        if self.ier is not None:
            self.names.append('IER_affine')
        self.names.append('SA')
        if self.cliff is not None:
            self.names.append('ACS')

    def score(self, record):
        item = dict(record)
        target_raw = dual_scores(item)
        raw = sum(target_raw) / 2.0
        smi = item['smiles']
        norm_dock = docking_objective(raw, self.config.get('reward', 'normal'))
        objectives = [docking_objective(d, self.config.get('reward', 'normal')) for d in target_raw]
        objectives.append(float(item['qed']))
        components = None
        if self.ier is not None:
            components = self.ier.calculate_ier_components(smi)
            if not components['valid']:
                raise ValueError('Qualified molecule has no valid IER fingerprint')
            objectives.append((components['IER'] + self.ier.gamma) / (1.0 + self.ier.gamma))
        objectives.append(sa_objective(item['sa'], self.config.get('sa_normalization', 'native')))
        pairs, acr, acs = [], None, None
        if self.cliff is not None:
            pairs = self.cliff.detect(smi, raw)
            acr = self.cliff.acr(pairs)
            if self.config.get('disable_acr_component', False):
                acs = norm_dock
            else:
                acs = self.config.get('acs_docking_weight', .8) * norm_dock + self.config.get('acs_acr_weight', .2) * (acr + 1) / 2
            objectives.append(acs)
        item.update(objectives=objectives, objective_names=self.names, ier=components,
                    mean_raw_docking=raw, integrated_docking_objective=norm_dock,
                    raw_docking_by_target=dict(zip(TARGET_ORDER, target_raw)),
                    integrated_docking_policy='mean_raw_then_transform',
                    cliff_score_basis='arithmetic_mean_raw_EGFR_HER2',
                    raw_acr=acr, acs=acs, cliff_pairs=pairs,
                    reference_history_size=len(self.ier.history_pool) if self.ier else 0,
                    reference_pareto_size=len(self.archive.records))
        # Each canonical molecule can enter the archive only at its first
        # successful evaluation; its history-dependent objective snapshot freezes.
        duplicate = smi in self.seen
        entered, reward = (False, 0.0) if duplicate else self.archive.offer(item)
        self.seen.add(smi)
        if self.ier is not None:
            self.ier.update_pools(pareto_pool=self.archive.compounds)
            self.ier.add_to_history(smi)  # Includes dominated molecules and repeats.
        if self.cliff is not None:
            self.cliff.pair_count += len(pairs)
            self.cliff.update(smi, raw)  # Mean of the two RAW energies, after detection.
        item.update(duplicate=duplicate, entered_archive=entered, reward=reward,
                    final_eligible=final_eligible(item, self.config))
        return item


METRIC_FIELDS = ['step', 'elapsed_seconds', 'attempts', 'qualified_visits', 'unique_qualified',
                 'docking_started', 'docking_successful', 'docking_failed', 'pareto_size',
                 'hypervolume', 'intdiv', 'diversity_status', 'training_novelty', 'novelty_status',
                 'ier_mean', 'ier_std', 'stop_reason']


def metrics_snapshot(context, budget, counters, elapsed, reason='', diversity_fn=None):
    diversity = None
    diversity_status = 'insufficient_molecules'
    if len(context.archive.records) > 1:
        fps = [fingerprint(s) for s in context.archive.compounds] if diversity_fn is None else None
        if diversity_fn:
            diversity = diversity_fn(context.archive.compounds)
        elif all(fp is not None for fp in fps):
            diversity = sum(1 - similarity(fps[i], fps[j]) for i in range(len(fps)) for j in range(i)) * 2 / (len(fps) * (len(fps) - 1))
        diversity_status = 'ok' if diversity is not None else 'invalid_fingerprint'
    stats = context.ier.get_pool_stats()['evaluation_stats'] if context.ier else {}
    return dict(step=counters['attempts'], elapsed_seconds=elapsed, attempts=counters['attempts'],
                qualified_visits=counters['qualified_visits'], unique_qualified=len(context.seen),
                docking_started=budget.started, docking_successful=budget.successful,
                docking_failed=budget.failed, pareto_size=len(context.archive.records),
                hypervolume=context.archive.hv(), intdiv=diversity, diversity_status=diversity_status,
                training_novelty=None, novelty_status='not_evaluated_use_benchmark_pipeline',
                ier_mean=stats.get('IER_mean'), ier_std=stats.get('IER_std'), stop_reason=reason)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def select_leaf(root, policy, config):
    """Skip exhausted paths, retaining stochastic rollouts from open prefixes."""
    node = root
    while not root.closed:
        if node.tokens[-1] == 0 or len(node.tokens) >= policy.maxlen:
            return node
        if node.untried is None:
            node.untried = policy.expand(node.tokens)
        if node.untried:
            child = Node(node.tokens + [node.untried.pop()], node)
            node.children.append(child)
            return child
        active = [child for child in node.children if not child.closed]
        if active:
            node = max(active, key=lambda n: n.uct(
                config.get('ucb_exploration_constant', 1.2),
                config.get('visit_penalty_coefficient', .01)))
        else:
            node.closed = True
            if node.parent is None:
                return None
            node = node.parent
    return None


def MCTS(policy, evaluator, config, run_dir, root=None, archive=None, context=None):
    config = validate_config(dict(config))
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / 'evaluations.jsonl').exists():
        raise FileExistsError('Refusing to append to an existing run: ' + str(run_dir))
    context = context or ScoringContext(config, archive=archive)
    root = root or Node()
    budget = evaluator.runner.budget
    counters = dict(attempts=0, qualified_visits=0)
    statuses, no_progress = {}, 0
    start = time.monotonic()
    deadline = start + config.get('time_budget_seconds', 84600)
    reason = ''
    with open(str(run_dir / 'evaluations.jsonl'), 'w', encoding='utf-8') as records, open(str(run_dir / 'metrics.csv'), 'w', encoding='utf-8', newline='') as metrics:
        writer = csv.DictWriter(metrics, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        while True:
            if budget.remaining <= 0:
                reason = 'docking_budget'
            elif getattr(evaluator.runner, 'exhausted', False):
                reason = 'target_docking_budget'
            elif time.monotonic() >= deadline:
                reason = 'time_budget'
            elif counters['attempts'] >= config.get('max_iterations', 200000):
                reason = 'max_iterations'
            elif no_progress >= config.get('max_no_progress', 1000):
                reason = 'no_progress'
            if reason:
                break
            node = select_leaf(root, policy, config)
            if node is None:
                reason = 'search_space_exhausted'
                break
            counters['attempts'] += 1
            molecule_id = counters['attempts']
            before = budget.started
            generated = policy.rollout(node.tokens)
            record = evaluator.evaluate(generated, molecule_id, deadline)
            record.update(molecule_id=molecule_id, seed=config.get('randomSeed', 42), step=molecule_id,
                          generated_smiles=generated, docking_started_total=budget.started)
            reward = 0.0
            if record['status'] == 'ok':
                record = context.score(record)  # Full objectives before Pareto admission.
                counters['qualified_visits'] += 1
                reward = record['reward']
            node.backpropagate(reward)  # Also valid for empty/failed/incomplete batches.
            terminal = node.tokens[-1] == 0 or len(node.tokens) >= policy.maxlen
            if terminal and not record.get('retryable', False):
                node.closed = True
            statuses[record['status']] = statuses.get(record['status'], 0) + 1
            records.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            records.flush()
            new_unique = record['status'] == 'ok' and not record.get('duplicate', False)
            no_progress = 0 if budget.started > before or new_unique else no_progress + 1
            if molecule_id % config.get('metrics_interval', 100) == 0:
                writer.writerow(metrics_snapshot(context, budget, counters, time.monotonic() - start))
                metrics.flush()
        summary = metrics_snapshot(context, budget, counters, time.monotonic() - start, reason)
        writer.writerow(summary)
    summary.update(status_counts=statuses, budget=budget.to_dict(), objective_names=context.names,
                   score_policy='first_successful_canonical_snapshot_frozen',
                   reward_policy='scalar_marginal_hypervolume', resume_supported=False)
    summary.update(algorithm_version=VERSION, target_order=TARGET_ORDER,
                   docking_budget_unit='actual_vina_processes_total',
                   per_target_budget={name: b.to_dict() for name, b in evaluator.runner.target_budgets.items()})
    write_json(run_dir / 'summary.json', summary)
    write_json(run_dir / 'pareto.json', context.archive.records)
    # Diagnostic state is explicitly not a resumable checkpoint.
    write_json(run_dir / 'state_snapshot.json', dict(resume_supported=False, tree=root.to_dict(),
               ier=context.ier.to_dict() if context.ier else None,
               cliff=context.cliff.to_dict() if context.cliff else None, budget=budget.to_dict()))
    return summary


def UCTchemical(dataDir=None, config_path=None, output_dir=None):
    from ligand_design.add_node_type import ModelPolicy, DualMoleculeEvaluator
    from ligand_design.docking import DockingBudget
    from ligand_design.dual_docking import DualDockingRunner
    from ligand_design.load_model import load_complete
    data_dir = Path(dataDir or ROOT / 'template_for_data').resolve()
    config_file = Path(config_path or data_dir / 'input' / 'python_config.json').resolve()
    config = validate_config(json.loads(config_file.read_text(encoding='utf-8-sig')))
    seed = config.get('randomSeed', 42)
    # NOTE: TensorFlow must be imported BEFORE pygmo. pygmo pulls in Intel OpenMP
    # (libiomp5.so), which conflicts with the OpenMP runtime TensorFlow loads and
    # segfaults on import in the mothra2 environment. Importing TensorFlow first
    # makes pygmo reuse the already-loaded runtime and avoids the crash.
    import networkx
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    import pygmo
    model_dir = Path(config.get('whereisRNNmodelDir', 'model3'))
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    model, vocab, meta = load_complete(model_dir, config.get('rnnModelFile', 'model_AIEMG.h5'))
    tox = None
    if config.get('isUseeToxPred', True):
        from joblib import load
        tox = load(str(ROOT / 'ligand_design' / 'etoxpred_best_model.joblib'))
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir = Path(output_dir or ROOT / 'runs' / (stamp + '_seed' + str(seed))).resolve()
    if run_dir.exists():
        raise FileExistsError('Choose a new output directory: ' + str(run_dir))
    budget = DockingBudget(config.get('docking_budget', 2000))
    runner = DualDockingRunner(config, data_dir, run_dir, budget)
    run_dir.mkdir(parents=True)
    sources = {p.relative_to(ROOT).as_posix(): sha256(p)
               for directory in ('ligand_design', 'analyze') for p in (ROOT / directory).glob('*.py')}
    import rdkit
    write_json(run_dir / 'run_manifest.json', dict(config=config, config_sha256=sha256(config_file),
               source_sha256=sources, model_manifest=meta, python=platform.python_version(),
               algorithm_version=VERSION,
               versions=dict(numpy=np.__version__, rdkit=rdkit.__version__, tensorflow=tf.__version__,
                             pygmo=pygmo.__version__, networkx=networkx.__version__),
               targets=runner.target_manifest(),
               evaluation_assets_sha256={name: sha256(ROOT / 'ligand_design' / name)
                   for name in ('fpscores.pkl.gz', 'etoxpred_best_model.joblib')},
               executable_paths=dict(vina=runner.vina, obabel=runner.obabel),
               executable_sha256=dict(vina=sha256(runner.vina), obabel=sha256(runner.obabel)),
               note='Seeds are recorded; cross-platform bitwise reproducibility is not guaranteed.'))
    evaluator = DualMoleculeEvaluator(config, runner, tox)
    policy = ModelPolicy(model, vocab, meta['maxlen'], seed)
    summary = MCTS(policy, evaluator, config, run_dir)
    from analyze.evaluate_benchmarks import evaluate_run
    evaluate_run(run_dir, config=config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Run directory:', run_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', '--dataDir', dest='data_dir')
    parser.add_argument('legacy_data_dir', nargs='?', help='Compatibility with the original positional data directory')
    parser.add_argument('--config')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    UCTchemical(args.data_dir or args.legacy_data_dir, args.config, args.output_dir)


if __name__ == '__main__':
    main()

