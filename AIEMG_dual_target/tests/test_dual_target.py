"""Behavioral tests. All docking process launches are simulated explicitly."""
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import uuid

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ligand_design.dual_protocol import TARGET_ORDER, dual_scores, experiment_identity, VERSION
from ligand_design.mcts_ligand import ScoringContext, MCTS, validate_config
from ligand_design.search_core import ParetoArchive, reference_hypervolume, Node
from ligand_design.activity_cliff import ActivityCliffDetector
from ligand_design.ier_evaluator import IEREvaluator
from ligand_design.docking import DockingBudget
from ligand_design.dual_docking import DualDockingRunner
from ligand_design.add_node_type import ModelPolicy, DualMoleculeEvaluator, check_node_type
from ligand_design.load_model import validate_package
from ligand_design.make_smile import sha256
from ligand_design.chemistry import final_eligible, properties
from analyze.evaluate_benchmarks import select_candidates, evaluate_run, aggregate_seed_results

BASE = json.loads((ROOT / 'template_for_data/input/python_config.json').read_text(encoding='utf-8'))


def config(**kwargs):
    result = copy.deepcopy(BASE)
    result.update(kwargs)
    return result


def record(s='CCO', e=-8., h=-10., **kwargs):
    result = dict(status='ok', smiles=s, raw_docking=[e, h],
        raw_docking_by_target={'EGFR': e, 'HER2': h}, target_order=list(TARGET_ORDER),
        qed=.7, sa=3., toxicity=.1, max_ring_size=0, molecule_id=1)
    result.update(kwargs)
    return result


def context(cfg=None):
    cfg = cfg or config()
    backend = dict(fingerprint_fn=lambda s: s, similarity_fn=lambda a, b: 1. if a == b else .9)
    return ScoringContext(cfg, ParetoArchive(reference_hypervolume),
        ActivityCliffDetector(canonical_fn=lambda s: s, **backend),
        IEREvaluator(h_max=100, **backend))


class FakeProcesses:
    def __init__(self, plan=None):
        self.plan = {k: list(v) for k, v in (plan or {}).items()}
        self.commands = []

    def __call__(self, command, cwd, stdout, stderr, shell):
        self.commands.append(list(command))
        target = 'conversion'
        if '--receptor' in command:
            stem = Path(command[command.index('--receptor') + 1]).stem
            target = 'HER2' if 'HER2' in stem else 'EGFR'
        action = self.plan.get(target, []).pop(0) if self.plan.get(target) else 'ok'
        if action == 'launch_error':
            raise OSError('simulated launch failure')
        if target == 'conversion' and action == 'ok':
            Path(command[command.index('-O') + 1]).write_text('MOCK PDBQT', encoding='utf-8')
        elif target != 'conversion' and action == 'ok':
            stdout.write('1 {} 0 0\n'.format(-8 if target == 'EGFR' else -10))
        elif action == 'parse_error':
            stdout.write('no mode 1 result\n')
        stdout.flush()

        class Process:
            returncode = 1 if action == 'process_error' else 0
            killed = False
            def communicate(self, timeout=None):
                if action == 'timeout' and not self.killed:
                    raise subprocess.TimeoutExpired(command, timeout)
                return None, None
            def kill(self):
                self.killed = True
        return Process()


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.scratch = ROOT / 'tests' / '_scratch'
        self.work = self.scratch / uuid.uuid4().hex
        self.work.mkdir(parents=True)

    def tearDown(self):
        resolved = self.work.resolve()
        resolved.relative_to(self.scratch.resolve())
        shutil.rmtree(str(resolved))

    def runner(self, cfg=None, plan=None):
        cfg = cfg or config()
        fake = FakeProcesses(plan)
        run = DualDockingRunner(cfg, ROOT / 'template_for_data', self.work / 'run',
                               DockingBudget(cfg['docking_budget']), popen=fake, resolve_tools=False)
        return run, fake


class ScoringTests(unittest.TestCase):
    def test_six_dimensions_and_mean_before_nonlinear_clip(self):
        ctx = context()
        r = ctx.score(record(e=-20, h=-4))
        self.assertEqual(r['objectives'][:3], [1., 4/15., .7])
        self.assertEqual(len(r['objectives']), 6)
        self.assertEqual(r['mean_raw_docking'], -12)
        self.assertAlmostEqual(r['integrated_docking_objective'], .8)
        self.assertAlmostEqual(r['acs'], .8*.8+.1)
        self.assertNotAlmostEqual(r['integrated_docking_objective'], (1+4/15.)/2)

    def test_cliff_cancellation_uses_mean_not_first_target(self):
        ctx = context()
        ctx.score(record('CCO', -8, -12))
        r = ctx.score(record('CCN', -9, -11))
        self.assertEqual(r['cliff_pairs'], [])
        self.assertEqual(r['raw_acr'], 0)
        self.assertEqual(ctx.cliff.memory['CCN']['raw_docking'], -10)

    def test_second_target_improvement_changes_acr_and_memory(self):
        ctx = context()
        ctx.score(record('CCO', -8, -8))
        r = ctx.score(record('CCN', -8, -10))
        self.assertEqual(r['raw_acr'], 1)
        self.assertEqual(r['cliff_pairs'][0]['delta'], 1)
        self.assertEqual(ctx.cliff.memory['CCN']['raw_docking'], -9)

    def test_pareto_keeps_target_tradeoff_at_equal_mean(self):
        ctx = context(config(enable_ier=False, enable_activity_cliff=False))
        ctx.score(record('CCO', -12, -6))
        ctx.score(record('CCN', -9, -9))
        self.assertEqual(set(ctx.archive.compounds), {'CCO', 'CCN'})
        self.assertEqual(len(ctx.archive.front[0]), 4)

    def test_duplicate_does_not_rewrite_six_dimensional_archive(self):
        ctx = context()
        first = ctx.score(record())
        frozen = copy.deepcopy(ctx.archive.front)
        second = ctx.score(record())
        self.assertGreater(first['reward'], 0)
        self.assertEqual(second['reward'], 0)
        self.assertEqual(ctx.archive.front, frozen)

    def test_partial_nonfinite_and_mislabeled_pairs_rejected(self):
        bad = [record(h=None), record(h=float('nan')),
               record(target_order=['HER2', 'EGFR']),
               record(raw_docking=[-8]), record(raw_docking_by_target={'EGFR': -7, 'HER2': -10})]
        for r in bad:
            with self.subTest(r=r):
                with self.assertRaises(ValueError):
                    context().score(r)
                self.assertFalse(final_eligible(r, BASE))

    def test_configuration_and_seed_packages(self):
        validate_config(BASE)
        self.assertEqual(BASE['docking_budget_unit'], 'actual_vina_processes_total')
        for seed in (42, 123, 333, 999):
            other = json.loads((ROOT / ('template_for_data/input/python_config.seed' + str(seed) + '.json')).read_text(encoding='utf-8'))
            self.assertEqual(other, dict(BASE, randomSeed=seed, vina_seed=seed))
        for kwargs in [dict(targets=[]), dict(dual_docking_aggregation='mean_normalized'),
                       dict(docking_budget=-1), dict(max_evaluation_attempts_per_molecule=0)]:
            with self.assertRaises(ValueError):
                validate_config(config(**kwargs))

    def test_official_sa_and_frozen_assets(self):
        sources = json.loads((ROOT / 'build_sources.json').read_text(encoding='utf-8'))
        for name in ('ligand_design/sascorer.py', 'ligand_design/fpscores.pkl.gz',
                     'ligand_design/etoxpred_best_model.joblib', 'model3/model_AIEMG.h5'):
            original = sources.get(name) or sources[name.replace('/', '\\')]
            self.assertEqual(sha256(ROOT / name), original['sha256'])
        from ligand_design import sascorer
        self.assertAlmostEqual(sascorer.calculateScore(Chem.MolFromSmiles('CCO')), 1.9802570386349831)
        tokens, meta, _ = validate_package(ROOT / 'model3')
        self.assertEqual((len(tokens), meta['maxlen']), (64, 82))


class DockingTests(WorkspaceTest):
    def test_prepare_once_two_targets_same_geometry(self):
        runner, fake = self.runner()
        r = runner.evaluate('CCO', 1)
        self.assertEqual(r['raw_docking'], [-8, -10])
        self.assertEqual(r['mean_raw_docking'], -9)
        self.assertEqual((runner.budget.started, runner.budget.successful), (2, 2))
        self.assertEqual(len(fake.commands), 3)
        self.assertEqual(fake.commands[1][fake.commands[1].index('--ligand')+1],
                         fake.commands[2][fake.commands[2].index('--ligand')+1])
        self.assertEqual({k:b.started for k,b in runner.target_budgets.items()}, {'EGFR':1,'HER2':1})

    def test_last_single_call_never_fakes_complete_pair(self):
        runner, _ = self.runner(config(docking_budget=1))
        r = runner.evaluate('CCO', 1)
        self.assertEqual(r['status'], 'dual_incomplete')
        self.assertEqual(r['raw_docking'], [-8, None])
        self.assertIsNone(r['mean_raw_docking'])
        self.assertEqual(runner.budget.started, 1)

    def test_2000_ceiling_no_2001st_launch(self):
        runner, fake = self.runner(config(docking_budget=2000))
        runner.budget.started = runner.budget.successful = 1999
        for name, count in [('EGFR', 999), ('HER2', 1000)]:
            runner.target_budgets[name].started = count
            runner.target_budgets[name].successful = count
        runner.evaluate('CCO', 2000)
        result = runner.evaluate('CCN', 2001)
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertEqual(runner.budget.started, 2000)
        self.assertEqual(len([c for c in fake.commands if '--receptor' in c]), 1)

    def test_partial_retry_reuses_success_and_ligand(self):
        runner, fake = self.runner(config(docking_budget=3), {'HER2':['timeout','ok']})
        first = runner.evaluate('CCO', 1)
        second = runner.evaluate('CCO', 2)
        self.assertEqual(first['status'], 'dual_incomplete')
        self.assertEqual(second['status'], 'ok')
        self.assertEqual(second['docking_calls_by_target'], {'EGFR':0,'HER2':1})
        self.assertEqual((runner.budget.started, runner.budget.successful, runner.budget.failed), (3,2,1))
        self.assertEqual(len([c for c in fake.commands if '-O' in c]), 1)

    def test_failure_first_target_can_recover_from_second_cache(self):
        runner, _ = self.runner(config(docking_budget=3), {'EGFR':['process_error','ok']})
        first = runner.evaluate('CCO', 1)
        second = runner.evaluate('CCO', 2)
        self.assertEqual(first['raw_docking'], [None, -10])
        self.assertEqual(second['docking_calls_by_target'], {'EGFR':1,'HER2':0})
        self.assertEqual(second['mean_raw_docking'], -9)

    def test_conversion_failure_consumes_no_docking(self):
        runner, _ = self.runner(plan={'conversion':['process_error']})
        r = runner.evaluate('CCO', 1)
        self.assertEqual(r['status'], 'conversion_process_error')
        self.assertEqual(runner.budget.started, 0)

    def test_launch_failure_and_parse_failure_accounted(self):
        for status in ('launch_error', 'parse_error'):
            runner, _ = self.runner(plan={'EGFR':[status]})
            r = runner.evaluate('CCO', 1)
            self.assertEqual(r['status'], 'dual_incomplete')
            self.assertEqual(runner.budget.started, 1 if status == 'launch_error' else 2)
            self.assertEqual(runner.budget.launch_failures, int(status == 'launch_error'))
            self.assertEqual(runner.budget.failed, int(status == 'parse_error'))

    def test_per_target_cap(self):
        runner, _ = self.runner(config(docking_budget=10, docking_budget_per_target=1))
        runner.evaluate('CCO', 1)
        r = runner.evaluate('CCN', 2)
        self.assertTrue(runner.exhausted)
        self.assertEqual(r['docking_calls'], 0)
        self.assertEqual(runner.budget.started, 2)

    def test_per_target_cap_does_not_block_completing_cached_pair(self):
        runner, _ = self.runner(config(docking_budget=2, docking_budget_per_target=1),
                                {'HER2':['launch_error','ok']})
        first = runner.evaluate('CCO', 1)
        self.assertEqual(first['raw_docking'], [-8,None])
        self.assertFalse(runner.exhausted)
        second = runner.evaluate('CCO', 2)
        self.assertEqual(second['status'], 'ok')
        self.assertEqual(runner.budget.started, 2)
        self.assertTrue(runner.exhausted)

    def test_evaluator_full_cache_and_retry_cap(self):
        runner, _ = self.runner(plan={'EGFR':['timeout']*2, 'HER2':['timeout']*2})
        ev = DualMoleculeEvaluator(BASE, runner, property_fn=lambda s,t: record(s))
        self.assertTrue(ev.evaluate('CCO',1)['retryable'])
        self.assertFalse(ev.evaluate('CCO',2)['retryable'])
        self.assertEqual(ev.evaluate('CCO',3)['status'], 'retry_exhausted')
        self.assertEqual(runner.budget.started, 4)
        success, _ = self.runner()
        ev = DualMoleculeEvaluator(BASE, success, property_fn=lambda s,t: record(s))
        ev.evaluate('OCC', 4)
        hit = ev.evaluate('CCO', 5)
        self.assertTrue(hit['cached'])
        self.assertEqual(hit['docking_calls_by_target'], {'EGFR':0,'HER2':0})
        self.assertEqual(success.budget.started, 2)

    def test_expired_deadline_never_starts_process(self):
        runner, fake = self.runner()
        result = runner.evaluate('CCO', 1, deadline=0)
        self.assertEqual(result['status'], 'conversion_time_limit')
        self.assertEqual(fake.commands, [])

    def test_batch_interface_preserves_both_raw_target_scores(self):
        runner, _ = self.runner()
        ev = DualMoleculeEvaluator(BASE, runner, property_fn=lambda s,t: record(s))
        indices, scores, smiles, calls = check_node_type(['CCO'], evaluator=ev)
        self.assertEqual(indices, [0])
        self.assertEqual(scores, [[-8,-10,.7,None,3.,None]])
        self.assertEqual(calls, 2)


class SearchTests(WorkspaceTest):
    @staticmethod
    def policy():
        class Model:
            def predict_on_batch(self, x):
                p = np.zeros((1,4,3))
                p[:,:,0] = 1
                p[:,0,0] = 0
                p[:,0,2] = 1
                return p
        return ModelPolicy(Model(), ['\n','&','C'], maxlen=4)

    def run_search(self, cfg, plan=None):
        runner, _ = self.runner(cfg, plan)
        evaluator = DualMoleculeEvaluator(cfg, runner, property_fn=lambda s,t: record(s))
        ctx = context(cfg)
        root = Node()
        summary = MCTS(self.policy(), evaluator, cfg, self.work/'search', root=root, context=ctx)
        return summary, ctx, root

    def test_terminal_path_closes_instead_of_1000_cache_repeats(self):
        summary, ctx, root = self.run_search(config())
        self.assertEqual(summary['attempts'], 2)
        self.assertEqual(summary['docking_started'], 2)
        self.assertEqual(summary['stop_reason'], 'search_space_exhausted')
        self.assertTrue(root.closed)
        self.assertEqual(len(ctx.archive.front[0]), 6)

    def test_partial_pair_never_enters_archive(self):
        summary, ctx, root = self.run_search(config(docking_budget=1))
        self.assertEqual(summary['stop_reason'], 'docking_budget')
        self.assertEqual(ctx.archive.hv(), 0)
        self.assertEqual(root.reward_sum, 0)
        self.assertEqual(ctx.cliff.memory, {})
        self.assertEqual(ctx.ier.history_pool, [])

    def test_full_pair_at_exact_budget_is_scored(self):
        summary, ctx, _ = self.run_search(config(docking_budget=2))
        self.assertEqual(summary['docking_started'], 2)
        self.assertEqual(summary['qualified_visits'], 1)
        self.assertGreater(ctx.archive.hv(), 0)

    def test_persistent_failure_stops_after_bounded_retries(self):
        summary, ctx, _ = self.run_search(config(), {'EGFR':['timeout']*4,'HER2':['timeout']*4})
        self.assertEqual(summary['docking_started'], 4)
        self.assertEqual(summary['stop_reason'], 'search_space_exhausted')
        self.assertFalse(ctx.archive.records)

    def test_closed_state_roundtrip(self):
        node = Node()
        node.closed = True
        self.assertTrue(Node.from_dict(node.to_dict()).closed)


class ReportingTests(WorkspaceTest):
    def manifest(self, cfg):
        runner, _ = self.runner(cfg)
        return dict(config=cfg, targets=runner.target_manifest(), algorithm_version=VERSION,
                    source_sha256={'code':'test'}, model_manifest={'model_sha256':'model','vocab_sha256':'vocab'},
                    evaluation_assets_sha256={'sa':'test'}, executable_sha256={'vina':'test','obabel':'test'},
                    versions={'test':'mock'})

    def test_identity_ignores_seeds_but_not_budget_target_or_model(self):
        manifest = self.manifest(config())
        signature = experiment_identity(manifest)[0]
        other = copy.deepcopy(manifest)
        other['config'].update(randomSeed=123, vina_seed=123)
        self.assertEqual(signature, experiment_identity(other)[0])
        for section, key, value in [('config','docking_budget',17),
                                    ('model_manifest','model_sha256','changed')]:
            other = copy.deepcopy(manifest)
            other[section][key] = value
            self.assertNotEqual(signature, experiment_identity(other)[0])
        other = copy.deepcopy(manifest)
        other['targets'][1]['receptor_sha256'] = 'different'
        self.assertNotEqual(signature, experiment_identity(other)[0])

    def test_raw_mean_ranking_keeps_both_target_columns(self):
        cfg = config()
        manifest = self.manifest(cfg)
        (self.work/'run_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        rows = [record('CCO',-12,-6),record('CCN',-8,-12),
                record('CCC',-15,None,status='dual_incomplete')]
        (self.work/'evaluations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        report = evaluate_run(self.work,top_ks=(1,2))
        top = report['top_k'][0]
        self.assertEqual((top['docking_mean'],top['docking_EGFR_mean'],top['docking_HER2_mean']),(-10,-8,-12))
        csv = (self.work/'top_1.csv').read_text(encoding='utf-8')
        self.assertIn('docking_EGFR,docking_HER2,mean_raw_docking',csv)
        self.assertIn('CCN',csv)
        good = copy.deepcopy(report)
        for r in good['top_k']:
            r['seed'] = 123
        self.assertEqual(aggregate_seed_results([report,good])[0]['complete_runs'],2)
        bad = copy.deepcopy(good)
        bad['experiment_signature'] = 'incompatible'
        with self.assertRaisesRegex(ValueError,'differs'):
            aggregate_seed_results([report,bad])

    def test_single_target_ok_record_is_rejected_in_postprocessing(self):
        r = record(raw_docking=[-8])
        selected, rejected = select_candidates([r], BASE, sa_fn=lambda _:3)
        self.assertEqual(selected, [])
        self.assertEqual(rejected['incomplete_or_mislabeled_target_pair'],1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
