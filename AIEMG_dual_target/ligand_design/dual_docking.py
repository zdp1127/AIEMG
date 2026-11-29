"""One ligand preparation, two isolated target evaluations, one total Vina budget."""
from pathlib import Path
import subprocess
import time
import uuid

from .docking import DockingRunner, DockingBudget, executable, validate_pocket, parse_vina_score
from .dual_protocol import TARGET_ORDER, validate_targets
from .make_smile import sha256


class DualDockingRunner(DockingRunner):
    def __init__(self, config, data_dir, run_dir, budget, popen=None, resolve_tools=True):
        validate_targets(config)
        self.config, self.budget = dict(config), budget
        self.popen = popen or subprocess.Popen
        self.run_dir = Path(run_dir).resolve()
        root = Path(__file__).resolve().parents[1]
        self.vina, self.obabel = config.get('vina_executable', 'vina'), config.get('obabel_executable', 'obabel')
        if resolve_tools:
            self.vina, self.obabel = executable(self.vina, root), executable(self.obabel, root)
        self.targets = []
        for target in config['targets']:
            row = dict(target)
            for key in ('receptor_file', 'pocket_file'):
                path = Path(row[key])
                path = path if path.is_absolute() else Path(data_dir) / 'input' / path
                path = path.resolve()
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError('Missing/empty target input: ' + str(path))
                row[key] = path
            row['pocket_values'] = validate_pocket(row['pocket_file'])
            self.targets.append(row)
        limit = config.get('docking_budget_per_target') or budget.limit
        self.target_budgets = {name: DockingBudget(limit) for name in TARGET_ORDER}
        # Retain successful target scores and prepared geometry after a partial failure.
        # Cache lifetime is exactly one run with immutable config/target inputs.
        self.partial_cache = {}

    def target_manifest(self):
        return [dict(name=t['name'], pdb_id=t['pdb_id'],
                     receptor_path=str(t['receptor_file']), pocket_path=str(t['pocket_file']),
                     receptor_sha256=sha256(t['receptor_file']),
                     pocket_sha256=sha256(t['pocket_file']), pocket=t['pocket_values'])
                for t in self.targets]

    @property
    def exhausted(self):
        if self.budget.remaining <= 0:
            return True
        if all(b.remaining > 0 for b in self.target_budgets.values()):
            return False
        # A cached success at an exhausted target may still permit completion
        # of the other target after a launch failure (which consumed no call).
        for state in self.partial_cache.values():
            missing = [name for name in TARGET_ORDER if name not in state['scores']]
            if missing and all(self.target_budgets[name].remaining > 0 for name in missing):
                return False
        return True

    def evaluate(self, smiles, molecule_id, deadline=None):
        state = self.partial_cache.setdefault(smiles, dict(scores={}, sources={}, ligand=None))
        calls = {name: 0 for name in TARGET_ORDER}
        target_results = {}

        def result(status, **extra):
            values = [state['scores'].get(name) for name in TARGET_ORDER]
            complete = all(v is not None for v in values)
            return dict(status=status, target_order=list(TARGET_ORDER),
                        raw_docking=values, raw_docking_by_target=dict(zip(TARGET_ORDER, values)),
                        mean_raw_docking=sum(values) / 2 if complete else None,
                        docking_calls=sum(calls.values()), docking_calls_by_target=dict(calls),
                        target_results=dict(target_results), **extra)

        if len(state['scores']) == 2:
            target_results.update({name: dict(state['sources'][name], cached=True, docking_calls=0)
                                   for name in TARGET_ORDER})
            return result('ok', dual_cache_hit=True)
        if self.budget.remaining <= 0:
            return result('budget_exhausted')
        if any(self.target_budgets[name].remaining <= 0
               for name in TARGET_ORDER if name not in state['scores']):
            return result('target_budget_exhausted')
        directory = self.run_dir / 'docking' / ('m{:08d}_{}'.format(molecule_id, uuid.uuid4().hex[:10]))
        directory.mkdir(parents=True, exist_ok=False)

        def timeout(key, default):
            value = float(self.config.get(key, default))
            return min(value, deadline - time.monotonic()) if deadline is not None else value

        if state['ligand'] is None:
            smi, ligand = directory / 'ligand.smi', directory / 'ligand.pdbqt'
            smi.write_text(smiles + '\n', encoding='utf-8')
            command = [self.obabel, str(smi), '-O', str(ligand), '--gen3D', '-p']
            if self.config.get('protonation_ph') is not None:
                command.append(str(self.config['protonation_ph']))
            status, detail = self._process(command, directory, directory / 'conversion.log',
                                           timeout('cvt_timeout_sec', 300))
            if status != 'ok' or not ligand.is_file() or not ligand.stat().st_size:
                return result('conversion_' + (status if status != 'ok' else 'empty_output'),
                              error=detail, docking_directory=str(directory))
            state['ligand'] = str(ligand)
        ligand = state['ligand']
        for target in self.targets:
            name = target['name']
            if name in state['scores']:
                target_results[name] = dict(state['sources'][name], cached=True, docking_calls=0)
                continue
            per_target = self.target_budgets[name]
            if self.budget.remaining <= 0 or per_target.remaining <= 0:
                target_results[name] = dict(status='budget_exhausted', docking_calls=0)
                continue
            log = directory / (name + '_vina.log')
            command = [self.vina, '--config', str(target['pocket_file']),
                       '--receptor', str(target['receptor_file']), '--ligand', ligand,
                       '--out', str(directory / (name + '_poses.pdbqt')),
                       '--num_modes', str(self.config.get('vina_num_modes', 9)),
                       '--exhaustiveness', str(self.config.get('vina_exhaustiveness', 8)),
                       '--seed', str(self.config.get('vina_seed', 42)),
                       '--cpu', str(self.config.get('vina_cpu', 1))]
            before, launches = self.budget.started, self.budget.launch_failures
            status, detail = self._process(command, directory, log,
                                           timeout('docking_timeout_sec', 600), is_docking=True)
            started = self.budget.started - before
            calls[name] = started
            per_target.started += started
            per_target.launch_failures += self.budget.launch_failures - launches
            raw = None
            if status == 'ok':
                try:
                    raw = parse_vina_score(log.read_text(encoding='utf-8', errors='replace'))
                except ValueError as exc:
                    status, detail = 'parse_error', str(exc)
            if started:
                if status == 'ok':
                    self.budget.successful += 1
                    per_target.successful += 1
                else:
                    self.budget.failed += 1
                    per_target.failed += 1
            target_results[name] = dict(status=status, raw_docking=raw, error=detail,
                docking_calls=started, cached=False, log_path=str(log), source_molecule_id=molecule_id)
            if status == 'ok':
                state['scores'][name] = raw
                state['sources'][name] = dict(target_results[name])
        return result('ok' if len(state['scores']) == 2 else 'dual_incomplete',
                      docking_directory=str(directory))
