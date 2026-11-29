"""Isolated external processes, explicit mode-1 parsing and one global budget."""
import math
from pathlib import Path
import shutil
import subprocess
import time
import uuid


def parse_vina_score(text):
    # Read only mode 1, independently of number of modes or trailing log lines.
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0] == '1':
            try:
                score, rmsd1, rmsd2 = map(float, fields[1:4])
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in (score, rmsd1, rmsd2)):
                raise ValueError('Non-finite mode-1 result')
            return score
    raise ValueError('Vina log has no parseable mode-1 result')


def validate_pocket(path):
    values = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.split('#', 1)[0].strip()
        if '=' not in line:
            continue
        key, value = [s.strip() for s in line.split('=', 1)]
        if key in values:
            raise ValueError('Duplicate Vina config key: ' + key)
        values[key] = value
    required = ['center_' + a for a in 'xyz'] + ['size_' + a for a in 'xyz']
    for key in required:
        if key not in values or not math.isfinite(float(values[key])):
            raise ValueError('Missing/non-finite pocket parameter: ' + key)
        if key.startswith('size_') and float(values[key]) <= 0:
            raise ValueError('Nonpositive pocket dimension: ' + key)
    return values


class DockingBudget:
    def __init__(self, limit):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError('docking_budget must be a positive integer')
        self.limit, self.started, self.successful, self.failed, self.launch_failures = limit, 0, 0, 0, 0

    @property
    def remaining(self):
        return self.limit - self.started

    def to_dict(self):
        return dict(limit=self.limit, started=self.started, successful=self.successful,
                    failed=self.failed, launch_failures=self.launch_failures)

    @classmethod
    def from_dict(cls, state):
        obj = cls(state['limit'])
        for key in ('started', 'successful', 'failed', 'launch_failures'):
            setattr(obj, key, int(state[key]))
        if obj.remaining < 0 or obj.started != obj.successful + obj.failed:
            raise ValueError('Inconsistent docking budget checkpoint')
        return obj


def executable(name, project_root):
    candidate = Path(name)
    if not candidate.is_absolute() and (Path(project_root) / candidate).is_file():
        candidate = Path(project_root) / candidate
    found = str(candidate.resolve()) if candidate.is_file() else shutil.which(name)
    if not found:
        raise FileNotFoundError('Executable unavailable in this environment: ' + name)
    return found


class DockingRunner:
    def __init__(self, config, data_dir, run_dir, budget, popen=None, resolve_tools=True):
        self.config, self.budget = dict(config), budget
        self.popen = popen or subprocess.Popen
        self.run_dir = Path(run_dir).resolve()
        root = Path(__file__).resolve().parents[1]
        self.vina = config.get('vina_executable', 'vina')
        self.obabel = config.get('obabel_executable', 'obabel')
        if resolve_tools:
            self.vina, self.obabel = executable(self.vina, root), executable(self.obabel, root)
        input_dir = Path(data_dir) / 'input'
        name = config.get('proteinName', 'receptor')
        self.receptor = (input_dir / (name + '.pdbqt')).resolve()
        self.pocket = (input_dir / (name + '_vina_config.txt')).resolve()
        if not self.receptor.is_file() or self.receptor.stat().st_size == 0:
            raise FileNotFoundError('Missing/empty receptor: ' + str(self.receptor))
        self.pocket_values = validate_pocket(self.pocket)

    def _process(self, command, directory, log_path, timeout, is_docking=False):
        if timeout <= 0:
            return 'time_limit', None
        if is_docking and self.budget.remaining <= 0:
            return 'budget_exhausted', None
        with open(str(log_path), 'w', encoding='utf-8') as output:
            try:
                process = self.popen(command, cwd=str(directory), stdout=output,
                                     stderr=subprocess.STDOUT, shell=False)
            except OSError as exc:
                if is_docking:
                    self.budget.launch_failures += 1
                return 'launch_error', str(exc)
            # Popen returned: an actual Vina process started. A timeout counts.
            if is_docking:
                self.budget.started += 1
            try:
                process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                return 'timeout', None
        if process.returncode != 0:
            return 'process_error', process.returncode
        return 'ok', None

    def evaluate(self, smiles, molecule_id, deadline=None):
        if self.budget.remaining <= 0:
            return dict(status='budget_exhausted', raw_docking=None)
        directory = self.run_dir / 'docking' / ('m{:08d}_{}'.format(molecule_id, uuid.uuid4().hex[:10]))
        directory.mkdir(parents=True, exist_ok=False)
        smi, ligand = directory / 'ligand.smi', directory / 'ligand.pdbqt'
        smi.write_text(smiles + '\n', encoding='utf-8')
        def timeout(key, default):
            value = float(self.config.get(key, default))
            return min(value, deadline - time.monotonic()) if deadline is not None else value
        # Preserve the old protonation arguments; optional explicit pH is logged
        # as a protocol change rather than silently imposed by this repair.
        conversion = [self.obabel, str(smi), '-O', str(ligand), '--gen3D', '-p']
        if self.config.get('protonation_ph') is not None:
            conversion.append(str(self.config['protonation_ph']))
        status, detail = self._process(conversion, directory, directory / 'conversion.log',
                                       timeout('cvt_timeout_sec', 300))
        if status != 'ok' or not ligand.is_file() or ligand.stat().st_size == 0:
            return dict(status='conversion_' + (status if status != 'ok' else 'empty_output'),
                        error=detail, raw_docking=None, docking_directory=str(directory))
        command = [self.vina, '--config', str(self.pocket), '--receptor', str(self.receptor),
                   '--ligand', str(ligand), '--out', str(directory / 'poses.pdbqt'),
                   '--num_modes', str(self.config.get('vina_num_modes', 9)),
                   '--exhaustiveness', str(self.config.get('vina_exhaustiveness', 8)),
                   '--seed', str(self.config.get('vina_seed', 42)),
                   '--cpu', str(self.config.get('vina_cpu', 1))]
        before = self.budget.started
        status, detail = self._process(command, directory, directory / 'vina.log',
                                       timeout('docking_timeout_sec', 600), is_docking=True)
        started = self.budget.started - before
        raw = None
        if status == 'ok':
            try:
                raw = parse_vina_score((directory / 'vina.log').read_text(encoding='utf-8', errors='replace'))
            except ValueError as exc:
                status, detail = 'parse_error', str(exc)
        if started:
            if status == 'ok':
                self.budget.successful += 1
            else:
                self.budget.failed += 1
        return dict(status=status, error=detail, raw_docking=[raw] if raw is not None else None,
                    docking_directory=str(directory), docking_calls=started)
