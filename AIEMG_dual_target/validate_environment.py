"""Read-only dual-target environment/model/input validation; never starts docking."""
import argparse
import importlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent


def inspect(config_path, model_smoke=False):
    from ligand_design.mcts_ligand import validate_config
    from ligand_design.docking import DockingBudget
    from ligand_design.dual_docking import DualDockingRunner
    from ligand_design.load_model import validate_package, load_complete
    config = validate_config(json.loads(Path(config_path).read_text(encoding='utf-8-sig')))
    report = dict(python=platform.python_version(), executable=sys.executable,
                  ready=True, packages={}, actual_docking_calls=0)
    for name in ('numpy', 'rdkit', 'networkx', 'tensorflow', 'keras', 'pygmo',
                 'joblib', 'sklearn', 'h5py'):
        try:
            module = importlib.import_module(name)
            if name == 'rdkit':
                importlib.import_module('rdkit.Chem')
                importlib.import_module('rdkit.Chem.AllChem')
            report['packages'][name] = dict(available=True, version=getattr(module, '__version__', None))
        except Exception as exc:
            report['packages'][name] = dict(available=False, error=str(exc))
            report['ready'] = False
    try:
        tokens, meta, _ = validate_package(ROOT / config['whereisRNNmodelDir'], config['rnnModelFile'])
        report['model_package'] = dict(valid=True, tokens=len(tokens), maxlen=meta['maxlen'])
    except Exception as exc:
        report['model_package'] = dict(valid=False, error=str(exc))
        report['ready'] = False
    try:
        runner = DualDockingRunner(config, ROOT / 'template_for_data', ROOT / 'runs/environment_check',
                                   DockingBudget(config['docking_budget']), resolve_tools=False)
        report['targets'] = runner.target_manifest()
    except Exception as exc:
        report['targets'] = dict(error=str(exc))
        report['ready'] = False
    from ligand_design.docking import executable
    for key in ('vina_executable', 'obabel_executable'):
        try:
            report[key] = executable(config[key], ROOT)
        except Exception as exc:
            report[key] = dict(error=str(exc))
            report['ready'] = False
    if model_smoke:
        try:
            import numpy as np
            model, tokens, meta = load_complete(ROOT / config['whereisRNNmodelDir'], config['rnnModelFile'])
            x = np.zeros((1, meta['maxlen']), dtype=np.int32)
            x[0, 0] = 1
            p = model.predict_on_batch(x)
            if p.shape != (1, meta['maxlen'], len(tokens)) or not np.all(np.isfinite(p)):
                raise ValueError('Invalid generator prediction')
            report['model_smoke'] = dict(passed=True, shape=list(p.shape))
        except Exception as exc:
            report['model_smoke'] = dict(passed=False, error=str(exc))
            report['ready'] = False
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT/'template_for_data/input/python_config.json'))
    parser.add_argument('--model-smoke', action='store_true')
    parser.add_argument('--report')
    args = parser.parse_args()
    report = inspect(args.config, args.model_smoke)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report:
        Path(args.report).write_text(text, encoding='utf-8')
    print(text)
    return 0 if report['ready'] else 1


if __name__ == '__main__':
    sys.exit(main())
