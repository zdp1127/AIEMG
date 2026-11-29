# AIEMG for single target：EGFR

## 1. ligand and pocket
| target | PDB ID | protein | pocket center（Å） | box（Å） |
|---|---|---|---|---|
| EGFR | 1M17 | template_for_data/input/EGFR.pdbqt | 21.857, 0.260, 52.761 | 25×25×25 |


## 2. check environment
~~~powershell
python validate_environment.py --model-smoke --report environment_report.json
python -m unittest discover -s tests -p "test_*.py" -v
~~~


## 3.running

Low-budget configuration: a maximum of 3 Vina launches in total:
~~~powershell
python -m ligand_design.mcts_ligand --config template_for_data/input/python_config.smoke.json
~~~


Official configuration:
~~~powershell
python -m ligand_design.mcts_ligand --config template_for_data/input/python_config_seed42.json
python -m ligand_design.mcts_ligand --config template_for_data/input/python_config_seed123.json
python -m ligand_design.mcts_ligand --config template_for_data/input/python_config_seed333.json
python -m ligand_design.mcts_ligand --config template_for_data/input/python_config_seed999.json
~~~



## 4. Output and Summary

The results are output to the ‘/runs’ folder

| File | Content |
|---|---|
| evaluations.jsonl | Each attempt, raw scores, mean score, five-dimensional target, IER/ACR/ACS, cache/fail status, docking calls |
| summary.json | Stop reason, total budget count, separate EGFR count, archive status |
| pareto.json | Five-dimensional archive of frozen target snapshots. |
| top_48.csv / top_96.csv / top_384.csv | Sorted by raw score, including mean score, QED, SA, etc. for each molecule. |
| benchmark.json | EGFR,  property metrics, complete top-K status, experiment identity |


## training

In this instance, the generator will not be retrained or replaced. Should retraining be required:

~~~powershell
python train_RNN/train_RNN.py --output-dir model_training_new
~~~
