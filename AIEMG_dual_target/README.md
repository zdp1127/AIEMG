# AIEMG for dual target：EGFR / HER2

## 1. ligand and pocket
| target | PDB ID | protein | pocket center（Å） | box（Å） |
|---|---|---|---|---|
| EGFR | 1M17 | template_for_data/input/EGFR.pdbqt | 21.857, 0.260, 52.761 | 25×25×25 |
| HER2 | 3PP0 | template_for_data/input/HER2_3PP0.pdbqt | 17.146, 16.815, 26.330 | 25×25×25 |

## 2. budget and failure handling
- docking_budget：The actual activation threshold for the two targets combined.
- docking_budget_per_target：Optional upper limit for each target, default null. The combined limit always takes effect.
- IER calculation, IER/ACS, Pareto addition, cliff memory update, and final candidate selection are only allowed if both targets are successful.

## 3. running
Navigate to this folder whilst in the complete original experimental environment. Dependencies include NumPy, RDKit, networkx, TensorFlow/Keras, pygmo, joblib/scikit-learn, h5py, as well as Vina and Open Babel in the PATH.

~~~powershell
python validate_environment.py --model-smoke --report environment_report.json
python -m unittest discover -s tests -v
~~~

Low-budget configuration: a maximum of 4 Vina launches in total:
~~~powershell
python run_dual.py --config template_for_data/input/python_config.smoke.json
~~~

Official configuration:
~~~powershell
python run_dual.py --config template_for_data/input/python_config.seed42.json
python run_dual.py --config template_for_data/input/python_config.seed123.json
python run_dual.py --config template_for_data/input/python_config.seed333.json
python run_dual.py --config template_for_data/input/python_config.seed999.json
~~~


## 4. Output and Summary

The results are output to the ‘/runs’ folder


| File | Content |
|---|---|
| run_manifest.json | Configuration, model/source/evaluation resource/program/hash of two targets and pockets |
| evaluations.jsonl | Each attempt, raw scores, mean score, six-dimensional target, IER/ACR/ACS, cache/fail status, docking calls |
| summary.json | Stop reason, total budget count, separate EGFR/HER2 count, archive status |
| pareto.json | Six-dimensional archive of frozen target snapshots. |
| top_48.csv / top_96.csv / top_384.csv | Sorted by raw score, including mean score, QED, SA, etc. for each molecule. |
| benchmark.json | EGFR/HER2, mean score, property metrics, complete top-K status, experiment identity |


Cross-seed summary:

~~~powershell
python -m analyze.evaluate_benchmarks runs/RUN42 runs/RUN123 runs/RUN333 runs/RUN999 --summary runs/seed_summary.json
~~~

