from pathlib import Path
import argparse
import math
import warnings
import joblib
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Docking_Score_top_filtered"
MODEL_PATHS = [
    ROOT.parent / "ligand_design" / "etoxpred_best_model.joblib",
    ROOT / "etoxpred_best_model.joblib",
]
MODEL_PATH = next((p for p in MODEL_PATHS if p.exists()), None)
if MODEL_PATH is None:
    raise FileNotFoundError("Cannot find ligand_design/etoxpred_best_model.joblib")

warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
model = joblib.load(MODEL_PATH)
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

parser = argparse.ArgumentParser()
parser.add_argument("--sources", nargs="+", help="Source folder names to process")
args = parser.parse_args()
runs = {}
if args.sources:
    for source_name in args.sources:
        case, seed = source_name.rsplit("_seed", 1)
        runs.setdefault(case, []).append(int(seed))
else:
    runs = {case: [42, 123, 333, 999] for case in
            ["present_-ACS", "present_-IER", "present_-SA", "present_-毒性"]}
summary = []

for case, seeds in runs.items():
    for seed in seeds:
        source_name = f"{case}_seed{seed}"
        source = ROOT / source_name / "results.csv"
        data = pd.read_csv(source)
        required = {"SMILES", "Docking_Score", "QED", "SA_Score"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{source}: missing columns {sorted(missing)}")

        invalid = duplicate = sa_fail = tox_fail = ring_fail = numeric_fail = 0
        rows = []
        seen = set()
        for record in data.to_dict("records"):
            raw = record.get("SMILES")
            mol = Chem.MolFromSmiles(str(raw)) if pd.notna(raw) else None
            if mol is None:
                invalid += 1
                continue
            smiles = Chem.MolToSmiles(mol, canonical=True)
            try:
                docking = float(record["Docking_Score"])
                qed = float(record["QED"])
                sa = float(record["SA_Score"])
            except (TypeError, ValueError):
                numeric_fail += 1
                continue
            if not all(math.isfinite(value) for value in (docking, qed, sa)):
                numeric_fail += 1
                continue
            if smiles in seen:
                duplicate += 1
                continue
            seen.add(smiles)
            if sa > 6:
                sa_fail += 1
                continue
            if any(len(ring) > 8 for ring in mol.GetRingInfo().AtomRings()):
                ring_fail += 1
                continue
            fp = generator.GetFingerprint(mol)
            tox = float(model.predict_proba([fp])[0][1])
            if tox > 0.7:
                tox_fail += 1
                continue
            rows.append({
                "SMILES": smiles,
                "Docking_Score": docking,
                "QED": qed,
                "SA_Score": sa,
                "Predicted_Toxicity": tox,
            })

        filtered = pd.DataFrame(rows, columns=["SMILES", "Docking_Score", "QED", "SA_Score", "Predicted_Toxicity"])
        filtered = filtered.sort_values("Docking_Score", ascending=True, kind="stable").reset_index(drop=True)
        top = filtered.head(384).copy()
        top.insert(0, "Source", source_name)
        top.insert(1, "Rank", range(1, len(top) + 1))
        out_file = OUT / f"{source_name}_top384_filtered.csv"
        OUT.mkdir(parents=True, exist_ok=True)
        top.to_csv(out_file, index=False, encoding="utf-8-sig", float_format="%.6f")
        summary.append({
            "Source": source_name,
            "Input_Count": len(data),
            "Invalid_Removed": invalid,
            "Numeric_Invalid_Removed": numeric_fail,
            "SA_Above_6_Removed": sa_fail,
            "Toxicity_Above_0.7_Removed": tox_fail,
            "Ring_Above_8_Removed": ring_fail,
            "Duplicate_Removed": duplicate,
            "Filtered_Unique_Count": len(filtered),
            "Output_Top384_Count": len(top),
            "Min_Docking_Score": top["Docking_Score"].min() if len(top) else None,
            "Max_Docking_Score": top["Docking_Score"].max() if len(top) else None,
        })

summary_path = OUT / "filter_summary.csv"
updated_summary = pd.DataFrame(summary)
if summary_path.exists():
    previous = pd.read_csv(summary_path)
    previous = previous[~previous["Source"].isin(updated_summary["Source"])]
    updated_summary = pd.concat([previous, updated_summary], ignore_index=True)
updated_summary.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.6f")
print(f"Output: {OUT}")
print(pd.DataFrame(summary).to_string(index=False))
