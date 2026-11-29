"""
计算SOTA-ChemTS下所有种子的top N分子统计数据，并汇总到CSV文件
"""
import csv
import os
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
import numpy as np

# 输入目录和输出文件
input_dir = r'E:\MCTS\2026.7.10修改意见版本\SOTA - 副本\ChemTS'
output_csv = r'E:\MCTS\2026.7.10修改意见版本\SOTA - 副本\ChemTS\summary_stats.csv'

def calc_internal_diversity(smiles_list):
    """计算内部多样性 (平均 pairwise Tanimoto distance)"""
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            fps.append(fp)
    
    if len(fps) < 2:
        return 0.0
    
    n = len(fps)
    distances = []
    for i in range(n):
        for j in range(i + 1, n):
            d = 1 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
            distances.append(d)
    
    return np.mean(distances)

def calc_scaffold_diversity(smiles_list):
    """计算骨架多样性 (Bemis-Murcko 骨架计数)"""
    scaffolds = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            scaffolds.add(scaffold)
    
    unique_scaffolds = len(scaffolds)
    total_molecules = len(smiles_list)
    coverage = unique_scaffolds / total_molecules if total_molecules > 0 else 0.0
    
    return unique_scaffolds, coverage

def calc_stats_for_file(filepath, top_n_list=[48, 96, 384]):
    """计算单个文件的统计数据"""
    results = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    max_available = len(rows)
    
    for top_n in top_n_list:
        if top_n > max_available:
            continue
            
        subset = rows[:top_n]
        
        # 提取数值
        docking_scores = []
        qeds = []
        sa_scores = []
        for r in subset:
            try:
                if r.get('Dock', ''):
                    docking_scores.append(float(r['Dock']))
                if r.get('QED', ''):
                    qeds.append(float(r['QED']))
                if r.get('SA', ''):
                    sa_scores.append(float(r['SA']))
            except (ValueError, KeyError):
                pass
        smiles_list = [r['SMILES'] for r in subset]
        
        # 计算统计值
        avg_docking = np.mean(docking_scores) if docking_scores else 0.0
        avg_qed = np.mean(qeds) if qeds else 0.0
        avg_sa = np.mean(sa_scores) if sa_scores else 0.0
        diversity = calc_internal_diversity(smiles_list)
        unique_scaffolds, scaffold_coverage = calc_scaffold_diversity(smiles_list)
        
        results.append({
            'top_n': top_n,
            'avg_docking': avg_docking,
            'avg_qed': avg_qed,
            'avg_sa': avg_sa,
            'internal_diversity': diversity,
            'scaffold_count': unique_scaffolds,
            'scaffold_coverage': scaffold_coverage
        })
    
    return results

# 获取所有sorted_by_docking.csv文件
files = []
for f in os.listdir(input_dir):
    if f.endswith('_sorted_by_docking.csv'):
        files.append(os.path.join(input_dir, f))

files.sort()

# 计算每个文件的统计
all_results = []
for filepath in files:
    filename = os.path.basename(filepath)
    seed_name = filename.replace('_sorted_by_docking.csv', '')
    print(f"处理: {seed_name}")
    
    stats = calc_stats_for_file(filepath)
    
    for s in stats:
        all_results.append({
            'seed': seed_name,
            'top_n': s['top_n'],
            'avg_docking': s['avg_docking'],
            'avg_qed': s['avg_qed'],
            'avg_sa': s['avg_sa'],
            'internal_diversity': s['internal_diversity'],
            'scaffold_count': s['scaffold_count'],
            'scaffold_coverage': s['scaffold_coverage']
        })

# 写入CSV文件
fieldnames = ['seed', 'top_n', 'avg_docking', 'avg_qed', 'avg_sa', 
             'internal_diversity', 'scaffold_count', 'scaffold_coverage']

with open(output_csv, 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_results)

print(f"\n结果已保存到: {output_csv}")

# 计算每个top_n的总体平均值和均方误差
print(f"\n{'='*60}")
print("各Top-N的汇总统计 (平均值 ± 均方误差):")
print(f"{'='*60}")

for top_n in [48, 96, 384]:
    subset = [r for r in all_results if r['top_n'] == top_n]
    if not subset:
        continue
        
    print(f"\nTop {top_n}:")
    for metric in ['avg_docking', 'avg_qed', 'avg_sa', 'internal_diversity', 'scaffold_count', 'scaffold_coverage']:
        values = [r[metric] for r in subset]
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"  {metric}: {mean_val:.4f} ± {std_val:.4f}")
