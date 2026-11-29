import pandas as pd

# ===================== Paths =====================
BASE = r'\...\'

# AIEMG source data (2026.11 run)
aiemg_path = BASE + r'\2026.11_aiemg_combined_top384_sorted.csv'

# ChEMBL docking results (score column is 'egfr' in both files)
chembl_egfr_path = BASE + r'\EGFR_docked copy.csv'
chembl_her2_path = BASE + r'\HER2_docked copy.csv'

# ===================== Load =====================
aiemg = pd.read_csv(aiemg_path)
print(f'AIEMG molecules: {len(aiemg)}')

aiemg['source'] = 'AIEMG'


def build_ranking(chembl_path, aiemg_col, chembl_col, output_path, label):
    """Merge AIEMG + ChEMBL docking scores, sort ascending (most negative = best)."""
    chembl = pd.read_csv(chembl_path)
    print(f'ChEMBL molecules ({label}): {len(chembl)}')

    chembl = chembl.copy()
    chembl['source'] = 'ChEMBL'

    combined = pd.concat([
        aiemg[['smiles', aiemg_col, 'source']].rename(columns={aiemg_col: 'docking'}),
        chembl[['smiles', chembl_col, 'source']].rename(columns={chembl_col: 'docking'}),
    ], ignore_index=True)

    # Sort by docking (low to high -> best scores first)
    combined = combined.sort_values('docking', ascending=True).reset_index(drop=True)
    combined['rank'] = range(1, len(combined) + 1)

    combined.to_csv(output_path, index=False)

    # ----- Report -----
    aiemg_ranked = combined[combined['source'] == 'AIEMG'].copy()
    n_total = len(combined)
    print(f'\n{"=" * 60}')
    print(f'AIEMG Ranking Report (vs ChEMBL {label})')
    print(f'=' * 60)
    print(f'Total molecules:    {n_total}')
    print(f'AIEMG molecules:    {len(aiemg_ranked)}')
    print(f'ChEMBL molecules:   {n_total - len(aiemg_ranked)}')

    print(f'\nAIEMG Ranking Statistics:')
    print(f'  Best rank:  {aiemg_ranked["rank"].min()}')
    print(f'  Worst rank: {aiemg_ranked["rank"].max()}')
    print(f'  Median rank: {aiemg_ranked["rank"].median():.0f}')
    print(f'  Mean rank:   {aiemg_ranked["rank"].mean():.1f}')

    print(f'\nTop 20 AIEMG molecules:')
    top20 = aiemg_ranked.head(20)[['rank', 'docking', 'smiles']]
    for _, row in top20.iterrows():
        print(f'  Rank {row["rank"]:4d}: {row["docking"]:.2f} | {row["smiles"][:60]}...')

    # Percentile (0 = worst, 100 = best)
    aiemg_ranked['percentile'] = (1 - aiemg_ranked['rank'] / n_total) * 100
    print(f'\nPercentile distribution:')
    print(f'  Top 1%:  {(aiemg_ranked["percentile"] >= 99).sum()} molecules')
    print(f'  Top 5%:  {(aiemg_ranked["percentile"] >= 95).sum()} molecules')
    print(f'  Top 10%: {(aiemg_ranked["percentile"] >= 90).sum()} molecules')
    print(f'  Top 25%: {(aiemg_ranked["percentile"] >= 75).sum()} molecules')
    print(f'  Top 50%: {(aiemg_ranked["percentile"] >= 50).sum()} molecules')

    print(f'\nSaved to: {output_path}\n')
    return combined


# ===================== EGFR =====================
build_ranking(
    chembl_egfr_path,
    aiemg_col='egfr',
    chembl_col='egfr',
    output_path=BASE + r'\aiemg_vs_chembl_ranked.csv',
    label='EGFR',
)

# ===================== HER2 =====================
build_ranking(
    chembl_her2_path,
    aiemg_col='her2',
    chembl_col='egfr',
    output_path=BASE + r'\aiemg_vs_chembl_her2_ranked.csv',
    label='HER2',
)
