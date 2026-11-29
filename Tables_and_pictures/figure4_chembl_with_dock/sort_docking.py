import pandas as pd
import os

folder = r'\...\'

files = ['EGFR_docked copy.csv', 'HER2_docked copy.csv']

for f in files:
    path = os.path.join(folder, f)
    df = pd.read_csv(path)
    print(f'{f}: {len(df)} rows, docking range: {df["docking"].min():.2f} ~ {df["docking"].max():.2f}')
    
    # Sort by docking (low to high)
    df_sorted = df.sort_values('docking', ascending=True)
    
    # Save with same name (overwrite)
    df_sorted.to_csv(path, index=False)
    print(f'  -> Sorted and saved')

print('\nDone!')
