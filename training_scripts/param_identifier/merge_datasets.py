import os
import glob
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = BASE_DIR
INPUT_DIR = os.path.join(ROOT, '..', '..', 'datasets', 'param_identifier')
OUTPUT_FILE = os.path.join(INPUT_DIR, 'master_dataset.csv')

def main():
    print(f"Looking for CSV files in: {INPUT_DIR}")
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))
    
    # Filter out the master_dataset.csv if it already exists to avoid recursive adding
    files = [f for f in files if os.path.basename(f) != 'master_dataset.csv']
    
    if not files:
        print("No CSV files found to merge.")
        return

    all_dfs = []
    
    for file_path in files:
        filename = os.path.basename(file_path)
        dataset_name = os.path.splitext(filename)[0]
        
        print(f"Reading {filename}...")
        try:
            df = pd.read_csv(file_path)
            # Add the Dataset column
            df['Dataset'] = dataset_name
            all_dfs.append(df)
        except Exception as e:
            print(f"  Error reading {filename}: {e}")

    if not all_dfs:
        print("No valid data found.")
        return

    print("Merging datasets...")
    master_df = pd.concat(all_dfs, ignore_index=True)
    
    # Reorder columns to put Dataset first or last? User didn't specify, but first is often good for visibility.
    # Current cols: LineId, Content, EventId, EventTemplate, Dataset
    # Let's make it: Dataset, LineId, Content, EventId, EventTemplate
    cols = ['Dataset'] + [c for c in master_df.columns if c != 'Dataset']
    master_df = master_df[cols]
    
    print(f"Saving to {OUTPUT_FILE}...")
    master_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    print(f"Done. Total rows: {len(master_df)}")

if __name__ == '__main__':
    main()
