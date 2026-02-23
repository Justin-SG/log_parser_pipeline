#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import csv
import sys

# --------- Edit these constants ----------
INPUT_DIR = Path("TODO/master/datasets/full")
PATTERN = "*_balanced_pairs_sampled.csv"
OUTPUT_FILE = Path("TODO/master/datasets/full/master_dataset.csv")
RANDOM_SEED = 42
# ----------------------------------------

def main():
    files = sorted(INPUT_DIR.rglob(PATTERN))
    if not files:
        print(f"[ERROR] No files matching {PATTERN} under {INPUT_DIR}", file=sys.stderr)
        return

    dfs = []
    for idx, f in enumerate(files):
        print(f"Reading {idx}/{len(files)}: {f}")
        try:
            df = pd.read_csv(f, dtype=object, keep_default_na=False)
        except Exception as e:
            print(f"[WARN] Skipping {f} ({e})")
            continue
        df["Dataset"] = f.parent.name
        dfs.append(df)

    if not dfs:
        print("[ERROR] No readable CSVs found.", file=sys.stderr)
        return

    combined = pd.concat(dfs, ignore_index=True, sort=False)
    combined = combined.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    combined.to_csv(OUTPUT_FILE, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    print(f"[OK] Wrote {len(combined)} rows to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
