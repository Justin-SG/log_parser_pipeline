
import argparse
import random
import pickle
import pandas as pd
import torch
import sys
from pathlib import Path
from tqdm import tqdm
from typing import Dict

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from LogGrouper.pair_models.helper import build_vocab_map, PADDING_IDX, GAP_IDX, UNK_IDX
from LogGrouper.preprocess import normalize_line
from LogGrouper.pair_models.pair_lstm_final_classifier import align_logs, extract_global_features

def encode_chars(text: str, vocab: Dict[str,int]) -> list:
    return [vocab.get(ch, UNK_IDX) for ch in text]

def process_row(row, vocab):
    txt_a = normalize_line(str(row.Content_a))
    txt_b = normalize_line(str(row.Content_b))
    label = int(row.Label)
    
    tokens_a = encode_chars(txt_a, vocab)
    tokens_b = encode_chars(txt_b, vocab)
    
    aligned_a, aligned_b = align_logs(tokens_a, tokens_b, GAP_IDX)
    feats = extract_global_features(txt_a, txt_b, aligned_a, aligned_b)
    
    return {
        "input_ids_a": torch.tensor(aligned_a, dtype=torch.long),
        "input_ids_b": torch.tensor(aligned_b, dtype=torch.long),
        "global_features": torch.tensor(feats, dtype=torch.float32),
        "labels": torch.tensor(label, dtype=torch.float32),
        "Dataset": row.get("Dataset", "Unknown"),
        "Split": "all", # No longer pre-splitting; train_aligned_final.py handles LODO split
        "content_a": txt_a,
        "content_b": txt_b
    }

def main():
    parser = argparse.ArgumentParser(description="Preprocess Full Grid Search Data (No Split)")
    parser.add_argument("--data-csv", type=str, default="datasets/full/master_dataset_grid_search.csv", help="Input CSV")
    parser.add_argument("--out-file", type=str, default="datasets/full/preprocessed_grid_full.pkl", help="Output PKL")
    parser.add_argument("--csv-sep", type=str, default=",")
    args = parser.parse_args()

    data_path = Path(args.data_csv)
    if not data_path.exists():
        raise FileNotFoundError(f"CSV not found: {data_path}")

    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path, sep=args.csv_sep, quotechar='"', escapechar="\\")
    
    # Just process everything. No strict template split needed here as Train/Val are distinct datasets.
    # No balancing here either; let training script handle per-fold balancing.
    
    print(f"Processing {len(df)} rows...")
    vocab = build_vocab_map()
    processed_data = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        processed_data.append(process_row(row, vocab))
        
    print(f"Saving to {args.out_file}...")
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_path, "wb") as f:
        pickle.dump(processed_data, f)
        
    print("Done.")

if __name__ == "__main__":
    main()
