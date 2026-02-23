from __future__ import annotations

import argparse
import os
import json
import random
import time
import difflib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
from tqdm import tqdm
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

# Import the model and helpers
from LogGrouper.pair_models.pair_lstm_final_classifier import AlignedLogLSTM, extract_global_features
from LogGrouper.pair_models.helper import build_vocab_map, PADDING_IDX, UNK_IDX, GAP_IDX
from LogGrouper.preprocess import normalize_line

"""============== DEFAULTS (overridable via CLI) =============="""
DATA_CSV_PATH = Path("datasets/full/master_dataset_grid_search.csv")
DATA_CSV_SEP = ","
CV_COLUMN = "Dataset"
OUT_DIR = Path("results/experiments_aligned")
GRAD_CLIP_NORM = 1.0 # Kept for back-compat fallback, but overridden by args
THRESHOLD_STEPS = 20
"""============== END DEFAULTS ==============================="""

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="LODO training/eval for Aligned LSTM Final Classifier"
    )
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--hidden-size", type=int, default=32)
    # Note: AlignedLogLSTM is hardcoded bidirectional in the model definition currently
    
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10) # Reduced default since full alignment is slower
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--early-stop", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pooling", type=str, default="last", choices=["last", "average", "max", "attention"], help="Pooling strategy for LSTM output")
    
    # New args
    ap.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    ap.add_argument("--clip-norm", type=float, default=1.0, help="Gradient clipping norm")
    
    ap.add_argument("--data-csv", type=str, default=str(DATA_CSV_PATH))
    ap.add_argument("--preprocessed-db", type=str, default=None, help="Path to precomputed .pkl dataset to skip on-the-fly processing")
    ap.add_argument("--csv-sep", type=str, default=DATA_CSV_SEP)
    ap.add_argument("--cv-column", type=str, default=CV_COLUMN)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    
    # Debug/Test flags
    ap.add_argument("--debug-train-limit", type=int, default=0, help="Limit training set size (0=no limit)")
    ap.add_argument("--debug-val-limit", type=int, default=0, help="Limit validation set size (0=use all remaining)")

    # Model Architecture Flags
    ap.add_argument("--no-sem-interactions", action="store_true", help="Disable semantic interaction channels (Diff, Prod, Gap)")
    ap.add_argument("--enable-param-input", action="store_true", help="Enable parameter input channel")

    return ap.parse_args()

def align_logs(tokens_a: List[int], tokens_b: List[int], pad_token_id: int) -> Tuple[List[int], List[int]]:
    """
    Alignment helper (mirrors the logic in pair_lstm_final_classifier but we import what we can).
    Duplicated locally or imported? Ideally imported, but let's keep it robust here if the model
    file doesn't expose it cleanly in a module way, actually we can just copy it to be safe 
    or assume the previous file has it. 
    
    Wait, the user said "Dont add the training to the classifier file". 
    Ideally we should use the `align_logs` from the classifier file if it was exposed.
    Checking the file content: define `align_logs` there.
    """
    # Import locally if possible, else implementation below
    try:
        from LogGrouper.pair_models.pair_lstm_final_classifier import align_logs as _align_logs
        return _align_logs(tokens_a, tokens_b, pad_token_id)
    except ImportError:
         pass
         
    # Fallback implementation if import fails (e.g. if name changed)
    sm = difflib.SequenceMatcher(None, tokens_a, tokens_b, autojunk=False)
    aligned_a, aligned_b = [], []
    for op, a_start, a_end, b_start, b_end in sm.get_opcodes():
        sub_a = tokens_a[a_start:a_end]
        sub_b = tokens_b[b_start:b_end]
        if op == 'replace' or op == 'equal':
            max_len = max(len(sub_a), len(sub_b))
            aligned_a.extend(sub_a + [pad_token_id]*(max_len - len(sub_a)))
            aligned_b.extend(sub_b + [pad_token_id]*(max_len - len(sub_b)))
        elif op == 'insert':
            aligned_a.extend([pad_token_id] * len(sub_b))
            aligned_b.extend(sub_b)
        elif op == 'delete':
            aligned_a.extend(sub_a)
            aligned_b.extend([pad_token_id] * len(sub_a))
    return aligned_a, aligned_b
# Removed fallback extract_global_features; relying on imported one.

def balance_dataset(data: object, seed: int = 42) -> object:
    """
    Balances the dataset to have 50/50 split of Positive (1) and Negative (0).
    Downsamples the majority class.
    
    Args:
        data: List[Dict] or pd.DataFrame
        seed: Random seed for shuffling
        
    Returns:
        Balanced data (same type as input)
    """
    if len(data) == 0:
        return data
        
    # Check type
    if isinstance(data, pd.DataFrame):
        pos = data[data['Label'] == 1]
        neg = data[data['Label'] == 0]
        
        min_len = min(len(pos), len(neg))
        if min_len == 0:
            print(f"  [Balance] Warning: One class is empty (Pos={len(pos)}, Neg={len(neg)}). Creating empty set.")
            return data.iloc[:0] # Return empty
            
        pos = pos.sample(n=min_len, random_state=seed)
        neg = neg.sample(n=min_len, random_state=seed)
        
        balanced = pd.concat([pos, neg])
        balanced = balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        print(f"  [Balance] DataFrame Balanced to {len(balanced)} samples ({min_len} Pos, {min_len} Neg)")
        return balanced
        
    elif isinstance(data, list):
        # List of dicts, assume "labels" key contains tensor/int or "Label" key
        # Precomputed data has "labels" as tensor or "Label" field?
        # preprocess script puts "labels": tensor(...)
        
        pos = []
        neg = []
        
        for item in data:
            # Check for tensor or scalar label
            l = item.get("labels")
            if l is None: l = item.get("Label") # fallback
            
            if isinstance(l, torch.Tensor):
                val = l.item()
            else:
                val = int(l)
                
            if val == 1:
                pos.append(item)
            else:
                neg.append(item)
                
        min_len = min(len(pos), len(neg))
        if min_len == 0:
            print(f"  [Balance] Warning: One class is empty (Pos={len(pos)}, Neg={len(neg)}). Returning empty list.")
            return []
            
        random.seed(seed)
        random.shuffle(pos)
        random.shuffle(neg)
        
        pos = pos[:min_len]
        neg = neg[:min_len]
        
        balanced = pos + neg
        random.shuffle(balanced)
        print(f"  [Balance] List Balanced to {len(balanced)} samples ({min_len} Pos, {min_len} Neg)")
        return balanced
        
    else:
        raise ValueError(f"Unsupported data type for balancing: {type(data)}")

def encode_chars(text: str, vocab: Dict[str,int]) -> List[int]:
    return [vocab.get(ch, UNK_IDX) for ch in text]
class AlignedPairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Dict[str, int]):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        txt_a = normalize_line(str(row.Content_a))
        txt_b = normalize_line(str(row.Content_b))
        label = int(row.Label)
        
        tokens_a = encode_chars(txt_a, self.vocab)
        tokens_b = encode_chars(txt_b, self.vocab)
        
        aligned_a, aligned_b = align_logs(tokens_a, tokens_b, GAP_IDX)
        feats = extract_global_features(txt_a, txt_b, aligned_a, aligned_b)
        
        return {
            "input_ids_a": torch.tensor(aligned_a, dtype=torch.long),
            "input_ids_b": torch.tensor(aligned_b, dtype=torch.long),
            "global_features": torch.tensor(feats, dtype=torch.float32),
            "labels": torch.tensor(label, dtype=torch.float32) # BCELoss expects float labels usually, or convert later
        }

class PrecomputedAlignedDataset(Dataset):
    def __init__(self, data_list: List[Dict]):
        self.data = data_list
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx]

def collate_aligned(batch):
    max_len = max(item["input_ids_a"].size(0) for item in batch)
    
    batch_a = []
    batch_b = []
    batch_g = []
    batch_y = []
    
    for item in batch:
        seq_a = item["input_ids_a"]
        seq_b = item["input_ids_b"]
        
        pad_len = max_len - seq_a.size(0)
        if pad_len > 0:
            pad_tensor = torch.full((pad_len,), PADDING_IDX, dtype=torch.long)
            seq_a = torch.cat([seq_a, pad_tensor])
            seq_b = torch.cat([seq_b, pad_tensor])
            
        batch_a.append(seq_a)
        batch_b.append(seq_b)
        batch_g.append(item["global_features"])
        batch_y.append(item["labels"])
        
    return {
        "input_ids_a": torch.stack(batch_a),
        "input_ids_b": torch.stack(batch_b),
        "global_features": torch.stack(batch_g),
        "labels": torch.stack(batch_y)
    }

@dataclass
class TrainConfig:
    embed_dim: int
    hidden_size: int
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    early_stop: int
    seed: int
    debug_train_limit: int
    debug_val_limit: int
    pooling: str
    dropout: float
    clip_norm: float
    enable_sem_interactions: bool
    enable_param_input: bool

def evaluate_model(model, loader, device, threshold_steps=20, return_details: bool = True):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    
    total_loss = 0.0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            seq_a = batch["input_ids_a"].to(device)
            seq_b = batch["input_ids_b"].to(device)
            glob = batch["global_features"].to(device)
            # Unsqueeze labels for BCEWithLogitsLoss [B, 1]
            labels = batch["labels"].to(device).unsqueeze(1) 
            
            logits = model(seq_a, seq_b, glob)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            
            # Apply Sigmoid for metrics
            probs = torch.sigmoid(logits)
            
            all_probs.extend(probs.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
            
    avg_loss = total_loss / len(all_labels) if all_labels else 0.0
    
    y_true = np.array(all_labels)
    y_scores = np.array(all_probs)
    y_pred_def = (y_scores >= 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred_def)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred_def, average='binary', zero_division=0)
    
    try:
        auc = roc_auc_score(y_true, y_scores)
    except:
        auc = 0.5
        
    # Threshold search
    best_thr, best_f1 = 0.5, f1
    for t in np.linspace(0.1, 0.9, threshold_steps):
        y_p = (y_scores >= t).astype(int)
        _, _, f_t, _ = precision_recall_fscore_support(y_true, y_p, average='binary', zero_division=0)
        if f_t > best_f1:
            best_f1 = f_t
            best_thr = t
            
    metrics = {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "best_threshold": best_thr,
        "best_threshold_f1": best_f1
    }
    
    if return_details:
        return metrics, y_scores, y_true
    return metrics

def train_one_split(
    cfg: TrainConfig, 
    train_data: object,  # Can be DataFrame or List[Dict]
    val_data: object, 
    device: torch.device,
    vocab: Dict[str, int],
    log_file_path: Optional[Path] = None,
    eval_freq_samples: int = 1000,
    is_precomputed: bool = False
) -> Tuple[nn.Module, Dict]:
    
    if is_precomputed:
        train_ds = PrecomputedAlignedDataset(train_data)
        val_ds = PrecomputedAlignedDataset(val_data)
    else:
        train_ds = AlignedPairDataset(train_data, vocab)
        val_ds = AlignedPairDataset(val_data, vocab)
    
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_aligned)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_aligned)
    
    # Init Model
    # Global feat dim is hardcoded to 4 in extract_global_features
    model = AlignedLogLSTM(
        vocab_size=len(vocab),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_size,
        global_feat_dim=18, # UPDATED: 18 dims based on reduced feature set
        pooling_strategy=cfg.pooling,
        dropout=cfg.dropout,
        enable_sem_interactions=cfg.enable_sem_interactions,
        enable_param_input=cfg.enable_param_input
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    
    # Initialize Log File
    if log_file_path:
        # Create/Overwrite and modify header
        with open(log_file_path, "w") as f:
            f.write("step,epoch,train_loss,val_loss,val_f1,val_acc,val_precision,val_recall,val_auc\n")
            
    # Calculate eval frequency in batches
    # Ensure at least 1 batch if batch_size > eval_freq_samples
    eval_freq_batches = max(1, eval_freq_samples // cfg.batch_size)
    print(f"  -> Validation interval: {eval_freq_batches} batches (~{eval_freq_batches * cfg.batch_size} samples)")

    best_metric = -1.0
    best_state = None
    patience = cfg.early_stop
    global_step = 0
    
    # helper for logging
    def run_val_and_log(current_epoch, current_train_loss=0.0):
        m, _, _ = evaluate_model(model, val_loader, device, return_details=True)
        v_f1 = m.get("f1", 0)
        v_loss = m.get("loss", 0)
        v_acc = m.get("accuracy", 0)
        v_prec = m.get("precision", 0)
        v_rec = m.get("recall", 0)
        v_auc = m.get("roc_auc", 0)
        
        if log_file_path:
            with open(log_file_path, "a") as f:
                f.write(f"{global_step},{current_epoch},{current_train_loss:.6f},{v_loss:.6f},{v_f1:.6f},{v_acc:.6f},{v_prec:.6f},{v_rec:.6f},{v_auc:.6f}\n")
        return v_f1

    # 1. Pre-training Validation (Step 0)
    print("  -> Running initial validation...")
    val_f1 = run_val_and_log(0, 0.0)
    print(f"  -> Initial Val F1: {val_f1:.4f}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        n_samples = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            
            seq_a = batch["input_ids_a"].to(device)
            seq_b = batch["input_ids_b"].to(device)
            glob = batch["global_features"].to(device)
            labels = batch["labels"].to(device).unsqueeze(1)
            
            outputs = model(seq_a, seq_b, glob)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            optimizer.step()
            
            # Update metrics
            bs = labels.size(0)
            train_loss += loss.item() * bs
            n_samples += bs
            global_step += 1
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            # Frequent Validation
            if (batch_idx + 1) % eval_freq_batches == 0:
                # Use current average train loss for logging
                curr_avg_loss = train_loss / n_samples if n_samples > 0 else 0.0
                run_val_and_log(epoch, curr_avg_loss)
                model.train() # Switch back to train mode

        # End of Epoch Eval
        curr_train_loss = train_loss / n_samples if n_samples > 0 else 0.0
        curr_score = run_val_and_log(epoch, curr_train_loss)
        
        print(f"Epoch {epoch}: Train Loss {curr_train_loss:.4f} | Val F1 {curr_score:.4f}")
        
        if curr_score > best_metric:
            best_metric = curr_score
            best_state = {k: v.cpu() for k,v in model.state_dict().items()}
            patience = cfg.early_stop
        else:
            patience -= 1
            if patience <= 0:
                print(f"Early stopping at epoch {epoch}")
                break
                
    if best_state:
        model.load_state_dict(best_state)
        # Move back to device for inference if needed immediately
        model.to(device)
        
    return model, best_metric

def main():
    args = parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # Load Data
    is_precomputed = False
    
    if args.preprocessed_db and Path(args.preprocessed_db).exists():
        print(f"Loading precomputed data from {args.preprocessed_db}...")
        with open(args.preprocessed_db, "rb") as f:
            full_data = pickle.load(f)
        is_precomputed = True
        
        # We need to reconstruct a dataframe-like structure or just extract datasets
        # The precomputed data is a list of dicts. We added "Dataset" key in preprocess script.
        # Let's organize it by dataset for LODO
        
        data_by_dataset = {}
        for item in full_data:
            ds_name = item["Dataset"]
            if ds_name not in data_by_dataset:
                data_by_dataset[ds_name] = []
            data_by_dataset[ds_name].append(item)
            
        unique_datasets = sorted(data_by_dataset.keys())
        print(f"Found {len(unique_datasets)} datasets in precomputed file: {unique_datasets}")

    else:
        data_path = Path(args.data_csv)
        if not data_path.exists():
            raise FileNotFoundError(f"CSV not found: {data_path}")
            
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path, sep=args.csv_sep, quotechar='"', escapechar="\\")
        
        required = {"Content_a", "Content_b", "Label", args.cv_column}
        if not required.issubset(df.columns):
            raise ValueError(f"Missing columns. Found {df.columns}, need {required}")
            
        unique_datasets = sorted(df[args.cv_column].dropna().unique().tolist())
        print(f"Found {len(unique_datasets)} datasets: {unique_datasets}")
    
    # Setup Output
    root = Path(args.out_dir) / f"aligned_lodo_{time.time_ns()}"
    root.mkdir(parents=True, exist_ok=True)
    
    cfg = TrainConfig(
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stop=args.early_stop,
        seed=args.seed,
        debug_train_limit=args.debug_train_limit,
        debug_val_limit=args.debug_val_limit,
        pooling=args.pooling,
        dropout=args.dropout,
        clip_norm=args.clip_norm,
        enable_sem_interactions=not args.no_sem_interactions,
        enable_param_input=args.enable_param_input
    )
    
    # Save config
    with open(root / "config.json", "w") as f:
        # filter out simple types for json dump
        json.dump(asdict(cfg), f, indent=2)
        
    vocab = build_vocab_map()
    rev_vocab = {v: k for k, v in vocab.items()}
    # Ensure PAD is handled (map to something visible or keep as empty if desired, 
    # but for alignment visualization, maybe a special char or just let it be handled in decode)
    # The user example showed underscores `_` for gaps. 
    # PADDING_IDX is usually 0.
    
    summary_rows = []
    
    set_seed(args.seed)
    
    # LODO Loop
    for idx, test_dataset in enumerate(unique_datasets):
        print(f"\n[{idx+1}/{len(unique_datasets)}] Processing LODO: Test Set = {test_dataset}")
        
        # Split Data
        # Split Data
        if is_precomputed:
            # LODO Round-Robin Validation Strategy:
            # Test = current dataset (test_dataset)
            # Val = (idx + 1) % N dataset
            # Train = All others
            
            val_idx = (idx + 1) % len(unique_datasets)
            val_dataset_name = unique_datasets[val_idx]
            
            if val_dataset_name == test_dataset:
                # Should not happen unless N=1
                raise ValueError("Only 1 dataset available, cannot do Train/Val/Test split!")
                
            print(f"  -> Validation Set: {val_dataset_name}")
            
            test_data = data_by_dataset[test_dataset]
            val_data = data_by_dataset[val_dataset_name]
            train_data = []
            
            for ds_name, items in data_by_dataset.items():
                if ds_name != test_dataset and ds_name != val_dataset_name:
                    train_data.extend(items)
            
            # Shuffle Train (Val/Test usually shuffled or not doesn't matter much for metrics, but Train needs it)
            random.shuffle(train_data)
            
            # Apply Debug Limits
            if args.debug_train_limit > 0:
                train_data = train_data[:args.debug_train_limit]
                
            if args.debug_val_limit > 0:
                val_data = val_data[:args.debug_val_limit]

        else:
            # CSV Path (Legacy/Non-precomputed) - Apply same logic
            val_idx = (idx + 1) % len(unique_datasets)
            val_dataset_name = unique_datasets[val_idx]
            print(f"  -> Validation Set: {val_dataset_name}")
            
            test_df = df[df[args.cv_column] == test_dataset]
            val_df = df[df[args.cv_column] == val_dataset_name]
            train_df = df[ (df[args.cv_column] != test_dataset) & (df[args.cv_column] != val_dataset_name) ]
            
            # Shuffle Train
            train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

            if args.debug_train_limit > 0:
                train_df = train_df.iloc[:args.debug_train_limit]
                
            if args.debug_val_limit > 0:
                val_df = val_df.iloc[:args.debug_val_limit]
                
            train_data = train_df
            val_data = val_df
            test_data = test_df
            
        if len(train_data) == 0:
            warnings.warn("Training set is empty!")
        if len(val_data) == 0:
            warnings.warn("Validation set is empty!")
        
        # --- NEW: Balance Training and Validation Sets (50/50) ---
        print(f"  [Pre-Balance] Train: {len(train_data)} | Val: {len(val_data)}")
        
        train_data = balance_dataset(train_data, seed=args.seed)
        val_data = balance_dataset(val_data, seed=args.seed)
        
        if len(train_data) == 0:
            warnings.warn("Training set is empty!")
        if len(val_data) == 0:
            warnings.warn("Validation set is empty!")
            
        if len(train_data) == 0:
            warnings.warn("Training set is empty!")
        if len(val_data) == 0:
            warnings.warn("Validation set is empty!")
        
        print(f"  Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")
        
        # Train
        train_log_path = root / f"training_log_{test_dataset}.csv"
        # We can hardcode 1000 or make it an arg, but user asked for "every ~1000 trained pairs"
        model_out, best_val_f1 = train_one_split(
            cfg, train_data, val_data, device, vocab, 
            is_precomputed=is_precomputed, 
            log_file_path=train_log_path,
            eval_freq_samples=1000
        )
        
        # Save Model
        model_path = root / f"model_{test_dataset}.pt"
        torch.save(model_out.state_dict(), model_path)
        print(f"  -> Saved model to {model_path}")
        
        # Inference on Test
        if is_precomputed:
             test_ds = PrecomputedAlignedDataset(test_data)
        else:
             test_ds = AlignedPairDataset(test_data, vocab)
             
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_aligned)
        
        test_metrics, test_probs, test_labels = evaluate_model(model_out, test_loader, device)
        print(f"  -> Test Results: F1={test_metrics['f1']:.4f}, Acc={test_metrics['accuracy']:.4f}")
        
        # Identify Mismatches
        test_preds = (test_probs >= 0.5).astype(int)
        mismatches = (test_preds != test_labels)
        
        if mismatches.sum() > 0:
            if is_precomputed:
                 # Reconstruct DataFrame for mismatches if precomputed
                 mismatched_indices = np.where(mismatches)[0]
                 mismatched_items = [test_data[i] for i in mismatched_indices]
                 
                 # Extract relevant fields for the CSV
                 # Decode tokens to show ALIGNED sequences
                 rows = []
                 for i, item in enumerate(mismatched_items):
                     # Handle tensor or list
                     ids_a = item["input_ids_a"]
                     ids_b = item["input_ids_b"]
                     if isinstance(ids_a, torch.Tensor): ids_a = ids_a.tolist()
                     if isinstance(ids_b, torch.Tensor): ids_b = ids_b.tolist()
                     
                     # PADDING_IDX is 0. Mapped strings often don't have 0.
                     # We can map 0 to "_" for visibility as per user snippet.
                     txt_a = "".join([rev_vocab.get(x, "_") if x != PADDING_IDX else "_" for x in ids_a])
                     txt_b = "".join([rev_vocab.get(x, "_") if x != PADDING_IDX else "_" for x in ids_b])
                     
                     rows.append({
                         "aligned_a": txt_a,
                         "aligned_b": txt_b,
                         "true_label": test_labels[mismatched_indices[i]],
                         "predicted_prob": test_probs[mismatched_indices[i]],
                         "predicted_label": test_preds[mismatched_indices[i]]
                     })
                 
                 mismatched_df = pd.DataFrame(rows)
                 mismatch_path = root / f"mismatches_{test_dataset}.csv"
                 mismatched_df.to_csv(mismatch_path, index=False)
                 print(f"  -> Saved {len(mismatched_df)} mismatches to {mismatch_path}")
            else:
                 mismatched_df = test_df.iloc[mismatches].copy()
                 # For the non-precomputed case, we can also generate aligned text if we wanted,
                 # but we'd need to re-align or access the dataset object. 
                 # For now, let's just stick to the dataframe content 
                 # OR we can replicate the decoding logic if we had access to the inputs used.
                 # But in standard df mode `test_loader` was used, so we don't easily have the aligned tokens 
                 # corresponding to these indices unless we fetched them from dataset again.
                 # Let's just keep the original behavior for non-precomputed (Content columns exist in DF).
                 mismatched_df["predicted_prob"] = test_probs[mismatches]
                 mismatched_df["predicted_label"] = test_preds[mismatches]
                 mismatched_df["true_label"] = test_labels[mismatches]
            
                 mismatch_path = root / f"mismatches_{test_dataset}.csv"
                 mismatched_df.to_csv(mismatch_path, index=False)
                 print(f"  -> Saved {len(mismatched_df)} mismatches to {mismatch_path}")
        
        # Log results
        result_row = {
            "dataset": test_dataset,
            "train_size": len(train_data),
            "val_size": len(val_data),
            "test_size": len(test_data),
            "val_f1_best": best_val_f1,
            **{f"test_{k}": v for k,v in test_metrics.items()}
        }
        summary_rows.append(result_row)
        
        # Save per-fold results
        pd.DataFrame([result_row]).to_csv(root / f"results_{test_dataset}.csv", index=False)
        
    # Final Summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = root / "overall_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    
    print("\n\n" + "="*30)
    print("FINAL SUMMARY (Top 5 by F1):")
    if not summary_df.empty:
        print(summary_df.sort_values("test_f1", ascending=False).head(5)[["dataset", "test_f1", "test_accuracy"]])
    else:
        print("No results to summarize.")
    print("="*30)
    print(f"Results saved to {root}")

if __name__ == "__main__":
    main()
