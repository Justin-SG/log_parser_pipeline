
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import random
import time
import torch

# Configuration
DATA_PATH = Path("preprocessed_grid_full.pkl")
OUT_FILE = Path("results/gbc_nested_results.csv")
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def balance_dataset(data_list, seed=42):
    """
    Balances the list of dicts to 50/50 Positive (1) and Negative (0).
    """
    pos = []
    neg = []
    
    for item in data_list:
        # labels might be tensor or int
        l = item["labels"]
        if hasattr(l, "item"):
            val = int(l.item())
        else:
            val = int(l)
            
        if val == 1:
            pos.append(item)
        else:
            neg.append(item)
            
    min_len = min(len(pos), len(neg))
    if min_len == 0:
        return []
        
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    
    balanced = pos[:min_len] + neg[:min_len]
    rng.shuffle(balanced)
    return balanced

def extract_arrays(data_list):
    """
    Extracts features (X) and labels (y) from list of dicts.
    """
    X = []
    y = []
    
    for item in data_list:
        gf = item["global_features"]
        if hasattr(gf, "tolist"):
            gf = gf.tolist()
        
        # Ensure it's flat
        X.append(gf)
        
        lbl = item["labels"]
        if hasattr(lbl, "item"):
            lbl = lbl.item()
        y.append(int(lbl))
        
    return np.array(X), np.array(y)

def main():
    set_seed(SEED)
    
    if not DATA_PATH.exists():
        print(f"File {DATA_PATH} not found.")
        return

    print(f"Loading {DATA_PATH}...")
    with open(DATA_PATH, "rb") as f:
        full_data = pickle.load(f)
        
    print(f"Loaded {len(full_data)} samples.")
    
    # Organize by dataset
    data_by_dataset = {}
    for item in full_data:
        ds = item.get("Dataset", "Unknown")
        if ds not in data_by_dataset:
            data_by_dataset[ds] = []
        data_by_dataset[ds].append(item)
        
    datasets = sorted(data_by_dataset.keys())
    print(f"Datasets found: {datasets}")
    
    # LODO Loop (Outer Fold: Test)
    final_results = []
    detailed_results = []

    for i, test_ds in enumerate(datasets):
        print(f"\n[Outer Fold {i+1}/{len(datasets)}] Test Dataset: {test_ds}")
        
        test_data = data_by_dataset[test_ds]
        available_training_datasets = [d for d in datasets if d != test_ds]
        
        inner_results = []
        
        # Inner Loop (Validation) - Train on 12, Val on 1
        for j, val_ds in enumerate(available_training_datasets):
            # Select Data
            val_data_raw = data_by_dataset[val_ds]
            
            train_data_raw = []
            for d in available_training_datasets:
                if d != val_ds:
                    train_data_raw.extend(data_by_dataset[d])
            
            # Balance Splits
            train_data_bal = balance_dataset(train_data_raw, seed=SEED)
            val_data_bal = balance_dataset(val_data_raw, seed=SEED)
            
            # Extract
            X_train, y_train = extract_arrays(train_data_bal)
            X_val, y_val = extract_arrays(val_data_bal)
            X_test, y_test = extract_arrays(test_data)
            
            # Train with Manual Early Stopping
            # Using HistGradientBoostingClassifier (fast) with warm_start
            MAX_ITER = 100
            PATIENCE = 5
            
            clf = HistGradientBoostingClassifier(
                random_state=SEED, 
                max_iter=1, 
                early_stopping=False, 
                warm_start=True,
                scoring='f1'
            )
            
            best_val_f1 = -1.0
            patience_counter = 0
            best_iter = 0
            
            # Stepwise Training Loop
            for n_trees in range(1, MAX_ITER + 1):
                clf.max_iter = n_trees
                clf.fit(X_train, y_train)
                
                # Eval on Val for Early Stopping
                y_val_pred = clf.predict(X_val)
                _, _, val_f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average='binary', zero_division=0)
                
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_iter = n_trees
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= PATIENCE:
                    # Early stopping triggered
                    break
            
            # Retrain to exact best iteration to avoid overfitting
            clf = HistGradientBoostingClassifier(
                random_state=SEED,
                max_iter=best_iter,
                early_stopping=False,
                warm_start=False
            )
            clf.fit(X_train, y_train)
            
            # Val Metrics
            y_val_pred = clf.predict(X_val)
            _, _, val_f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average='binary', zero_division=0)
            
            # Test Metrics (for this specific inner model)
            y_test_pred = clf.predict(X_test)
            y_test_prob = clf.predict_proba(X_test)[:, 1]
            
            test_acc = accuracy_score(y_test, y_test_pred)
            _, _, test_f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average='binary', zero_division=0)
            try:
                test_auc = roc_auc_score(y_test, y_test_prob)
            except:
                test_auc = 0.5
            
            print(f"  [Inner {j+1}/{len(available_training_datasets)}] Val={val_ds}: Val_F1={val_f1:.4f} | Test_F1={test_f1:.4f}")
            
            row = {
                "test_dataset": test_ds,
                "val_dataset": val_ds,
                "train_size": len(train_data_bal),
                "val_f1": val_f1,
                "test_f1": test_f1,
                "test_acc": test_acc,
                "test_auc": test_auc
            }
            inner_results.append(row)
            detailed_results.append(row)
        
        # Aggregate Inner Results for this Outer Fold
        avg_val_f1 = np.mean([r["val_f1"] for r in inner_results])
        std_val_f1 = np.std([r["val_f1"] for r in inner_results])
        
        # For Test F1, we can report the Mean Test F1 across the 13 inner models
        # This represents the expected performance of the architecture trained on "N-2" datasets.
        # Alternatively, we could retrain on (N-1) and test, but the user asked for comparison to the Log Grouper "CV scores".
        # We will report the Mean Test F1 of the 13 models.
        avg_test_f1 = np.mean([r["test_f1"] for r in inner_results])
        std_test_f1 = np.std([r["test_f1"] for r in inner_results])
        avg_test_acc = np.mean([r["test_acc"] for r in inner_results])
        
        print(f"  => Summary {test_ds}: Mean Val F1={avg_val_f1:.4f}, Mean Test F1={avg_test_f1:.4f}")
        
        final_results.append({
            "dataset": test_ds,
            "inner_val_f1_mean": avg_val_f1,
            "inner_val_f1_std": std_val_f1,
            "outer_test_f1_mean": avg_test_f1,
            "outer_test_f1_std": std_test_f1,
            "outer_test_acc_mean": avg_test_acc
        })

    # Save Results
    # 1. Summary (One row per Test Dataset)
    res_df = pd.DataFrame(final_results)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_FILE, index=False)
    
    # 2. Detailed (All 182 rows)
    det_path = OUT_FILE.parent / "gbc_baseline_detailed_inner_folds.csv"
    pd.DataFrame(detailed_results).to_csv(det_path, index=False)

    print("\nFinal Aggregated Results:")
    print(res_df[["dataset", "inner_val_f1_mean", "outer_test_f1_mean"]])
    print(f"Saved summary to {OUT_FILE}")
    print(f"Saved detailed folds to {det_path}")
    
    print("\nFinal Results:")
    print(res_df)
    print(f"Saved to {OUT_FILE}")

if __name__ == "__main__":
    main()
