from __future__ import annotations

# LODO training/evaluation for a single configuration (no grid search).
#
# For each dataset value in the CSV column (default: Dataset), we:
# - Hold it out as test (outer fold)
# - Run inner CV across the remaining datasets using the provided hyperparameters
# - No final retraining on dev or separate test evaluation (inner-CV only)
#
# Example usage (PowerShell):
#   # LSTM (has bidirectional, layers)
#   python -X utf8 -m LogGrouper.training.train_lodo_gs_cv_lstm \
#       --model lstm --embed-dim 2 --hidden-size 10 --layers 3 \
#       --bidirectional --batch-size 4096 --epochs 30 --lr 1e-3 \
#       --weight-decay 1e-4 --early-stop 5 --seed 42
#
#   # GRU (has bidirectional, layers)
#   python -X utf8 -m LogGrouper.training.train_lodo_gs_cv_lstm \
#       --model gru --embed-dim 2 --hidden-size 10 --layers 2 --bidirectional
#
#   # xLSTM (sLSTM+mLSTM stack; no bidirectional)
#   python -X utf8 -m LogGrouper.training.train_lodo_gs_cv_lstm \
#       --model xlstm --embed-dim 4 --hidden-size 64 --layers 3
#
# The script reads `datasets/full/master_dataset_grid_search.csv` by default.

import argparse
import os
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import warnings

# Repo-local imports (import LSTM/GRU directly to avoid optional deps at import time)
from LogGrouper.pair_models import (
    PairGRUClassifier,
    PairLSTMClassifier,
    PairGRUClassifierConfig,
    PairLSTMClassifierConfig,
)  # noqa: E402
from LogGrouper.data_module import PairDatasetDF, collate_fn  # noqa: E402


"""============== DEFAULTS (overridable via CLI) =============="""
# Data & IO
DATA_CSV_PATH = Path("datasets/full/master_dataset_grid_search.csv")
DATA_CSV_SEP = ","
CV_COLUMN = "Dataset"
OUT_DIR = Path("results/experiments")

# Device preference ("auto" | "cuda" | "cpu")
DEVICE_PREF = "auto"

# Training controls
GRAD_CLIP_NORM = 1.0
THRESHOLD_STEPS = 20
"""============== END DEFAULTS ==============================="""


def _resolve_device() -> torch.device:
    if DEVICE_PREF == "cuda":
        return torch.device("cuda")
    if DEVICE_PREF == "cpu":
        return torch.device("cpu")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="LODO training/eval for a single config (no grid search)"
    )
    # Model & training hyperparameters
    ap.add_argument(
        "--model", type=str, default="lstm", choices=["lstm", "gru", "slstm", "xlstm"]
    )
    ap.add_argument("--embed-dim", type=int, default=2)
    ap.add_argument("--hidden-size", type=int, default=10)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--early-stop", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--pooling-strategy",
        type=str,
        default="mean",
        choices=["mean", "max", "cls"],
        help="Pooling strategy for slstm/xlstm models (ignored by others)",
    )
    # xLSTM-specific: comma-separated layer indices for sLSTM placement
    ap.add_argument(
        "--slstm-at",
        type=str,
        default="",
        help="Comma-separated list of layer indices (0-based) to use sLSTM blocks (xlstm only)",
    )
    # Data & device overrides
    ap.add_argument("--data-csv", type=str, default=str(DATA_CSV_PATH))
    ap.add_argument("--csv-sep", type=str, default=DATA_CSV_SEP)
    ap.add_argument("--cv-column", type=str, default=CV_COLUMN)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument(
        "--device", type=str, default=DEVICE_PREF, choices=["auto", "cuda", "cpu"]
    )
    ap.add_argument("--threshold-steps", type=int, default=THRESHOLD_STEPS)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run a tiny smoke test: train on 10 examples per dataset",
    )
    return ap.parse_args()


def make_model(
    name: str,
    embed_dim: int,
    hidden_dim: int,
    bidirectional: bool,
    num_layers: int,
    slstm_at: Optional[List[int]] = None,
    pooling_strategy: str = "mean",
) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        model_config = PairLSTMClassifierConfig(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            bidirectional=bidirectional,
            num_layers=num_layers,
        )
        return PairLSTMClassifier(model_config)
    if name == "gru":
        model_config = PairGRUClassifierConfig(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            bidirectional=bidirectional,
            num_layers=num_layers,
        )
        return PairGRUClassifier(model_config)
    if name == "xlstm":
        try:
            from LogGrouper.pair_models.pair_xlstm_classifier import (
                PairSLSTMClassifier as PairXLSTMClassifier,
                PairSLSTMClassifierConfig as PairXLSTMClassifierConfig,
            )
        except Exception as e:
            raise RuntimeError(
                "The 'xlstm' model requires the optional 'xlstm' package. Install it or choose a different model."
            ) from e
        if bidirectional:
            warnings.warn("'--bidirectional' is not supported for xlstm; ignoring.")
        model_config = PairXLSTMClassifierConfig(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            slstm_at=slstm_at,
            pooling_strategy=pooling_strategy,
        )
        return PairXLSTMClassifier(model_config)
    raise ValueError(f"Unknown model: {name}")


@dataclass
class TrainConfig:
    model: str
    embed_dim: int
    hidden_size: int
    layers: int
    bidirectional: bool
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    early_stop: int
    seed: int
    slstm_at: Optional[List[int]] = None
    pooling_strategy: str = "mean"


def evaluate(model, loader, device, threshold_steps=20):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    all_labels, all_probs = [], []
    total_loss, n_samples = 0.0, 0

    with torch.no_grad():
        for batch in loader:
            for k in batch:
                batch[k] = batch[k].to(device)
            logits = model(batch)
            loss = loss_fn(logits, batch["labels"])
            total_loss += loss.item() * batch["labels"].size(0)
            n_samples += batch["labels"].size(0)

            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(batch["labels"].cpu().numpy())

    labels = np.array(all_labels)
    prob1 = np.array(all_probs)
    preds = (prob1 >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    try:
        auc = roc_auc_score(labels, prob1)
    except ValueError:
        auc = 0.0

    return {
        "loss": total_loss / n_samples,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
    }


def train_one_fold(
    cfg: TrainConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, float]:
    set_seed(cfg.seed)

    include_cls_token = cfg.pooling_strategy == "cls"
    train_ds = PairDatasetDF(train_df, include_cls_token=include_cls_token)
    val_ds = PairDatasetDF(val_df, include_cls_token=include_cls_token)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn
    )
    model = make_model(
        cfg.model,
        cfg.embed_dim,
        cfg.hidden_size,
        cfg.bidirectional,
        cfg.layers,
        slstm_at=cfg.slstm_at,
        pooling_strategy=cfg.pooling_strategy,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    loss_fn = nn.CrossEntropyLoss()

    best_metric = -1.0
    best_state = None
    patience = cfg.early_stop
    history: List[Dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            for k in batch:
                batch[k] = batch[k].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = loss_fn(logits, batch["labels"])  # type: ignore[index]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            epoch_loss += float(loss.item()) * int(batch["labels"].size(0))
            n_samples += int(batch["labels"].size(0))

        train_loss = epoch_loss / max(1, n_samples)
        metrics_val = evaluate(model, val_loader, device, THRESHOLD_STEPS)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"val_{k}": v for k, v in metrics_val.items()},
            }
        )

        # Monitor validation F1 (fallback to negative train loss if unavailable)
        current_score = metrics_val.get("f1", -train_loss)
        improved = current_score > best_metric
        if improved:
            best_metric = current_score
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience = cfg.early_stop
        else:
            patience -= 1
        if patience <= 0:
            break

    # Save fold artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    if best_state is not None:
        torch.save(best_state, out_dir / "model.pt")

    return metrics_val


def config_name(params: Dict) -> str:
    parts = []
    for k in sorted(params.keys()):
        v = params[k]
        if isinstance(v, float):
            v_str = f"{v:g}"
        else:
            v_str = str(v)
        parts.append(f"{k}={v_str}")
    return ",".join(parts).replace("/", "-")


def _pick_metric(cols: List[str], prefixes: List[str]) -> str | None:
    """Pick the first available metric column by preference order.

    prefixes examples: ["avg_accuracy", "avg_f1"] for inner summary, or
    ["accuracy", "f1"] for fold metrics, or ["test_accuracy", "test_f1"] for outer.
    """
    for p in prefixes:
        if p in cols:
            return p
    return None


def main():
    args = parse_args()
    # Apply overrides
    global DATA_CSV_PATH, DATA_CSV_SEP, CV_COLUMN, OUT_DIR, DEVICE_PREF, THRESHOLD_STEPS
    DATA_CSV_PATH = Path(args.data_csv)
    DATA_CSV_SEP = args.csv_sep
    CV_COLUMN = args.cv_column
    OUT_DIR = Path(args.out_dir)
    DEVICE_PREF = args.device
    THRESHOLD_STEPS = max(2, int(args.threshold_steps))

    # Parse slstm-at ("0,2") -> [0,2]
    slstm_at_list: Optional[List[int]]
    if args.slstm_at:
        try:
            slstm_at_list = [
                int(x) for x in str(args.slstm_at).split(",") if str(x).strip() != ""
            ]
        except ValueError:
            slstm_at_list = None
    else:
        slstm_at_list = None

    device = _resolve_device()
    print(f"Using device: {device}")

    if not DATA_CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {DATA_CSV_PATH}")
    # master_dataset.csv uses the default comma delimiter
    df = pd.read_csv(DATA_CSV_PATH, sep=DATA_CSV_SEP, quotechar='"', escapechar="\\")

    required = {"Content_a", "Content_b", "Label", CV_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    unique_datasets_all = sorted(df[CV_COLUMN].dropna().unique().tolist())
    print(f"Datasets for LODO (cv_col={CV_COLUMN}): {unique_datasets_all}")
    # In smoke mode, only run a single outer dataset to shorten runtime
    if args.smoke and len(unique_datasets_all) > 1:
        unique_datasets_all = unique_datasets_all[:1]
        print(f"SMOKE: restricting outer datasets to: {unique_datasets_all}")

    root = OUT_DIR / f"lodo_cv_{time.time_ns()}_{os.getpid()}"
    root.mkdir(parents=True, exist_ok=False)

    # outer-level summary rows
    outer_summary_rows: List[Dict] = []

    # Build train config from CLI
    cfg = TrainConfig(
        model=args.model,
        embed_dim=int(args.embed_dim),
        hidden_size=int(args.hidden_size),
        layers=int(args.layers),
        bidirectional=bool(args.bidirectional),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        early_stop=int(args.early_stop),
        seed=int(args.seed),
        slstm_at=slstm_at_list,
        pooling_strategy=str(args.pooling_strategy),
    )

    # In smoke mode, force a single epoch to minimize runtime
    if args.smoke:
        cfg.epochs = 1

    # Outer loop: leave one dataset completely out
    for outer_idx, outer_name in enumerate(unique_datasets_all):
        print(
            f"\n===== Outer {outer_idx + 1}/{len(unique_datasets_all)}: test={outer_name} ====="
        )
        dev_df = df[df[CV_COLUMN] != outer_name]
        inner_datasets = sorted(dev_df[CV_COLUMN].dropna().unique().tolist())
        # In smoke mode, only run the first inner fold
        if args.smoke and len(inner_datasets) > 1:
            inner_datasets = inner_datasets[:1]
            print(
                f"SMOKE: restricting inner folds to first dataset: {inner_datasets[0]}"
            )
        else:
            print(
                f"Inner CV across {len(inner_datasets)} datasets (excluding '{outer_name}')"
            )

        outer_dir = root / f"outer_{outer_idx}_{outer_name}"
        outer_dir.mkdir(parents=True, exist_ok=True)

        config_id = config_name({**asdict(cfg), "device": str(device)})
        print(f"\n--- Inner CV for config: {config_id}")

        # prepare inner fold args (within dev_df only)
        fold_metrics: List[Dict[str, float]] = []
        fold_args: List[Tuple[int, str, pd.DataFrame, pd.DataFrame, str, str]] = []
        for fold_idx, val_name in enumerate(inner_datasets):
            tr_df = dev_df[dev_df[CV_COLUMN] != val_name]
            if args.smoke:
                # sample up to 10 rows per dataset for quick smoke run
                tr_df = tr_df.groupby(CV_COLUMN, group_keys=False).apply(
                    lambda g: g.sample(n=min(10, len(g)), random_state=cfg.seed)
                )
            vl_df = dev_df[dev_df[CV_COLUMN] == val_name]
            fold_out = (
                outer_dir / "inner" / f"{config_id}" / f"fold_{fold_idx}_{val_name}"
            )
            print(
                f"Schedule inner fold {fold_idx + 1}/{len(inner_datasets)}: val={val_name}, train={len(tr_df)}, val={len(vl_df)}"
            )
            fold_args.append(
                (fold_idx, val_name, tr_df, vl_df, str(device), str(fold_out))
            )

        # Run inner folds serially to avoid large DataFrame transfer issues on Windows
        for fold_idx, val_name, tr_df, vl_df, device_str, out_dir_str in fold_args:
            try:
                metrics = train_one_fold(cfg, tr_df, vl_df, device, Path(out_dir_str))
                print(f"Completed inner fold {fold_idx + 1}: val={val_name}")
                fold_metrics.append({"fold": fold_idx, "val_name": val_name, **metrics})
            except Exception as e:
                print(f"Inner fold {fold_idx} (val={val_name}) failed: {e}")
                raise

        # aggregate inner results for this config
        agg = {
            k: np.mean([m[k] for m in fold_metrics])
            for k in fold_metrics[0]
            if isinstance(fold_metrics[0][k], (int, float))
        }
        avg_row = {
            "outer": outer_name,
            "config": config_id,
            **asdict(cfg),
            "device": str(device),
            "folds": len(fold_metrics),
            **{f"avg_{k}": v for k, v in agg.items()},
        }
        config_dir = outer_dir / "inner" / f"{config_id}"
        config_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fold_metrics).to_csv(config_dir / "fold_metrics.csv", index=False)
        with (config_dir / "config_summary.json").open("w", encoding="utf-8") as f:
            json.dump(avg_row, f, indent=2)

        # Keep only the best fold model to save disk space
        # Prefer F1, then accuracy, else minimize loss
        metric_key = (
            "f1"
            if "f1" in fold_metrics[0]
            else ("accuracy" if "accuracy" in fold_metrics[0] else "loss")
        )
        maximize = metric_key in ("f1", "accuracy")
        values = [fm.get(metric_key, float("nan")) for fm in fold_metrics]
        best_idx = int(np.nanargmax(values)) if maximize else int(np.nanargmin(values))
        # Record which fold is best
        with (config_dir / "best_fold.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "metric": metric_key,
                    "maximize": maximize,
                    "best_fold_index": best_idx,
                    "best_fold_val_name": fold_metrics[best_idx].get("val_name"),
                    "best_metric_value": values[best_idx],
                },
                f,
                indent=2,
            )

        # Remove non-best fold model.pt files
        for i, fm in enumerate(fold_metrics):
            val_name_i = fm.get("val_name")
            fold_path = outer_dir / "inner" / f"{config_id}" / f"fold_{i}_{val_name_i}"
            model_path = fold_path / "model.pt"
            if i != best_idx and model_path.exists():
                try:
                    model_path.unlink()
                except Exception:
                    pass

        # Outer summary row using only inner averages (no final train/test to save time)
        row = {
            "outer": outer_name,
            "config": config_id,
            **{f"inner_{k}": v for k, v in avg_row.items() if k.startswith("avg_")},
        }
        outer_summary_rows.append(row)

        # Write inner summary for this single config
        inner_csv = outer_dir / "inner_summary.csv"
        pd.DataFrame([avg_row]).to_csv(inner_csv, index=False)
        sort_key = (
            _pick_metric(list(avg_row.keys()), ["avg_accuracy", "avg_f1"])
            or "avg_accuracy"
        )
        print(
            f"Inner summary for test={outer_name}: {sort_key}={avg_row.get(sort_key, 'n/a')}"
        )

    # global summary across outer tests
    outer_df = pd.DataFrame(outer_summary_rows)
    sort_key = (
        _pick_metric(outer_df.columns.tolist(), ["inner_avg_accuracy", "inner_avg_f1"])
        or "inner_avg_accuracy"
    )
    if sort_key in outer_df.columns:
        outer_df = outer_df.sort_values(by=sort_key, ascending=False)
    outer_csv = root / "outer_summary.csv"
    outer_df.to_csv(outer_csv, index=False)

    print("\nOuter summary (top 5):")
    cols = [c for c in ["outer", "config", sort_key] if c in outer_df.columns]
    print(outer_df[cols].head(5))
    print(f"\nDone. Outputs in: {root}")


if __name__ == "__main__":
    main()
