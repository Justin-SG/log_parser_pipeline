
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


def detect_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Detect dataset, event_a, event_b columns (fall back to single EventId).

    Returns (dataset_col, event_a_col, event_b_col). If pair columns are not
    present, event_a_col will be set to the single EventId column and
    event_b_col will be None.
    """
    dataset_col = None
    for c in ("Dataset", "Dataset", "dataset"):
        if c in df.columns:
            dataset_col = c
            break

    event_a = None
    event_b = None
    if "EventId_a" in df.columns and "EventId_b" in df.columns:
        event_a, event_b = "EventId_a", "EventId_b"
    else:
        # Fallback to single event column
        for c in ("EventId", "eventid", "event", "eid"):
            if c in df.columns:
                event_a = c
                event_b = None
                break

    return dataset_col, event_a, event_b


def _inverse_freq_weights(keys: pd.Series) -> pd.Series:
    """Compute inverse-frequency weights for sampling.

    Parameters
    ----------
    keys: Series of hashable keys (e.g., event ids or event-pairs) aligned to rows.

    Returns
    -------
    pd.Series of weights summing to 1. If keys contain NaN, they are treated as a
    separate category. Clipped to avoid extreme imbalance.
    """
    counts = keys.value_counts(dropna=False)
    # Avoid division by zero
    inv = 1.0 / counts.reindex(keys, fill_value=1).values.astype(float)
    # Clip to 95th percentile to avoid ultra-small probabilities for frequent keys
    clipped = np.minimum(inv, np.percentile(inv, 95))
    w = clipped / clipped.sum()
    return pd.Series(w, index=keys.index)


def _normalize_pair(a: pd.Series, b: Optional[pd.Series]) -> pd.Series:
    """Return a normalized event-pair key as 'min|max' string.

    If b is None, simply return a as string.
    """
    if b is None:
        return a.astype(str)
    a_s = a.astype(str)
    b_s = b.astype(str)
    # Normalized, order-independent pair key
    left = np.minimum(a_s, b_s)
    right = np.maximum(a_s, b_s)
    return left + "|" + right


def _downsample_group(
    g: pd.DataFrame,
    cap: int,
    label_col: str,
    event_a_col: Optional[str],
    event_b_col: Optional[str],
    seed: int,
) -> pd.DataFrame:
    """Downsample a single dataset group to at most `cap` rows using smart sampling.

    Strategy:
    - Determine target counts per label to be as balanced as possible (split cap roughly 50/50,
      but never exceed available rows for a label).
    - For positives, weight by inverse frequency of per-event key (EventId_a for pair data,
      or single EventId otherwise).
    - For negatives, weight by inverse frequency of normalized event-pair key.
    - Sample without replacement according to weights.
    """
    if len(g) <= cap:
        return g

    # Label detection: allow 0/1 ints or strings "0"/"1"/others
    lbl = g[label_col]
    # Try to coerce to integers 0/1 where possible for split, but keep original values for grouping
    try:
        lbl_num = pd.to_numeric(lbl, errors="coerce")
    except Exception:
        lbl_num = pd.Series(np.nan, index=g.index)

    # Identify positives and negatives by common values; fallback to most/least frequent two classes
    if set(lbl_num.dropna().unique()).issuperset({0, 1}):
        pos_mask = lbl_num == 1
        neg_mask = lbl_num == 0
    else:
        # Fallback: choose two most common classes as (neg, pos)
        vc = lbl.value_counts()
        if len(vc) >= 2:
            neg_class, pos_class = vc.index[:2]
            neg_mask = lbl == neg_class
            pos_mask = lbl == pos_class
        else:
            # Single class; just sample uniformly
            return g.sample(n=cap, random_state=seed)

    g_pos = g[pos_mask]
    g_neg = g[neg_mask]

    # Balanced as possible
    half = cap // 2
    need_pos = min(len(g_pos), half)
    need_neg = min(len(g_neg), cap - need_pos)
    # If we couldn't fill with negatives, top up positives, and vice versa
    if need_pos + need_neg < cap:
        if len(g_pos) - need_pos >= len(g_neg) - need_neg:
            need_pos = min(len(g_pos), cap - need_neg)
        else:
            need_neg = min(len(g_neg), cap - need_pos)

    # random_state is passed directly to pandas sampling APIs

    # Build positive sampling weights: by event frequency
    if need_pos > 0 and not g_pos.empty:
        if event_a_col is not None:
            pos_key = g_pos[event_a_col].astype(str)
        else:
            # No event column; uniform
            pos_key = pd.Series("_no_event_", index=g_pos.index)
        w_pos = _inverse_freq_weights(pos_key)
        g_pos_sampled = g_pos.sample(n=need_pos, replace=False, weights=w_pos, random_state=seed)
    else:
        g_pos_sampled = g_pos.head(0)

    # Build negative sampling weights: by normalized event-pair frequency
    if need_neg > 0 and not g_neg.empty:
        if event_a_col is not None:
            neg_pair = _normalize_pair(g_neg[event_a_col], g_neg[event_b_col] if event_b_col else None)
        else:
            neg_pair = pd.Series("_no_pair_", index=g_neg.index)
        w_neg = _inverse_freq_weights(neg_pair)
        g_neg_sampled = g_neg.sample(n=need_neg, replace=False, weights=w_neg, random_state=seed)
    else:
        g_neg_sampled = g_neg.head(0)

    out = pd.concat([g_pos_sampled, g_neg_sampled], ignore_index=False)
    # If due to rounding we have < cap (e.g., odd cap), top-up from remaining rows with same weighting
    remaining = cap - len(out)
    if remaining > 0:
        leftover = g.drop(index=out.index)
        if leftover.empty:
            return out.sample(frac=1, random_state=seed)
        # Blend weights based on label-specific strategies
        if event_a_col is not None:
            # Create a composite key using normalized pair; this downweights frequent pairs
            comp_key = _normalize_pair(leftover[event_a_col], leftover[event_b_col] if event_b_col else None)
            w_left = _inverse_freq_weights(comp_key)
        else:
            w_left = pd.Series(1.0 / len(leftover), index=leftover.index)
        out = pd.concat(
            [out, leftover.sample(n=min(remaining, len(leftover)), replace=False, weights=w_left, random_state=seed)],
            ignore_index=False,
        )

    return out.sample(frac=1, random_state=seed)


def rebalance(
    input_path: Path,
    output_path: Path,
    cap_per_dataset: int = 100_000,
    seed: int = 42,
) -> None:
    df = pd.read_csv(input_path, dtype=object, keep_default_na=False)
    if df.empty:
        print("[ERROR] Input is empty", file=sys.stderr)
        return

    dataset_col, event_a_col, event_b_col = detect_columns(df)
    if dataset_col is None:
        raise ValueError("Could not find a dataset column (expected one of: Dataset, Dataset, dataset)")

    label_col = None
    for c in ("Label", "label", "same", "labels"):
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise ValueError("Could not find a label column (expected one of: Label, label, same, labels)")

    groups = []
    for ds, g in df.groupby(dataset_col, sort=False):
        target = min(cap_per_dataset, len(g))
        if len(g) > target:
            print(f"Rebalancing dataset='{ds}': {len(g)} -> {target}")
            g_out = _downsample_group(g, target, label_col, event_a_col, event_b_col, seed)
        else:
            g_out = g
        groups.append(g_out)

    result = pd.concat(groups, ignore_index=True)
    # Shuffle globally for randomness
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)
    result.to_csv(output_path, index=False)
    print(f"[OK] Wrote {len(result)} rows to {output_path}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cap and rebalance per-dataset pairs with inverse-frequency sampling")
    p.add_argument(
        "--input",
        type=Path,
        default=Path("TODO/master/datasets/full/master_dataset.csv"),
        help="Path to input master CSV",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("TODO/master/datasets/full/master_dataset.capped100k_balanced.csv"),
        help="Path to output CSV",
    )
    p.add_argument("--cap", type=int, default=7_500, help="Max rows per Dataset group")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    rebalance(args.input, args.output, cap_per_dataset=args.cap, seed=args.seed)


if __name__ == "__main__":
    main()
