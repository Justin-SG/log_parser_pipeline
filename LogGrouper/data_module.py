from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import pandas as pd

from torch.utils.data import Dataset

# Local preprocessing
from LogGrouper.preprocess import normalize_line

from LogGrouper.pair_models.helper import (
    build_vocab_map,
    PADDING_IDX,
    UNK_IDX,
)

def encode_chars(text: str, vocab: Dict[str,int]) -> List[int]:
    out: List[int] = []
    # ensure we operate on normalized text when available
    for ch in text:
        out.append(vocab.get(ch, UNK_IDX))
    return out

class PairDataset:
    def __init__(self, csv_path: Path, include_cls_token: bool = False):
        self.df = pd.read_csv(csv_path)
        self.vocab = build_vocab_map(include_cls_token=include_cls_token)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        # Normalize log lines so models see redacted tokens for variables
        txt_a = normalize_line(str(row.Content_a))
        txt_b = normalize_line(str(row.Content_b))
        ids_a = encode_chars(txt_a, self.vocab)
        ids_b = encode_chars(txt_b, self.vocab)
        return {
            "input_ids_a": ids_a,
            "input_ids_b": ids_b,
            "len_a": len(ids_a),
            "len_b": len(ids_b),
            "label": int(row.Label),
        }

def collate_fn(batch):
    import torch
    # Compute unified max length across both sides so they can be processed
    # in parallel timestep-aligned by models that concatenate embeddings.
    max_a = max(x['len_a'] for x in batch)
    max_b = max(x['len_b'] for x in batch)
    max_len = max(max_a, max_b)

    pad_a = []
    pad_b = []
    len_a = []
    len_b = []
    labels = []
    for item in batch:
        pad_a.append(item['input_ids_a'] + [PADDING_IDX] * (max_len - item['len_a']))
        pad_b.append(item['input_ids_b'] + [PADDING_IDX] * (max_len - item['len_b']))
        len_a.append(item['len_a'])
        len_b.append(item['len_b'])
        labels.append(item['label'])

    return {
        "input_ids_a": torch.tensor(pad_a, dtype=torch.long),
        "input_ids_b": torch.tensor(pad_b, dtype=torch.long),
        "len_a": torch.tensor(len_a, dtype=torch.long),
        "len_b": torch.tensor(len_b, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }



class PairDatasetDF(Dataset):
    """A dataset reading from a pandas DataFrame with columns: Content_a, Content_b, Label.

    Uses the same encoding as LogGrouper.data_module.PairDataset to stay consistent
    with collate_fn. Extra columns are ignored.
    """

    def __init__(self, frame: pd.DataFrame, include_cls_token: bool = False):
        self.df = frame.reset_index(drop=True)
        self.vocab = build_vocab_map(include_cls_token=include_cls_token)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        txt_a = normalize_line(str(row.Content_a))
        txt_b = normalize_line(str(row.Content_b))
        ids_a = encode_chars(txt_a, self.vocab)
        ids_b = encode_chars(txt_b, self.vocab)
        return {
            "input_ids_a": ids_a,
            "input_ids_b": ids_b,
            "len_a": len(ids_a),
            "len_b": len(ids_b),
            "label": int(row.Label),
        }