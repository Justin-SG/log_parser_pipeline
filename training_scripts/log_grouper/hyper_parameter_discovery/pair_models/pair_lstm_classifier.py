"""Pair LSTM classifier with optional projection.

Mirrors the style of the repo's pair classifiers:
- shared token embedding for both inputs
- concat per time-step -> (B, S, 2*E)
- optional projection 2*E -> hidden_dim
- run nn.LSTM and use final hidden state (handles bidirectional)
- linear classifier from final hidden state -> num_classes
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .helper import build_vocab_map, PADDING_IDX

@dataclass
class PairLSTMClassifierConfig:
    embed_dim: int
    hidden_dim: Optional[int] = None  # if None, use embed_dim
    num_layers: int = 1
    bidirectional: bool = False
    #dropout: float = 0.0
    num_classes: int = 2
    #use_projection: bool = True


class PairLSTMClassifier(nn.Module):
    def __init__(self, config: PairLSTMClassifierConfig):
        super().__init__()
        self.config = config

        self.embed_dim = config.embed_dim
        self.hidden_dim = config.hidden_dim or config.embed_dim

        # shared token embedding
        self.vocab_map = build_vocab_map()
        vocab_size_final = len(self.vocab_map)
        self.token_embedding = nn.Embedding(vocab_size_final, self.embed_dim, padding_idx=PADDING_IDX)

        # optional projection concatenated embeddings (2*E) -> hidden_dim (LSTM input dim)
        self.concat_proj = nn.Linear(self.embed_dim * 2, self.hidden_dim)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
        )

        out_dim = self.hidden_dim * (2 if config.bidirectional else 1)
        self.classifier = nn.Linear(out_dim, config.num_classes)

    def forward(self, batch) -> torch.Tensor:
        input_ids_a = batch["input_ids_a"]
        input_ids_b = batch["input_ids_b"]
        if input_ids_a.shape != input_ids_b.shape:
            raise ValueError("input_ids_a and input_ids_b must have the same shape")

        emb_a = self.token_embedding(input_ids_a)
        emb_b = self.token_embedding(input_ids_b)

        x = torch.cat([emb_a, emb_b], dim=-1)
        x = self.concat_proj(x)

        # handle variable-length sequences using pack_padded_sequence when lengths are provided
        lengths = None
        if "len_a" in batch and "len_b" in batch:
            lengths = torch.max(batch["len_a"], batch["len_b"])  # per-sample effective lengths
            if lengths is not None and lengths.dtype != torch.long:
                lengths = lengths.long()

        if lengths is not None:
            x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)

        outputs, (h_n, c_n) = self.lstm(x)

        # select final layer hidden state and handle bidirectionality
        if self.config.bidirectional:
            # h_n shape: (num_layers * 2, B, H) -> take last layer pair
            last_layer_idx = (self.config.num_layers - 1) * 2
            h_fwd = h_n[last_layer_idx]
            h_bwd = h_n[last_layer_idx + 1]
            final_hidden = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            # h_n shape: (num_layers, B, H)
            final_hidden = h_n[self.config.num_layers - 1]

        logits = self.classifier(final_hidden)
        return logits