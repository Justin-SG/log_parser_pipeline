"""Pair GRU classifier.

Model that takes two token-id tensors of shape (batch, seq_len), embeds them,
concatenates the embeddings per time-step, projects to the GRU input dim,
runs a standard PyTorch GRU and uses the final hidden state for 2-class
classification.

This mirrors the style of the other `pair_*_classifier` modules in this repo.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from .helper import build_vocab_map, PADDING_IDX
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass
class PairGRUClassifierConfig:
    embed_dim: int
    hidden_dim: Optional[int] = None  # if None, use embed_dim
    num_layers: int = 1
    bidirectional: bool = False
    #dropout: float = 0.0
    num_classes: int = 2
    #use_projection: bool = True


class PairGRUClassifier(nn.Module):
    """Vanilla GRU classifier for paired token sequences.

    Forward inputs:
      idx_a: LongTensor of shape (B, S)
      idx_b: LongTensor of shape (B, S)

    Processing:
      - embed both with a shared embedding
      - concat embeddings per time-step -> (B, S, 2*E)
      - linear project to GRU input dim
      - run nn.GRU across sequence
      - take final hidden state and apply a linear classifier -> logits (B, num_classes)
    """

    def __init__(self, config: PairGRUClassifierConfig):
        super().__init__()
        self.config = config

        self.embed_dim = config.embed_dim
        self.hidden_dim = config.hidden_dim or config.embed_dim

        # shared token embedding
        self.vocab_map = build_vocab_map()
        vocab_size_final = len(self.vocab_map)
        self.token_embedding = nn.Embedding(vocab_size_final, self.embed_dim, padding_idx=PADDING_IDX)

        # optional projection concatenated embeddings (2*E) -> hidden_dim (GRU input dim)
        self.concat_proj = nn.Linear(self.embed_dim * 2, self.hidden_dim)

        # vanilla GRU
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
        )

        gru_out_dim = self.hidden_dim * (2 if config.bidirectional else 1)

        # classifier from final hidden state -> num_classes
        self.classifier = nn.Linear(gru_out_dim, config.num_classes)


    def forward(self, batch) -> torch.Tensor:
        """Return logits of shape (B, num_classes).

        Assumes input_ids_a and input_ids_b have the same shape (B, S).
        """
        input_ids_a = batch["input_ids_a"]
        input_ids_b = batch["input_ids_b"]
        
        if input_ids_a.shape != input_ids_b.shape:
            raise ValueError("input_ids_a and input_ids_b must have the same shape")

        emb_a = self.token_embedding(input_ids_a)
        emb_b = self.token_embedding(input_ids_b)

        x = torch.cat([emb_a, emb_b], dim=-1)
        x = self.concat_proj(x)

        # GRU forward
        # outputs: (B, S, num_directions * hidden_size)
        # h_n: (num_layers * num_directions, B, hidden_size)
        # handle variable-length sequences using pack_padded_sequence when lengths are provided
        lengths = None
        if "len_a" in batch and "len_b" in batch:
            lengths = torch.max(batch["len_a"], batch["len_b"])  # (B,)
            if lengths is not None and lengths.dtype != torch.long:
                lengths = lengths.long()

        if lengths is not None:
            x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)

        outputs, h_n = self.gru(x)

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
