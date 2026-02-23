"""Pair sLSTM classifier (xLSTM-based), GRU-style API.

This mirrors the GRU classifier style:
  - Shared token embedding
  - Concatenate per-timestep embeddings of the two sequences
  - Linear projection to `hidden_dim`
  - xLSTM sLSTM stack over time
    - Masked pooling over valid time steps -> classifier

Key implementation detail: we use xLSTM's sLSTM via xLSTMBlockStack, following
`scripts/xlstm_test.py`. We lazily build the stack per observed context length
so batches of different padded lengths are supported.
"""

from dataclasses import dataclass
from typing import Optional, List, Literal

import torch
from torch import nn

from .helper import build_vocab_map, PADDING_IDX

from xlstm import (
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    FeedForwardConfig,
)


@dataclass
class PairSLSTMClassifierConfig:
    embed_dim: int
    hidden_dim: Optional[int] = None  # if None, use embed_dim
    num_layers: int = 1
    num_classes: int = 2
    pooling_strategy: Literal["mean", "max", "cls"] = "mean"
    # Which layer indices (0-based) in the xLSTM stack should be sLSTM blocks.
    # If None, defaults to last layer only.
    slstm_at: Optional[List[int]] = None


class PairSLSTMClassifier(nn.Module):
    """Vanilla sLSTM classifier for paired token sequences using xLSTM.

    Inputs:
      batch["input_ids_a"], batch["input_ids_b"]: LongTensor (B, S)
      Optional: batch["len_a"], batch["len_b"]: LongTensor (B,) with true lengths

    Output:
      logits: Tensor (B, num_classes)
    """

    def __init__(self, config: PairSLSTMClassifierConfig):
        super().__init__()
        self.config = config

        self.embed_dim = config.embed_dim
        self.hidden_dim = config.hidden_dim or config.embed_dim
        self.pooling_strategy = config.pooling_strategy.lower()
        if self.pooling_strategy not in {"mean", "max", "cls"}:
            raise ValueError("pooling_strategy must be one of 'mean', 'max', or 'cls'")
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim)) if self.pooling_strategy == "cls" else None

        # shared token embedding
        self.vocab_map = build_vocab_map(include_cls_token=self.pooling_strategy == "cls")
        vocab_size_final = len(self.vocab_map)
        self.token_embedding = nn.Embedding(vocab_size_final, self.embed_dim, padding_idx=PADDING_IDX)

        # projection concatenated embeddings (2*E) -> hidden_dim (sLSTM input dim)
        self.concat_proj = nn.Linear(self.embed_dim * 2, self.hidden_dim)

        # xLSTM stack is built lazily based on context length (S)
        slstm_cfg = sLSTMLayerConfig(
            backend="cuda" if torch.cuda.is_available() else "vanilla",
            embedding_dim=self.hidden_dim,
            num_heads=1,
            # conv1d_kernel_size=10,
        )
        
        mlstm_cfg = mLSTMLayerConfig(
            # conv1d_kernel_size=10,
            num_heads=1,
        )

        # Resolve which layers will be sLSTM blocks
        if config.slstm_at is None:
            slstm_at = [max(0, config.num_layers - 1)]
        else:
            # sanitize: unique, sorted, within range
            slstm_at = sorted({int(i) for i in config.slstm_at if 0 <= int(i) < config.num_layers})
            if not slstm_at:
                # fall back to last layer if user provided invalid indices
                slstm_at = [max(0, config.num_layers - 1)]

        stack_cfg = xLSTMBlockStackConfig(
            slstm_block=sLSTMBlockConfig(
                slstm=slstm_cfg,
                feedforward=FeedForwardConfig()
            ),
            mlstm_block=mLSTMBlockConfig(mlstm=mlstm_cfg),
            context_length=1024,
            num_blocks=config.num_layers,
            embedding_dim=self.hidden_dim,
            slstm_at=slstm_at,
        )
        # Keep a local copy so we can enforce max context length at runtime
        self.max_context_length = stack_cfg.context_length
        self.xlstm_stack = xLSTMBlockStack(stack_cfg)
        self.classifier = nn.Linear(self.hidden_dim, config.num_classes)

    def forward(self, batch) -> torch.Tensor:
        input_ids_a = batch["input_ids_a"]
        input_ids_b = batch["input_ids_b"]
        if input_ids_a.shape != input_ids_b.shape:
            raise ValueError("input_ids_a and input_ids_b must have the same shape")

        # Enforce max context length by truncating to the last tokens if needed
        # Shape: (B, S)
        if input_ids_a.dim() != 2:
            raise ValueError("Expected input_ids tensors of shape (B, S)")
        seq_len = input_ids_a.size(1)
        reserve_for_cls = 1 if self.pooling_strategy == "cls" else 0
        if self.max_context_length is not None:
            allowed_tokens = max(1, self.max_context_length - reserve_for_cls)
            if seq_len > allowed_tokens:
                tail_len = allowed_tokens

                # keep the most recent tokens so the model focuses on fresh context
                input_ids_a = input_ids_a[:, -tail_len:]
                input_ids_b = input_ids_b[:, -tail_len:]
                # If lengths are provided, clamp them for consistency
                if "len_a" in batch:
                    batch["len_a"] = batch["len_a"].clamp(max=allowed_tokens)
                if "len_b" in batch:
                    batch["len_b"] = batch["len_b"].clamp(max=allowed_tokens)

        # embedding and concat per time-step -> (B, S, 2*E)
        emb_a = self.token_embedding(input_ids_a)
        emb_b = self.token_embedding(input_ids_b)
        x = torch.cat([emb_a, emb_b], dim=-1)
        x = self.concat_proj(x)

        if self.pooling_strategy == "cls":
            cls_token = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls_token, x], dim=1)

        # forward sLSTM stack
        y_internal = self.xlstm_stack(x)  # (B, S, H)

        if self.pooling_strategy == "cls":
            pooled = y_internal[:, 0, :]
        else:
            # Masking covers any position where either sequence has a real token
            valid = ((input_ids_a != PADDING_IDX) | (input_ids_b != PADDING_IDX)).unsqueeze(-1)
            mask = valid.float()

            if self.pooling_strategy == "mean":
                pooled = (y_internal * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp_min(1.0)
                pooled = pooled / denom
            else:  # max pooling
                valid_full = valid.expand_as(y_internal)
                masked_values = y_internal.masked_fill(~valid_full, float("-inf"))
                pooled = masked_values.max(dim=1).values
                has_valid = valid.any(dim=1).squeeze(-1)
                if (~has_valid).any():
                    pooled[(~has_valid)] = 0.0

        logits = self.classifier(pooled)
        return logits
