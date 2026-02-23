import torch
import torch.nn as nn
import torch.nn.functional as F
import difflib
import math
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from torch.utils.data import Dataset, DataLoader
from LogGrouper.pair_models.helper import build_vocab_map, PADDING_IDX, UNK_IDX, GAP_IDX

def extract_global_features(txt_a: str, txt_b: str, aligned_a: List[int] = None, aligned_b: List[int] = None) -> List[float]:
    """
    Phase 4: Global Information Injection (Enhanced)
    Extracts rich global features (~18 dims) capturing alignment structure, 
    token overlap, and character statistics.
    
    If aligned_a/b are provided (lists of token IDs), alignment-based features 
    (special char mismatches, gaps) are calculated.
    """
    # --- 1. Basic Length Stats ---
    len_a = len(txt_a)
    len_b = len(txt_b)
    max_len = max(len_a, len_b) + 1.0
    
    len_diff_ratio = abs(len_a - len_b) / max_len
    
    # --- 2. Token Overlap Stats ---
    tokens_a = txt_a.split()
    tokens_b = txt_b.split()
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    jaccard = intersection / (union + 1e-9)
    
    # Prefix/Suffix match using raw tokens
    prefix_len = 0
    min_tokens = min(len(tokens_a), len(tokens_b))
    for i in range(min_tokens):
        if tokens_a[i] == tokens_b[i]:
            prefix_len += 1
        else:
            break
    
    suffix_len = 0
    for i in range(1, min_tokens + 1):
        if tokens_a[-i] == tokens_b[-i]:
            suffix_len += 1
        else:
            break
            
    # Normalized prefix/suffix
    norm_prefix = prefix_len / (max(len(tokens_a), len(tokens_b)) + 1.0)
    norm_suffix = suffix_len / (max(len(tokens_a), len(tokens_b)) + 1.0)

    # Base features: 4
    features = [
        len_diff_ratio,
        jaccard,
        norm_prefix, norm_suffix
    ]
    
    # --- 4. Alignment-Based Features ---
    # These require aligned token sequences (integers).
    # If not provided, we zero them out.
    if aligned_a is None or aligned_b is None:
        # Fallback: fill remaining 14 dims with 0
        # Param Ratio (1) + LCS Ratio (1) + Special Chars (11) + Other Special (1) = 14
        features.extend([0.0] * 14)
        return features

    # aligned_a and aligned_b should be same length
    seq_len = len(aligned_a)
    
    # 4a. Parameter/Gap Stats
    # Mismatch count:
    mismatches = 0
    for a, b in zip(aligned_a, aligned_b):
        if a != b:
            mismatches += 1
            
    param_ratio = mismatches / (seq_len + 1e-9)
    
    # LCS approximation from alignment (matching tokens / total aligned length)
    matches = seq_len - mismatches
    lcs_ratio = matches / (seq_len + 1e-9)
    
    features.extend([param_ratio, lcs_ratio])
    
    # 4b. Special Character Mismatches (Positional)
    global _VOCAB_MAP, _SPECIAL_IDS
    if '_VOCAB_MAP' not in globals():
        _VOCAB_MAP = build_vocab_map()
        # chars to track:
        specials = ['-', '.', ':', '/', '_', '[', ']', '=', ',', '(', ')']
        _SPECIAL_IDS = {}
        for c in specials:
            if c in _VOCAB_MAP:
                _SPECIAL_IDS[c] = _VOCAB_MAP[c]
            else:
                _SPECIAL_IDS[c] = -999 # Not in vocab
                
    # Calculate mismatch for each special char
    for char_key in ['-', '.', ':', '/', '_', '[', ']', '=', ',', '(', ')']:
        cid = _SPECIAL_IDS.get(char_key, -999)
        if cid == -999:
            features.append(0.0)
            continue
            
        cnt = 0
        for a, b in zip(aligned_a, aligned_b):
            # XOR-like check: One has it, other doesn't
            has_a = (a == cid)
            has_b = (b == cid)
            if has_a != has_b:
                cnt += 1
        features.append(float(cnt))
        
    # 4c. Other Special Chars Mismatch
    global _OTHER_SPECIAL_IDS
    if '_OTHER_SPECIAL_IDS' not in globals():
        _OTHER_SPECIAL_IDS = set()
        # All printable non-alnum, non-space, not in explicit list
        import string
        explicit = set(['-', '.', ':', '/', '_', '[', ']', '=', ',', '(', ')'])
        for c in string.printable:
            if not c.isalnum() and not c.isspace() and c not in explicit:
                if c in _VOCAB_MAP:
                    _OTHER_SPECIAL_IDS.add(_VOCAB_MAP[c])
                    
    other_cnt = 0
    for a, b in zip(aligned_a, aligned_b):
         # Check if a is other special
         is_odd_a = (a in _OTHER_SPECIAL_IDS)
         is_odd_b = (b in _OTHER_SPECIAL_IDS)
         if is_odd_a != is_odd_b:
             other_cnt += 1
             
    features.append(float(other_cnt))

    return features

class AlignedLogLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, global_feat_dim, pooling_strategy='average', dropout=0.0,
                 enable_sem_interactions=True, enable_param_input=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PADDING_IDX)
        self.pooling_strategy = pooling_strategy
        
        self.enable_sem_interactions = enable_sem_interactions
        self.enable_param_input = enable_param_input
        
        # Interaction Input Calculation
        # Base: [A; B] -> 2 * embed_dim
        dim = 2 * embed_dim
        
        if self.enable_sem_interactions:
            # [Diff; Prod] -> 2 * embed_dim
            # (Gap input removed as it matches param logic)
            dim += 2 * embed_dim
            
        if self.enable_param_input:
            # [ParamMatch] -> 1
            dim += 1
            
        self.input_dim = dim
        
        # Point 6: Normalization
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.global_norm = nn.LayerNorm(global_feat_dim)
        
        # Bidirectional LSTM (Point 7)
        self.lstm = nn.LSTM(self.input_dim, hidden_dim, batch_first=True, bidirectional=True)
        
        # Bi-LSTM outputs 2 * hidden_dim
        self.lstm_out_dim = 2 * hidden_dim
        
        if self.pooling_strategy == 'attention':
            # Simple additive attention: Score = W * h
            self.attention_weights = nn.Linear(self.lstm_out_dim, 1)
        
        # MLP parts (Point 9)
        # self.global_gate = nn.Linear(global_feat_dim, self.lstm_out_dim)
        
        # Classifier Head (Point 1: Single logit output, no sigmoid)
        self.classifier = nn.Sequential(
            nn.Linear(self.lstm_out_dim + global_feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)  # single logit
        )
        self.dropout_layer = nn.Dropout(dropout)
    def forward(self, seq_a, seq_b, global_features):
        # 1. Embed
        emb_a = self.embedding(seq_a) # [batch, seq_len, dim]
        emb_b = self.embedding(seq_b)
        
        inputs = [emb_a, emb_b]
        
        if self.enable_sem_interactions:
            # Mask semantic interactions (Point 4)
            # Prevent padding from corrupting A-B and A*B
            valid = ((seq_a != PADDING_IDX) & (seq_b != PADDING_IDX)).float().unsqueeze(-1)
            diff = (emb_a - emb_b) * valid
            prod = (emb_a * emb_b) * valid
            
            # Gap input removed (implicit in Param if enabled, or just masked out here)
            inputs.extend([diff, prod])
            
        if self.enable_param_input:
            # Flag enable_param_input: 1 where logs mismatch (params), 0 where they match
            # We treat PADDING as matching (0) or mismatching? 
            # Request says: "1 where the two log lines dont match... 0 for everything that matches"
            # It's safer to mask padding out or treat it as match (0) so it doesn't trigger param signal.
            # (seq_a != seq_b) gives true for mismatch. 
            param_indicator = (seq_a != seq_b).float().unsqueeze(-1)
            inputs.append(param_indicator)
        
        # 4. Concatenate model input (Point 5)
        combined_input = torch.cat(inputs, dim=-1)
        
        # 5. Normalization (Point 6)
        combined_input = self.input_norm(combined_input)
        combined_input = self.dropout_layer(combined_input) # Dropout before LSTM
        global_features = self.global_norm(global_features)
        
        # 6. LSTM processing (Point 7)
        # We need h_n for 'last' pooling
        lstm_out, (h_n, _) = self.lstm(combined_input)
        
        # 7. Pooling Strategy
        # Mask selects positions where AT LEAST ONE sequence has content (Gap or Match/Mismatch)
        mask = ((seq_a != PADDING_IDX) | (seq_b != PADDING_IDX)).float().unsqueeze(-1)
        
        if self.pooling_strategy == 'last':
            # Handle Bidirectional: concat last hidden state of forward and backward
            # h_n shape: [num_layers * num_directions, batch, hidden_size]
            # Assumes 1 layer bidirectional (standard for this setup)
            # h_n[-2, :, :] -> Forward (Top layer if multiple), h_n[-1, :, :] -> Backward (Top layer)
            final_state = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
            
        elif self.pooling_strategy == 'average':
            # Masked Average Pooling (Blueprint recommendation)
            # Sum / Count (clamped)
            final_state = (lstm_out * mask).sum(1) / mask.sum(1).clamp(min=1)
            
        elif self.pooling_strategy == 'max':
            # Masked Max Pooling
            # Set padded positions to large negative value so they aren't selected
            # mask is 1 for valid, 0 for pad. (mask-1)*1e9 gives 0 for valid, -1e9 for pad.
            masked_out = lstm_out + (mask - 1) * 1e9
            final_state, _ = torch.max(masked_out, dim=1)
            
        elif self.pooling_strategy == 'attention':
             # Shape: [batch, seq_len, 2*hidden]
             attn_scores = self.attention_weights(lstm_out).squeeze(-1) # [batch, seq_len]
             
             # Mask padding (set to -inf)
             # mask shape: [batch, seq_len, 1] -> squeeze -> [batch, seq_len]
             # mask is 1.0 for valid, 0.0 for padding
             attn_scores = attn_scores.masked_fill(mask.squeeze(-1) == 0, -1e9)
             
             attn_probs = F.softmax(attn_scores, dim=1).unsqueeze(-1) # [batch, seq_len, 1]
             
             # Weighted sum
             final_state = (lstm_out * attn_probs).sum(dim=1)
            
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
        
        # 8. Global gating and classification (Point 9)
        # gate = torch.sigmoid(self.global_gate(global_features))
        # gated_lstm = final_state * gate
        
        # Simplification: Direct concatenation
        concat_final = torch.cat([final_state, global_features], dim=1)
        
        # Output logits (Point 1)
        return self.classifier(concat_final)
# Helper for Alignment (Phase 1, #3)
def align_logs(tokens_a: List[int], tokens_b: List[int], pad_token_id: int) -> Tuple[List[int], List[int]]:
    """
    Uses Python's difflib to insert PAD tokens into the lists 
    so they align visually/semantically before entering the model.
    """
    # difflib works on hashable items. Integers are fine.
    # optimizing: difflib can be slow on very long sequences.
    sm = difflib.SequenceMatcher(None, tokens_a, tokens_b, autojunk=False)
    aligned_a, aligned_b = [], []
    
    for op, a_start, a_end, b_start, b_end in sm.get_opcodes():
        sub_a = tokens_a[a_start:a_end]
        sub_b = tokens_b[b_start:b_end]
        
        # If 'replace' or 'equal', lengths might differ, pad the shorter one to match the larger block
        if op == 'replace' or op == 'equal':
            max_len = max(len(sub_a), len(sub_b))
            aligned_a.extend(sub_a + [pad_token_id]*(max_len - len(sub_a)))
            aligned_b.extend(sub_b + [pad_token_id]*(max_len - len(sub_b)))
        
        # If 'insert' (in b but not a), pad a
        elif op == 'insert':
            length = len(sub_b)
            aligned_a.extend([pad_token_id] * length)
            aligned_b.extend(sub_b)
            
        # If 'delete' (in a but not b), pad b
        elif op == 'delete':
            length = len(sub_a)
            aligned_a.extend(sub_a)
            aligned_b.extend([pad_token_id] * length)
        
    return aligned_a, aligned_b
