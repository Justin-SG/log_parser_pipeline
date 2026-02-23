import torch
import torch.nn as nn
from transformers import AutoTokenizer
import json
import sys
from pathlib import Path
from typing import List, Optional

# Assuming the repo root is in sys.path, we can import from param_identifier
try:
    from param_identifier.model import ParamIdentifierModel
except ImportError:
    # Fallback or error if path not set up correctly
    raise ImportError("Could not import ParamIdentifierModel. Ensure repo root is in sys.path.")

class ParamIdentifierInference:
    def __init__(self, checkpoint_path: str | Path, device: str = "cpu", model_name: str = 'answerdotai/ModernBERT-base'):
        self.device = torch.device(device)
        self.label_map = {0: 'O', 1: 'B-PARAM', 2: 'I-PARAM'}
        
        # Load Model
        self.model = ParamIdentifierModel(model_name).to(self.device)
        
        ckpt = Path(checkpoint_path)
        if ckpt.is_dir():
            # Prioritize model_final.pt, then fallback to model.pt, then any .pt
            candidates = ["model_final.pt", "model.pt"]
            found = False
            for c in candidates:
                if (ckpt / c).exists():
                    ckpt = ckpt / c
                    found = True
                    break
            if not found:
                 pts = list(ckpt.glob("*.pt"))
                 if pts:
                     ckpt = pts[0]
        
        if not ckpt.exists():
            raise FileNotFoundError(f"ParamIdentifier checkpoint not found at {ckpt}")

        print(f"Loading ParamIdentifier checkpoint from {ckpt}")
        state = torch.load(ckpt, map_location=self.device)
        
        # Determine if this is a whole model state dict or just the backbone
        # ParamIdentifierModel state dict keys start with 'backbone.'
        # If keys start with 'embeddings.' or 'layers.', it's likely a backbone-only dict.
        first_key = next(iter(state.keys()))
        
        if first_key.startswith("backbone."):
            # Whole model (ParamIdentifierModel)
            self.model.load_state_dict(state)
        else:
            # Backbone only (AutoModel)
            print("Detected backbone-only checkpoint. Loading into model.backbone.")
            self.model.backbone.load_state_dict(state)
        
        self.model.eval()
        
        # Load Tokenizer
        print(f"DEBUG: Loading tokenizer for {model_name}...", file=sys.stderr, flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("DEBUG: Tokenizer loaded.", file=sys.stderr, flush=True)

    def infer(self, text: str) -> str:
        """
        Runs the parameter identifier on the input text and returns a template 
        where detected parameters are replaced with <*>.
        """
        if not text.strip():
            return text

        # Tokenize
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True,
            return_offsets_mapping=True
        )
        
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        offset_mapping = inputs["offset_mapping"][0].cpu().numpy() # (Seq, 2)
        
        # Inference
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask, phase=2)
            probs = torch.softmax(logits, dim=-1) # (1, Seq, NumClasses)
            
            # Logic: If prob(Param) > 0.7 -> predict Param, else O
            # Param classes are 1 and 2. 
            param_probs, param_indices = torch.max(probs[:, :, 1:], dim=-1) # max over class 1 and 2
            param_indices = param_indices + 1 # shift back to 1, 2
            
            # Threshold
            preds = torch.where(param_probs > 0.7, param_indices, torch.zeros_like(param_indices))
            preds = preds[0].cpu().numpy() # (Seq,)

        # Reconstruct template
        # We need to map token predictions back to the original string.
        # We will build a list of character ranges that are parameters.
        param_ranges = []
        if len(preds) > 0:
            current_range = None
            for i, p in enumerate(preds):
                if p > 0: # 1: B-PARAM, 2: I-PARAM
                    start, end = offset_mapping[i]
                    if start == 0 and end == 0: continue # Skip [CLS], [SEP] etc.
                    
                    if current_range is None:
                        current_range = [start, end]
                    else:
                        # Extend current range
                        current_range[1] = end
                else:
                    if current_range is not None:
                        param_ranges.append(tuple(current_range))
                        current_range = None
            if current_range is not None:
                param_ranges.append(tuple(current_range))


        # Replace identified ranges with <*>
        # Work in reverse to avoid index shifting
        result = list(text)
        for start, end in reversed(param_ranges):
            # Trim leading/trailing whitespace from the range to avoid swallowing structural spaces
            actual_start, actual_end = start, end
            while actual_start < actual_end and text[actual_start].isspace():
                actual_start += 1
            while actual_end > actual_start and text[actual_end-1].isspace():
                actual_end -= 1
            
            if actual_start < actual_end:
                result[actual_start:actual_end] = list("<*>")
            
        return "".join(result)

