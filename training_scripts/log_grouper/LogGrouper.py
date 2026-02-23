"""Lightweight log grouper using a trained pair classifier.

Features:
- Load a saved pair model from an absolute path (either a .pt file or a folder containing model.pt).
- Maintain a list of templates: id + the first observed event as example.
- Expose `group(text: str) -> tuple[int, str]` that returns (group_id, adjusted_template).
- To group, compare the new line with each template example using the model and pick the highest equality score.
- Before returning, adjust the chosen template by comparing example vs new text and marking differing spans as "<*>".

Notes:
- Scoring uses normalized strings (LogGrouper.preprocess.normalize_line) for model consistency.
- Template adjustment uses token-wise diff on raw strings to mark parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict
import difflib
import re
import sys


import torch
import torch.nn.functional as F

# Import models directly from their modules to avoid optional backends
from LogGrouper.preprocess import normalize_line
from LogGrouper.data_module import build_vocab_map, encode_chars, collate_fn
from LogGrouper.pair_models.pair_lstm_final_classifier import (
	AlignedLogLSTM,
	align_logs,
	extract_global_features,
)
from LogGrouper.pair_models.helper import PADDING_IDX, GAP_IDX

# Note: Trie-based caching is managed by HybridParser; LogGrouper focuses on model-based grouping only.

token_pattern = re.compile(r"\s+|\w+|\S")

@dataclass
class TemplateEntry:
	id: int
	example: str  # first observed event line for this template
	template: str  # current template with wildcards (initially equal to example)


def _collapse_wildcards(tokens: list[str]) -> list[str]:
	out = []
	prev_wildcard = False
	for t in tokens:
		if t == "<*>":
			if not prev_wildcard:
				out.append(t)
			prev_wildcard = True
		else:
			out.append(t)
			prev_wildcard = False
	return out


def _tokenize_all(text: str):
	"""Tokenize text so that joining tokens reproduces the original string."""
	return token_pattern.findall(text or "")


def _make_adjusted_template(example: str, new_text: str) -> str:
	"""Compare example and new_text token-wise; mark differences as <*>.

	Uses difflib to align tokens with a tokenizer that preserves whitespace and
	special characters as separate tokens. Equal tokens are kept; replace/
	insert/delete segments are mapped to a single "<*>" per contiguous region.
	Collapses repeated wildcards.
	"""
	ex_toks = _tokenize_all(example)
	new_toks = _tokenize_all(new_text)

	matcher = difflib.SequenceMatcher(a=ex_toks, b=new_toks, autojunk=False)

	output_tokens: List[str] = []
	for tag, i1, i2, j1, j2 in matcher.get_opcodes():
		if tag == "equal":
			output_tokens.extend(ex_toks[i1:i2])
		else:
			output_tokens.append("<*>")

	return "".join(_collapse_wildcards(output_tokens))


def _is_degenerate_template(tpl: str) -> bool:
	"""Return True if template contains no alphanumeric characters at all (ignoring '<*>').

	Robust to tokenization: simply remove '<*>' substrings and then check whether any
	letter or digit remains. If none, it's degenerate (i.e., only wildcards, spaces,
	and punctuation).
	"""
	if not tpl:
		return True
	reduced = tpl.replace("<*>", "")
	return not any(ch.isalnum() for ch in reduced)


def _count_equal_tokens(example: str, new_text: str) -> int:
	"""Count equal tokens using the fine-grained tokenizer (whitespace and specials included)."""
	ex_toks = _tokenize_all(example)
	new_toks = _tokenize_all(new_text)
	if not ex_toks or not new_toks:
		return 0
	sm = difflib.SequenceMatcher(a=ex_toks, b=new_toks, autojunk=False)
	equal = 0
	for tag, i1, i2, j1, j2 in sm.get_opcodes():
		if tag == "equal":
			equal += (i2 - i1)
	return equal


def _resolve_checkpoint_path(path: Path) -> Path:
	if path.is_dir():
		candidate = path / "model.pt"
		if candidate.exists():
			return candidate
		# fallback: first .pt file in folder
		pts = sorted(path.glob("*.pt"))
		if pts:
			return pts[0]
		raise FileNotFoundError(f"No .pt checkpoint found in folder: {path}")
	if path.suffix.lower() == ".pt" and path.exists():
		return path
	raise FileNotFoundError(f"Checkpoint not found: {path}")


def _extract_state_dict(state) -> Dict[str, torch.Tensor]:
	# state might be a raw state_dict or a dict containing a 'model' sub-dict
	if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
		return state["model"]
	if isinstance(state, dict):
		return state
	raise ValueError("Unsupported checkpoint format: expected dict or dict with 'model'")


def _make_model_from_cfg(cfg: dict):
	"""Construct the AlignedLogLSTM model using a config dict."""
	vocab_map = build_vocab_map()
	vocab_size = len(vocab_map)
	
	emb = int(cfg.get("embed_dim", 16))
	hidden = int(cfg.get("hidden_size", 64))
	pooling = str(cfg.get("pooling", "average"))
	dropout = float(cfg.get("dropout", 0.0))
	enable_sem = bool(cfg.get("enable_sem_interactions", True))
	enable_param = bool(cfg.get("enable_param_input", True))

	# The global feat dim is fixed at 18 based on extract_global_features implementation
	global_feat_dim = 18

	model = AlignedLogLSTM(
		vocab_size=vocab_size,
		embed_dim=emb,
		hidden_dim=hidden,
		global_feat_dim=global_feat_dim,
		pooling_strategy=pooling,
		dropout=dropout,
		enable_sem_interactions=enable_sem,
		enable_param_input=enable_param
	)
	return "aligned_lstm", model



class LogGrouper:
	def __init__(self, checkpoint_path: str | Path, device: str = "cpu", min_match_prob: float = 0.5, skip_loading: bool = False):
		"""Initialize and load a pair model from an absolute path.

		checkpoint_path: absolute path to a .pt file OR a folder containing model.pt
		device: torch device string, e.g. 'cpu' or 'cuda'
		min_match_prob: if the highest equality probability is below this threshold,
			create a new template instead of matching an existing one.
		skip_loading: if True, bypass model loading. Useful for ID management only.
		"""
		self.device = torch.device(device)
		self.min_match_prob = float(min_match_prob)
		self._templates: List[TemplateEntry] = []
		self._next_id = 1

		# If skip_loading is True, we don't load the model.
		# This is useful for CacheOnly mode where we just use LogGrouper for ID management.
		if skip_loading:
			self.model = None
			self._model_name = "Skipped"
			self.vocab = build_vocab_map() # Vocab is still needed for _add_template if it's called
			return

		p = Path(checkpoint_path)
		if not p.is_absolute():
			raise ValueError("Please provide an absolute checkpoint path.")
		ckpt_file = _resolve_checkpoint_path(p)

		state = torch.load(ckpt_file, map_location=self.device)
		sd = _extract_state_dict(state)

		# Prefer config.json next to the checkpoint if present
		cfg_path = ckpt_file.parent / "config.json"
		self._model_name: str
		if cfg_path.exists():
			import json
			with cfg_path.open("r", encoding="utf-8") as f:
				cfg_file = json.load(f)
			self._model_name, self.model = _make_model_from_cfg(cfg_file)
		else:
			# Throw error if config is missing
			raise RuntimeError(f"Missing config.json next to checkpoint: {cfg_path}")

		# Load weights (be permissive if minor mismatches)
		try:
			self.model.load_state_dict(sd)
		except Exception:
			clean = {k.replace("module.", ""): v for k, v in sd.items()}
			self.model.load_state_dict(clean, strict=False)

		self.model.to(self.device).eval()

		# Encoder state
		self.vocab = build_vocab_map()

		# Templates storage
		self._templates: List[TemplateEntry] = []
		self._next_id = 1
		self.min_match_prob = float(min_match_prob)

	# Public API
	def group(self, text: str) -> Tuple[int, str]:
		"""Assign a group to `text` and return (group_id, adjusted_template).

		If no templates exist yet, a new template is created with this text as example.
		"""
		if not self._templates:
			tid = self._add_template(text)
			# First item matches itself; template is the text
			return tid, text

		# Model scoring over all current examples
		if len(self._templates) % 10 == 0:
			print(f"DEBUG: LogGrouper scanning {len(self._templates)} templates...", file=sys.stderr) 
		_, probs = self._best_match_index(text)
		# Threshold filter: candidates are those with prob >= min_match_prob
		candidates = [i for i, p in enumerate(probs) if p >= self.min_match_prob]
		if not candidates:
			# No sufficiently confident matches -> create new template
			tid = self._add_template(text)
			return tid, text

		# Among candidates, choose the one with most equal tokens (tie-breaker: higher prob, then lower id)
		best_choice = None
		best_equal = -1
		best_prob = -1.0
		for idx in candidates:
			eq = _count_equal_tokens(self._templates[idx].example, text)
			p = probs[idx]
			if (eq > best_equal) or (eq == best_equal and p > best_prob) or (
				eq == best_equal and p == best_prob and self._templates[idx].id < self._templates[best_choice].id if best_choice is not None else True
			):
				best_choice = idx
				best_equal = eq
				best_prob = p

		# Safety fallback (shouldn't happen) if best_choice remained None
		if best_choice is None:
			best_choice = max(range(len(probs)), key=lambda i: probs[i])

		entry = self._templates[best_choice]
		adjusted = _make_adjusted_template(entry.template, text)
		adjusted = _make_adjusted_template(entry.template, text)
		# Prevent degenerate templates that are only wildcard(s)
		if _is_degenerate_template(adjusted):
			# This line can't belong to the same group; start a new template
			tid = self._add_template(text)
			return tid, text
		# If the adjusted template differs from the current cached template, update it
		if adjusted != entry.template:
			entry.template = adjusted
		return entry.id, adjusted

	def templates(self) -> List[Tuple[int, str]]:
		"""Return list of (id, example) currently stored."""
		return [(t.id, t.example) for t in self._templates]

	def update_template(self, gid: int, new_template: str) -> None:
		"""Update the template for a given group ID."""
		# Linear search is fine since we update only occasionally
		for entry in self._templates:
			if entry.id == gid:
				entry.template = new_template
				return
		# If not found, ignore (or raise, but ignore is safer for cache consistency)


	# Internal helpers
	def _add_template(self, example: str) -> int:
		tid = self._next_id
		self._next_id += 1
		entry = TemplateEntry(id=tid, example=str(example), template=str(example))
		self._templates.append(entry)
		return tid

	def _best_match_index(self, text: str) -> Tuple[int, List[float]]:
		"""Return (best_index, prob_equal_list) using AlignedLogLSTM model scores."""
		# 0. Normalize inputs (Central fix for model consistency)
		norm_a = normalize_line(text)
		ids_a = encode_chars(norm_a, self.vocab)
		
		items = []
		for entry in self._templates:
			# 1. Align sequences on normalized text
			norm_b = normalize_line(entry.example)
			ids_b = encode_chars(norm_b, self.vocab)
			aligned_a, aligned_b = align_logs(ids_a, ids_b, GAP_IDX)
			
			# 2. Extract global features from normalized text
			gfe = extract_global_features(norm_a, norm_b, aligned_a, aligned_b)

			
			items.append({
				"seq_a": torch.tensor(aligned_a, dtype=torch.long),
				"seq_b": torch.tensor(aligned_b, dtype=torch.long),
				"global_features": torch.tensor(gfe, dtype=torch.float)
			})


		# Manual batching (simplified for inference)
		# For performance with many templates, we should use a proper DataLoader or batching.
		# But usually BGL/Mac etc. have < 1000 templates. 
		# Padding for the batch:
		max_len = max(len(it["seq_a"]) for it in items)
		batch_seq_a = []
		batch_seq_b = []
		batch_gfe = []
		
		for it in items:
			curr_len = len(it["seq_a"])
			pad_len = max_len - curr_len
			batch_seq_a.append(F.pad(it["seq_a"], (0, pad_len), value=PADDING_IDX))
			batch_seq_b.append(F.pad(it["seq_b"], (0, pad_len), value=PADDING_IDX))
			batch_gfe.append(it["global_features"])
			
		tensor_a = torch.stack(batch_seq_a).to(self.device)
		tensor_b = torch.stack(batch_seq_b).to(self.device)
		tensor_gfe = torch.stack(batch_gfe).to(self.device)

		with torch.no_grad():
			logits = self.model(tensor_a, tensor_b, tensor_gfe)  # (N, 1)
			prob = torch.sigmoid(logits).squeeze(-1)  # probability of equality
			
		probs = prob.cpu().tolist()
		best_idx = int(torch.argmax(prob).item())
		return best_idx, probs



__all__ = ["LogGrouper"]

