from __future__ import annotations

import re
from pathlib import Path

from typing import Dict, Tuple, Optional

from LogGrouper.LogGrouper import LogGrouper
from trie.LogTemplateMatcher import LogTemplateMatcher


class HybridParser:
	"""Wraps a trie cache and a LogGrouper. For each log line:
	- Try fast path via trie; if a template matches, return that group.
	- Otherwise, delegate to LogGrouper (threshold + model + adjustment).
	- Keep the trie and mappings in sync with the latest templates.
	"""

	def __init__(
		self,
		checkpoint_path: str | Path,
		device: str = "cpu",
		min_match_prob: float = 0.5,
		param_id_checkpoint: str | Path | None = None,
		use_grouper: bool = True,
		use_param_identifier: bool = False,
		rex: List[str] = None
	):
		self.use_grouper = use_grouper
		self.rex = [re.compile(r) for r in (rex or [])]
		self.grouper = None
		
		if self.use_grouper:
			self.grouper = LogGrouper(checkpoint_path=checkpoint_path, device=device, min_match_prob=min_match_prob)
		else:
			# Initialize without model loading (for ID tracking)
			self.grouper = LogGrouper(checkpoint_path=checkpoint_path, device=device, min_match_prob=min_match_prob, skip_loading=True)

		# Optional ParamIdentifier
		self.param_identifier = None
		if use_param_identifier and param_id_checkpoint:
			from HybridParser.ParamIdentifierInference import ParamIdentifierInference
			self.param_identifier = ParamIdentifierInference(
				checkpoint_path=param_id_checkpoint,
				device=device
			)


		# Mappings between templates and group ids (owned here)
		self._tpl_to_group: Dict[str, int] = {}
		self._group_to_tpl: Dict[int, str] = {}

		# Trie over current templates (owned here)
		self._matcher = LogTemplateMatcher([])

	def bootstrap_cache(self, templates: List[str]) -> None:
		"""Pre-load the cache with known templates.
		
		This expects a list of unique template strings.
		It will assign them IDs (using the Grouper to manage IDs) and build the Trie.
		"""
		for tpl in templates:
			if not tpl: continue
			# We use the internal grouper to maintain ID consistency
			# Use _add_template to inject it. 
			# NOTE: _add_template expects 'example' text, but here we have the template itself.
			# For the cache, this is fine.
			if tpl not in self._tpl_to_group:
				tid = self.grouper._add_template(tpl)
				# Update the entry in grouper to be the actual template (in case it differs from 'example' logic)
				# _add_template sets example=tpl, template=tpl.
				
				# Update HybridParser mappings
				self._tpl_to_group[tpl] = tid
				self._group_to_tpl[tid] = tpl
				
		self._rebuild_trie()

	def _rebuild_trie(self) -> None:
		self._matcher = LogTemplateMatcher(list(self._tpl_to_group.keys()))

	def _apply_regexes(self, text: str) -> str:
		if not self.rex:
			return text
		for rx in self.rex:
			text = rx.sub("<*>", text)
		return text

	def _is_degenerate_template(self, tpl: str) -> bool:
		if not tpl or tpl == "<*>":
			return True
		reduced = tpl.replace("<*>", "")
		return not any(ch.isalnum() for ch in reduced)

	def group(self, text: str) -> Tuple[int, str]:
		"""Group a single log line. Returns (group_id, template)."""
		# Fast path via trie
		if self._tpl_to_group:
			match_tpl: Optional[str] = self._matcher.match(text)
			if match_tpl:
				gid = self._tpl_to_group.get(match_tpl)
				if gid is not None and not self._is_degenerate_template(match_tpl):
					return gid, match_tpl
				
				# Safety fallback
				if gid is not None:
					self._tpl_to_group.pop(match_tpl, None)
					self._group_to_tpl.pop(gid, None)
					self._matcher.remove_template(match_tpl)

		# Fallback Logic: Use raw text for statistical models
		if not self.use_grouper:
			gid = self.grouper._add_template(text)
			tpl = text
		else:
			gid, tpl = self.grouper.group(text)
		
		# Refinement via ParamIdentifier if it's a new local group
		is_new_locally = (gid not in self._group_to_tpl)
		if is_new_locally and self.param_identifier:
			if tpl == text:
				refined_tpl = self.param_identifier.infer(text)
				if refined_tpl != tpl:
					self.grouper.update_template(gid, refined_tpl)
					tpl = refined_tpl


		# Ensure the final template is normalized via regex before caching
		tpl = self._apply_regexes(tpl)


		# Sync cache and mappings
		prev_tpl = self._group_to_tpl.get(gid)
		if prev_tpl != tpl:
			if prev_tpl is not None:
				self._tpl_to_group.pop(prev_tpl, None)
				self._matcher.remove_template(prev_tpl)
			
			if not self._is_degenerate_template(tpl):
				self._tpl_to_group[tpl] = gid
				self._group_to_tpl[gid] = tpl
				self._matcher.add_template(tpl)
			else:
				self._group_to_tpl[gid] = tpl
		return gid, tpl
