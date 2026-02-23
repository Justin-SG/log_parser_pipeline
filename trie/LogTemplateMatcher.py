import re
from typing import Dict, List, Tuple, Optional


class LogTemplateMatcher:
    """Efficient log template matcher using a character-level Trie.

    Notes
    -----
    * Wildcard token '<*>' (self._WILDCARD) matches ZERO OR MORE characters in
      the target log line (the earlier doc claimed exactly one, but behavior
      and tests depend on 0..N). Matching prefers exact literal edges; wildcard
      expansions are explored via an explicit backtracking stack for greedy yet
      correct resolution.
    * Matching operates in O(L) typical time (L = log line length) with added
      cost proportional to the number/placement of wildcards.
    * Templates are stored verbatim at terminal nodes; first successful path
      returns the stored template string.
    """

    _END_MARKER = "_template_end_"
    _WILDCARD = "<*>"
    _WS_COLLAPSE_RE = re.compile(r" {2,}")

    def __init__(self, templates: List[str]):
        self.trie: Dict[str, Dict] = {}
        self.template_count = 0
        if templates:
            self._build_trie(templates)

    # ---------------------------------------------------------------------
    # Template management
    # ---------------------------------------------------------------------
    def _normalize(self, text: str) -> str:
        if not text:
            return ""  # fast-path
        return self._WS_COLLAPSE_RE.sub(" ", text).strip()

    def _tokenize(self, text: str) -> List[str]:
        """Split template into tokens: wildcard token or single literal char.

        We operate at character granularity to allow arbitrary character-level
        wildcard absorption (spaces included), mirroring prior implementation.
        """
        text = self._normalize(text)
        if not text:
            return []
        tokens: List[str] = []
        i = 0
        while i < len(text):
            if text.startswith(self._WILDCARD, i):
                tokens.append(self._WILDCARD)
                i += len(self._WILDCARD)
            else:
                tokens.append(text[i])
                i += 1
        return tokens

    def _build_trie(self, templates: List[str]) -> None:
        for tpl in templates:
            self.add_template(tpl)

    def add_template(self, template: str) -> None:
        tokens = self._tokenize(template)
        node = self.trie
        for tok in tokens:
            node = node.setdefault(tok, {})
        if self._END_MARKER not in node:  # ignore duplicates
            node[self._END_MARKER] = template
            self.template_count += 1

    def remove_template(self, template: str) -> bool:
        tokens = self._tokenize(template)
        node = self.trie
        stack: List[Tuple[Dict, str]] = []
        for tok in tokens:
            if tok not in node:
                return False
            stack.append((node, tok))
            node = node[tok]  # type: ignore[index]
        if self._END_MARKER not in node:
            return False
        del node[self._END_MARKER]
        self.template_count -= 1
        # prune empty chain back up
        for parent, tok in reversed(stack):
            child = parent[tok]
            if child:  # still has children
                break
            del parent[tok]
        return True

    def update_template(self, old_template: str, new_template: str) -> bool:
        removed = self.remove_template(old_template)
        self.add_template(new_template)
        return removed

    # ---------------------------------------------------------------------
    # Matching
    # ---------------------------------------------------------------------
    def match(self, log_line: str) -> Optional[str]:
        """Return matching template or None.

        Order:
          1. If wildcard present, push consuming path (idx+1)
          2. Try exact literal at current node
          3. Try zero-length wildcard + immediate literal (child of wildcard node)
          4. Otherwise advance/backtrack via _advance_wildcard
        """
        if not self.trie:
            return None
        line = self._normalize(log_line)
        idx = 0
        node: Dict = self.trie
        backtrack: List[Tuple[Dict, int]] = []

        while True:
            # End-of-line checks
            if idx == len(line):
                if self._END_MARKER in node:
                    return node[self._END_MARKER]  # type: ignore[index]
                # Allow trailing zero-length wildcard
                if (self._WILDCARD in node and
                        self._END_MARKER in node[self._WILDCARD]):  # type: ignore[index]
                    return node[self._WILDCARD][self._END_MARKER]  # type: ignore[index]
                adv = self._advance_wildcard(line, backtrack)
                if adv:
                    node, idx = adv
                    continue
                return None

            ch = line[idx]

            # 1) Push consuming wildcard alternative
            wnode = None
            if self._WILDCARD in node:
                wnode = node[self._WILDCARD]  # type: ignore[index]
                backtrack.append((wnode, idx + 1))

            # 2) Exact literal
            if ch in node:
                node = node[ch]  # type: ignore[index]
                idx += 1
                continue

            # 3) Zero-length wildcard + immediate literal
            if wnode is not None and ch in wnode:
                node = wnode[ch]  # type: ignore[index]
                idx += 1
                continue

            # 4) Advance/backtrack
            adv = self._advance_wildcard(line, backtrack)
            if adv:
                node, idx = adv
                continue
            return None

    def _advance_wildcard(self, line: str, backtrack: List[Tuple[Dict, int]]) -> Optional[Tuple[Dict, int]]:
        """Pop wildcard states until one can progress.

        Each backtrack entry is (wildcard_node, next_index_after_chars_consumed).
        Strategy:
          - If at end and terminal, accept (return node, idx)
          - If char available:
              * If literal edge exists from node, re-push extended consumption
                (node, idx+1) to allow the wildcard to absorb more later,
                then return (child, idx+1)
              * Else extend wildcard consumption by pushing (node, idx+1)
                and continue popping.
        """
        while backtrack:
            node, idx = backtrack.pop()

            # End-of-line acceptance
            if idx == len(line):
                if self._END_MARKER in node:
                    return node, idx
                # Also allow zero-length trailing wildcard under this node
                if (self._WILDCARD in node and
                        self._END_MARKER in node[self._WILDCARD]):  # type: ignore[index]
                    return node[self._WILDCARD], idx  # type: ignore[index]
                continue

            ch = line[idx]
            # Literal continuation possible
            if ch in node:
                # Re-add state to allow further wildcard expansion later
                backtrack.append((node, idx + 1))
                return node[ch], idx + 1  # type: ignore[index]

            # Could not match literal here -> try letting wildcard consume another char
            if idx < len(line):
                backtrack.append((node, idx + 1))
                continue

        return None
    
    '''
    def _pop_backtrack(self, line: str, backtrack: list[tuple[dict, int]]) -> tuple[dict, int] | None:
        """
        Pop last wildcard entry and expand by one char if possible.
        """
        while backtrack:
            node, idx = backtrack.pop()
            # can expand only if next char exists and isn't whitespace
            if idx < len(line) and line[idx] != ' ':
                # record further expansion point
                backtrack.append((node, idx + 1))
                return node, idx
        return None
    '''
    
    
    
    
    

    def print_trie(self):
        """Print the whole trie, collapsing single‑child chains."""
        self._print_node(self.trie, indent_str="", pending_str="")

    def _print_node(self, node: dict, indent_str: str, pending_str: str):
        """
        :param node:       current trie sub‑dict
        :param indent_str: characters already printed (indentation)
        :param pending_str: accumulated tokens since last branch
        """
        # 1) If this node is terminal, print it now
        if self._END_MARKER in node:
            print(f"{indent_str}{pending_str} -> \"{node[self._END_MARKER]}\"")

        # 2) Gather real children (ignore the end marker)
        children = [(tok, child) for tok, child in node.items()
                    if tok != self._END_MARKER]
        if not children:
            return

        # 3) If exactly one child, defer printing (extend pending_str)
        if len(children) == 1:
            tok, child = children[0]
            self._print_node(child,
                             indent_str=indent_str,
                             pending_str=pending_str + tok)
        else:
            # 4) On a branch: flush any pending_str first
            if pending_str:
                print(f"{indent_str}{pending_str}")
                indent_str += pending_str
                pending_str = ""
            # 5) Print each branch edge and recurse
            for tok, child in children:
                print(f"{indent_str}{tok}")
                self._print_node(child,
                                 indent_str=indent_str + tok,
                                 pending_str="")

# Example Usage
def main():
    templates = [
        "A <*> E",
        "A B C",
        "A BC D"
    ]
    matcher = LogTemplateMatcher(templates)
    log = "A BCD E"
    print(log, "=>", matcher.match(log))
    
    '''
    templates = [
        "<*>:<*> Served block <*> to <*>",
        "<*>:<*> Starting thread to transfer block <*> to <*>:<*>",
        "<*>:<*>:Got exception while serving <*> to <*>:",
        "Service <*> starting...",
        "Service <*> shutting down."
    ]
    matcher = LogTemplateMatcher(templates)
    print(f"Built trie for {matcher.template_count} templates.")
    test_logs = [
        "10.0.0.1:INFO Served block blk_12345 to 192.168.1.100",
        "DatabaseService shutting down.",
        "Unknown line"
    ]
    for log in test_logs:
        print(log, "=>", matcher.match(log))
    
    matcher.print_trie()
    '''

if __name__ == '__main__':
    main()
