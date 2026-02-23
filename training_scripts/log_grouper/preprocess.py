from __future__ import annotations

import re
from typing import List, Tuple, Pattern


_RULES: List[Tuple[Pattern[str], str]] = [
]

# Collapse runs of whitespace to a single space
_WS_COLLAPSE = re.compile(r"\s+")


def normalize_line(text: str) -> str:
    if text is None:
        return ""
    s = str(text)

    # Apply ordered rules
    for patt, repl in _RULES:
        s = patt.sub(repl, s)

    # Collapse whitespace and trim
    s = _WS_COLLAPSE.sub(" ", s).strip()
    return s


__all__ = ["normalize_line"]
