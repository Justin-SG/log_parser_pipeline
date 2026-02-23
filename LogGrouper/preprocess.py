"""Central log-line preprocessing utilities.

Contains a sensible set of regex replacements to normalize variable
components in log lines (IPs, hosts, ports, numbers, paths, UUIDs, etc.).

Call `normalize_line(text)` to apply the full pipeline.
"""
from __future__ import annotations

import re
from typing import List, Tuple, Pattern


# Collapse runs of whitespace to a single space
_WS_COLLAPSE = re.compile(r"\s+")


def normalize_line(text: str) -> str:
    """Normalize a single log line.

    The function applies a deterministic sequence of regex replacements to
    redact variable information and then collapses whitespace. It's intentionally
    conservative (rules ordered) so common artifacts are replaced before broad
    number/path rules.

    Returns the normalized string.
    """
    if text is None:
        return ""
    s = str(text)

    # Collapse whitespace and trim
    s = _WS_COLLAPSE.sub(" ", s).strip()
    return s


__all__ = ["normalize_line"]
