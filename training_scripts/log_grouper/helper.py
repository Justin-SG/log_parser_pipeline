from typing import Dict
import string

PADDING_IDX = 0
UNK_IDX = 1
GAP_IDX = 2
CLS_TOKEN = "<CLS>"
CLS_IDX = len(string.printable) + 3


def build_vocab_map(include_cls_token: bool = False) -> Dict[str, int]:
    """Return character-level vocab with optional CLS token slot."""

    vocab_chars = string.printable  # digits, letters, punctuation, whitespace
    vocab = {"<PAD>": PADDING_IDX, "<UNK>": UNK_IDX, "<GAP>": GAP_IDX}
    for idx, ch in enumerate(vocab_chars, start=3):
        vocab[ch] = idx

    if include_cls_token:
        vocab[CLS_TOKEN] = len(vocab)

    return vocab
