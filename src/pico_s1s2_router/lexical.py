import re
import unicodedata
from typing import List


def kata_to_hira(text: str) -> str:
    """Normalize NFKC and convert full-width Katakana to Hiragana."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c
        for c in text
    )


def char_ngrams(text: str, min_n: int = 2, max_n: int = 3) -> List[str]:
    """Generate character n-grams for Japanese lexical BM25s matching."""
    t = re.sub(r"\s+", "", kata_to_hira(text.lower()))
    grams: List[str] = []
    for n in range(min_n, max_n + 1):
        grams.extend(t[i : i + n] for i in range(max(0, len(t) - n + 1)))
    return grams or ["_empty_"]
