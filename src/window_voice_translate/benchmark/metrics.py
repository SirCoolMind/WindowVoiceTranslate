"""Korean character accuracy metrics (1:1 port of Android AccuracyMetrics.kt)."""

from __future__ import annotations

import re

_PUNCT_AND_SPACE_RE = re.compile(r"[\s\.,!?~'\"“”‘’…\-:;()\[\]{}/\\]+")


def normalize_korean(text: str) -> str:
    return _PUNCT_AND_SPACE_RE.sub("", text.strip()).lower()


def _levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        ca = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def character_accuracy_percent(expected: str, actual: str) -> float:
    """Character Accuracy % = (1 - CER) * 100 after stripping whitespace & punctuation."""
    ref = normalize_korean(expected)
    hyp = normalize_korean(actual)
    if not ref:
        return 100.0 if not hyp else 0.0
    if not hyp:
        return 0.0
    dist = _levenshtein(ref, hyp)
    cer = dist / float(len(ref))
    return max(0.0, min(1.0, 1.0 - cer)) * 100.0
