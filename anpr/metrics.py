"""Plate-level metrics: exact match and character error rate (CER)."""
from __future__ import annotations

import math
import re


def normalize(text: str | None) -> str:
    """Upper-cases and drops spaces, dashes and other separators: '34 ABC 123' -> '34ABC123'."""
    return re.sub(r"[^0-9A-Z]", "", (text or "").upper())


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(predictions: list[str], references: list[str]) -> float:
    """Total edits divided by total reference characters (corpus-level CER)."""
    pairs = [(normalize(p), normalize(r)) for p, r in zip(predictions, references, strict=True)]
    chars = sum(len(r) for _, r in pairs)
    return sum(edit_distance(p, r) for p, r in pairs) / chars if chars else 0.0


def exact_match(predictions: list[str], references: list[str]) -> float:
    pairs = list(zip(predictions, references, strict=True))
    return sum(normalize(p) == normalize(r) for p, r in pairs) / len(pairs) if pairs else 0.0


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return s[k]
