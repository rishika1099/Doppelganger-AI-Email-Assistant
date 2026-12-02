"""Dependency-free metrics for reply generation."""
from __future__ import annotations

import re

from app.taxonomy import EQUIVALENT

_WORD = re.compile(r"[a-z0-9]+")


def label_prf(pred: list[str], gold: list[str], lenient: bool = True) -> dict[str, float]:
    """Precision / recall / F1 / exact match for a label set. `lenient` credits interchangeable labels."""
    p, g = set(pred), set(gold)
    if lenient:
        p = {x if x in g or not (EQUIVALENT.get(x, set()) & g) else next(iter(EQUIVALENT[x] & g)) for x in p}
    if not p and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": 1.0}
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "exact": float(p == g)}


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(generated: str, reference: str) -> float:
    g, r = _WORD.findall(generated.lower()), _WORD.findall(reference.lower())
    lcs = _lcs(g, r)
    if not lcs:
        return 0.0
    prec, rec = lcs / len(g), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_1(generated: str, reference: str) -> float:
    from collections import Counter

    g, r = Counter(_WORD.findall(generated.lower())), Counter(_WORD.findall(reference.lower()))
    overlap = sum((g & r).values())
    if not overlap:
        return 0.0
    prec, rec = overlap / sum(g.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
