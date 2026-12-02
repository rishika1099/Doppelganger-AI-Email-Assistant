"""Rewards.

- `edit_reward`: the online RL signal. How close the sent reply is to the draft we produced.
- `RewardModel`: a cheap, transparent reward model used for best-of-N reranking of candidates
  before the user sees anything (rejection sampling). Features are things we know correlate with
  drafts users keep: it delivers the needed artifacts, invents nothing, sounds like the user's past
  replies, has a length similar to theirs, and greets the sender by name.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

import numpy as np

from app.guard import GuardResult
from app.retrieval.embedder import Embedder

_WS = re.compile(r"\s+")


def edit_reward(draft: str, final: str) -> float:
    """1.0 if sent unchanged, ~0 if rewritten. Word-level similarity, robust to whitespace edits."""
    a, b = _WS.sub(" ", draft).strip().split(" "), _WS.sub(" ", final).strip().split(" ")
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio()


@dataclass
class RewardWeights:
    coverage: float = 0.35
    clean: float = 0.25
    style: float = 0.2
    length: float = 0.1
    greeting: float = 0.1


class RewardModel:
    def __init__(self, embedder: Embedder, weights: RewardWeights | None = None):
        self.embedder = embedder
        self.w = weights or RewardWeights()

    def score(self, candidate: GuardResult, *, needed: list[str], example_replies: list[str],
              sender_name: str) -> tuple[float, dict[str, float]]:
        text = candidate.text
        coverage = (sum(a in candidate.used_artifacts for a in needed) / len(needed)) if needed else 1.0
        # The guard appends missing artifacts, so "coverage" is always met; penalise needing the patch.
        patched = any(w.startswith("Added missing") for w in candidate.warnings)
        invented = sum(("invented" in w) or ("unavailable" in w) for w in candidate.warnings)
        clean = max(0.0, 1.0 - 0.5 * invented - (0.3 if patched else 0.0))

        style = 0.5
        length = 1.0
        if example_replies:
            vecs = self.embedder.encode([text, *example_replies])
            style = float(np.clip(np.max(vecs[1:] @ vecs[0]), 0, 1))
            target = float(np.median([len(r.split()) for r in example_replies]))
            n = len(text.split())
            length = float(np.exp(-abs(np.log((n + 1) / (target + 1)))))  # 1 when equal, 0.5 at 2x off

        first_line = text.split("\n", 1)[0].lower()
        greeting = 1.0 if (sender_name and sender_name.lower() in first_line) or not sender_name else 0.4

        parts = {"coverage": coverage, "clean": clean, "style": style, "length": length, "greeting": greeting}
        total = sum(getattr(self.w, k) * v for k, v in parts.items())
        return round(total, 4), {k: round(v, 3) for k, v in parts.items()}
