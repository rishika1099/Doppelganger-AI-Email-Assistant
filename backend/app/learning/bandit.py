"""Contextual Thompson-sampling bandit over generation strategies.

Each *arm* is a generation strategy (how many examples to show, temperature, graph vs semantic weight,
how many candidates to sample). The *context* is the email topic. The *reward* is how little the user
had to edit the draft before sending it (1.0 = sent as-is), observed through /api/feedback.

Rewards are in [0, 1], so we use Beta posteriors with fractional updates (a standard trick for
Bernoulli Thompson sampling with bounded rewards). Per-topic posteriors are shrunk toward a global
posterior, so a new topic starts from what worked elsewhere instead of from scratch.
"""
from __future__ import annotations

import json
import random
import threading
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Strategy:
    name: str
    top_k: int
    temperature: float
    graph_weight: float
    n_candidates: int


DEFAULT_STRATEGIES: tuple[Strategy, ...] = (
    Strategy("balanced", top_k=4, temperature=0.4, graph_weight=0.55, n_candidates=1),
    Strategy("style-heavy", top_k=6, temperature=0.3, graph_weight=0.35, n_candidates=1),
    Strategy("label-precise", top_k=3, temperature=0.2, graph_weight=0.8, n_candidates=1),
    Strategy("best-of-3", top_k=4, temperature=0.8, graph_weight=0.55, n_candidates=3),
)

PRIOR = (1.0, 1.0)
GLOBAL = "__global__"
SHRINK = 0.5  # weight of the global posterior's evidence added to a topic's posterior


class ThompsonBandit:
    def __init__(self, strategies: tuple[Strategy, ...] = DEFAULT_STRATEGIES, state_path: Path | None = None,
                 seed: int | None = None, max_candidates: int = 3):
        self.strategies = {s.name: s for s in strategies if s.n_candidates <= max_candidates}
        self.state_path = state_path
        self.rng = random.Random(seed)
        self._lock = threading.Lock()
        # context -> arm -> [alpha, beta, pulls]
        self.state: dict[str, dict[str, list[float]]] = {}
        if state_path and state_path.is_file():
            try:
                self.state = json.loads(state_path.read_text())
            except (json.JSONDecodeError, OSError):
                self.state = {}

    def _params(self, ctx: str, arm: str) -> list[float]:
        return self.state.setdefault(ctx, {}).setdefault(arm, [PRIOR[0], PRIOR[1], 0])

    def _posterior(self, ctx: str, arm: str) -> tuple[float, float]:
        g = self._params(GLOBAL, arm)
        if ctx == GLOBAL:
            return g[0], g[1]
        t = self._params(ctx, arm)
        return t[0] + SHRINK * (g[0] - PRIOR[0]), t[1] + SHRINK * (g[1] - PRIOR[1])

    def select(self, context: str = "") -> Strategy:
        ctx = context or GLOBAL
        with self._lock:
            samples = {arm: self.rng.betavariate(*self._posterior(ctx, arm)) for arm in self.strategies}
        return self.strategies[max(samples, key=samples.get)]

    def update(self, arm: str, reward: float, context: str = "") -> None:
        if arm not in self.strategies:
            return
        r = min(1.0, max(0.0, reward))
        with self._lock:
            for ctx in {context or GLOBAL, GLOBAL}:
                p = self._params(ctx, arm)
                p[0] += r
                p[1] += 1.0 - r
                p[2] += 1
            self._save()

    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def summary(self) -> dict:
        """Posterior mean reward and pull count per arm (global context)."""
        out = {}
        with self._lock:
            for arm, s in self.strategies.items():
                a, b = self._posterior(GLOBAL, arm)
                out[arm] = {"mean_reward": round(a / (a + b), 3), "pulls": int(self._params(GLOBAL, arm)[2]),
                            **{k: v for k, v in asdict(s).items() if k != "name"}}
        return out
