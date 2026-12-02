"""Label knowledge graph: example emails connected to their intent, artifact and topic nodes.

The v1 graph only returned examples matching the exact intersection of predicted intents and
artifacts, which silently returned nothing for any new combination. Here every example gets a soft
overlap score (weighted Jaccard with partial credit for interchangeable labels), so retrieval
degrades gracefully, and the score is fused with semantic similarity by the pipeline.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from app.taxonomy import EQUIVALENT

EQUIV_CREDIT = 0.6
INTENT_WEIGHT = 0.5
ARTIFACT_WEIGHT = 0.4
TOPIC_WEIGHT = 0.1


@dataclass
class Example:
    id: str
    subject: str
    sender: str
    body: str
    reply: str
    intents: list[str]
    artifacts: list[str]
    topic: str = ""
    source: str = "dataset"  # dataset | user

    @property
    def search_text(self) -> str:
        return f"{self.subject}\n{self.body}"


@dataclass
class LabelGraph:
    # adjacency: "intent:schedule" -> {example ids}; example id -> {label nodes}
    label_to_examples: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    example_to_labels: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def add(self, ex: Example) -> None:
        nodes = {f"intent:{i}" for i in ex.intents} | {f"artifact:{a}" for a in ex.artifacts}
        if ex.topic:
            nodes.add(f"topic:{ex.topic}")
        for node in nodes:
            self.label_to_examples[node].add(ex.id)
        self.example_to_labels[ex.id] |= nodes

    def neighbors(self, label_node: str) -> set[str]:
        return set(self.label_to_examples.get(label_node, set()))

    def stats(self) -> dict[str, int]:
        return {"label_nodes": len(self.label_to_examples), "example_nodes": len(self.example_to_labels),
                "edges": sum(len(v) for v in self.example_to_labels.values())}

    @staticmethod
    def _overlap(query: set[str], target: set[str]) -> float:
        if not query and not target:
            return 1.0
        if not query or not target:
            return 0.0
        credit = 0.0
        for q in query:
            if q in target:
                credit += 1.0
            elif EQUIVALENT.get(q, set()) & target:
                credit += EQUIV_CREDIT
        return credit / len(query | target)

    def score(self, example_id: str, intents: list[str], artifacts: list[str], topic: str = "") -> float:
        labels = self.example_to_labels.get(example_id, set())
        ex_intents = {n.split(":", 1)[1] for n in labels if n.startswith("intent:")}
        ex_artifacts = {n.split(":", 1)[1] for n in labels if n.startswith("artifact:")}
        s = INTENT_WEIGHT * self._overlap(set(intents), ex_intents)
        s += ARTIFACT_WEIGHT * self._overlap(set(artifacts), ex_artifacts)
        if topic:
            s += TOPIC_WEIGHT * (1.0 if f"topic:{topic}" in labels else 0.0)
        else:
            s /= INTENT_WEIGHT + ARTIFACT_WEIGHT
        return s

    def candidates(self, intents: list[str], artifacts: list[str]) -> set[str]:
        """Examples sharing at least one label (or an equivalent label) with the query."""
        out: set[str] = set()
        for i in intents:
            for lbl in {i} | EQUIVALENT.get(i, set()):
                out |= self.neighbors(f"intent:{lbl}")
        for a in artifacts:
            for lbl in {a} | EQUIVALENT.get(a, set()):
                out |= self.neighbors(f"artifact:{lbl}")
        return out
