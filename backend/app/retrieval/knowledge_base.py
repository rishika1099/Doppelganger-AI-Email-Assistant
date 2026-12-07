"""Loads the example emails and knowledge snippets and keeps the indexes in sync."""
from __future__ import annotations

import csv
import json
import logging
import threading
import uuid
from pathlib import Path

from app.retrieval.embedder import Embedder
from app.retrieval.graph import Example, LabelGraph
from app.retrieval.index import Hit, HybridIndex

logger = logging.getLogger(__name__)


def _load_examples(path: Path, source: str) -> list[Example]:
    if not path.is_file():
        return []
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        labels = r.get("labels", {})  # also accept nested {"labels": {...}} rows
        out.append(Example(
            id=str(r.get("id") or uuid.uuid4()),
            subject=r.get("subject", ""),
            sender=r.get("sender") or r.get("sender_email", ""),
            body=r.get("body") or r.get("prospect_email", ""),
            reply=r.get("reply", ""),
            intents=list(r.get("intents") or labels.get("intents") or []),
            artifacts=list(r.get("artifacts") or labels.get("artifacts") or []),
            topic=r.get("topic") or labels.get("topic", ""),
            source=source,
        ))
    return out


class KnowledgeBase:
    def __init__(self, embedder: Embedder, data_dir: Path, user_examples_path: Path, facts: list[str]):
        self.embedder = embedder
        self.user_examples_path = user_examples_path
        self._lock = threading.Lock()

        self.examples: list[Example] = []
        self.by_id: dict[str, Example] = {}
        self.graph = LabelGraph()
        self.example_index = HybridIndex(embedder)
        self.knowledge: list[str] = []
        self.knowledge_index = HybridIndex(embedder)

        examples = _load_examples(data_dir / "examples.json", "dataset")
        examples += _load_examples(user_examples_path, "user")
        self._add_examples(examples)

        knowledge = list(facts)
        kpath = data_dir / "knowledge.csv"
        if kpath.is_file():
            with kpath.open(encoding="utf-8") as f:
                knowledge += [f"Q: {r['question']}\nA: {r['answer']}" for r in csv.DictReader(f)]
        self.knowledge = knowledge
        self.knowledge_index.add(knowledge)
        logger.info("Indexed %d examples, %d knowledge snippets (%s), graph %s", len(self.examples),
                    len(knowledge), embedder.name, self.graph.stats())

    def _add_examples(self, examples: list[Example]) -> None:
        for ex in examples:
            self.graph.add(ex)
            self.by_id[ex.id] = ex
        self.examples.extend(examples)
        self.example_index.add([ex.search_text for ex in examples])

    def add_user_example(self, ex: Example) -> None:
        """Persist a reply the user actually sent and make it retrievable immediately."""
        with self._lock:
            self.user_examples_path.parent.mkdir(parents=True, exist_ok=True)
            with self.user_examples_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "id": ex.id, "subject": ex.subject, "sender": ex.sender, "body": ex.body, "reply": ex.reply,
                    "intents": ex.intents, "artifacts": ex.artifacts, "topic": ex.topic,
                }, ensure_ascii=False) + "\n")
            self._add_examples([ex])

    def search_examples(self, query: str, k: int) -> list[tuple[Example, Hit]]:
        return [(self.examples[h.idx], h) for h in self.example_index.search(query, k)]

    def dense_example_scores(self, query: str):
        return self.example_index.dense_scores(query)

    def search_knowledge(self, query: str, k: int) -> list[tuple[str, Hit]]:
        return [(self.knowledge[h.idx], h) for h in self.knowledge_index.search(query, k)]
