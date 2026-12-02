"""Hybrid (dense + BM25) in-memory index with reciprocal rank fusion.

The original project used an embedded Qdrant store, which locked the data folder whenever the notebook
was open. For a personal mailbox-sized corpus (hundreds to a few thousand items) an in-memory numpy index
is faster, has no lock files, and can be updated live when the user saves a new example.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from app.retrieval.embedder import Embedder, _stem, tokenize


@dataclass
class Hit:
    idx: int
    score: float  # fused score in [0, 1]
    dense: float  # raw cosine similarity


class BM25:
    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[Counter] = []
        self.df: Counter = Counter()
        self.avgdl = 0.0

    def add(self, text: str) -> None:
        tf = Counter(_stem(t) for t in tokenize(text))
        self.docs.append(tf)
        self.df.update(tf.keys())
        self.avgdl = sum(sum(d.values()) for d in self.docs) / len(self.docs)

    def scores(self, query: str) -> np.ndarray:
        n = len(self.docs)
        out = np.zeros(n, dtype=np.float32)
        if not n:
            return out
        for term in {_stem(t) for t in tokenize(query)}:
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, doc in enumerate(self.docs):
                tf = doc.get(term)
                if tf:
                    dl = sum(doc.values())
                    out[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out


class HybridIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.texts: list[str] = []
        self.vectors = np.zeros((0, embedder.dim or 1), dtype=np.float32)
        self.bm25 = BM25()

    def __len__(self) -> int:
        return len(self.texts)

    def add(self, texts: list[str]) -> None:
        if not texts:
            return
        vecs = self.embedder.encode(texts)
        self.vectors = vecs if not len(self.texts) else np.vstack([self.vectors, vecs])
        for t in texts:
            self.bm25.add(t)
        self.texts.extend(texts)

    def dense_scores(self, query: str) -> np.ndarray:
        if not self.texts:
            return np.zeros(0, dtype=np.float32)
        q = self.embedder.encode([query])[0]
        return self.vectors @ q

    def search(self, query: str, k: int = 5, rrf_k: int = 20) -> list[Hit]:
        """Return the top-k items by reciprocal-rank fusion of dense and BM25 rankings."""
        n = len(self.texts)
        if not n:
            return []
        dense = self.dense_scores(query)
        sparse = self.bm25.scores(query)
        fused = np.zeros(n, dtype=np.float64)
        for ranking in (np.argsort(-dense), np.argsort(-sparse)):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1.0 / (rrf_k + rank + 1)
        fused /= 2.0 / (rrf_k + 1)  # best possible = 1.0
        order = np.argsort(-fused)[:k]
        return [Hit(int(i), float(fused[i]), float(dense[i])) for i in order]
