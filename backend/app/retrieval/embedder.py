"""Text embedders.

`HashingEmbedder` is dependency-free (numpy only), deterministic and fast; it is the default when
sentence-transformers is not installed. `SentenceTransformerEmbedder` gives better semantic recall.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOP = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "to", "of", "in", "on", "at", "for", "with", "by", "from", "is", "are", "was", "were", "be", "been", "being", "i", "you", "he", "she", "it", "we", "they", "me", "my", "your", "our", "their", "this", "that", "these", "those", "as", "so", "do", "does", "did", "can", "could", "would", "should", "will", "just", "hi", "hello", "dear", "thanks", "thank", "regards", "best", "please"]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


class Embedder:
    name = "base"
    dim = 0

    def encode(self, texts: list[str]) -> np.ndarray:  # (n, dim), L2-normalized
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Feature-hashed unigrams + bigrams + char trigrams with sublinear TF, L2-normalized."""

    name = "hashing"

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _bucket(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _features(self, text: str) -> dict[str, float]:
        toks = [_stem(t) for t in tokenize(text)]
        feats: dict[str, float] = {}
        for t in toks:
            feats[f"w:{t}"] = feats.get(f"w:{t}", 0) + 1.0
            padded = f"#{t}#"
            for i in range(len(padded) - 2):
                key = f"c:{padded[i:i + 3]}"
                feats[key] = feats.get(key, 0) + 0.25
        for a, b in zip(toks, toks[1:]):
            feats[f"b:{a}_{b}"] = feats.get(f"b:{a}_{b}", 0) + 1.0
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, tf in self._features(text).items():
                idx, sign = self._bucket(feat)
                out[row, idx] += sign * (1.0 + math.log(tf)) if tf >= 1 else sign * tf
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"sentence-transformers/{model_name}"

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def build_embedder(backend: str, model_name: str) -> Embedder:
    if backend in ("auto", "sentence-transformers"):
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception as exc:  # noqa: BLE001
            if backend == "sentence-transformers":
                raise
            logger.info("sentence-transformers unavailable (%s); using hashing embedder", exc.__class__.__name__)
    return HashingEmbedder()
