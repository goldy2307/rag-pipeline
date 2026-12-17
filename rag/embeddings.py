"""Embedding models behind one interface: `embed(list[str]) -> list[list[float]]`.

Offline models (no download, deterministic, used in tests):
  hash-word   - hashed word unigrams+bigrams, sublinear tf, L2-normalised
  hash-char   - hashed character 3-5 grams (robust to typos / word forms)
Optional neural model (needs `pip install sentence-transformers` and internet once):
  st:<model>  - e.g. st:all-MiniLM-L6-v2
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "and", "or", "is", "are", "in", "on", "for", "be",
         "it", "that", "this", "with", "as", "by", "at", "from", "what", "how", "do", "does"}


def _bucket(feature: str, dim: int) -> tuple[int, int]:
    h = hashlib.md5(feature.encode()).digest()
    idx = int.from_bytes(h[:4], "little") % dim
    sign = 1 if h[4] & 1 else -1
    return idx, sign


def _normalise(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


class HashEmbedder:
    def __init__(self, name: str, features, dim: int = 1024):
        self.name, self._features, self.dim = name, features, dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            vec = [0.0] * self.dim
            for feat, cnt in Counter(self._features(t.lower())).items():
                i, sign = _bucket(feat, self.dim)
                vec[i] += sign * (1 + math.log(cnt))
            out.append(_normalise(vec))
        return out


def _word_features(text: str) -> list[str]:
    toks = [t for t in _TOKEN.findall(text) if t not in _STOP]
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


def _char_features(text: str) -> list[str]:
    s = " " + " ".join(_TOKEN.findall(text)) + " "
    return [s[i:i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1)]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install sentence-transformers to use st:<model>") from e
        self.name = f"st:{model_name}"
        self._m = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        return self._m.encode(texts, normalize_embeddings=True).tolist()


def get_embedder(name: str):
    if name == "hash-word":
        return HashEmbedder(name, _word_features)
    if name == "hash-char":
        return HashEmbedder(name, _char_features)
    if name.startswith("st:"):
        return SentenceTransformerEmbedder(name[3:])
    raise ValueError(f"unknown embedder {name!r}")


OFFLINE_EMBEDDERS = ["hash-word", "hash-char"]
