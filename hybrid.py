"""
hybrid.py — keyword search (BM25) + vector search, fused with Reciprocal Rank Fusion (RRF).

Why: embeddings understand meaning ("box overheating" ~ "thermal shutdown") but are weak on exact
tokens ("POST error 1792", "AES-128"). BM25 is the opposite. Hybrid search gets both.
Pure Python + NumPy: no installs.
"""

import math
import re
from collections import Counter

import numpy as np

from llm import embed, normalize

STOPWORDS = set("""a an and are as at be but by can do does for from how i if in into is it its of on or
should so that the their then there these this to was what when which why will with you your""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words; keeps codes like 'aes-128', '140-3', '2.95' and '1792' as single tokens."""
    tokens = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


class BM25:
    """Classic Okapi BM25 ranking. k1 = term-frequency saturation, b = length normalisation."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]           # term counts per chunk
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        n = len(docs)
        df = Counter(term for d in self.docs for term in d)          # how many chunks contain each term
        # rare terms get a high IDF (they are informative); common terms get a low one
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (tf, length) in enumerate(zip(self.docs, self.lengths)):
            for t in q_terms:
                if t in tf:
                    f = tf[t]
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return out


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion: score = sum over rankers of 1 / (k + rank). Uses ranks, not raw scores,
    so BM25 scores (0..20+) and cosine scores (0..1) can be combined without rescaling."""
    fused = np.zeros(len(rankings[0]))
    for scores in rankings:
        order = np.argsort(-scores)
        for rank, idx in enumerate(order, start=1):
            fused[idx] += 1.0 / (k + rank)
    return fused


class Retriever:
    """One object, three modes: 'vector', 'bm25', 'hybrid'."""

    def __init__(self, chunks: list[dict], vecs: np.ndarray):
        self.chunks, self.vecs = chunks, vecs
        self.bm25 = BM25([c["text"] for c in chunks])

    def search(self, question: str, mode: str = "hybrid", k: int = 4,
               min_score: float = 0.60, bm25_min: float = 8.0, q_vec: np.ndarray | None = None) -> list[dict]:
        if q_vec is None:
            q_vec = normalize(embed([question]))[0]
        cos = self.vecs @ q_vec
        kw = self.bm25.scores(question)

        # relevance gate: answer only if meaning matches OR a strong keyword match exists
        relevant = cos.max() >= min_score if mode == "vector" else (
            kw.max() >= bm25_min if mode == "bm25" else (cos.max() >= min_score or kw.max() >= bm25_min))
        if not relevant:
            return []

        ranking = {"vector": cos, "bm25": kw, "hybrid": rrf([cos, kw])}[mode]
        top = np.argsort(-ranking)[:k]
        return [{**self.chunks[i], "score": round(float(cos[i]), 3), "bm25": round(float(kw[i]), 2)} for i in top]
