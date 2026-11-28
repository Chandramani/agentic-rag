"""Hybrid retrieval: keyword and semantic search, fused and reranked.

- Keyword search (BM25) is exact. It finds error codes, product names and rare
  words, and misses paraphrases.
- Semantic search (embeddings) finds paraphrases, and is vague about exact
  strings.
- Hybrid runs both and merges the two rankings with reciprocal rank fusion,
  which needs no tuning because it uses ranks, not scores.
- A reranker then reorders the merged candidates against the question.

Embeddings and the reranker are functions you pass in. The defaults here need no
model and no network: a hashed bag-of-words embedding and a term-coverage
reranker. They make the pipeline run and be tested offline. Swap in a real
embedding model and a cross-encoder for real use.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Callable, Sequence

from .corpus import Chunk

Embed = Callable[[str], Sequence[float]]
Reranker = Callable[[str, list[Chunk]], list[float]]

STOPWORDS = frozenset("a an and are as at be but by can do does for from has have how i if in is it "
                      "its me my of on or our so that the their there this to was we what when "
                      "where which who why will with you your".split())


def tokens(text: str) -> list[str]:
    """Lowercase terms. Codes such as ERR-4012 are kept whole and also split."""
    found = []
    for word in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        if word in STOPWORDS:
            continue
        found.append(word)
        if "-" in word:
            found.extend(part for part in word.split("-") if part not in STOPWORDS)
    return found


def _matches(chunk: Chunk, where: dict | None) -> bool:
    if not where:
        return True
    return all((chunk.source if key == "source" else chunk.metadata.get(key)) == value
               for key, value in where.items())


class KeywordIndex:
    """BM25."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks = {c.id: c for c in chunks}
        self._counts = {c.id: Counter(tokens(f"{c.title} {c.text}")) for c in chunks}

    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[tuple[Chunk, float]]:
        pool = [c for c in self.chunks.values() if _matches(c, where)]
        if not pool:
            return []
        lengths = {c.id: sum(self._counts[c.id].values()) for c in pool}
        average = sum(lengths.values()) / len(pool) or 1.0
        scores: dict[str, float] = {}
        for term in set(tokens(query)):
            holders = [c for c in pool if term in self._counts[c.id]]
            if not holders:
                continue
            idf = math.log(1 + (len(pool) - len(holders) + 0.5) / (len(holders) + 0.5))
            for c in holders:
                tf = self._counts[c.id][term]
                scores[c.id] = scores.get(c.id, 0.0) + idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * lengths[c.id] / average))
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.chunks[cid], score) for cid, score in ranked]


def hashed_embedding(text: str, dimensions: int = 512) -> list[float]:
    """A stand-in embedding: words and character trigrams hashed into a fixed vector.

    It matches word variants ("exporting" and "export") through shared trigrams.
    It doesn't know that "bill" and "invoice" mean the same thing. A real
    embedding model does, and should replace this.
    """
    vector = [0.0] * dimensions
    for word in tokens(text):
        vector[zlib.crc32(word.encode()) % dimensions] += 1.0
        padded = f"^{word}$"
        for i in range(len(padded) - 2):
            vector[zlib.crc32(padded[i:i + 3].encode()) % dimensions] += 0.5
    return vector


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class SemanticIndex:
    """Cosine similarity over embeddings."""

    def __init__(self, chunks: list[Chunk], embed: Embed = hashed_embedding):
        self.embed = embed
        self.chunks = {c.id: c for c in chunks}
        self._vectors = {c.id: list(embed(f"{c.title} {c.text}")) for c in chunks}

    def search(self, query: str, k: int = 5, where: dict | None = None,
               min_score: float = 0.05) -> list[tuple[Chunk, float]]:
        target = list(self.embed(query))
        scored = [(_cosine(target, self._vectors[c.id]), c) for c in self.chunks.values()
                  if _matches(c, where)]
        scored = [(s, c) for s, c in scored if s >= min_score]
        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [(c, s) for s, c in scored[:k]]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked id lists. Each list gives an item 1 / (k + its rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def coverage_reranker(question: str, chunks: list[Chunk]) -> list[float]:
    """A stand-in reranker: the share of the question's terms that a chunk contains."""
    wanted = set(tokens(question))
    if not wanted:
        return [0.0] * len(chunks)
    return [len(wanted & set(tokens(f"{c.title} {c.text}"))) / len(wanted) for c in chunks]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embed: Embed = hashed_embedding,
                 reranker: Reranker = coverage_reranker):
        self.keyword = KeywordIndex(chunks)
        self.semantic = SemanticIndex(chunks, embed)
        self.reranker = reranker
        self.chunks = {c.id: c for c in chunks}

    def search(self, query: str, k: int = 4, mode: str = "hybrid", where: dict | None = None,
               candidates: int = 12) -> list[tuple[Chunk, float]]:
        """mode is "keyword", "semantic" or "hybrid". Hybrid results are reranked."""
        if mode == "keyword":
            return self.keyword.search(query, k, where)
        if mode == "semantic":
            return self.semantic.search(query, k, where)
        if mode != "hybrid":
            raise ValueError('mode must be "keyword", "semantic" or "hybrid"')
        fused = reciprocal_rank_fusion([
            [c.id for c, _ in self.keyword.search(query, candidates, where)],
            [c.id for c, _ in self.semantic.search(query, candidates, where)]])
        pool = [self.chunks[cid] for cid, _ in fused[:candidates]]
        if not pool:
            return []
        fused_score = dict(fused)
        scores = self.reranker(query, pool)
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], -fused_score[pool[i].id], pool[i].id))
        return [(pool[i], round(scores[i], 4)) for i in order[:k]]
