"""Documents, chunks and evidence.

A source document is split into overlapping chunks, so a fact that falls on a
boundary is still whole in one of them. Every chunk keeps the id, title and
source of the document it came from, which is what makes a citation possible.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str                  # "<doc id>#<n>"
    text: str
    source: str              # which collection it belongs to, such as "docs" or "tickets"
    title: str = ""
    metadata: dict = field(default_factory=dict, compare=False)

    @property
    def doc_id(self) -> str:
        return self.id.split("#")[0]


@dataclass(frozen=True)
class Evidence:
    """One retrieved item, with where it came from and which tool found it."""
    id: str
    text: str
    source: str
    title: str
    tool: str
    score: float = 0.0

    @property
    def doc_id(self) -> str:
        return self.id.split("#")[0]


def chunk_document(doc_id: str, text: str, source: str, title: str = "",
                   max_words: int = 80, overlap: int = 15, metadata: dict | None = None) -> list[Chunk]:
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be at least 0 and smaller than max_words")
    words = text.split()
    if not words:
        return []
    step = max_words - overlap
    starts = range(0, max(len(words) - overlap, 1), step)
    return [Chunk(f"{doc_id}#{n}", " ".join(words[start:start + max_words]), source, title,
                  metadata or {}) for n, start in enumerate(starts)]
