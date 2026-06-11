from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Document:
    """A loaded source document or page."""
    text: str
    source: str
    page: int | None = None


@dataclass
class Chunk:
    """A retrievable text chunk with source-tracking metadata."""
    chunk_id: str
    text: str
    source: str
    page: int | None
    chunk_index: int
    token_start: int
    token_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)


@dataclass
class SearchResult:
    """A retrieved chunk plus its cosine-similarity score."""
    chunk: Chunk
    score: float

    def citation_label(self, rank: int) -> str:
        page = f", page {self.chunk.page}" if self.chunk.page is not None else ""
        return f"[S{rank}] {self.chunk.source}{page}, chunk {self.chunk.chunk_index}, score={self.score:.3f}"
