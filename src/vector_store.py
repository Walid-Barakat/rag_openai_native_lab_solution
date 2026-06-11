from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .models import Chunk, SearchResult


class InMemoryVectorStore:
    """A simple NumPy vector store that saves to disk and performs cosine search."""
    def __init__(self, chunks: list[Chunk] | None = None, embeddings: np.ndarray | None = None) -> None:
        self.chunks = chunks or []
        if embeddings is None:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
        else:
            self.embeddings = np.asarray(embeddings, dtype=np.float32)

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def add(self, chunks: Iterable[Chunk], embeddings: list[list[float]]) -> None:
        new_chunks = list(chunks)
        if len(new_chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        new_matrix = np.asarray(embeddings, dtype=np.float32)
        if new_matrix.ndim != 2:
            raise ValueError("Embeddings must be a 2D array-like structure.")

        self.chunks.extend(new_chunks)
        if self.embeddings.size == 0:
            self.embeddings = new_matrix
        else:
            self.embeddings = np.vstack([self.embeddings, new_matrix])

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[SearchResult]:
        if not self.chunks or self.embeddings.size == 0:
            raise RuntimeError("Vector store is empty. Build it before searching.")

        query = np.asarray([query_embedding], dtype=np.float32)
        normalized_docs = self._normalize(self.embeddings)
        normalized_query = self._normalize(query)
        scores = normalized_docs @ normalized_query.T
        scores = scores.reshape(-1)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self.chunks[int(index)], score=float(scores[int(index)]))
            for index in top_indices
        ]

    def save(self, store_dir: str | Path) -> None:
        store_path = Path(store_dir)
        store_path.mkdir(parents=True, exist_ok=True)

        np.save(store_path / "embeddings.npy", self.embeddings)
        with (store_path / "chunks.jsonl").open("w", encoding="utf-8") as file:
            for chunk in self.chunks:
                file.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, store_dir: str | Path) -> "InMemoryVectorStore":
        store_path = Path(store_dir)
        embeddings_path = store_path / "embeddings.npy"
        chunks_path = store_path / "chunks.jsonl"

        if not embeddings_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Vector store not found in {store_path}. Run with --build first."
            )

        embeddings = np.load(embeddings_path)
        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(chunks=chunks, embeddings=embeddings)
