from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from openai import OpenAI


class EmbeddingCache:
    """Small JSON cache to avoid paying to embed unchanged text again."""
    def __init__(self, cache_path: str | Path = ".cache/openai_embeddings.json") -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.exists():
            self._cache: dict[str, list[float]] = json.loads(self.cache_path.read_text(encoding="utf-8"))
        else:
            self._cache = {}

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()

    def get(self, model: str, text: str) -> list[float] | None:
        return self._cache.get(self.key(model, text))

    def set(self, model: str, text: str, embedding: list[float]) -> None:
        self._cache[self.key(model, text)] = embedding

    def save(self) -> None:
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")


class OpenAIEmbeddingClient:
    """OpenAI embedding helper with batching and optional local cache."""
    def __init__(
        self,
        client: OpenAI | None = None,
        model: str = "text-embedding-3-small",
        cache: EmbeddingCache | None = None,
    ) -> None:
        self.client = client or OpenAI()
        self.model = model
        self.cache = cache or EmbeddingCache()

    def embed_texts(self, texts: Sequence[str], batch_size: int = 50) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(texts):
            cached = self.cache.get(self.model, text)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        for start in range(0, len(missing_texts), batch_size):
            batch_texts = missing_texts[start:start + batch_size]
            batch_indices = missing_indices[start:start + batch_size]

            response = self.client.embeddings.create(
                model=self.model,
                input=list(batch_texts),
            )

            for original_index, item, text in zip(batch_indices, response.data, batch_texts):
                embedding = list(item.embedding)
                results[original_index] = embedding
                self.cache.set(self.model, text, embedding)

            print(f"Embedded {min(start + batch_size, len(missing_texts))}/{len(missing_texts)} uncached texts")

        self.cache.save()

        return [embedding for embedding in results if embedding is not None]
