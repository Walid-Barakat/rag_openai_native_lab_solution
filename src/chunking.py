from __future__ import annotations

import hashlib
from typing import Iterable

import tiktoken

from .models import Chunk, Document


def _encoding():
    """Use a modern tokenizer. Fall back if a model-specific encoding is unavailable."""
    try:
        return tiktoken.encoding_for_model("gpt-4o-mini")
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def _short_hash(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """Split documents into overlapping token chunks for retrieval."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be 0 or greater.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    enc = _encoding()
    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []

    for document in documents:
        tokens = enc.encode(document.text)
        if not tokens:
            continue

        chunk_index = 0
        for token_start in range(0, len(tokens), step):
            token_end = min(token_start + chunk_size, len(tokens))
            token_slice = tokens[token_start:token_end]
            text = enc.decode(token_slice).strip()

            if not text:
                continue

            stable_id_input = f"{document.source}|{document.page}|{chunk_index}|{token_start}|{token_end}|{text}"
            chunks.append(
                Chunk(
                    chunk_id=_short_hash(stable_id_input),
                    text=text,
                    source=document.source,
                    page=document.page,
                    chunk_index=chunk_index,
                    token_start=token_start,
                    token_end=token_end,
                )
            )
            chunk_index += 1

            if token_end == len(tokens):
                break

    return chunks
