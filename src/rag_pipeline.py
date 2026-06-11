from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openai import OpenAI

from .chunking import chunk_documents
from .config import RAGConfig, require_openai_key
from .document_loader import load_documents
from .embeddings import OpenAIEmbeddingClient
from .models import SearchResult
from .vector_store import InMemoryVectorStore


SYSTEM_PROMPT = """You are a careful RAG assistant.
Use only the provided context to answer.
Cite sources using bracket labels such as [S1] and [S2].
If the answer is not in the context, say that the documents do not contain enough information.
Do not invent facts."""


class NativeOpenAIRAG:
    """Complete RAG pipeline: load/chunk/embed/store/retrieve/generate."""
    def __init__(
        self,
        config: RAGConfig | None = None,
        client: OpenAI | None = None,
        vector_store: InMemoryVectorStore | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.config.validate()
        require_openai_key()
        self.client = client or OpenAI()
        self.embedder = OpenAIEmbeddingClient(client=self.client, model=self.config.embedding_model)
        self.vector_store = vector_store

    def build_index(self) -> InMemoryVectorStore:
        documents = load_documents(self.config.data_dir)
        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            raise RuntimeError("No chunks were created. Check document text extraction.")

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts, batch_size=self.config.embed_batch_size)

        store = InMemoryVectorStore()
        store.add(chunks, embeddings)
        store.save(self.config.store_dir)
        self.vector_store = store

        print(f"Indexed {len(chunks)} chunks from {len(documents)} loaded document/page records.")
        print(f"Saved vector store to {self.config.store_dir}.")
        return store

    def load_index(self) -> InMemoryVectorStore:
        self.vector_store = InMemoryVectorStore.load(self.config.store_dir)
        print(f"Loaded {len(self.vector_store.chunks)} chunks from {self.config.store_dir}.")
        return self.vector_store

    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        if self.vector_store is None:
            self.load_index()

        assert self.vector_store is not None
        query_embedding = self.embedder.embed_texts([question], batch_size=1)[0]
        return self.vector_store.search(query_embedding, top_k=top_k or self.config.top_k)

    @staticmethod
    def format_context(results: list[SearchResult]) -> str:
        context_blocks = []
        for rank, result in enumerate(results, start=1):
            page = f", page {result.chunk.page}" if result.chunk.page is not None else ""
            header = f"[S{rank}] Source: {result.chunk.source}{page}; chunk={result.chunk.chunk_index}; score={result.score:.3f}"
            context_blocks.append(f"{header}\n{result.chunk.text}")
        return "\n\n---\n\n".join(context_blocks)

    def answer(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        results = self.retrieve(question, top_k=top_k)
        context = self.format_context(results)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer with citations:",
            },
        ]

        response = self.client.chat.completions.create(
            model=self.config.chat_model,
            messages=messages,
            temperature=0,
        )

        answer_text = response.choices[0].message.content or ""
        sources = [
            {
                "label": f"S{rank}",
                "source": result.chunk.source,
                "page": result.chunk.page,
                "chunk_index": result.chunk.chunk_index,
                "score": result.score,
                "preview": result.chunk.text[:240],
            }
            for rank, result in enumerate(results, start=1)
        ]

        return {
            "question": question,
            "answer": answer_text,
            "sources": sources,
            "context": context,
            "models": {
                "embedding_model": self.config.embedding_model,
                "chat_model": self.config.chat_model,
            },
        }

    def save_answer(self, result: dict[str, Any], filename: str = "last_answer.json") -> Path:
        self.config.outputs_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.config.outputs_dir / filename
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return output_path
