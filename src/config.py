from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class RAGConfig:
    """Runtime configuration read from environment variables with safe defaults."""
    data_dir: Path = Path(os.getenv("DATA_DIR", "data/documents"))
    store_dir: Path = Path(os.getenv("STORE_DIR", "data/vector_store"))
    outputs_dir: Path = Path(os.getenv("OUTPUTS_DIR", "data/outputs"))
    embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    embed_batch_size: int = int(os.getenv("EMBED_BATCH_SIZE", "50"))

    def validate(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0.")
        if self.chunk_overlap < 0:
            raise ValueError("CHUNK_OVERLAP must be 0 or greater.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.top_k <= 0:
            raise ValueError("TOP_K must be greater than 0.")
        if self.embed_batch_size <= 0:
            raise ValueError("EMBED_BATCH_SIZE must be greater than 0.")


def require_openai_key() -> str:
    """Return OPENAI_API_KEY or raise a beginner-friendly error."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("sk-your-"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Copy .env.example to .env, paste your real OpenAI API key, "
            "then rerun the command. Anthropic is not required for this OpenAI-native lab."
        )
    return api_key
