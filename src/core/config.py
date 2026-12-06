"""Central configuration for the RAG platform."""

import os
from dotenv import load_dotenv
from pathlib import Path
from dataclasses import dataclass, field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Shared application settings."""

    ollama_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        )
    )

    llm_model: str = field(
        default_factory=lambda: os.getenv(
            "LLM_MODEL",
            "llama3.2:3b",
        )
    )

    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL",
            "qwen3-embedding:0.6b",
        )
    )

    chroma_collection: str = field(
        default_factory=lambda: os.getenv(
            "CHROMA_COLLECTION",
            "sau_regulations",
        )
    )

    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"

    chunk_size: int = field(
        default_factory=lambda: int(
            os.getenv("CHUNK_SIZE", "1000")
        )
    )

    chunk_overlap: int = field(
        default_factory=lambda: int(
            os.getenv("CHUNK_OVERLAP", "150")
        )
    )

    top_k: int = field(
        default_factory=lambda: int(
            os.getenv("TOP_K", "5")
        )
    )

    request_timeout: int = 120

    def __post_init__(self):
        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Invalid chunk overlap.")

        if self.top_k <= 0:
            raise ValueError("Top-K must be positive.")


settings = Settings()
