"""Shared data contracts for the RAG platform."""

from dataclasses import dataclass, field
from typing import TypeAlias


MetadataValue: TypeAlias = str | int | float | bool


@dataclass
class ParsedDocument:
    """Document produced by the PDF conversion module."""

    document_id: str
    source: str
    markdown: str
    metadata: dict[str, MetadataValue] = field(
        default_factory=dict
    )


@dataclass
class TextChunk:
    """Text segment prepared for embedding and indexing."""

    chunk_id: str
    document_id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict[str, MetadataValue] = field(
        default_factory=dict
    )


@dataclass
class RetrievedChunk:
    """Text chunk retrieved from the vector database."""

    chunk: TextChunk
    distance: float


@dataclass
class SourceReference:
    """Source information included in the final answer."""

    chunk_id: str
    source: str
    excerpt: str
    distance: float
    article: str | None = None
    page: int | None = None


@dataclass
class RAGResponse:
    """Final response returned by the RAG pipeline."""

    query: str
    answer: str
    sources: list[SourceReference] = field(
        default_factory=list
    )
    has_context: bool = False
    elapsed_seconds: float = 0.0


@dataclass
class IngestionResult:
    """Result of the document ingestion pipeline."""

    document_id: str
    source: str
    chunk_count: int
    indexed_count: int
    elapsed_seconds: float = 0.0
