"""Split parsed Markdown documents into deterministic text chunks."""

from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.contracts import ParsedDocument, TextChunk


_SEPARATORS = [
    r"\n(?=(?:#{1,3}[ \t]+|MADDE[ \t]+[0-9]+\b))",
    "\n\n",
    "\n",
    " ",
    "",
]
_METADATA_TYPES = (str, int, float, bool)


def _validate_document(document: ParsedDocument) -> None:
    """Validate the runtime shape of a parsed document."""
    if not isinstance(document, ParsedDocument):
        raise TypeError("document must be a ParsedDocument.")

    for field_name in ("document_id", "source", "markdown"):
        value = getattr(document, field_name)
        if not isinstance(value, str):
            raise TypeError(f"document.{field_name} must be a string.")
        if field_name != "markdown" and not value.strip():
            raise ValueError(f"document.{field_name} must not be empty.")

    if not document.markdown.strip():
        raise ValueError("document.markdown must not be empty.")

    if not isinstance(document.metadata, dict):
        raise TypeError("document.metadata must be a dictionary.")
    for key, value in document.metadata.items():
        if not isinstance(key, str) or not key:
            raise TypeError("Metadata keys must be non-empty strings.")
        if not isinstance(value, _METADATA_TYPES):
            raise TypeError(
                "Metadata values must be ChromaDB-compatible scalars."
            )


def _validate_options(chunk_size: int, chunk_overlap: int) -> None:
    """Validate splitter options before constructing the splitter."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")


def _chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    """Return a stable ID that remains unique for repeated chunk text."""
    payload = f"{document_id}\0{chunk_index}\0{text}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return f"{document_id}:chunk:{chunk_index}:{digest[:16]}"


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split a parsed Markdown document into ordered :class:`TextChunk` values.

    The source document metadata is copied to every chunk. No page or article
    fields are inferred because those values are not present in the contract.
    """
    _validate_document(document)
    _validate_options(chunk_size, chunk_overlap)

    splitter = RecursiveCharacterTextSplitter(
        separators=_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator="start",
        is_separator_regex=True,
        strip_whitespace=True,
    )
    texts = [text for text in splitter.split_text(document.markdown) if text.strip()]

    chunks: list[TextChunk] = []
    for chunk_index, text in enumerate(texts):
        clean_text = text.strip()
        chunks.append(
            TextChunk(
                chunk_id=_chunk_id(document.document_id, chunk_index, clean_text),
                document_id=document.document_id,
                text=clean_text,
                source=document.source,
                chunk_index=chunk_index,
                metadata=dict(document.metadata),
            )
        )
    return chunks
