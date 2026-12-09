"""Split parsed Markdown documents into deterministic text chunks."""

from __future__ import annotations

import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.contracts import ParsedDocument, TextChunk


_SEPARATORS = [
    r"\n(?=#{1,6}[ \t]+)",
    "\n\n",
    "\n",
    " ",
    "",
]
_ARTICLE_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*{1,3}|_{1,3})?"
    r"(?P<label>(?:(?:ek|geçici|mükerrer)[ \t\u00a0]+)?"
    r"madde[ \t\u00a0]+[0-9]+(?:/\w+)?)\b(?:\*{1,3}|_{1,3})?",
    re.IGNORECASE | re.MULTILINE,
)
_ARTICLE_DELIMITER = re.compile(r"[ \t\u00a0–—−:.*_-]*")
_NUMBERED_CLAUSE = re.compile(r"\([0-9]+\)")
_ARTICLE_TITLE = re.compile(r"^[ \t]*#{1,6}[ \t]+\S[^\n]*\n[ \t\r\n]*\Z", re.MULTILINE)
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
        if not isinstance(key, str) or not key.strip():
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


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        separators=_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator="start",
        is_separator_regex=True,
        strip_whitespace=True,
    )
    return [part for part in splitter.split_text(text) if part.strip()]


def _split_article(
    markdown: str,
    start: int,
    end: int,
    heading: re.Match[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    article = markdown[start:end].rstrip()
    if len(article.strip()) <= chunk_size:
        return [article.strip()]

    label = heading.group("label")
    label_end = heading.end() - start
    inline_start = _ARTICLE_DELIMITER.match(article, label_end).end()
    heading_line_end = article.find("\n", label_end)
    continuation_prefix = f"{label}\n"
    if heading_line_end == -1 or _NUMBERED_CLAUSE.match(article, inline_start):
        # In text such as "MADDE 1 – (1) ...", the clause is body text.
        first_prefix = article[:inline_start]
        body = article[inline_start:]
    else:
        body_start = heading_line_end + 1
        first_prefix = article[:body_start]
        body = article[body_start:]
        heading_prefix = article[heading.start() - start : body_start].lstrip()
        if len(heading_prefix) < chunk_size:
            continuation_prefix = heading_prefix

    if len(continuation_prefix) >= chunk_size:
        continuation_prefix = ""

    stripped_body = body.lstrip()
    if not stripped_body:
        return _split_text(article, chunk_size, chunk_overlap)
    first_prefix = (first_prefix + body[: len(body) - len(stripped_body)]).lstrip()

    prefix_size = len(continuation_prefix)
    if len(first_prefix) < chunk_size:
        prefix_size = max(prefix_size, len(first_prefix))
    # If the original heading and separator leave no room for body text, only
    # the first chunk may exceed the limit. Keep the heading intact with the
    # first body fragment, and bound all remaining chunks by their own prefix.
    body_size = chunk_size - prefix_size
    parts = _split_text(stripped_body, body_size, min(chunk_overlap, body_size - 1))
    return [first_prefix + parts[0]] + [continuation_prefix + part for part in parts[1:]]


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split a parsed Markdown document into ordered :class:`TextChunk` values.

    Articles are split independently. Continuations repeat the heading or label
    when it fits alongside body text. If the original heading and separator
    leave no room for body text, the first chunk may exceed the limit to keep
    the heading with the first body fragment. Source metadata is copied without
    inferring page or article fields.
    """
    _validate_document(document)
    _validate_options(chunk_size, chunk_overlap)

    markdown = document.markdown
    headings = list(_ARTICLE_HEADING.finditer(markdown))
    article_starts: list[int] = []
    previous_heading_end = 0
    for heading in headings:
        # An adjacent Markdown title belongs with the article that follows it.
        title = _ARTICLE_TITLE.search(markdown, previous_heading_end, heading.start())
        article_starts.append(title.start() if title else heading.start())
        previous_heading_end = heading.end()
    article_starts.append(len(markdown))

    texts = _split_text(markdown[: article_starts[0]], chunk_size, chunk_overlap)
    for start, end, heading in zip(article_starts, article_starts[1:], headings):
        texts.extend(_split_article(markdown, start, end, heading, chunk_size, chunk_overlap))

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
