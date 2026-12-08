"""Focused tests for document chunking."""

import pytest

from src.chunking.splitter import chunk_document
from src.core.contracts import ParsedDocument, TextChunk
from tests.fixtures.mock_data import mock_document


def test_chunks_preserve_turkish_text_and_markdown_structure() -> None:
    document = ParsedDocument(
        document_id="turkish-001",
        source="yonetmelik.md",
        markdown="# Öğrenci İşleri\n\nMadde 1 — Öğrencilerin çöküşü değil, başarısı önemlidir.",
    )

    chunks = chunk_document(document, chunk_size=45, chunk_overlap=5)

    assert chunks
    combined = "\n".join(chunk.text for chunk in chunks)
    assert "Öğrenci İşleri" in combined
    assert "çöküşü" in combined
    assert any(chunk.text.startswith("# ") for chunk in chunks)


def test_markdown_headings_stay_with_their_sections() -> None:
    document = ParsedDocument(
        document_id="headings-001",
        source="yonetmelik.md",
        markdown=(
            "# Genel Hükümler\nKapsam ve amaç açıklaması.\n\n"
            "## Öğrenci Hakları\nHaklara ilişkin açıklama.\n\n"
            "### Başvuru\nBaşvuru süreci açıklaması."
        ),
    )

    chunks = chunk_document(document, chunk_size=80, chunk_overlap=10)

    assert [chunk.text.splitlines()[0] for chunk in chunks] == [
        "# Genel Hükümler",
        "## Öğrenci Hakları",
        "### Başvuru",
    ]


def test_turkish_madde_headings_stay_with_their_content() -> None:
    document = ParsedDocument(
        document_id="madde-001",
        source="yonetmelik.md",
        markdown=(
            "MADDE 1 — Amaç\nBu düzenlemenin amacı açıklanır.\n\n"
            "MADDE 2 — Kapsam\nBu düzenlemenin kapsamı açıklanır."
        ),
    )

    chunks = chunk_document(document, chunk_size=90, chunk_overlap=10)

    assert [chunk.text.splitlines()[0] for chunk in chunks] == [
        "MADDE 1 — Amaç",
        "MADDE 2 — Kapsam",
    ]


def test_long_heading_section_splits_without_losing_section_markers() -> None:
    body = " ".join(f"düzenleme{i}" for i in range(40))
    document = ParsedDocument(
        document_id="long-section-001",
        source="yonetmelik.md",
        markdown=f"## Uzun Bölüm\n{body}\n\n## Sonraki Bölüm\nSon içerik.",
    )

    chunks = chunk_document(document, chunk_size=75, chunk_overlap=12)
    section_text = "\n".join(chunk.text for chunk in chunks)

    assert len(chunks) > 2
    assert "## Uzun Bölüm" in chunks[0].text
    assert "## Sonraki Bölüm" in section_text
    assert all(f"düzenleme{i}" in section_text for i in range(40))


def test_chunk_ids_are_deterministic_and_unique() -> None:
    document = mock_document()

    first = chunk_document(document, chunk_size=80, chunk_overlap=10)
    second = chunk_document(document, chunk_size=80, chunk_overlap=10)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert len({chunk.chunk_id for chunk in first}) == len(first)


def test_chunk_order_and_overlap_are_preserved() -> None:
    document = ParsedDocument(
        document_id="order-001",
        source="order.md",
        markdown="0123456789ABCDEFGHIJklmnopqrstUVWXYZ",
    )

    chunks = chunk_document(document, chunk_size=15, chunk_overlap=5)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)
    assert all(left.text[-5:] in right.text for left, right in zip(chunks, chunks[1:]))


def test_metadata_and_identity_are_preserved_without_invention() -> None:
    document = ParsedDocument(
        document_id="metadata-001",
        source="source.pdf",
        markdown="Birinci bölüm.\n\nİkinci bölüm.",
        metadata={"is_mock": True, "language": "tr", "revision": 2},
    )

    chunks = chunk_document(document, chunk_size=20, chunk_overlap=3)

    assert chunks
    for index, chunk in enumerate(chunks):
        assert chunk.document_id == document.document_id
        assert chunk.source == document.source
        assert chunk.chunk_index == index
        assert chunk.metadata == document.metadata
        assert "page" not in chunk.metadata
        assert "article" not in chunk.metadata


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_chunk_options_are_rejected(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(mock_document(), chunk_size, chunk_overlap)


@pytest.mark.parametrize(
    "document",
    [
        ParsedDocument("", "source.pdf", "text"),
        ParsedDocument("document", "", "text"),
        ParsedDocument("document", "source.pdf", "   "),
        ParsedDocument("document", "source.pdf", "text", {"bad": []}),
    ],
)
def test_malformed_or_empty_documents_are_rejected(document: ParsedDocument) -> None:
    with pytest.raises((TypeError, ValueError)):
        chunk_document(document)
