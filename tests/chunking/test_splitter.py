"""Focused tests for document chunking."""

from dataclasses import replace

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

    chunks = chunk_document(document)

    assert [chunk.text for chunk in chunks] == [
        "MADDE 1 — Amaç\nBu düzenlemenin amacı açıklanır.",
        "MADDE 2 — Kapsam\nBu düzenlemenin kapsamı açıklanır.",
    ]


def test_markdown_titles_immediately_before_articles_stay_with_them() -> None:
    first = "## Amaç\n\nMADDE 1 – (1) Amaç açıklanır."
    second = "## Dayanak\n\nMADDE 2 – (1) Dayanak açıklanır."
    document = ParsedDocument("titles", "yonetmelik.pdf", f"{first}\n\n{second}")

    assert [chunk.text for chunk in chunk_document(document)] == [first, second]


def test_long_article_chunks_repeat_the_heading_and_preserve_body_text() -> None:
    heading = "## MADDE 1 — Başvuru"
    body = " ".join(f"öğrenci{i} başvurur." for i in range(12))
    next_article = "MADDE 2 — Kapsam\nKapsam açıklaması."
    document = ParsedDocument(
        "long-article", "yonetmelik.pdf", f"{heading}\n\n{body}\n\n{next_article}"
    )

    chunks = chunk_document(document, chunk_size=72, chunk_overlap=0)
    article_chunks = chunks[:-1]

    assert len(article_chunks) > 1
    assert chunks[-1].text == next_article
    assert all(chunk.text.startswith(f"{heading}\n") for chunk in article_chunks)
    fragments = [chunk.text.removeprefix(heading).strip() for chunk in article_chunks]
    assert all(fragments)
    assert " ".join(fragments) == body
    assert all(len(chunk.text) <= 72 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert chunks == chunk_document(document, chunk_size=72, chunk_overlap=0)


def test_inline_numbered_clause_keeps_its_text_and_article_label() -> None:
    label = "GEÇİCİ MADDE 3/A"
    heading = f"### **{label} –**"
    body = "(1) " + " ".join(f"geçiş{i} korunur." for i in range(10))
    document = ParsedDocument(
        "inline-article", "yonetmelik.pdf", f"{heading} {body}\n\nEk Madde 4\nDiğer hükümler."
    )

    chunks = chunk_document(document, chunk_size=64, chunk_overlap=0)
    article_chunks = chunks[:-1]

    assert len(article_chunks) > 1
    assert chunks[-1].text == "Ek Madde 4\nDiğer hükümler."
    assert article_chunks[0].text.startswith(f"{heading} (1) ")
    assert all(chunk.text.startswith(f"{label}\n") for chunk in article_chunks[1:])
    fragments = [article_chunks[0].text.removeprefix(f"{heading} ")]
    fragments.extend(chunk.text.removeprefix(f"{label}\n") for chunk in article_chunks[1:])
    assert " ".join(fragments) == body
    assert all(len(chunk.text) <= 64 for chunk in chunks)


def test_preamble_and_empty_article_are_preserved_as_separate_sections() -> None:
    preamble = "# Yönetmelik\nGiriş bölümünde MADDE 1 anılır."
    empty_article = "## **MADDE 1 – Amaç**"
    final_article = "## Madde 2 — Kapsam\nÖğrenciler kapsamdadır."
    document = ParsedDocument(
        "preamble", "yonetmelik.pdf", f"{preamble}\n\n{empty_article}\n\n{final_article}"
    )

    assert [chunk.text for chunk in chunk_document(document)] == [
        preamble,
        empty_article,
        final_article,
    ]


def test_oversized_heading_stays_with_body_and_uses_shorter_continuation_label() -> None:
    label = "MADDE 1"
    heading = f"{label} — " + " ".join(
        f"{number}. başvuru ve değerlendirme koşulu" for number in range(20)
    )
    body = "Öğrenciler başvurur. Başvurular değerlendirilir. Sonuçlar açıklanır."
    next_article = "MADDE 2 — Kapsam\nDiğer hükümler."
    document = ParsedDocument(
        "oversized-heading", "yonetmelik.pdf", f"{heading}\n{body}\n\n{next_article}"
    )

    chunks = chunk_document(document, chunk_size=32, chunk_overlap=0)
    first, *continuations, last = chunks

    assert first.text.startswith(f"{heading}\nÖğrenciler")
    assert len(first.text) > 32
    assert last.text == next_article
    assert continuations
    assert all(chunk.text.startswith(f"{label}\n") for chunk in continuations)
    assert all(len(chunk.text) <= 32 for chunk in chunks[1:])
    fragments = [first.text.removeprefix(f"{heading}\n")]
    fragments.extend(chunk.text.removeprefix(f"{label}\n") for chunk in continuations)
    assert all(fragments)
    assert " ".join(fragments) == body


@pytest.mark.parametrize(
    ("label", "chunk_size"),
    [
        ("MADDE 12", 1),
        ("MADDE 12", 8),
        ("MADDE 12", 9),
        ("GEÇİCİ MADDE 123456789/Öğrenci", 16),
    ],
)
def test_continuations_omit_labels_that_leave_no_room_for_body(label: str, chunk_size: int) -> None:
    heading = f"{label} — Kapsam"
    body = "Öğrenciler için düzenleme açıklanır."
    document = ParsedDocument(
        "small-chunks", "yonetmelik.pdf", f"{heading}\n{body}", {"article": label}
    )

    chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=0)
    first, *continuations = chunks

    assert first.text.startswith(f"{heading}\nÖ")
    assert continuations
    assert all(0 < len(chunk.text) <= chunk_size for chunk in continuations)
    fragments = [first.text.removeprefix(f"{heading}\n")]
    fragments.extend(chunk.text for chunk in continuations)
    # Tiny chunks can split words and trim surrounding whitespace.
    assert "".join("".join(fragments).split()) == "".join(body.split())
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.source == document.source for chunk in chunks)
    assert all(chunk.metadata == document.metadata for chunk in chunks)
    assert chunks == chunk_document(document, chunk_size=chunk_size, chunk_overlap=0)


def test_oversized_article_without_body_is_split_within_the_limit() -> None:
    label = "GEÇİCİ MADDE 123456789/Öğrenci"
    document = ParsedDocument("no-body", "yonetmelik.pdf", f"## **{label}**")

    chunks = chunk_document(document, chunk_size=8, chunk_overlap=0)

    assert len(chunks) > 1
    assert all(0 < len(chunk.text) <= 8 for chunk in chunks)
    assert "".join("".join(chunk.text for chunk in chunks).split()) == "".join(
        document.markdown.split()
    )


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
        metadata={"is_mock": True, " dil adı ": " Türkçe ", "revision": 2, "score": 0.5},
    )

    chunks = chunk_document(document, chunk_size=20, chunk_overlap=3)
    chunks_without_metadata = chunk_document(
        replace(document, metadata={}), chunk_size=20, chunk_overlap=3
    )

    assert chunks
    assert [chunk.chunk_id for chunk in chunks] == [
        chunk.chunk_id for chunk in chunks_without_metadata
    ]
    for index, chunk in enumerate(chunks):
        assert chunk.document_id == document.document_id
        assert chunk.source == document.source
        assert chunk.chunk_index == index
        assert chunk.metadata == document.metadata
        assert "page" not in chunk.metadata
        assert "article" not in chunk.metadata


@pytest.mark.parametrize("key", ["", " ", "\t\n", "\u00a0\u2003"])
def test_empty_and_whitespace_only_metadata_keys_are_rejected(key: str) -> None:
    document = ParsedDocument("metadata-002", "source.pdf", "MADDE 1 — Amaç", {key: "tr"})

    with pytest.raises(TypeError, match="Metadata keys must be non-empty strings"):
        chunk_document(document)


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
