"""Retrieval-Augmented Generation orchestration."""

from math import isfinite
from time import perf_counter

from src.core.contracts import (
    RAGResponse,
    RetrievedChunk,
    SourceReference,
)

from src.generation.llm import generate_answer

from src.generation.prompts import (
    build_prompt,
    build_correction_prompt,
    NO_CONTEXT_ANSWER,
)

from src.generation.validation import validate_answer


UNVERIFIED_ANSWER = (
    "Getirilen kaynaklardan doğrulanabilir "
    "bir cevap oluşturulamadı."
)


UNCITED_ANSWER_WARNING = (
    "Uyarı: Model bu yanıt için açık kaynak "
    "referansı belirtmemiştir. Yanıtı getirilen "
    "kaynaklarla karşılaştırarak kontrol ediniz."
)



class RAGError(RuntimeError):
    """Raised when the RAG pipeline fails."""


def _retrieve(
    query: str,
    top_k: int,
) -> list[RetrievedChunk]:
    """Connect to the vector retrieval module."""

    try:
        from src.vectorstore.retriever import retrieve

    except ImportError as error:
        raise RAGError(
            "Vector retrieval module is not available."
        ) from error

    return retrieve(query, top_k=top_k)


def _prepare_chunks(
    results: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """Validate, sort and deduplicate retrieved chunks."""

    valid_results = []

    for item in results:
        if not isinstance(item, RetrievedChunk):
            raise RAGError(
                "Invalid retrieval result."
            )

        if not isfinite(item.distance):
            raise RAGError(
                "Invalid retrieval distance."
            )

        if not item.chunk.chunk_id.strip():
            raise RAGError(
                "Retrieved chunk has no valid ID."
            )

        if item.chunk.text.strip():
            valid_results.append(item)

    ordered_results = sorted(
        valid_results,
        key=lambda item: item.distance,
    )

    selected = []
    seen_ids = set()

    for item in ordered_results:
        chunk_id = item.chunk.chunk_id

        if chunk_id in seen_ids:
            continue

        seen_ids.add(chunk_id)
        selected.append(item)

        if len(selected) >= top_k:
            break

    return selected


def _build_sources(
    results: list[RetrievedChunk],
) -> list[SourceReference]:
    """Convert retrieved chunks into source references."""

    sources = []

    for item in results:
        chunk = item.chunk

        article = chunk.metadata.get("article")
        page = chunk.metadata.get("page")

        if isinstance(article, str) and article.strip():
            article = article.strip()
        else:
            article = None

        if type(page) is not int or page <= 0:
            page = None

        sources.append(
            SourceReference(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                excerpt=chunk.text.strip(),
                distance=item.distance,
                article=article,
                page=page,
            )
        )

    return sources


def ask(
    query: str,
    top_k: int = 5,
) -> RAGResponse:
    """Answer a question using retrieved document context."""

    started_at = perf_counter()

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    if type(top_k) is not int or top_k <= 0:
        raise ValueError(
            "Top-K must be a positive integer."
        )

    query = query.strip()

    try:
        retrieved = _retrieve(query, top_k)

        prepared = _prepare_chunks(
            retrieved,
            top_k,
        )

    except RAGError:
        raise

    except Exception as error:
        raise RAGError(
            f"Document retrieval failed: {error}"
        ) from error

    if not prepared:
        return RAGResponse(
            query=query,
            answer=NO_CONTEXT_ANSWER,
            sources=[],
            has_context=False,
            elapsed_seconds=(
                perf_counter() - started_at
            ),
        )

    try:
        prompt = build_prompt(
            query,
            prepared,
        )

        answer = generate_answer(prompt)

        validation = validate_answer(
            answer,
            len(prepared),
        )

        if (
            not validation.is_valid
            and validation.reason != "missing_citation"
        ):
            correction_prompt = build_correction_prompt(
                query,
                prepared,
            )

            answer = generate_answer(correction_prompt)

            validation = validate_answer(
                answer,
                len(prepared),
            )

        if not validation.is_valid:
            if validation.reason == "missing_citation":
                if any(character.isalnum() for character in answer):
                    answer = (
                        answer.strip()
                        + "\n\n"
                        + UNCITED_ANSWER_WARNING
                    )
                else:
                    answer = UNVERIFIED_ANSWER
            else:
                answer = UNVERIFIED_ANSWER

        sources = _build_sources(prepared)

    except Exception as error:
        raise RAGError(
            f"Answer generation failed: {error}"
        ) from error

    return RAGResponse(
        query=query,
        answer=answer,
        sources=sources,
        has_context=True,
        elapsed_seconds=(
            perf_counter() - started_at
        ),
    )
