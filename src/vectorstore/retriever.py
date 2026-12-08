"""Semantic retrieval from ChromaDB."""

from src.core.config import settings
from src.core.contracts import TextChunk, RetrievedChunk
from src.embeddings.qwen_embedder import embed_query
from src.vectorstore.chroma_store import get_collection


def retrieve(
    query: str,
    top_k: int = settings.top_k
) -> list[RetrievedChunk]:
    """Retrieve the most relevant chunks for a query."""

    if not query.strip():
        raise ValueError("Query must not be empty.")

    if top_k <= 0:
        raise ValueError("Top-K must be positive.")

    collection = get_collection()

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    top_k = min(top_k, total_chunks)

    query_vector = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ],
    )

    retrieved_chunks = []

    for chunk_id, text, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        metadata = dict(metadata)

        chunk = TextChunk(
            chunk_id=chunk_id,
            document_id=metadata.pop("document_id"),
            text=text,
            source=metadata.pop("source"),
            chunk_index=int(metadata.pop("chunk_index")),
            metadata=metadata,
        )

        retrieved_chunks.append(
            RetrievedChunk(
                chunk=chunk,
                distance=float(distance),
            )
        )

    return retrieved_chunks
