"""Persistent ChromaDB storage for the RAG platform."""

import chromadb

from src.core.config import settings


def get_client():
    """Create a persistent ChromaDB client."""

    settings.chroma_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return chromadb.PersistentClient(
        path=str(settings.chroma_dir)
    )


def get_collection():
    """Get or create a compatible vector collection."""

    client = get_client()

    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": settings.embedding_model
        },
        embedding_function=None,
    )

    metadata = dict(collection.metadata or {})
    stored_model = metadata.get("embedding_model")

    if stored_model != settings.embedding_model:

        if collection.count() > 0:
            raise RuntimeError(
                "Embedding model mismatch. "
                "Create a new collection and reindex documents."
            )

        metadata["embedding_model"] = (
            settings.embedding_model
        )

        collection.modify(metadata=metadata)

    return collection


def count_chunks() -> int:
    """Return the number of indexed chunks."""

    return get_collection().count()
