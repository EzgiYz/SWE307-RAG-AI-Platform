"""Index text chunks in ChromaDB using Qwen3 embeddings."""

from src.core.contracts import TextChunk
from src.embeddings.qwen_embedder import embed_texts
from src.vectorstore.chroma_store import (
    get_client,
    get_collection,
)


def index_chunks(chunks: list[TextChunk]) -> int:
    """Generate embeddings and store chunks in ChromaDB."""

    if not chunks:
        return 0

    ids = [chunk.chunk_id for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs in input.")

    collection = get_collection()
    client = get_client()

    batch_size = min(
        100,
        client.get_max_batch_size()
    )

    indexed_count = 0

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        batch_ids = [chunk.chunk_id for chunk in batch]
        documents = [chunk.text for chunk in batch]

        embeddings = embed_texts(documents)

        metadatas = [
            {
                **chunk.metadata,
                "document_id": chunk.document_id,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in batch
        ]

        collection.upsert(
            ids=batch_ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        indexed_count += len(batch)

    return indexed_count
