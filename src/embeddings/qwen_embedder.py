"""Qwen3 embedding module using Ollama."""

import requests

from src.core.config import settings


BATCH_SIZE = 16


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into embedding vectors."""

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Texts must not be empty.")

    embeddings = []

    url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        try:
            response = requests.post(
                url,
                json={
                    "model": settings.embedding_model,
                    "input": batch,
                    "truncate": False,
                },
                timeout=settings.request_timeout,
            )

            response.raise_for_status()

            vectors = response.json()["embeddings"]

        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"Ollama embedding request failed: {exc}"
            ) from exc

        except (KeyError, ValueError) as exc:
            raise RuntimeError(
                "Invalid embedding response from Ollama."
            ) from exc

        if len(vectors) != len(batch):
            raise RuntimeError(
                "Embedding count does not match input count."
            )

        embeddings.extend(vectors)

    dimension = len(embeddings[0])

    if dimension == 0 or any(
        len(vector) != dimension for vector in embeddings
    ):
        raise RuntimeError("Invalid embedding dimensions.")

    return embeddings


def embed_query(query: str) -> list[float]:
    """Convert a search query into an embedding vector."""

    if not query.strip():
        raise ValueError("Query must not be empty.")

    return embed_texts([query])[0]

