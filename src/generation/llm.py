"""Ollama-based LLM generation layer."""

import requests

from src.core.config import settings


class LLMError(RuntimeError):
    """Raised when LLM generation fails."""


def generate_answer(prompt: str) -> str:
    """Generate an answer using the configured Ollama model."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    endpoint = (
        f"{settings.ollama_base_url.rstrip('/')}/api/generate"
    )

    payload = {
        "model": settings.llm_model,
        "prompt": prompt.strip(),
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 512,
        },
    }

    try:
        response = requests.post(
            endpoint,
            json=payload,
            timeout=settings.request_timeout,
        )

        response.raise_for_status()

    except requests.exceptions.Timeout as error:
        raise LLMError(
            "Ollama generation request timed out."
        ) from error

    except requests.exceptions.ConnectionError as error:
        raise LLMError(
            "Cannot connect to Ollama. "
            "Make sure the Ollama server is running."
        ) from error

    except requests.exceptions.HTTPError as error:
        if (
            error.response is not None
            and error.response.status_code == 404
        ):
            raise LLMError(
                f"Ollama model '{settings.llm_model}' "
                "or generation endpoint was not found."
            ) from error

        raise LLMError(
            f"Ollama returned an HTTP error: {error}"
        ) from error

    except requests.exceptions.RequestException as error:
        raise LLMError(
            f"Ollama request failed: {error}"
        ) from error

    try:
        data = response.json()

    except ValueError as error:
        raise LLMError(
            "Ollama returned invalid JSON."
        ) from error

    if not isinstance(data, dict):
        raise LLMError(
            "Ollama returned an invalid response format."
        )

    if data.get("error"):
        raise LLMError(
            f"Ollama error: {data['error']}"
        )

    answer = data.get("response")

    if not isinstance(answer, str) or not answer.strip():
        raise LLMError(
            "Ollama returned an empty or invalid answer."
        )

    return answer.strip()
