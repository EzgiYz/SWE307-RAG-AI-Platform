"""Command-line interface for the SWE307 RAG platform."""

import argparse
import json
import sys

from dataclasses import asdict
from pathlib import Path

import requests

from src.core.config import settings
from src.core.contracts import RAGResponse
from src.pipeline.ingest import ingest_pdf
from src.pipeline.rag import ask


def positive_integer(value: str) -> int:
    """Validate positive integer CLI arguments."""

    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        ) from error

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be positive."
        )

    return number


def print_response(response: RAGResponse) -> None:
    """Display a RAG answer with its retrieved sources."""

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(response.answer)

    if response.sources:
        print("\nRETRIEVED SOURCES")
        print("-" * 60)

        for index, source in enumerate(
            response.sources,
            start=1,
        ):
            print(f"\n[Kaynak {index}]")
            print("Document:", source.source)
            print("Chunk ID:", source.chunk_id)

            if source.article is not None:
                print("Article:", source.article)

            if source.page is not None:
                print("Page:", source.page)

            print(
                "Cosine distance:",
                f"{source.distance:.4f}",
            )

            print("Excerpt:", source.excerpt)

    print("\n" + "-" * 60)
    print("Context available:", response.has_context)

    print(
        "Elapsed:",
        f"{response.elapsed_seconds:.3f} seconds",
    )

    print("=" * 60)


def command_status(args: argparse.Namespace) -> int:
    """Check configuration and Ollama model availability."""

    print("=" * 60)
    print("SWE307 PROJECT 4 - SYSTEM STATUS")
    print("=" * 60)

    print("Ollama URL:", settings.ollama_base_url)
    print("LLM model:", settings.llm_model)
    print("Embedding model:", settings.embedding_model)
    print("Collection:", settings.chroma_collection)
    print("Chunk size:", settings.chunk_size)
    print("Chunk overlap:", settings.chunk_overlap)
    print("Top-K:", settings.top_k)

    print("\n========== DATA DIRECTORIES ==========")

    directories = [
        settings.raw_data_dir,
        settings.processed_data_dir,
        settings.chroma_dir,
    ]

    directories_ready = True

    for directory in directories:
        if directory.is_dir():
            print(f"[PASS] {directory}")
        else:
            print(f"[FAIL] {directory}")
            directories_ready = False

    print("\n========== OLLAMA SERVER ==========")

    endpoint = (
        f"{settings.ollama_base_url.rstrip('/')}"
        "/api/tags"
    )

    try:
        response = requests.get(
            endpoint,
            timeout=5,
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            raise ValueError("Invalid Ollama response.")

        models = data.get("models")

        if not isinstance(models, list):
            raise ValueError("Invalid model list.")

        installed_models = {
            model.get("name") or model.get("model")
            for model in models
            if isinstance(model, dict)
        }

    except (
        requests.exceptions.RequestException,
        ValueError,
    ) as error:

        print("[PENDING] Ollama server unavailable.")
        print("Details:", error)

        return 1

    print("[PASS] Ollama server reachable")

    print("\n========== REQUIRED MODELS ==========")

    models_ready = True

    for model_name in (
        settings.llm_model,
        settings.embedding_model,
    ):
        if model_name in installed_models:
            print(f"[PASS] {model_name}")
        else:
            print(f"[PENDING] {model_name}")
            models_ready = False

    print("\n" + "=" * 60)

    if directories_ready and models_ready:
        print("[PASS] Configuration and model availability")
        return 0

    print("[PENDING] Environment setup incomplete")

    return 1


def command_ingest(args: argparse.Namespace) -> int:
    """Ingest a PDF into the vector database."""

    print("Starting PDF ingestion...")
    print("File:", args.pdf)

    result = ingest_pdf(Path(args.pdf))

    print("\n========== INGESTION RESULT ==========")

    print(
        json.dumps(
            asdict(result),
            ensure_ascii=False,
            indent=2,
        )
    )

    print("[PASS] Document ingestion completed")

    return 0


def command_ask(args: argparse.Namespace) -> int:
    """Execute a single RAG query."""

    response = ask(
        args.query,
        top_k=args.top_k,
    )

    if args.json:
        print(
            json.dumps(
                asdict(response),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print_response(response)

    return 0


def command_chat(args: argparse.Namespace) -> int:
    """Run an interactive question-answering session."""

    print("=" * 60)
    print("SAKARYA UNIVERSITY - RAG ASSISTANT")
    print("=" * 60)
    print("Type exit or quit to close the application.")

    while True:

        try:
            query = input("\nQuestion: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nSession closed.")
            return 0

        if query.lower() in {"exit", "quit"}:
            print("Session closed.")
            return 0

        if not query:
            continue

        try:
            response = ask(
                query,
                top_k=args.top_k,
            )

            print_response(response)

        except Exception as error:
            print(
                f"[ERROR] {error}",
                file=sys.stderr,
            )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI command parser."""

    parser = argparse.ArgumentParser(
        description=(
            "SWE307 - Sakarya University "
            "RAG AI Platform"
        )
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    status_parser = commands.add_parser(
        "status",
        help="Check configuration and Ollama status.",
    )

    status_parser.set_defaults(
        handler=command_status
    )

    ingest_parser = commands.add_parser(
        "ingest",
        help="Ingest a PDF document.",
    )

    ingest_parser.add_argument(
        "pdf",
        help="Path to the PDF document.",
    )

    ingest_parser.set_defaults(
        handler=command_ingest
    )

    ask_parser = commands.add_parser(
        "ask",
        help="Ask a single question.",
    )

    ask_parser.add_argument(
        "query",
        help="Question to answer.",
    )

    ask_parser.add_argument(
        "--top-k",
        type=positive_integer,
        default=settings.top_k,
        help="Number of retrieved chunks.",
    )

    ask_parser.add_argument(
        "--json",
        action="store_true",
        help="Return the answer as JSON.",
    )

    ask_parser.set_defaults(
        handler=command_ask
    )

    chat_parser = commands.add_parser(
        "chat",
        help="Start an interactive session.",
    )

    chat_parser.add_argument(
        "--top-k",
        type=positive_integer,
        default=settings.top_k,
        help="Number of retrieved chunks.",
    )

    chat_parser.set_defaults(
        handler=command_chat
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Application entry point."""

    parser = build_parser()

    args = parser.parse_args(argv)

    try:
        return args.handler(args)

    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        return 130

    except Exception as error:
        print(
            f"[ERROR] {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
