"""Structural validation of generated answers and citations."""

import re
from dataclasses import dataclass

from src.generation.prompts import NO_CONTEXT_ANSWER


CITATION_PATTERN = re.compile(
    r"\[Kaynak ([1-9][0-9]*)\]"
)

CITATION_CANDIDATE = re.compile(
    r"\[\s*kaynak\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    reason: str
    cited_sources: tuple[int, ...] = ()


def validate_answer(
    answer: str,
    source_count: int,
) -> ValidationResult:
    """Validate answer structure and citation references.

    This function does not establish factual correctness
    or semantic entailment between an answer and a source.
    """

    if type(source_count) is not int or source_count < 0:
        raise ValueError(
            "Source count must be a non-negative integer."
        )

    if not isinstance(answer, str) or not answer.strip():
        return ValidationResult(
            False,
            "empty_or_invalid_answer",
        )

    answer = answer.strip()

    if answer == NO_CONTEXT_ANSWER:
        return ValidationResult(
            True,
            "model_abstention",
        )

    if source_count == 0:
        return ValidationResult(
            False,
            "no_available_sources",
        )

    matches = list(CITATION_PATTERN.finditer(answer))

    if len(matches) != len(
        CITATION_CANDIDATE.findall(answer)
    ):
        return ValidationResult(
            False,
            "malformed_citation",
        )

    if not matches:
        return ValidationResult(
            False,
            "missing_citation",
        )

    allowed = {
        str(number): number
        for number in range(1, source_count + 1)
    }

    cited_sources = []

    for match in matches:
        number = allowed.get(match.group(1))

        if number is None:
            return ValidationResult(
                False,
                "citation_out_of_range",
            )

        if number not in cited_sources:
            cited_sources.append(number)

    content = CITATION_PATTERN.sub("", answer)

    if not any(character.isalnum() for character in content):
        return ValidationResult(
            False,
            "missing_answer_content",
        )

    return ValidationResult(
        True,
        "citation_structure_valid",
        tuple(cited_sources),
    )
