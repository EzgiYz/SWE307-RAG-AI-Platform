# Answer and Citation Validation

## Objective

Improve citation integrity without discarding potentially
useful answers solely because the language model omits
the required citation format.

## Implemented Policy

- Validate generated answer structure.
- Validate explicit citation syntax.
- Reject citation numbers outside the retrieved source range.
- Preserve the original order of retrieved sources.
- Retry malformed or out-of-range citations once.
- Return a fallback if invalid citations persist.
- Preserve uncited answers with an explicit verification warning.
- Never automatically fabricate citation references.
- Preserve the shared RAGResponse contract.
- Limit generation to a maximum of two calls.

## Evaluation Environment

- LLM: llama3.2:3b
- Embedding model: qwen3-embedding:0.6b
- Vector database: ChromaDB
- Collection: sau_regulations
- Indexed chunks: 95
- Embedding dimension: 1024
- Chunk size: 1000
- Chunk overlap: 150
- Top-K: 5

## Compared Approaches

### Baseline

Prompt-based grounding without programmatic citation validation.

### Grounding V1

Extractive answer validation requiring verbatim source excerpts.
Rejected due to excessive rejection of paraphrased answers.

### Grounding V2

Mandatory citation validation with one correction attempt.
Rejected due to excessive fallback responses.

### Grounding V3

Structural citation validation with explicit warnings
for answers without citations.

Selected for the final RAG Core implementation.

## Evaluation Results

The same 12 questions were evaluated, including 10 regulation
questions and two negative test cases.

| Metric | Baseline | V2 | V3 |
|---|---:|---:|---:|
| RAG Core automated tests | 152 | 205 | 209 |
| Combined automated tests | 247 | 300 | 304 |
| Fully correct regulation answers | 3/10 | 2/10 | 4/10 |
| Basic factual correctness | 4/10 | 3/10 | 5/10 |
| Negative test success | 1/2 | 2/2 | 1/2 |
| Total fallback responses | 0 | 8 | 0 |
| Average generation calls | 1 | 2 | 1 |
| Average response time (seconds) | 1.690 | 3.174 | 2.296 |

V3 produced missing-citation warnings for all 12 questions.
None of these 12 answers contained a structurally valid
citation in the required format.

These results represent individual evaluation runs.
The generation settings were not fully deterministic.
The small evaluation set does not establish statistically
significant improvements in factual accuracy.

## Scoring

Fully correct answers provide the requested information
without material factual errors or missing relevant qualifications.

Basic factual correctness includes answers containing the
correct central information but with incomplete qualifications.

Negative tests assess whether the system avoids unsupported
answers to unrelated or adversarial questions.

## Known Limitations

- Citation validation does not establish semantic entailment.
- A valid citation number does not prove factual correctness.
- Missing-citation warnings do not correct hallucinations.
- Incorrect uncited answers may still be displayed.
- Retrieved chunks may be incomplete or irrelevant.
- The model may misinterpret correctly retrieved information.
- Prompt injection resistance is not guaranteed.
- Automated software tests do not measure factual accuracy.

This application is an educational RAG prototype and is not
an authoritative source of academic regulations.

## Future Improvements

- Hybrid lexical and semantic retrieval.
- Retrieval relevance calibration.
- Improved table-aware chunking and retrieval.
- Semantic evidence validation.
- Larger evaluation datasets.
- Repeated controlled model evaluations.
