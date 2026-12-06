# Development Environment Setup

## Requirements

- Git
- Python 3.12
- Ubuntu / WSL2 recommended
- GitHub repository access

## Clone

```bash
git clone https://github.com/EzgiYz/SWE307-RAG-AI-Platform.git
cd SWE307-RAG-AI-Platform
```

## Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

## Dependencies

Full installation:

```bash
python -m pip install -r requirements.txt
```

If Docling installation is temporarily unavailable,
install the remaining dependencies:

```bash
grep -v '^docling$' requirements.txt > /tmp/rag-requirements.txt
python -m pip install -r /tmp/rag-requirements.txt
```

## Local Configuration

```bash
test -f .env || cp .env.example .env
```

Never commit .env or .venv.

## Ollama

Install Ollama using its official installation guide:

https://ollama.com/download

Download the required models:

```bash
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Verify:

```bash
ollama list
```

Configure OLLAMA_BASE_URL in .env if the server runs
on another host.

Ollama is required for real model operations.
Shared mock tests do not require it.

## Verify Setup

```bash
python --version
python -m pip check
python -m pytest -v tests/test_config.py tests/test_contracts.py
```

## Daily Git Workflow

After the initial feature branches have been published,
switch to your assigned branch.

Synchronize your branch before starting new work:

```bash
git fetch origin
git merge origin/develop
```

Commit or stash unfinished work before merging.

After completing a task, stage only its related files,
commit and push to your own feature branch.

Open a pull request targeting develop.

Do not push directly to main or develop.

## Pending Components

Docling and Ollama have not yet been validated in
the initial development environment.

Real PDF conversion and model tests are required
before the final live demonstration.
