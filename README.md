# RAGForge

**Build. Retrieve. Rank. Generate.**

A Retrieval-Augmented Generation platform built from scratch, without LangChain, LlamaIndex or
Haystack. Chunking, vector search, BM25, rank fusion, context building, citation checking and
evaluation are implemented in this repository. Embedding, reranking and language models are
pretrained.

> **Under construction.** Phase 1 of 10 is complete: document ingestion. Nothing can be searched or
> asked yet. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## What works today

- Text extraction from PDF (with page numbers), DOCX, TXT and CSV
- Cleaning that repairs extraction artefacts without changing content
- Detection of duplicates, mislabelled, corrupt, encrypted, empty and oversized files

## Setup

Needs Python 3.11 or newer. From the repository folder:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, use `.venv\Scripts\activate` instead.

```bash
pip install -r requirements-dev.txt -e .
```

## Try it

```bash
python scripts/create_samples.py
```

```bash
python scripts/ingest.py samples --show-text
```

Two of the six samples are rejected on purpose. To use your own files, pass their paths instead of
`samples`.

## Configuration

Limits are read from environment variables, listed in [.env.example](.env.example). To load them from
a file:

```bash
cp .env.example .env
```

```bash
set -a; source .env; set +a
```

## Development

```bash
pytest
```

```bash
ruff check . && ruff format --check . && mypy
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): design, technology choices, risks
- [Implementation checklist](docs/IMPLEMENTATION_CHECKLIST.md): all ten phases
- [Phase 1](docs/phases/phase-1.md): ingestion in detail
