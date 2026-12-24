# Project status

**Current phase:** 1 of 10 complete. Phase 2 has not been started.

## Completed

- Project setup: structure, dependencies, linting, strict type checking, tests
- [Architecture](docs/ARCHITECTURE.md) and [implementation checklist](docs/IMPLEMENTATION_CHECKLIST.md)
- [Phase 1, ingestion](docs/phases/phase-1.md): PDF, DOCX, TXT and CSV

## Pending

Phases 2 to 10. There is no chunking, search, answer generation, API, database, frontend or Docker
setup yet. Folders holding only a `.gitkeep` are reserved for them.

## Known bugs

None known. See the [Phase 1 limitations](docs/phases/phase-1.md#known-limitations).

## Test status

Last run 2026-12-24: 136 passed, 0 failed, on Python 3.11 and 3.13. Coverage of `rag_engine` is 98%.
`ruff` and `mypy --strict` report nothing. There is no continuous integration yet (Phase 10).

## Next tasks

1. Allow `huggingface.co` in the cloud environment, or plan to verify embeddings locally.
2. Chunk model and the fixed-size, sliding-window and recursive chunkers.
3. Embedding engine, then semantic chunking, which depends on it.
