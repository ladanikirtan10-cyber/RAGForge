# Project status

**Current phase:** all ten phases are built. Last updated 2026-12-24.

## Completed

| Phase | Result |
|---|---|
| 1 | [Ingestion](docs/phases/phase-1.md): PDF, DOCX, TXT, CSV |
| 2 | [Chunking and embeddings](docs/phases/phase-2.md): four methods |
| 3 | [Vector store](docs/phases/phase-3.md): exact cosine search on NumPy |
| 4 | [BM25 and hybrid retrieval](docs/phases/phase-4.md) |
| 5 | [Reranking and context](docs/phases/phase-5.md) |
| 6 | [Generation](docs/phases/phase-6.md): checked citations, follow-ups, refusals |
| 7 | [Evaluation](docs/phases/phase-7.md): four experiments, public benchmark |
| 8 | [Backend](docs/phases/phase-8.md): API, accounts, PostgreSQL |
| 9 | [Frontend](docs/phases/phase-9.md): seven pages |
| 10 | [Deployment](docs/phases/phase-10.md): Docker, CI, [security](docs/SECURITY.md) |

## Pending

- Written answers on the [live site](https://ragforge-liard.vercel.app): they need
  [a language model provider](docs/VERCEL.md#setting-it-up)
- First downloads of the reranking and language models inside the containers
- The items under *Later* in the [checklist](docs/IMPLEMENTATION_CHECKLIST.md#later)

## Known bugs

None known. Limitations are listed in each phase document and under
[known gaps](docs/SECURITY.md#known-gaps).

## Test status

Last run 2026-12-24 on Python 3.13:

| Check | Result |
|---|---|
| Unit and integration tests | 446 passed |
| API tests on PostgreSQL 16 | 98 passed |
| Frontend tests | 30 passed |
| Ruff, mypy (strict), ESLint, TypeScript | no findings |
| [CI on GitHub](https://github.com/ladanikirtan10-cyber/RAGForge/actions): Python 3.11 and 3.13, frontend, containers | first run passed |
| End-to-end demo with real models, in Docker | completed: 5 questions, 3 answered and 2 rightly refused |
| Walk through the live site on Vercel in a browser | every page works except written answers |

## Next tasks

1. OCR for scanned PDFs.
2. A time limit for parsing.
