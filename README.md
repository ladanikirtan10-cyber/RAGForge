# RAGForge

**Build. Retrieve. Rank. Generate.**

Upload documents, ask questions about them, and see for every answer which passages were found, how they were
ranked and which ones it cites.

RAGForge is a Retrieval-Augmented Generation platform built from scratch, without LangChain, LlamaIndex, Haystack
or a vector database. With Docker it runs entirely on your own machine.

**Live site: [ragforge-liard.vercel.app](https://ragforge-liard.vercel.app)**

Create an account with any email address and upload a document. The first visit after a quiet period takes about
half a minute. It is a public demo, so do not upload anything confidential: to write an answer, the live site sends
your question and the passages it found to Groq, which runs the language model gpt-oss-120b. [How it is set up](docs/VERCEL.md)

![Retrieval explorer: lines follow each passage from its first rank to its last](docs/images/explorer.png)

## What is built here, and what is not

| Implemented in this repository | Pretrained or from a library |
|---|---|
| Ingestion pipeline and text cleaning | Decoding PDF and DOCX (pypdf, python-docx) |
| Fixed, sliding-window, recursive and semantic chunking | |
| Vector store, cosine similarity, top-K search (NumPy) | Embedding model: all-MiniLM-L6-v2 |
| BM25, hybrid search, Reciprocal Rank Fusion | |
| Candidate selection and ordering for reranking | Cross-encoder: ms-marco-MiniLM-L-6-v2 |
| Context building, citation checks, injection defences | Language model: Qwen 2.5 3B, through Ollama |
| Precision, recall, MRR, NDCG, benchmark engine | |

No model was trained for this project.

## Results

Search quality on [SciFact](docs/EVALUATION.md#results-on-scifact), a public benchmark with 5,183 abstracts and 300 questions:

| | Recall@10 | NDCG@10 | MRR | Mean latency |
|---|---|---|---|---|
| Vector | 0.783 | 0.645 | 0.605 | 53 ms |
| BM25 | 0.792 | 0.675 | 0.644 | 2 ms |
| Hybrid | 0.847 | 0.694 | 0.652 | 79 ms |
| Hybrid + reranking | 0.850 | 0.702 | 0.666 | 1138 ms |

Measured on 4 CPU cores without a graphics card.

The vector result equals the published one for the same model, which confirms the search and the metrics.
Every number can be [reproduced](docs/EVALUATION.md) with two commands.

![Chat: an answer with its citation and the evidence next to it](docs/images/chat.png)

## Start with Docker

You need Docker with Compose, about 12 GB of free disk space and 8 GB of memory.

**1. Clone the repository:**

```bash
git clone https://github.com/ladanikirtan10-cyber/RAGForge.git
```

```bash
cd RAGForge
```

**2. Create the configuration:**

```bash
cp .env.example .env
```

Open `.env` and fill in `POSTGRES_PASSWORD` and `RAGFORGE_JWT_SECRET`. Run this once for each:

```bash
openssl rand -hex 32
```

**3. Start everything:**

```bash
docker compose up --build --detach
```

The first start downloads the embedding model and the language model (1.9 GB). The reranking model follows at the first
question, which therefore takes longer. Follow the latter with:

```bash
docker compose logs --follow ollama-model
```

**4. Open <http://localhost:8080>** and create an account.

To use Ollama on your own machine instead, for example with a graphics card, set `COMPOSE_PROFILES=` and
`DOCKER_LLM_BASE_URL=http://host.docker.internal:11434` in `.env`. On Linux, Ollama must then listen on more than
localhost (`OLLAMA_HOST=0.0.0.0`).

## Ask your first question

1. Under **Knowledge bases**, create one and drop in PDF, DOCX, TXT or CSV files. Each shows *Indexed* when ready.
2. Under **Chat**, ask something. Click a number in the answer to see the passage it rests on.
3. *See the ranking* shows how that passage was found.

No documents at hand? `python scripts/create_samples.py` writes a few to `samples/`. It needs the
Python packages from step 1 of [Start without Docker](#start-without-docker).

## Start without Docker

You need Python 3.11 or newer, Node.js 22, PostgreSQL and [Ollama](https://ollama.com).

**1. Install:**

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, use `.venv\Scripts\activate` instead.

```bash
pip install -r requirements-dev.txt -c constraints.txt -e .
```

The constraints need Python 3.12 or newer. On 3.11, leave out `-c constraints.txt`.

**2. Configure.** Create `.env` as in the Docker steps, and put the password into `RAGFORGE_DATABASE_URL` too.

**3. Start PostgreSQL.** The easiest way is the one from the Compose file:

```bash
docker compose up --detach db
```

**4. Create the tables:**

```bash
python -m backend.app.database.migrate
```

**5. Get the language model:**

```bash
ollama pull qwen2.5:3b
```

**6. Start the backend.** It downloads the embedding model the first time, and the reranking model at the first question.

```bash
uvicorn backend.app.main:create_app --factory --port 8000
```

**7. Start the frontend** in a second terminal, then open <http://localhost:5173>:

```bash
cd frontend && npm ci && npm run dev
```

**8. Check that everything works together.** This uploads samples, asks questions and runs a benchmark:

```bash
python scripts/demo.py
```

## Other language models

Any model in Ollama works: set `RAGFORGE_LLM_MODEL`. For a server with an OpenAI-compatible API, set
`RAGFORGE_LLM_PROVIDER=openai`, its address and `RAGFORGE_LLM_API_KEY`. In Docker, the address goes into
`DOCKER_LLM_BASE_URL`. Passages from your documents are then sent to that server.

## Tests

```bash
pytest
```

The API tests need `RAGFORGE_TEST_DATABASE_URL` with an empty database that may be wiped, and are skipped without it.

```bash
ruff check . && ruff format --check . && mypy
```

```bash
cd frontend && npm run lint && npm test && npm run build
```

## Good to know

- Scanned PDFs are rejected, since there is no OCR yet.
- The default models were trained on English.
- The small default language model sometimes says that it found nothing although the answer is there.
- There is no HTTPS. Read [the known gaps](docs/SECURITY.md#known-gaps) before opening RAGForge to a network.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): design, technology choices, risks
- [Evaluation](docs/EVALUATION.md): metrics, dataset format, results
- [Running on Vercel](docs/VERCEL.md): setup, differences, limits
- [Security](docs/SECURITY.md): measures, tests, known gaps
- [Project status](PROJECT_STATUS.md) and [checklist](docs/IMPLEMENTATION_CHECKLIST.md)
- Phases: [1 Ingestion](docs/phases/phase-1.md), [2 Chunking](docs/phases/phase-2.md),
  [3 Vector store](docs/phases/phase-3.md), [4 BM25 and hybrid](docs/phases/phase-4.md),
  [5 Reranking](docs/phases/phase-5.md), [6 Generation](docs/phases/phase-6.md),
  [7 Evaluation](docs/phases/phase-7.md), [8 Backend](docs/phases/phase-8.md),
  [9 Frontend](docs/phases/phase-9.md), [10 Deployment](docs/phases/phase-10.md)
