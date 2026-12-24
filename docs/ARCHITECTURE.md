# RAGForge architecture

All parts described here are built. For what is still open, see [PROJECT_STATUS.md](../PROJECT_STATUS.md).

## 1. System overview

```mermaid
flowchart LR
    UI[React frontend] -->|REST + JWT| API[FastAPI backend]
    API --> DB[(PostgreSQL)]
    API --> FILES[(Uploaded files)]
    API --> ENGINE[rag_engine]
    ENGINE --> VEC[(NumPy vector index)]
    ENGINE --> LLM[Ollama or OpenAI-compatible API]
    EVAL[evaluation] --> ENGINE
```

Dependencies point one way: `frontend → backend → rag_engine`, and `evaluation → rag_engine`.
The engine knows nothing about HTTP, users or SQL, so it can be tested, benchmarked and run from
the command line without a server. Where it needs something from outside, the caller passes it in.
For example, duplicate detection takes a lookup function rather than a database session.

## 2. The two pipelines

**Indexing**, once per document:

```mermaid
flowchart LR
    F[File] --> V[Validate + hash] --> P[Parse] --> C[Clean] --> K[Chunk] --> E[Embed] --> I[Vector index]
    K --> B[BM25 index]
    K --> D[(chunks table)]
```

**Query**, once per question:

```mermaid
flowchart LR
    Q[Question] --> VS[Vector search] --> R[RRF fusion]
    Q --> BM[BM25 search] --> R
    R --> X[Cross-encoder rerank] --> CTX[Context builder] --> G[LLM] --> CV[Citation check] --> A[Answer]
```

| Step | Package | Built by us | Library's role | Phase |
|---|---|---|---|---|
| Validate, hash, clean, orchestrate | `rag_engine/ingestion` | everything | none | 1 |
| Parse | `rag_engine/ingestion/parsers` | reading order, tables, limits, error handling | pypdf and python-docx decode the file formats | 1 |
| Chunk | `rag_engine/chunking` | four algorithms | none (semantic chunking calls our embedder) | 2 |
| Embed | `rag_engine/embeddings` | batching, normalisation, checks, versioning | **pretrained** model inference | 2 |
| Vector index | `rag_engine/vector_store` | storage, persistence, cosine search, filters | NumPy arrays | 3 |
| BM25, RRF, hybrid | `rag_engine/retrieval` | everything | none | 4 |
| Rerank | `rag_engine/reranking` | candidate selection, ordering, rank tracking | **pretrained** cross-encoder inference | 5 |
| Context, generation, citations | `rag_engine/generation` | context builder, prompts, citation check | HTTP client for the LLM | 5–6 |
| Metrics, benchmark | `evaluation` | everything | none | 7 |

RAGForge trains no models. The embedding model, cross-encoder and LLM are pretrained.

## 3. Decisions that shape everything else

### 3.1 One document text, addressed by character offset

Ingestion produces a single cleaned string per document plus a list of page spans pointing into
it. Chunks store `char_start` and `char_end` in that string. The page number, citation highlight
and evaluation evidence are all derived from offsets instead of being copied from step to step.

### 3.2 Chunk size is measured against the embedding model's limit

`all-MiniLM-L6-v2` reads at most 256 word pieces and silently ignores the rest. A 1,000-token chunk
would be stored in full but be findable only by its first quarter. The number of chunks
over the limit is therefore counted and shown as a warning on the document.

### 3.3 Benchmark answers are evidence spans, not chunk IDs alone

The spec's dataset lists relevant *chunk IDs*, but those change with every chunking setting, so
such a dataset could never compare chunkers. Datasets store the document and the supporting
quote, and a retrieved chunk counts as relevant if it covers that quote. Chunk IDs stay
supported for datasets fixed to one index.

### 3.4 PostgreSQL is the source of truth; indexes are derived

Vectors live in NumPy files and chunk text in PostgreSQL, and no transaction spans both. The
`embeddings` table records model, dimension and index version. Vectors are found by chunk ID; their
position in the file is not stored, because it changes with every deletion. A document becomes
`indexed` only after its vectors are saved. At startup, vectors that are missing are computed again
from the `chunks` table, and ones without a chunk are dropped. Index files are written to a temporary name and then renamed, so a crash
never leaves a half-written index.

### 3.5 One backend process

The indexes live in the memory of the API process. Several worker processes would each hold their
own copy and drift apart. So there is one worker, with a background thread for indexing.
Scaling out needs a separate index service or pgvector, which the vector store interface allows.

Where servers come and go, as on [Vercel](VERCEL.md), a stateless mode takes over: vectors and files are in
PostgreSQL, and before a search each server compares the versions of the documents with those in its memory
and reads what has changed. It costs one small query per search and keeps the index code the same.

### 3.6 Retrieved text is data, never instructions

Passages go into the prompt inside marked blocks, separate from the system instructions. The LLM
has no tools. It cites passages by labels we assign (`[1]`, `[2]`), and each label is checked against
the passages actually sent, so it cannot make up a document ID or page number. Commands planted in
documents are also filtered, and answers checked against the question. [SECURITY.md](SECURITY.md) has measurements.
This limits prompt injection but cannot rule it out.

### 3.7 "Not enough evidence" is decided on absolute scores

RRF scores depend only on rank: the best of ten irrelevant passages scores as high as a perfect
match. Relevance thresholds use the cross-encoder score, or cosine similarity when reranking
is off.

## 4. Technology choices

| Choice | Why | Alternative and its cost |
|---|---|---|
| pypdf | Pure Python, so a hostile PDF cannot corrupt memory; permissive licence | PyMuPDF is faster and handles layout better, but is AGPL. pypdfium2 is fast, but native code |
| python-docx plus our own XML walk | Its paragraph view drops tracked insertions, content controls and text boxes | Library view alone: less code, silent text loss |
| Dataclasses in the engine, Pydantic in the API | Pydantic validates untrusted requests; the engine's values are already checked | Pydantic everywhere couples the engine to the API |
| Brute-force NumPy search | Exact, simple, and a correct reference for judging any later approximate index | ANN index: faster at millions of vectors, approximate, more complex |
| FastAPI, SQLAlchemy, Alembic, PostgreSQL | Specified; typed, with generated API docs and real migrations | none considered |
| Background thread for indexing | No extra service to run; the queue is the documents' status in the database, so it survives restarts | Celery + Redis: several workers, two more services |
| Ollama by default | Free and local, as specified | Hosted APIs stay optional through the OpenAI-compatible interface |

## 5. Data model

```mermaid
erDiagram
    users ||--o{ knowledge_bases : owns
    knowledge_bases ||--o{ documents : contains
    knowledge_bases ||--o{ conversations : scopes
    documents ||--o{ chunks : "split into"
    chunks ||--o{ embeddings : "embedded as"
    conversations ||--o{ messages : holds
    knowledge_bases ||--o{ queries : receives
    queries ||--o{ retrieval_logs : records
    chunks |o--o{ retrieval_logs : "ranked in"
    knowledge_bases ||--o{ evaluations : "measured by"
    evaluations ||--o{ evaluation_results : produces
```

- `documents` is unique on (`knowledge_base_id`, `sha256`): the same file may exist in two knowledge
  bases, but not twice in one.
- `embeddings` is unique on (`chunk_id`, `model`, `index_version`).
- Deleting a knowledge base or document cascades to its chunks and embeddings. `retrieval_logs`
  keeps its scores and sets `chunk_id` to null, so analytics survive a deletion.
- Document states: `pending → processing → indexed | failed`. A failure stores the ingestion error
  code. Documents left in `processing` by a crash are queued again at startup.

## 6. Additions to the specified API

The acceptance criteria need these, but the endpoint list does not contain them:

- `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`
- `DELETE /api/conversations/{id}/messages`, to clear a history
- `POST /api/query/stream`, for streamed answers
- `GET /api/health`, `/api/settings` and `/api/settings/models`, and `GET` and `PUT /api/settings/preferences`
- `PATCH /api/knowledge-bases/{id}` and `POST /api/knowledge-bases/{id}/reindex`
- `GET /api/documents/{id}/chunks`
- `GET /api/evaluation/datasets` and `GET /api/evaluation/results/{id}/report`

## 7. Risks

| Risk | Effect | Response |
|---|---|---|
| Mixed embedding models in one index | Meaningless similarity scores | Index stores model name and dimension and rejects others |
| Vector files and database diverge | Missing or ghost results | Section 3.4 |
| PyTorch adds a very large dependency | Slow image builds | CPU-only wheels; models cached in a volume |
| Slow parsing of large PDFs | A 1,550-page file took 28 s | Index in the background; report progress |
| Hostile documents | Resource exhaustion, prompt injection | Size, page, character and unpacked-size limits; section 3.6. Parsing still has no time limit |
| Small local LLMs ignore citation instructions | Uncited answers | Every answer is validated, and those that fail are flagged |
| Benchmarks on a small dataset | Differences that are only noise | Report dataset size and per-question results next to averages |
