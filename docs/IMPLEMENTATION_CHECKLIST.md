# Implementation checklist

A box is ticked only when the item is implemented, tested and has been run.

## Phase 1: Setup and ingestion

- [x] Repository structure, dependencies, lint, type checking, tests
- [x] Architecture, technology choices, risks
- [x] PDF, DOCX, TXT and CSV text extraction
- [x] PDF page numbers and document metadata
- [x] Text cleaning
- [x] Character offsets that map back to pages
- [x] Extension and content validation, size limits
- [x] Duplicate detection by SHA-256
- [x] Empty, corrupt, encrypted and scanned documents reported with error codes
- [x] Batch ingestion that continues after a failure
- [x] Command-line tool and sample documents

## Phase 2: Chunking and embeddings

- [x] Fixed-size, sliding-window, recursive and semantic chunking
- [x] Chunk metadata: IDs, index, page, offsets, strategy, timestamp
- [x] Validation of chunk size and overlap, including the model's token limit
- [x] Embedding engine: single, batch, caching, normalisation, dimension check, versioning

## Phase 3: Vector store

- [x] Add, get, update, delete
- [x] Cosine similarity and top-K search
- [x] Filters by knowledge base and document
- [x] Atomic persistence and loading
- [x] Empty-index and dimension handling

## Phase 4: BM25 and hybrid retrieval

- [x] Tokenizer, TF, DF, IDF, average length, BM25 with configurable k1 and b
- [x] Reciprocal Rank Fusion with configurable k
- [x] Vector, BM25 and hybrid modes with filters and ranking explanations

## Phase 5: Reranking and context

- [x] Cross-encoder reranking with before and after positions, and an off switch
- [x] Context builder: token budget, duplicate removal, relevance threshold

## Phase 6: Generation

- [x] Ollama and OpenAI-compatible providers, with streaming
- [x] Grounded prompts, citation validation, insufficient-evidence answers
- [x] Follow-up questions using conversation history
- [x] End-to-end pipeline

## Phase 7: Evaluation

- [x] Precision@K, Recall@K, MRR, NDCG, latency, indexing time
- [x] Dataset format and a real benchmark dataset
- [x] Vector, BM25, hybrid and hybrid + rerank experiments; reports
- [x] Optional answer-quality metrics

## Phase 8: Backend

- [x] Models, constraints and Alembic migrations for all 11 tables
- [x] Registration, login, JWT, per-user authorization
- [x] All REST endpoints, pagination, structured errors
- [x] Safe file storage and background indexing
- [x] Structured JSON logs

## Phase 9: Frontend

- [x] Dashboard, knowledge bases, chat, retrieval explorer
- [x] Chunking lab, evaluation studio, settings
- [x] Loading, empty and error states; responsive layout

## Phase 10: Hardening and deployment

- [x] Rate limiting and security review
- [x] Dockerfiles, Compose, health checks, volumes
- [x] GitHub Actions workflow (linted; first run on GitHub is still to come)
- [x] Complete setup guide
- [x] End-to-end demonstration with real models (`scripts/demo.py`)

## Later

- [ ] OCR for scanned documents
- [ ] FAISS comparison baseline, pgvector
- [ ] RAGAS as an external evaluation baseline
- [ ] Time limit for parsing
- [ ] Revoking sessions, password reset
