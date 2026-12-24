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

- [ ] Fixed-size, sliding-window, recursive and semantic chunking
- [ ] Chunk metadata: IDs, index, page, offsets, strategy, timestamp
- [ ] Validation of chunk size and overlap, including the model's token limit
- [ ] Embedding engine: single, batch, caching, normalisation, dimension check, versioning

## Phase 3: Vector store

- [ ] Add, get, update, delete
- [ ] Cosine similarity and top-K search
- [ ] Filters by knowledge base and document
- [ ] Atomic persistence and loading
- [ ] Empty-index and dimension handling

## Phase 4: BM25 and hybrid retrieval

- [ ] Tokenizer, TF, DF, IDF, average length, BM25 with configurable k1 and b
- [ ] Reciprocal Rank Fusion with configurable k
- [ ] Vector, BM25 and hybrid modes with filters and ranking explanations

## Phase 5: Reranking and context

- [ ] Cross-encoder reranking with before and after positions, and an off switch
- [ ] Context builder: token budget, duplicate removal, relevance threshold

## Phase 6: Generation

- [ ] Ollama and OpenAI-compatible providers, with streaming
- [ ] Grounded prompts, citation validation, insufficient-evidence answers
- [ ] Follow-up questions using conversation history
- [ ] End-to-end pipeline

## Phase 7: Evaluation

- [ ] Precision@K, Recall@K, MRR, NDCG, latency, indexing time
- [ ] Dataset format and a real benchmark dataset
- [ ] Vector, BM25, hybrid and hybrid + rerank experiments; reports
- [ ] Optional answer-quality metrics

## Phase 8: Backend

- [ ] Models, constraints and Alembic migrations for all 11 tables
- [ ] Registration, login, JWT, per-user authorization
- [ ] All REST endpoints, pagination, structured errors
- [ ] Safe file storage and background indexing
- [ ] Structured JSON logs

## Phase 9: Frontend

- [ ] Dashboard, knowledge bases, chat, retrieval explorer
- [ ] Chunking lab, evaluation studio, settings
- [ ] Loading, empty and error states; responsive layout

## Phase 10: Hardening and deployment

- [ ] Rate limiting and security review
- [ ] Dockerfiles, Compose, health checks, volumes
- [ ] GitHub Actions
- [ ] Complete setup guide
- [ ] Recorded end-to-end demonstration

## Later

- [ ] OCR for scanned documents
- [ ] FAISS comparison baseline, pgvector
