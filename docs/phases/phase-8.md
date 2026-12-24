# Phase 8: Backend

FastAPI on PostgreSQL. With the server running, `/api/docs` lists and tries every endpoint.

| Folder | What it does |
|---|---|
| `backend/app/models` | The 11 tables |
| `backend/migrations` | Alembic migrations |
| `backend/app/schemas` | Checked requests and responses |
| `backend/app/services` | Indexing, queries, evaluation, analytics |
| `backend/app/api` | Endpoints |
| `backend/app/core` | Settings, passwords and tokens, errors, limits, logs |

**Indexing** runs in the background, one document at a time. A document counts as indexed only after its
vectors are on disk. After a crash, unfinished documents are queued again at start.

**The database is the truth.** Vectors missing from the index file are computed again at start, and ones without
a chunk are dropped.

**Errors** always look like `{"error": {"code": ..., "message": ..., "request_id": ...}}`. The request ID is also in the log.

**Logs** are one JSON object per line, without questions, document text or secrets.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
pytest tests/api
```

Needs PostgreSQL and `RAGFORGE_TEST_DATABASE_URL`, an empty database that may be wiped. Expected: all pass.
Without the variable, these tests are skipped.

## Checked beyond the test suite

- The server was killed while it indexed a 3,000-chunk document. After the restart it finished the document,
  and a passage from it was found.
- 16 searches at once during indexing all succeeded, the slowest in 0.7 s.

## Known limitations

- One process only, since the indexes are in its memory. Do not add workers. The exception is
  [stateless mode](../VERCEL.md), in which servers read each other's work from the database.
- Parsing has no time limit, so one very slow PDF delays those after it.
