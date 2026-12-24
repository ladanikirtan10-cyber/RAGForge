# Phase 3: Vector store

Finds the passages whose vectors point in the direction of the question's.

| File | What it does |
|---|---|
| `rag_engine/vector_store/base.py` | The interface, so another index can take its place later |
| `rag_engine/vector_store/numpy_store.py` | Cosine similarity, exact search, filters, saving and loading |

**Search.** Vectors are scaled to length 1 when added. Cosine similarity then is a plain dot product, and a
search is one matrix-vector product over all rows. The result is exact, never approximate.

**Editing.** The last row moves into the place of a deleted one, so the matrix has no holes and nothing else
moves. Adding is all or nothing.

**Saving.** The file is written under another name, flushed to disk and renamed, so a crash leaves either
the old or the new index. A checksum finds damaged files.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
pytest tests/unit/test_vector_store.py
```

Expected: all pass.

## Known limitations

- Search time grows with the number of vectors. On SciFact (5,183 vectors) a whole vector search takes tens of
  milliseconds, most of it for embedding the question. For millions, an approximate index is needed.
- The index lives in the memory of one process.
- Each save writes the whole file.
