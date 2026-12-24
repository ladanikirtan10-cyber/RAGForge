# Phase 4: BM25 and hybrid retrieval

| File | What it does |
|---|---|
| `rag_engine/retrieval/tokenizer.py` | Splits text into search terms |
| `rag_engine/retrieval/bm25.py` | BM25 from its formula, on an inverted index |
| `rag_engine/retrieval/fusion.py` | Reciprocal Rank Fusion |
| `rag_engine/retrieval/retriever.py` | Runs the three modes, filters, explains each rank |

**BM25** rewards passages that contain rare words of the question, often, in little text:

```text
score(q, d) = Σ idf(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · (1 - b + b · |d| / avgdl))
```

**Codes** such as `E-104` are indexed whole and in parts, so both `E-104` and `104` find them. Single letters
are left out, or a search for `E-500` would match every code that starts with E.

**Fusion** adds `1 / (k + rank)` from both lists. It uses ranks only, because cosine similarities and BM25
scores are on scales that cannot be compared. Passages found by both methods rise.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
pytest tests/unit/test_bm25.py tests/unit/test_hybrid.py
```

Expected: all pass. The BM25 scores in the tests were worked out by hand from the formula.

## Known limitations

- No stemming: `lubricate` does not find `lubrication`. Vector search covers this in hybrid mode.
- The stop-word list is English.
- The BM25 index is rebuilt from the database at each start.
