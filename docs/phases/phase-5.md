# Phase 5: Reranking and context

| File | What it does |
|---|---|
| `rag_engine/reranking/cross_encoder.py` | Loads the **pretrained** cross-encoder and scores passages |
| `rag_engine/reranking/service.py` | Chooses candidates, orders them, keeps both ranks |
| `rag_engine/generation/context.py` | Chooses what the language model gets to read |

**Why rerank.** The embedding model turns question and passage into vectors separately. A cross-encoder reads
both together, which is more accurate but far slower. So it only sees the best 20 candidates.

**Choosing the context.** In rank order, a passage is left out if it is not relevant enough, repeats one
already chosen, or does not fit the token budget. It is never cut short. The reader can see what was left
out and why.

**"Not relevant" needs an absolute score.** Fusion scores only reflect rank: the best of ten useless passages
looks as good as a perfect one. The cross-encoder score does not have this problem. Its limit of -5 comes from
measurements on the sample documents.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
pytest tests/unit/test_reranking.py tests/unit/test_context.py
```

Expected: all pass. In the browser, the Retrieval explorer draws every passage's way from its first rank to its last.

## Known limitations

- On a CPU, reranking 20 long passages takes about a second.
- The limits were measured on few documents, in English. Both can be changed in the settings.
