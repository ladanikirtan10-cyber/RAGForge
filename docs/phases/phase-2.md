# Phase 2: Chunking and embeddings

Cuts a document into passages and turns each into a vector.

| File | What it does |
|---|---|
| `rag_engine/chunking/strategies.py` | The four algorithms, all working on character positions |
| `rag_engine/chunking/sentences.py` | Finds sentence ends, without a library |
| `rag_engine/chunking/models.py` | `Chunk`, and the checked settings |
| `rag_engine/chunking/service.py` | Runs a method and adds IDs, pages, offsets and time |
| `rag_engine/embeddings/engine.py` | Loads the pretrained model once; batches, normalises, checks |

## The four methods

| Method | Cuts | Good for |
|---|---|---|
| Fixed size | Every N characters, at a word boundary | A baseline |
| Sliding window | Like fixed size, each chunk repeating the end of the last | Text without structure |
| Recursive (default) | At paragraphs; if too long at lines, then sentences, then words. Small pieces are merged | Most documents |
| Semantic | Where the topic changes | Long text that wanders between topics |

**Semantic chunking** embeds each sentence and compares the average of the two before a gap with the
average of the two after it. It cuts at the largest changes, by default the top 15% of the document's gaps.

**Offsets.** A chunk's text is always exactly `document.text[char_start:char_end]`, so its page and place
can be looked up instead of being copied along.

**The model's limit.** `all-MiniLM-L6-v2` reads 256 word pieces and silently ignores the rest. Longer chunks
are counted and shown as a warning on the document.

**The model** is pretrained, not trained here. RAGForge records its name and revision with every index and
refuses to mix vectors from different ones.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
pytest tests/unit/test_chunking.py tests/unit/test_embeddings.py
```

Expected: all pass. The first run downloads the embedding model. In the browser, the Chunking lab shows every
method on your own text.

## Known limitations

- Sizes are in characters, not tokens. 800 characters are about 200 tokens in English, but more in
  other languages.
- Sentence ends are found by rules made for European, Chinese and Japanese punctuation.
- The default model was trained on English. Set `RAGFORGE_EMBEDDING_MODEL` to a multilingual one for others.
