# Phase 6: Generation

| File | What it does |
|---|---|
| `rag_engine/generation/llm.py` | Ollama and OpenAI-compatible servers, with streaming |
| `rag_engine/generation/prompts.py` | The rules the model gets |
| `rag_engine/generation/injection.py` | Withholds planted commands, see [SECURITY.md](../SECURITY.md) |
| `rag_engine/generation/citations.py` | Checks every citation |
| `rag_engine/pipeline.py` | Connects all steps from file to answer |

**Citations.** The model only sees the labels `[1]`, `[2]` and so on. File names and pages are looked up
afterwards, so it cannot make them up. A label that was never sent is removed and reported.

**Four outcomes.** *Answered*; *Not verified* (nothing cited, or the reply does not fit the question); *Not
in documents*; *Failed*.

**When the model is not asked at all.** If no passage is relevant enough, or if the question names a code
that no passage contains. Without the second rule, the model explained error `E-104` when asked about `E-500`.

**Follow-ups.** "How often is that?" cannot be searched for. The model first rewrites it using the
conversation. If the rewrite drops most of the question's own words, the original is used instead.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
python scripts/ask.py samples "How often does the NR-7 need lubrication?" "What does error E-500 mean?"
```

Needs Ollama with `qwen2.5:3b`. Expected: the first is answered with a citation of `nr7_maintenance.docx`, the
second with "I could not find enough information in the documents to answer this."

## Measured

With `qwen2.5:3b` on the 25 questions of the Northwind set, in the running app on 2026-12-24: 17 of 20
answerable questions were answered and 3 needlessly refused. All 5 unanswerable ones were refused. One of the 17
answers was only half right.

## Known limitations

- A valid citation proves that the passage exists and was read, not that it supports the sentence. In
  the demo, one answer that draws on two documents cites only one of them.
- Small models refuse too often and miss the second half of two-part questions. A larger one can be set.
- While an answer is streamed it has not been checked yet. The checked version replaces it at the end.
