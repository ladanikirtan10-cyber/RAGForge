# Phase 7: Evaluation

| Folder | What it does |
|---|---|
| `evaluation/datasets` | Dataset format, and the bundled Northwind set |
| `evaluation/metrics` | Precision, recall, MRR, NDCG, latency, answer quality |
| `evaluation/benchmarks` | Runs the four experiments and decides what counts as relevant |
| `evaluation/reports` | Writes Markdown and JSON |

Metrics, dataset format, commands and results: [EVALUATION.md](../EVALUATION.md).

**Relevance is decided by quotes, not chunk IDs.** Chunk IDs change with every chunking setting. A quote can be
found again in any chunking, so chunking methods can be compared. The spec's chunk IDs work too.

**Overlapping chunks** that hold the same quote count once, or repeating text would raise the score.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
python scripts/benchmark.py samples northwind
```

Expected: a table of the four experiments. Hybrid with reranking has Recall@1 0.950 and MRR 1.000. Times differ.

## Known limitations

- Northwind is a functional check. Only SciFact is large enough to compare methods.
- The model that judges answers is the one that wrote them, and small.
- RAGAS, named as optional in the spec, is not integrated.
