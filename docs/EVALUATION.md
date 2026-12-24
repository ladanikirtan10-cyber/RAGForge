# Evaluation

RAGForge compares four ways of finding passages: vector search, BM25, hybrid, and hybrid with
reranking. All metrics are implemented in `evaluation/metrics`.

## Metrics

| Metric | Question it answers |
|---|---|
| Recall@K | Which share of the relevant evidence is in the first K passages? |
| Precision@K | Which share of the first K passages is relevant? |
| MRR | How far up is the first relevant passage? (1 / its rank, averaged) |
| NDCG@K | Are relevant passages ranked above others? (1 = ideal order) |
| Latency | Mean and 95th percentile per search |
| Indexing time | For all documents of the run |

With `--answers`, the language model also answers each question, and the report shows citation
correctness (the share of cited passages that hold the evidence) and correct refusals. With `--judge`, the
model also rates faithfulness, answer relevance and context relevance. A small model is an unreliable judge,
so treat those three as a hint. RAGAS is not integrated.

## Dataset format

A dataset is a JSON file:

```json
{
  "name": "my-documents",
  "questions": [
    {
      "id": "warranty",
      "question": "How long is the warranty?",
      "expected_answer": "36 months.",
      "evidence": [
        {"document": "contract.pdf", "text": "The warranty lasts 36 months."}
      ]
    },
    {
      "id": "not-in-there",
      "question": "Who founded the company?",
      "answerable": false
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `question` | Required |
| `id` | Unique; the position in the list if left out |
| `expected_answer` | Reference answer, optional |
| `evidence` | Quotes from the documents. A passage is relevant if it covers the quote |
| `relevant_chunk_ids` | Used if there is no `evidence`. Valid for one index only: re-indexing changes the IDs |
| `relevant_documents` | File names or IDs. Used if there is neither. Any passage of the document counts |
| `answerable` | `false` if the right response is to say that the documents do not hold the answer |

Prefer `evidence`: it stays valid when you change the chunking, so chunking methods can be compared too.

## Run it

In the browser: Evaluation studio, *Run evaluation*, with the bundled dataset or your own file. On the
command line:

```bash
python scripts/create_samples.py
```

```bash
python scripts/benchmark.py samples northwind
```

The report is printed and saved to `evaluation/reports`.

## Results on SciFact

SciFact is a public benchmark: 5,183 scientific abstracts and 300 test claims. It can be reproduced with:

```bash
python scripts/download_scifact.py
```

```bash
python scripts/benchmark.py storage/benchmarks/scifact/documents storage/benchmarks/scifact/dataset.json --chunk-size 20000
```

The large chunk size keeps each abstract in one piece, as the benchmark intends.

| | Recall@1 | Recall@10 | NDCG@10 | MRR | Mean latency |
|---|---|---|---|---|---|
| Vector | 0.482 | 0.783 | 0.645 | 0.605 | 53 ms |
| BM25 | 0.538 | 0.792 | 0.675 | 0.644 | 2 ms |
| Hybrid | 0.522 | 0.847 | 0.694 | 0.652 | 79 ms |
| Hybrid + reranking | 0.551 | 0.850 | 0.702 | 0.666 | 1138 ms |

Measured on 2026-12-24 on 4 CPU cores without a graphics card. Indexing took 136.5 s. All columns are in the
[full report](../evaluation/reports/scifact.md).

- **It can be trusted.** The vector result equals the
  [published result](https://github.com/embeddings-benchmark/results) of the same model on SciFact:
  NDCG@10 0.64508 and Recall@10 0.78333. An error in the search or the metrics would show here.
- **Hybrid search beats either method alone:** Recall@10 is 0.847, against 0.783 and 0.792.
- **Reranking adds little here** and costs by far the most time. It was trained on web searches, not on
  scientific claims. On the small Northwind set it raises Recall@1 from 0.85 to 0.95.
- **Northwind is too small to rank methods by.** With 20 questions, one question is 5 points.
