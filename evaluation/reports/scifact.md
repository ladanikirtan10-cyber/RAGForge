# Benchmark: scifact

Measured 2026-12-24 09:51 UTC on 300 questions.
Indexing took 136.5 s.

## Retrieval

| Experiment | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Precision@1 | NDCG@1 | Precision@3 | NDCG@3 | Precision@5 | NDCG@5 | Precision@10 | NDCG@10 | MRR | Mean latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vector | 0.482 | 0.660 | 0.738 | 0.783 | 0.503 | 0.503 | 0.238 | 0.597 | 0.164 | 0.629 | 0.088 | 0.645 | 0.605 | 53 ms | 133 ms |
| BM25 | 0.538 | 0.684 | 0.724 | 0.792 | 0.557 | 0.557 | 0.242 | 0.634 | 0.157 | 0.650 | 0.088 | 0.675 | 0.644 | 2 ms | 4 ms |
| Hybrid | 0.522 | 0.703 | 0.770 | 0.847 | 0.543 | 0.543 | 0.253 | 0.641 | 0.171 | 0.669 | 0.095 | 0.694 | 0.652 | 79 ms | 137 ms |
| Hybrid + reranking | 0.551 | 0.700 | 0.745 | 0.850 | 0.580 | 0.580 | 0.252 | 0.649 | 0.165 | 0.667 | 0.095 | 0.702 | 0.666 | 1138 ms | 1282 ms |
