# Benchmark: scifact

Measured 2026-12-24 08:36 UTC on 300 questions.
Indexing took 132.2 s.

## Retrieval

| Experiment | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Precision@1 | NDCG@1 | Precision@3 | NDCG@3 | Precision@5 | NDCG@5 | Precision@10 | NDCG@10 | MRR | Mean latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vector | 0.482 | 0.660 | 0.738 | 0.783 | 0.503 | 0.503 | 0.238 | 0.597 | 0.164 | 0.629 | 0.088 | 0.645 | 0.605 | 52 ms | 135 ms |
| BM25 | 0.545 | 0.684 | 0.728 | 0.791 | 0.563 | 0.563 | 0.242 | 0.635 | 0.157 | 0.653 | 0.088 | 0.676 | 0.647 | 2 ms | 4 ms |
| Hybrid | 0.529 | 0.703 | 0.777 | 0.847 | 0.550 | 0.550 | 0.253 | 0.644 | 0.172 | 0.674 | 0.095 | 0.697 | 0.656 | 73 ms | 136 ms |
| Hybrid + reranking | 0.551 | 0.700 | 0.748 | 0.840 | 0.580 | 0.580 | 0.252 | 0.649 | 0.165 | 0.669 | 0.094 | 0.700 | 0.666 | 995 ms | 1245 ms |
