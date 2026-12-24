"""Download the SciFact retrieval benchmark (BEIR version) for scripts/benchmark.py.

Writes ``storage/benchmarks/scifact/`` with one text file per abstract and a dataset file. SciFact
is by the Allen Institute for AI and has its own licence, so it is not part of this repository.
Needs pyarrow, from requirements-dev.txt.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore[import-untyped]
from huggingface_hub import hf_hub_download

TARGET = Path(__file__).resolve().parents[1] / "storage" / "benchmarks" / "scifact"


def main() -> int:
    """Run the command."""
    parser = argparse.ArgumentParser(description="Download the SciFact benchmark.")
    parser.add_argument("--output", type=Path, default=TARGET)
    output = parser.parse_args().output

    corpus = _table("BeIR/scifact", "corpus/corpus-00000-of-00001.parquet")
    queries = _table("BeIR/scifact", "queries/queries-00000-of-00001.parquet")
    relevant: dict[str, list[str]] = defaultdict(list)
    judgements = hf_hub_download("BeIR/scifact-qrels", "test.tsv", repo_type="dataset")
    with Path(judgements).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant[row["query-id"]].append(f"{row['corpus-id']}.txt")

    documents = output / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    for row in corpus:
        path = documents / f"{int(row['_id'])}.txt"
        path.write_text(f"{row['title']}\n\n{row['text']}", encoding="utf-8")
    questions = [
        {"id": row["_id"], "question": row["text"], "relevant_documents": relevant[row["_id"]]}
        for row in queries
        if row["_id"] in relevant
    ]
    dataset = {"name": "scifact", "questions": questions}
    (output / "dataset.json").write_text(json.dumps(dataset, indent=1), encoding="utf-8")
    print(f"{len(corpus)} documents and {len(questions)} test questions in {output}")
    return 0


def _table(repository: str, filename: str) -> list[dict[str, str]]:
    path = hf_hub_download(repository, filename, repo_type="dataset")
    rows: list[dict[str, str]] = pq.read_table(path).to_pylist()
    return rows


if __name__ == "__main__":
    sys.exit(main())
