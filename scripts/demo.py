"""Walk through the whole system over its HTTP API, with real models.

Creates a throwaway account and knowledge base, uploads the sample documents, compares search
modes, asks questions and runs the bundled benchmark. Needs a running API and language model.

Example:
    python scripts/create_samples.py
    python scripts/demo.py --url http://localhost:8000
"""

import argparse
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import httpx

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
FILES = ["employee_handbook.pdf", "nr7_maintenance.docx", "parts.csv", "release_notes.txt"]


class Api:
    """A small client that stops the demo at the first unexpected answer."""

    def __init__(self, url: str) -> None:
        self._client = httpx.Client(base_url=url, timeout=300)

    def __call__(self, method: str, path: str, **options: Any) -> Any:  # noqa: ANN401
        """Send a request and return the decoded body."""
        response = self._client.request(method, f"/api{path}", **options)
        if response.is_error:
            raise RuntimeError(f"{method} {path}: {response.status_code} {response.text}")
        return response.json() if response.content else None

    def log_in(self) -> None:
        """Register a new account and use its token."""
        email = f"demo-{secrets.token_hex(6)}@example.com"
        body = {"email": email, "password": secrets.token_urlsafe(24)}
        token = self("POST", "/auth/register", json=body)["access_token"]
        self._client.headers["Authorization"] = f"Bearer {token}"
        print(f"registered {email}")


def main() -> int:
    """Run the command. Returns 0 on success and 1 if a step fails."""
    parser = argparse.ArgumentParser(description="Demonstrate RAGForge end to end.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--keep", action="store_true", help="keep the knowledge base")
    arguments = parser.parse_args()
    api = Api(arguments.url)
    try:
        api.log_in()
        knowledge_base = api("POST", "/knowledge-bases", json={"name": "Demo", "chunk_size": 300})
        _upload(api, knowledge_base["id"])
        _compare(api, knowledge_base["id"], "What does E-221 mean?")
        _converse(api, knowledge_base["id"])
        _benchmark(api, knowledge_base["id"])
        if not arguments.keep:
            api("DELETE", f"/knowledge-bases/{knowledge_base['id']}")
    except (RuntimeError, httpx.HTTPError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _upload(api: Api, knowledge_base: str) -> None:
    print("\n== Upload and index")
    for name in FILES:
        document = api(
            "POST",
            "/documents/upload",
            data={"knowledge_base_id": knowledge_base},
            files={"file": (name, (SAMPLES / name).read_bytes())},
        )
        while document["status"] in ("pending", "processing"):
            time.sleep(0.2)
            document = api("GET", f"/documents/{document['id']}")
        if document["status"] != "indexed":
            raise RuntimeError(f"{name}: {document['error_message']}")
        print(f"{name}: {document['chunk_count']} chunks in {document['indexing_ms']:.0f} ms")


def _compare(api: Api, knowledge_base: str, question: str) -> None:
    print(f"\n== Search modes: {question}")
    for mode in ("vector", "bm25", "hybrid"):
        body = {
            "knowledge_base_id": knowledge_base,
            "question": question,
            "mode": mode,
            "rerank": mode == "hybrid",
            "generate": False,
        }
        query = api("POST", "/query", json=body)
        passages = api("GET", f"/query/{query['id']}/retrieval")["passages"]
        print(f"{mode} ({query['latency_ms']:.0f} ms)")
        for passage in passages[:3]:
            rerank = passage["rerank_score"]
            shown = "" if rerank is None else f", reranked {rerank:.2f}"
            print(
                f"  {passage['original_rank']} -> {passage['final_rank']} "
                f"{passage['source_name']}: {passage['explanation']}{shown}"
            )


def _converse(api: Api, knowledge_base: str) -> None:
    print("\n== Conversation")
    conversation = api("POST", "/conversations", json={"knowledge_base_id": knowledge_base})
    for question in (
        "How many days per week can I work remotely?",
        "Where do I have to record those days?",
        "How often does the NR-7 arm need lubrication, and which lubricant is in stock?",
        "What does error E-500 mean?",
        "What is the capital of France?",
    ):
        body = {
            "knowledge_base_id": knowledge_base,
            "conversation_id": conversation["id"],
            "question": question,
        }
        answer = api("POST", "/query", json=body)
        print(f"Q: {question}")
        if answer["search_query"] != question:
            print(f"   searched for: {answer['search_query']}")
        print(f"A: {answer['answer']}  ({answer['status']}, {answer['latency_ms'] / 1000:.1f} s)")
        for citation in answer["citations"]:
            page = f", page {citation['page_start']}" if citation["page_start"] else ""
            print(f"   [{citation['label']}] {citation['source_name']}{page}")


def _benchmark(api: Api, knowledge_base: str) -> None:
    print("\n== Benchmark")
    body = {"knowledge_base_id": knowledge_base, "dataset": "northwind"}
    run = api("POST", "/evaluation/run", json=body)
    while run["status"] in ("queued", "running") or "experiments" not in run:
        time.sleep(0.5)
        run = api("GET", f"/evaluation/results/{run['id']}")
    if run["status"] == "failed":
        raise RuntimeError(run["error"])
    for experiment in run["experiments"]:
        metrics = experiment["metrics"]
        print(
            f"{experiment['name']:20} recall@1 {metrics['recall@1']:.2f}  "
            f"recall@3 {metrics['recall@3']:.2f}  MRR {metrics['mrr']:.2f}  "
            f"{experiment['latency']['mean_ms']:.0f} ms"
        )


if __name__ == "__main__":
    sys.exit(main())
