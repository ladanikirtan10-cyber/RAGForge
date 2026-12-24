import json

import pytest

from rag_engine.generation import LLMError
from tests.api.conftest import upload, wait_for


def code(response):
    return response.json()["error"]["code"]


def ask(client, auth, kb, question="arm oil when?", **fields):
    return client.post(
        "/api/query",
        json={"knowledge_base_id": kb, "question": question, **fields},
        headers=auth,
    )


def test_answers_with_citations_and_keeps_the_whole_trace(client, auth, kb):
    response = ask(client, auth, kb)
    assert response.status_code == 200, response.text
    query = response.json()
    assert (query["status"], query["answer"]) == ("answered", "Oil it every 500 hours [1].")
    [citation] = query["citations"]
    assert (citation["label"], citation["source_name"]) == (1, "guide.txt")
    assert citation["text"] == "The arm needs oil every 500 hours."
    assert query["model"] == "fake-llm"
    assert query["latency_ms"] > 0
    assert client.get(f"/api/query/{query['id']}", headers=auth).json() == query

    trace = client.get(f"/api/query/{query['id']}/retrieval", headers=auth).json()
    assert trace["mode"] == "hybrid"
    first = trace["passages"][0]
    assert first["final_rank"] == 1
    assert first["in_context"] is True
    for score in ("vector_score", "bm25_score", "rrf_score", "rerank_score"):
        assert isinstance(first[score], float)
    assert "rank" in first["explanation"]
    assert first["term_scores"].keys() == {"arm", "oil"}


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_search_without_an_answer_never_calls_the_model(client, auth, kb, llm, mode):
    query = ask(client, auth, kb, mode=mode, rerank=False, generate=False).json()
    assert (query["status"], query["answer"], llm.prompts) == ("search_only", None, [])
    trace = client.get(f"/api/query/{query['id']}/retrieval", headers=auth).json()
    top = trace["passages"][0]
    assert top["text"] == "The arm needs oil every 500 hours."
    assert (top["vector_score"] is None) == (mode == "bm25")
    assert (top["bm25_score"] is None) == (mode == "vector")
    assert (top["rrf_score"] is None) == (mode != "hybrid")
    assert top["rerank_score"] is None


def test_unanswerable_questions_say_so(client, auth, kb, llm):
    query = ask(client, auth, kb, "capital of France").json()
    assert query["status"] == "insufficient_evidence"
    assert query["citations"] == []
    assert llm.prompts == []


@pytest.mark.parametrize(
    "fields",
    [
        {"question": "  "},
        {"question": "x" * 5000},
        {"top_k": 0},
        {"top_k": 1000},
        {"mode": "psychic"},
        {"rrf_k": -1},
        {"knowledge_base_id": "not-a-uuid"},
    ],
)
def test_invalid_questions_are_refused(client, auth, kb, fields):
    body = {"knowledge_base_id": kb, "question": "x", **fields}
    response = client.post("/api/query", json=body, headers=auth)
    assert (response.status_code, code(response)) == (422, "invalid_request")


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        ("llm_unavailable", 503),
        ("llm_timeout", 504),
        ("llm_model_missing", 503),
        ("llm_failed", 502),
    ],
)
def test_model_failures_are_reported_and_not_stored(client, auth, kb, llm, failure, status):
    llm.error = LLMError("down", code=failure)
    response = ask(client, auth, kb)
    assert (response.status_code, code(response)) == (status, failure)
    assert client.get("/api/analytics/overview", headers=auth).json()["queries"] == 0


def events(response):
    parsed = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n")
        parsed.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


def test_streams_tokens_and_then_the_checked_answer(client, auth, kb):
    response = client.post(
        "/api/query/stream",
        json={"knowledge_base_id": kb, "question": "arm oil when?"},
        headers=auth,
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    *tokens, (last, query) = events(response)
    assert tokens == [("token", {"text": "Oil it every 500 "}), ("token", {"text": "hours [1]."})]
    assert last == "result"
    assert client.get(f"/api/query/{query['id']}", headers=auth).json() == query


def test_a_failure_while_streaming_is_an_event(client, auth, kb, llm):
    llm.error = LLMError("down", code="llm_unavailable")
    response = client.post(
        "/api/query/stream", json={"knowledge_base_id": kb, "question": "arm oil"}, headers=auth
    )
    assert events(response) == [("error", {"code": "llm_unavailable", "message": "down"})]


def conversation(client, auth, kb):
    response = client.post("/api/conversations", json={"knowledge_base_id": kb}, headers=auth)
    assert response.status_code == 201
    return response.json()["id"]


def test_conversations_keep_messages_and_understand_follow_ups(start):
    from tests.api.conftest import create_kb, sign_up

    client = start()
    auth = sign_up(client)
    kb = create_kb(client, auth, chunk_size=40)
    wait_for(client, auth, upload(client, auth, kb).json()["id"])
    chat = conversation(client, auth, kb)
    ask(client, auth, kb, "Does the arm need oil?", conversation_id=chat)
    follow_up = ask(client, auth, kb, "How often?", conversation_id=chat).json()
    assert follow_up["search_query"] == "How often does the arm need oil?"

    client = start()
    stored = client.get(f"/api/conversations/{chat}", headers=auth).json()
    assert stored["title"] == "Does the arm need oil?"
    assert [m["role"] for m in stored["messages"]] == ["user", "assistant"] * 2
    assert stored["messages"][3]["query"]["citations"][0]["source_name"] == "guide.txt"

    assert client.delete(f"/api/conversations/{chat}/messages", headers=auth).status_code == 204
    assert client.get(f"/api/conversations/{chat}", headers=auth).json()["messages"] == []
    after_clearing = ask(client, auth, kb, "arm oil?", conversation_id=chat).json()
    assert after_clearing["search_query"] == "arm oil?"

    assert client.delete(f"/api/conversations/{chat}", headers=auth).status_code == 204
    assert client.get(f"/api/conversations/{chat}", headers=auth).status_code == 404


def test_a_conversation_belongs_to_one_knowledge_base(client, auth, kb):
    from tests.api.conftest import create_kb

    other = create_kb(client, auth, "Other")
    response = ask(client, auth, other, conversation_id=conversation(client, auth, kb))
    assert response.status_code == 404


def test_conversation_list_is_paged_with_the_latest_first(client, auth, kb):
    first, second = conversation(client, auth, kb), conversation(client, auth, kb)
    ask(client, auth, kb, conversation_id=first)
    page = client.get("/api/conversations?limit=1", headers=auth).json()
    assert (page["total"], page["items"][0]["id"]) == (2, first)
    assert second != first


def test_a_trace_survives_the_deletion_of_its_document(client, auth, kb):
    query = ask(client, auth, kb).json()
    document = client.get("/api/documents", headers=auth).json()["items"][0]["id"]
    client.delete(f"/api/documents/{document}", headers=auth)
    trace = client.get(f"/api/query/{query['id']}/retrieval", headers=auth).json()
    assert trace["passages"][0]["text"] is None
    assert trace["passages"][0]["source_name"] == "guide.txt"
