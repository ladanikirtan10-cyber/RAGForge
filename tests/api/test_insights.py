"""Analytics, evaluation, settings, health and error handling."""

import time

import pytest

from tests.api.conftest import create_kb, sign_up, upload, wait_for
from tests.api.test_queries import ask

DATASET = {
    "name": "mine",
    "questions": [
        {
            "id": "oil",
            "question": "arm oil",
            "evidence": [{"document": "guide.txt", "text": "needs oil every 500 hours"}],
        },
        {"id": "no", "question": "capital of France", "answerable": False},
    ],
}


def code(response):
    return response.json()["error"]["code"]


def test_analytics_report_what_happened(client, auth, kb):
    empty = client.get("/api/analytics/overview", headers=auth).json()
    assert (empty["queries"], empty["average_latency_ms"]) == (0, None)
    ask(client, auth, kb)
    ask(client, auth, kb, "capital of France", mode="bm25")
    ask(client, auth, kb, generate=False, mode="vector", rerank=False)

    overview = client.get("/api/analytics/overview", headers=auth).json()
    assert (overview["documents"], overview["chunks"], overview["knowledge_bases"]) == (1, 2, 1)
    assert overview["queries"] == 3
    assert overview["average_latency_ms"] > 0
    assert overview["documents_by_status"] == {"indexed": 1}
    assert overview["strategy_usage"] == {"hybrid": 1, "bm25": 1, "vector": 1}
    assert overview["recent_activity"][0]["kind"] == "query"
    assert {"query", "document"} == {a["kind"] for a in overview["recent_activity"]}

    retrieval = client.get("/api/analytics/retrieval", headers=auth).json()
    assert retrieval["answer_status"] == {
        "answered": 1,
        "insufficient_evidence": 1,
        "search_only": 1,
    }
    assert retrieval["reranked_queries"] == 2
    assert sum(day["queries"] for day in retrieval["queries_per_day"]) == 3

    performance = client.get("/api/analytics/performance", headers=auth).json()
    assert performance["p95_latency_ms"] >= performance["p50_latency_ms"] > 0
    assert performance["stages"]["retrieval"] > 0
    assert performance["average_indexing_ms"] > 0


def finished(client, auth, evaluation_id):
    for _ in range(200):
        result = client.get(f"/api/evaluation/results/{evaluation_id}", headers=auth).json()
        if result["status"] in ("completed", "failed"):
            return result
        time.sleep(0.02)
    raise AssertionError(result)


def test_runs_a_benchmark_and_offers_its_report(client, auth, kb):
    response = client.post(
        "/api/evaluation/run",
        json={"knowledge_base_id": kb, "dataset": DATASET, "k_values": [1, 3], "answers": True},
        headers=auth,
    )
    assert response.status_code == 202, response.text
    result = finished(client, auth, response.json()["id"])
    assert result["status"] == "completed", result
    assert (result["done"], result["total"]) == (8, 8)
    assert [e["name"] for e in result["experiments"]] == [
        "Vector",
        "BM25",
        "Hybrid",
        "Hybrid + reranking",
    ]
    for experiment in result["experiments"]:
        assert experiment["metrics"]["recall@1"] == 1
        assert experiment["latency"]["mean_ms"] > 0
        assert len(experiment["questions"]) == 2
    assert result["experiments"][3]["metrics"]["refusal_accuracy"] == 1

    listed = client.get("/api/evaluation/results", headers=auth).json()
    assert (listed["total"], listed["items"][0]["dataset_name"]) == (1, "mine")
    url = f"/api/evaluation/results/{result['id']}/report"
    markdown = client.get(url, headers=auth)
    assert "| Hybrid + reranking |" in markdown.text
    assert "attachment" in markdown.headers["content-disposition"]
    data = client.get(url + "?format=json", headers=auth).json()
    assert data["experiments"][0]["metrics"] == result["experiments"][0]["metrics"]


def test_a_dataset_that_does_not_fit_fails_with_the_reason(client, auth, kb):
    response = client.post(
        "/api/evaluation/run", json={"knowledge_base_id": kb, "dataset": "northwind"}, headers=auth
    )
    result = finished(client, auth, response.json()["id"])
    assert result["status"] == "failed"
    assert "employee_handbook.pdf" in result["error"]
    report = client.get(f"/api/evaluation/results/{result['id']}/report", headers=auth)
    assert (report.status_code, code(report)) == (409, "evaluation_not_completed")


@pytest.mark.parametrize(
    "fields",
    [
        {"dataset": "missing"},
        {"dataset": {"name": "x"}},
        {"k_values": []},
        {"k_values": [0]},
        {"judge": True},
        {"dataset": "../../etc/passwd"},
    ],
)
def test_invalid_evaluations_are_refused(client, auth, kb, fields):
    body = {"knowledge_base_id": kb, "dataset": DATASET, **fields}
    response = client.post("/api/evaluation/run", json=body, headers=auth)
    assert (response.status_code, code(response)) == (422, "invalid_request")


def test_evaluations_cut_off_by_a_restart_are_marked(start, settings):
    from sqlalchemy import create_engine, text

    client = start()
    auth = sign_up(client)
    kb = create_kb(client, auth, chunk_size=40)
    wait_for(client, auth, upload(client, auth, kb).json()["id"])
    run = client.post(
        "/api/evaluation/run", json={"knowledge_base_id": kb, "dataset": DATASET}, headers=auth
    ).json()["id"]
    finished(client, auth, run)
    engine = create_engine(settings.database_url)
    with engine.begin() as connection:
        connection.execute(text("UPDATE evaluations SET status = 'running'"))
    engine.dispose()
    result = finished(start(), auth, run)
    assert (result["status"], "restart" in result["error"]) == ("failed", True)


def test_bundled_datasets_are_listed(client, auth):
    listed = client.get("/api/evaluation/datasets", headers=auth).json()
    assert {"name": "northwind", "questions": 25} in listed


def test_settings_show_the_configuration_but_no_secrets(client, auth, settings):
    response = client.get("/api/settings", headers=auth)
    shown = response.json()
    assert shown["llm"]["model"] == settings.llm_model
    assert shown["embedding"]["dimension"] > 0
    assert shown["index"]["vectors"] == 0
    assert settings.jwt_secret.get_secret_value() not in response.text
    assert "ragforge@" not in response.text
    models = client.get("/api/settings/models", headers=auth).json()
    assert models == {"available": True, "models": ["fake-llm", "other"], "error": None}


def test_retrieval_preferences_are_kept_per_user(client, auth):
    preferences = client.get("/api/settings/preferences", headers=auth).json()
    assert (preferences["mode"], preferences["rerank"]) == ("hybrid", True)
    changed = preferences | {"mode": "bm25", "top_k": 8, "rerank": False}
    response = client.put("/api/settings/preferences", json=changed, headers=auth)
    assert response.json() == changed
    assert client.get("/api/settings/preferences", headers=auth).json() == changed
    other = sign_up(client, "eve@example.com")
    assert client.get("/api/settings/preferences", headers=other).json() == preferences
    bad = client.put("/api/settings/preferences", json=changed | {"top_k": 0}, headers=auth)
    assert bad.status_code == 422


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["database"] == "ok"
    assert response.json()["engine"] in ("loading", "ready")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-request-id"]


def test_unknown_routes_and_large_bodies_have_structured_errors(client, auth):
    missing = client.get("/api/nothing")
    assert (missing.status_code, code(missing)) == (404, "not_found")
    huge = client.post("/api/knowledge-bases", content=b" " * (6 * 1024 * 1024), headers=auth)
    assert (huge.status_code, code(huge)) == (413, "request_too_large")


def test_unexpected_errors_reveal_nothing(client, auth, kb, llm):
    llm.error = RuntimeError("secret detail")
    response = ask(client, auth, kb)
    assert (response.status_code, code(response)) == (500, "internal_error")
    assert "secret detail" not in response.text


def test_the_api_runs_while_the_models_cannot_be_loaded(settings):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app
    from rag_engine.embeddings import EmbeddingError

    def broken(_):
        raise EmbeddingError("no network")

    with TestClient(create_app(settings, load_models=broken)) as client:
        auth = sign_up(client)
        kb = create_kb(client, auth)
        response = ask(client, auth, kb)
        assert (response.status_code, code(response)) == (503, "engine_unavailable")
        document = upload(client, auth, kb).json()
        result = wait_for(client, auth, document["id"])
        assert (result["status"], result["error_code"]) == ("failed", "engine_unavailable")
        assert client.get("/api/health").json()["engine"] == "failed"
