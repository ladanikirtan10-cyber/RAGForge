"""Several servers that come and go, with one database and nothing else in common."""

import json
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from backend.app.main import create_app
from backend.app.services.engine import EngineModels, load_models
from tests.api.conftest import create_kb, sign_up, upload
from tests.fakes import WordHashEmbedder
from tests.integration.test_pipeline import OverlapScorer


class CountingEmbedder(WordHashEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def server(settings, tmp_path, llm):
    """Start another server, with its own empty disk and its own models."""
    clients = []

    def run():
        embedder = CountingEmbedder()
        changes = {"stateless": True, "storage_dir": tmp_path / f"disk{len(clients)}"}
        models = EngineModels(embedder, OverlapScorer(), lambda name: llm)
        app = create_app(settings.model_copy(update=changes), load_models=lambda _: models)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        client.embedder = embedder
        clients.append(client)
        return client

    yield run
    for client in clients:
        client.__exit__(None, None, None)


def found(client, auth, kb, mode="hybrid"):
    """Return the texts a search finds."""
    body = {"knowledge_base_id": kb, "question": "arm oil when?", "mode": mode, "generate": False}
    response = client.post("/api/query", json=body, headers=auth)
    assert response.status_code == 200, response.text
    url = f"/api/query/{response.json()['id']}/retrieval"
    return [passage["text"] for passage in client.get(url, headers=auth).json()["passages"]]


def status(client, auth, document):
    return client.get(f"/api/documents/{document}", headers=auth).json()["status"]


def test_a_document_is_indexed_when_the_upload_returns(server):
    client = server()
    auth = sign_up(client)
    document = upload(client, auth, create_kb(client, auth)).json()["id"]
    assert status(client, auth, document) == "indexed"


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_servers_see_each_others_documents(server, mode):
    first, second = server(), server()
    auth = sign_up(first)
    kb = create_kb(first, auth, chunk_size=40)
    assert found(second, auth, kb, mode) == []
    document = upload(first, auth, kb).json()["id"]
    assert "The arm needs oil every 500 hours." in found(second, auth, kb, mode)
    assert found(second, auth, kb, mode) == found(first, auth, kb, mode)
    first.delete(f"/api/documents/{document}", headers=auth)
    assert found(second, auth, kb, mode) == []


def test_a_new_server_reads_vectors_instead_of_computing_them(server):
    first = server()
    auth = sign_up(first)
    kb = create_kb(first, auth, chunk_size=40)
    upload(first, auth, kb)
    expected = found(first, auth, kb, "vector")
    second = server()
    assert found(second, auth, kb, "vector") == expected
    assert second.embedder.embedded == 1  # the question


def test_another_server_can_index_again(server):
    first, second = server(), server()
    auth = sign_up(first)
    kb = create_kb(first, auth, chunk_size=40)
    document = upload(first, auth, kb).json()["id"]
    assert len(found(first, auth, kb)) == 2
    changed = first.patch(f"/api/knowledge-bases/{kb}", json={"chunk_size": 500}, headers=auth)
    assert changed.status_code == 200, changed.text
    response = second.post(f"/api/documents/{document}/reindex", headers=auth)
    assert response.status_code == 202, response.text
    assert status(second, auth, document) == "indexed"
    assert len(found(first, auth, kb)) == 1


def test_starting_leaves_the_work_of_other_servers_alone(server, database_url):
    first = server()
    auth = sign_up(first)
    kb = create_kb(first, auth)
    busy = upload(first, auth, kb).json()["id"]
    lost = upload(first, auth, kb, "b.txt", "Something else.").json()["id"]
    engine = create_engine(database_url)
    with engine.begin() as connection:
        change = text("UPDATE documents SET status = 'processing', updated_at = :at WHERE id = :id")
        now = datetime.now(UTC)
        connection.execute(change, {"at": now, "id": uuid.UUID(busy)})
        connection.execute(change, {"at": now - timedelta(minutes=11), "id": uuid.UUID(lost)})
    engine.dispose()
    second = server()
    assert status(second, auth, busy) == "processing"
    document = second.get(f"/api/documents/{lost}", headers=auth).json()
    assert (document["status"], document["error_code"]) == ("failed", "interrupted")


def test_an_evaluation_is_finished_when_the_request_returns(server):
    client = server()
    auth = sign_up(client)
    kb = create_kb(client, auth, chunk_size=40)
    upload(client, auth, kb)
    question = {
        "question": "arm oil when?",
        "evidence": [{"document": "guide.txt", "text": "The arm needs oil every 500 hours."}],
    }
    body = {"knowledge_base_id": kb, "dataset": {"name": "mine", "questions": [question]}}
    run = client.post("/api/evaluation/run", json=body, headers=auth)
    assert run.status_code == 202, run.text
    result = client.get(f"/api/evaluation/results/{run.json()['id']}", headers=auth).json()
    assert result["status"] == "completed"


@pytest.mark.parametrize("path", ["/api/query", "/api/query/stream"])
def test_the_model_server_gets_the_identity_vercel_adds_to_the_request(settings, path):
    seen = []

    def model_server(request):
        seen.append(request.headers.get("Authorization"))
        piece = {"choices": [{"delta": {"content": "Oil it every 500 hours [1]."}}]}
        return httpx.Response(200, text=f"data: {json.dumps(piece)}\n\ndata: [DONE]\n\n")

    changes = {"llm_provider": "openai", "llm_vercel_identity": True, "stateless": True}
    real = httpx.Client

    def load(settings):
        make_llm = load_models(settings).make_llm
        return EngineModels(WordHashEmbedder(), OverlapScorer(), make_llm)

    with pytest.MonkeyPatch.context() as patch:
        transport = httpx.MockTransport(model_server)
        patch.setattr(
            "rag_engine.generation.llm.httpx.Client",
            lambda **options: real(**(options | {"transport": transport})),
        )
        app = create_app(settings.model_copy(update=changes), load_models=load)
        with TestClient(app) as client:
            auth = sign_up(client)
            kb = create_kb(client, auth, chunk_size=40)
            upload(client, auth, kb)
            headers = auth | {"x-vercel-oidc-token": "from-vercel"}
            body = {"knowledge_base_id": kb, "question": "arm oil when?"}
            response = client.post(path, json=body, headers=headers)
    assert "500 hours" in response.text
    assert set(seen) == {"Bearer from-vercel"}
