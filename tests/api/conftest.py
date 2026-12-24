"""A real API on a real PostgreSQL. Only the pretrained models are replaced.

Set RAGFORGE_TEST_DATABASE_URL to an empty database that may be wiped.
"""

import os
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from backend.app.core.config import Settings
from backend.app.database.migrate import upgrade
from backend.app.main import create_app
from backend.app.models import Base
from backend.app.services.engine import EngineModels
from tests.fakes import WordHashEmbedder
from tests.integration.test_pipeline import OverlapScorer

DATABASE_URL = os.environ.get("RAGFORGE_TEST_DATABASE_URL")
PASSWORD = "correct horse battery"
GUIDE = "Paint the arm blue.\n\nThe arm needs oil every 500 hours."


class ApiLLM:
    """Answers every question from the first passage, or fails on demand."""

    name = "fake-llm"

    def __init__(self):
        self.error = None
        self.prompts = []

    def generate(self, messages, config):
        return "".join(self.stream(messages, config))

    def stream(self, messages, config):
        self.prompts.append(messages)
        if self.error:
            raise self.error
        if messages[0].content.startswith("Rewrite"):
            yield "How often does the arm need oil?"
            return
        yield "Oil it every 500 "
        yield "hours [1]."

    def list_models(self):
        return ["fake-llm", "other"]


@pytest.fixture(scope="session")
def database_url():
    if not DATABASE_URL:
        pytest.skip("RAGFORGE_TEST_DATABASE_URL is not set")
    upgrade(DATABASE_URL)
    return DATABASE_URL


@pytest.fixture
def settings(database_url, tmp_path):
    engine = create_engine(database_url)
    with engine.begin() as connection:
        names = ", ".join(table.name for table in Base.metadata.sorted_tables)
        connection.execute(text(f"TRUNCATE {names} CASCADE"))
    engine.dispose()
    return Settings(
        _env_file=None,
        database_url=database_url,
        jwt_secret="test-secret-" + "x" * 32,
        storage_dir=tmp_path / "storage",
        max_file_mb=1,
        rate_limit_auth=1000,
        rate_limit_query=1000,
        rate_limit_default=10000,
    )


@pytest.fixture
def llm():
    return ApiLLM()


@pytest.fixture
def models(llm):
    return EngineModels(WordHashEmbedder(), OverlapScorer(), lambda name: llm)


@pytest.fixture
def start(settings, models):
    """Start the API. Calling it again stands for a restart."""
    clients = []

    def run(**changes):
        for client in clients:
            client.__exit__(None, None, None)
        clients.clear()
        app = create_app(settings.model_copy(update=changes), load_models=lambda _: models)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield run
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(start):
    return start()


def sign_up(client, email="ada@example.com"):
    response = client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def create_kb(client, headers, name="Manuals", **fields):
    response = client.post("/api/knowledge-bases", json={"name": name, **fields}, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def upload(client, headers, kb, name="guide.txt", content=GUIDE, mime="text/plain"):
    content = content.encode() if isinstance(content, str) else content
    return client.post(
        "/api/documents/upload",
        data={"knowledge_base_id": kb},
        files={"file": (name, content, mime)},
        headers=headers,
    )


def wait_for(client, headers, document_id):
    for _ in range(200):
        document = client.get(f"/api/documents/{document_id}", headers=headers).json()
        if document["status"] in ("indexed", "failed"):
            return document
        time.sleep(0.02)
    raise AssertionError(f"Indexing did not finish: {document}")


@pytest.fixture
def auth(client):
    return sign_up(client)


@pytest.fixture
def kb(client, auth):
    """A knowledge base with one indexed document."""
    kb = create_kb(client, auth, chunk_size=40)
    response = upload(client, auth, kb)
    assert response.status_code == 202, response.text
    assert wait_for(client, auth, response.json()["id"])["status"] == "indexed"
    return kb
