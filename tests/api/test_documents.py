import threading

import pytest

from tests.api.conftest import GUIDE, create_kb, sign_up, upload, wait_for
from tests.builders import write_pdf


def code(response):
    return response.json()["error"]["code"]


def stored_files(settings):
    files = [path for path in settings.storage_dir.rglob("*") if path.is_file()]
    return [path for path in files if path.parent.name != "index"]


def test_upload_index_and_inspect_a_pdf(client, auth, tmp_path):
    kb = create_kb(client, auth, chunk_size=40)
    path = write_pdf(tmp_path / "g.pdf", [["Paint the arm blue."], ["Oil it every 500 hours."]])
    response = upload(client, auth, kb, "g.pdf", path.read_bytes(), "application/pdf")
    assert response.status_code == 202
    assert response.json()["status"] == "pending"

    document = wait_for(client, auth, response.json()["id"])
    assert document["status"] == "indexed"
    assert (document["page_count"], document["chunk_count"]) == (2, 2)
    assert document["chunking"] == {"strategy": "recursive", "chunk_size": 40, "overlap": 0}
    assert document["embedding_model"] == "word-hash" or document["embedding_model"]
    assert len(document["sha256"]) == 64

    chunks = client.get(f"/api/documents/{document['id']}/chunks", headers=auth).json()
    assert [c["page_start"] for c in chunks["items"]] == [1, 2]
    assert chunks["items"][1]["text"] == "Oil it every 500 hours."
    assert client.get(f"/api/knowledge-bases/{kb}", headers=auth).json()["chunk_count"] == 2


def test_the_same_file_twice_is_a_conflict(client, auth, kb):
    response = upload(client, auth, kb, "copy.txt")
    assert (response.status_code, code(response)) == (409, "duplicate_document")
    existing = client.get("/api/documents", headers=auth).json()["items"][0]["id"]
    assert response.json()["error"]["details"] == {"document_id": existing}


def test_simultaneous_uploads_of_one_file_create_one_document(client, auth):
    kb = create_kb(client, auth)
    statuses = []
    threads = [
        threading.Thread(target=lambda: statuses.append(upload(client, auth, kb).status_code))
        for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [202, 409, 409, 409, 409, 409]


@pytest.mark.parametrize(
    ("name", "content", "mime", "status", "expected"),
    [
        ("a.exe", b"MZ", "application/octet-stream", 415, "unsupported_format"),
        ("a.pdf", b"not a pdf", "application/pdf", 415, "content_mismatch"),
        ("a.txt", b"text", "image/png", 415, "content_mismatch"),
        ("a.txt", b"", "text/plain", 422, "empty_document"),
        ("a.txt", b"x" * (1024 * 1024 + 1), "text/plain", 413, "file_too_large"),
        ("a.txt", b"x" * (4 * 1024 * 1024), "text/plain", 413, "file_too_large"),
    ],
)
def test_bad_uploads_are_refused_and_leave_nothing(
    client, auth, settings, name, content, mime, status, expected
):
    response = upload(client, auth, create_kb(client, auth), name, content, mime)
    assert (response.status_code, code(response)) == (status, expected)
    assert client.get("/api/documents", headers=auth).json()["total"] == 0
    assert stored_files(settings) == []


def test_hostile_names_cannot_leave_the_storage_folder(client, auth, settings):
    kb = create_kb(client, auth)
    response = upload(client, auth, kb, "../../../etc/cron.d/evil.txt")
    assert response.json()["filename"] == "evil.txt"
    wait_for(client, auth, response.json()["id"])
    stored = stored_files(settings)
    assert [p.stem for p in stored] == [response.json()["id"]]


def test_unreadable_files_are_recorded_as_failed(client, auth):
    kb = create_kb(client, auth)
    response = upload(client, auth, kb, "a.pdf", b"%PDF-1.4 broken", "application/pdf")
    document = wait_for(client, auth, response.json()["id"])
    assert document["status"] == "failed"
    assert document["error_code"] == "corrupt_document"
    assert document["error_message"]


def test_deleting_removes_text_vectors_and_file(client, auth, kb, settings):
    document = client.get("/api/documents", headers=auth).json()["items"][0]["id"]
    assert client.delete(f"/api/documents/{document}", headers=auth).status_code == 204
    assert client.get(f"/api/documents/{document}", headers=auth).status_code == 404
    assert stored_files(settings) == []
    query = client.post(
        "/api/query",
        json={"knowledge_base_id": kb, "question": "arm oil", "generate": False},
        headers=auth,
    ).json()
    retrieval = client.get(f"/api/query/{query['id']}/retrieval", headers=auth).json()
    assert retrieval["passages"] == []


def test_deleting_a_knowledge_base_removes_everything_in_it(client, auth, kb, settings):
    client.post("/api/conversations", json={"knowledge_base_id": kb}, headers=auth)
    assert client.delete(f"/api/knowledge-bases/{kb}", headers=auth).status_code == 204
    assert client.get("/api/documents", headers=auth).json()["total"] == 0
    assert client.get("/api/conversations", headers=auth).json()["total"] == 0
    assert stored_files(settings) == []


def test_new_chunking_settings_apply_after_reindexing(client, auth, kb):
    document = client.get("/api/documents", headers=auth).json()["items"][0]
    changed = client.patch(
        f"/api/knowledge-bases/{kb}",
        json={"chunking_strategy": "sliding", "chunk_size": 30, "chunk_overlap": 10},
        headers=auth,
    )
    assert changed.status_code == 200
    response = client.post(f"/api/knowledge-bases/{kb}/reindex", headers=auth)
    assert (response.status_code, response.json()) == (202, {"queued": 1})
    updated = wait_for(client, auth, document["id"])
    assert updated["chunking"] == {"strategy": "sliding", "chunk_size": 30, "overlap": 10}
    assert updated["index_version"] == document["index_version"] + 1
    assert updated["chunk_count"] > document["chunk_count"]

    again = client.post(f"/api/documents/{document['id']}/reindex", headers=auth)
    assert again.status_code == 202
    assert wait_for(client, auth, document["id"])["status"] == "indexed"


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "  "},
        {"name": "x", "chunk_size": 5},
        {"name": "x", "chunk_size": 100, "chunk_overlap": 60},
        {"name": "x", "chunking_strategy": "fixed", "chunk_overlap": 10},
        {"name": "x", "chunking_strategy": "magic"},
        {"name": "x", "unknown": 1},
    ],
)
def test_invalid_knowledge_bases_are_refused(client, auth, fields):
    response = client.post("/api/knowledge-bases", json=fields, headers=auth)
    assert (response.status_code, code(response)) == (422, "invalid_request")


def test_names_are_unique_per_user(client, auth):
    create_kb(client, auth, "Manuals")
    response = client.post("/api/knowledge-bases", json={"name": "Manuals"}, headers=auth)
    assert (response.status_code, code(response)) == (409, "name_taken")
    create_kb(client, sign_up(client, "eve@example.com"), "Manuals")


def test_lists_are_paged_and_filtered(client, auth, kb):
    for n in range(3):
        upload(client, auth, kb, f"n{n}.txt", f"text number {n}")
    page = client.get("/api/documents?limit=3&offset=0", headers=auth).json()
    rest = client.get("/api/documents?limit=3&offset=3", headers=auth).json()
    assert (page["total"], len(page["items"]), len(rest["items"])) == (4, 3, 1)
    assert not {d["id"] for d in page["items"]} & {d["id"] for d in rest["items"]}
    found = client.get("/api/documents?search=N1", headers=auth).json()
    assert [d["filename"] for d in found["items"]] == ["n1.txt"]
    assert client.get("/api/documents?search=%25", headers=auth).json()["total"] == 0
    assert client.get("/api/documents?limit=1000", headers=auth).status_code == 422
    other = create_kb(client, auth, "Empty")
    assert (
        client.get(f"/api/documents?knowledge_base_id={other}", headers=auth).json()["total"] == 0
    )


def test_the_index_survives_a_restart(start):
    client = start()
    auth = sign_up(client)
    kb = create_kb(client, auth, chunk_size=40)
    wait_for(client, auth, upload(client, auth, kb).json()["id"])

    def best():
        query = client.post(
            "/api/query",
            json={"knowledge_base_id": kb, "question": "arm oil", "generate": False},
            headers=auth,
        ).json()
        url = f"/api/query/{query['id']}/retrieval"
        return client.get(url, headers=auth).json()["passages"][0]

    before = best()
    client = start()
    after = best()
    assert after["text"] == before["text"]
    assert after["vector_score"] == pytest.approx(before["vector_score"])


def test_work_interrupted_by_a_crash_is_finished_at_the_next_start(start, settings):
    from sqlalchemy import create_engine, text

    client = start()
    auth = sign_up(client)
    kb = create_kb(client, auth)
    document = upload(client, auth, kb).json()["id"]
    wait_for(client, auth, document)
    engine = create_engine(settings.database_url)
    with engine.begin() as connection:
        connection.execute(text("UPDATE documents SET status = 'processing'"))
    engine.dispose()
    assert wait_for(start(), auth, document)["status"] == "indexed"


@pytest.mark.parametrize("strategy", ["fixed", "sliding", "recursive", "semantic"])
def test_chunking_preview(client, auth, kb, strategy):
    document = client.get("/api/documents", headers=auth).json()["items"][0]["id"]
    for source in ({"document_id": document}, {"text": GUIDE}):
        response = client.post(
            "/api/chunking/preview",
            json={**source, "strategy": strategy, "chunk_size": 30},
            headers=auth,
        )
        assert response.status_code == 200, response.text
        preview = response.json()
        assert preview["chunk_count"] == len(preview["chunks"]) > 1
        for chunk in preview["chunks"]:
            assert preview["text"][chunk["char_start"] : chunk["char_end"]] == chunk["text"]
            assert chunk["token_count"] > 0


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": "a", "document_id": "00000000-0000-0000-0000-000000000000"},
        {"text": "  "},
        {"text": "abc", "chunk_size": 100, "overlap": 80},
    ],
)
def test_invalid_previews_are_refused(client, auth, body):
    assert client.post("/api/chunking/preview", json=body, headers=auth).status_code == 422


@pytest.mark.parametrize("path", ["documents", "conversations", "evaluation/results"])
def test_offsets_the_database_cannot_count_to_are_refused(client, auth, path):
    response = client.get(f"/api/{path}", params={"offset": 2**63}, headers=auth)
    assert response.status_code == 422
