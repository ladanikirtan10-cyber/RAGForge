import jwt
import pytest

from tests.api.conftest import PASSWORD, create_kb, sign_up, upload, wait_for


def code(response):
    return response.json()["error"]["code"]


def test_register_log_in_and_read_the_account(client):
    sign_up(client, "Ada@Example.com")
    response = client.post(
        "/api/auth/login", json={"email": "ada@example.com", "password": PASSWORD}
    )
    token = response.json()["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).json()
    assert me["email"] == "ada@example.com"
    assert "password" not in str(me)


def test_passwords_are_stored_as_argon2_hashes(client, settings):
    from sqlalchemy import create_engine, text

    sign_up(client)
    engine = create_engine(settings.database_url)
    with engine.connect() as connection:
        stored = connection.execute(text("SELECT password_hash FROM users")).scalar_one()
    engine.dispose()
    assert stored.startswith("$argon2id$")
    assert PASSWORD not in stored


def test_wrong_credentials_look_the_same_for_known_and_unknown_accounts(client):
    sign_up(client)
    answers = [
        client.post("/api/auth/login", json={"email": email, "password": "wrong password"})
        for email in ("ada@example.com", "nobody@example.com")
    ]
    assert [a.status_code for a in answers] == [401, 401]
    assert answers[0].json()["error"]["message"] == answers[1].json()["error"]["message"]


def test_one_account_per_address(client):
    sign_up(client)
    again = client.post(
        "/api/auth/register", json={"email": "ADA@example.com", "password": PASSWORD}
    )
    assert (again.status_code, code(again)) == (409, "email_taken")


@pytest.mark.parametrize(
    "body",
    [
        {"email": "not an address", "password": PASSWORD},
        {"email": "a@example.com", "password": "short"},
        {"email": "a@example.com", "password": "x" * 1000},
        {"email": "a@example.com"},
    ],
)
def test_bad_registrations_are_rejected_without_echoing_the_password(client, body):
    response = client.post("/api/auth/register", json=body)
    assert (response.status_code, code(response)) == (422, "invalid_request")
    assert body.get("password", "-none-") not in response.text


def test_registration_can_be_closed(start):
    client = start(allow_registration=False)
    response = client.post(
        "/api/auth/register", json={"email": "a@example.com", "password": PASSWORD}
    )
    assert (response.status_code, code(response)) == (403, "registration_closed")


def test_forged_expired_and_missing_tokens_are_refused(client, settings, start):
    headers = sign_up(client)
    claims = jwt.decode(headers["Authorization"][7:], options={"verify_signature": False})
    secret = settings.jwt_secret.get_secret_value()
    bad = [
        jwt.encode(claims, "another-secret-another-secret-another", algorithm="HS256"),
        jwt.encode(claims | {"exp": 1}, secret, algorithm="HS256"),
        jwt.encode({k: v for k, v in claims.items() if k != "exp"}, secret, algorithm="HS256"),
        jwt.encode(claims, "", algorithm="none"),
        "garbage",
    ]
    for token in bad:
        response = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert (response.status_code, code(response)) == (401, "not_authenticated")
    assert client.get("/api/auth/me").status_code == 401


def test_every_route_but_a_few_needs_a_login(client):
    public = {"/api/health", "/api/auth/register", "/api/auth/login"}
    checked = 0
    for path, methods in client.get("/api/openapi.json").json()["paths"].items():
        for method in methods:
            if path not in public:
                url = path.replace("{", "").replace("}", "")
                assert client.request(method, url).status_code == 401, (method, path)
                checked += 1
    assert checked > 20


def test_users_cannot_reach_each_others_data(client, auth, kb):
    document = client.get("/api/documents", headers=auth).json()["items"][0]["id"]
    query = client.post(
        "/api/query", json={"knowledge_base_id": kb, "question": "arm oil?"}, headers=auth
    ).json()["id"]
    conversation = client.post(
        "/api/conversations", json={"knowledge_base_id": kb}, headers=auth
    ).json()["id"]
    other = sign_up(client, "eve@example.com")
    own = create_kb(client, other)

    attempts = [
        ("GET", f"/api/knowledge-bases/{kb}", None),
        ("PATCH", f"/api/knowledge-bases/{kb}", {"name": "mine"}),
        ("DELETE", f"/api/knowledge-bases/{kb}", None),
        ("POST", f"/api/knowledge-bases/{kb}/reindex", None),
        ("GET", f"/api/documents/{document}", None),
        ("GET", f"/api/documents/{document}/chunks", None),
        ("DELETE", f"/api/documents/{document}", None),
        ("POST", f"/api/documents/{document}/reindex", None),
        ("GET", f"/api/query/{query}", None),
        ("GET", f"/api/query/{query}/retrieval", None),
        ("GET", f"/api/conversations/{conversation}", None),
        ("DELETE", f"/api/conversations/{conversation}", None),
        ("DELETE", f"/api/conversations/{conversation}/messages", None),
        ("POST", "/api/query", {"knowledge_base_id": kb, "question": "oil"}),
        ("POST", "/api/query/stream", {"knowledge_base_id": kb, "question": "oil"}),
        (
            "POST",
            "/api/query",
            {"knowledge_base_id": own, "question": "oil", "conversation_id": conversation},
        ),
        ("POST", "/api/conversations", {"knowledge_base_id": kb}),
        ("POST", "/api/chunking/preview", {"document_id": document}),
        ("POST", "/api/evaluation/run", {"knowledge_base_id": kb, "dataset": "northwind"}),
    ]
    for method, url, body in attempts:
        response = client.request(method, url, json=body, headers=other)
        assert response.status_code == 404, (method, url, response.text)
    assert upload(client, other, kb).status_code == 404

    for url in ("/api/documents", "/api/conversations", "/api/evaluation/results"):
        assert client.get(url, headers=other).json()["total"] == 0
    assert client.get("/api/analytics/overview", headers=other).json()["documents"] == 0
    # A document ID from another knowledge base finds nothing.
    response = client.post(
        "/api/query",
        json={
            "knowledge_base_id": own,
            "question": "arm oil",
            "document_ids": [document],
            "generate": False,
        },
        headers=other,
    )
    retrieval = client.get(f"/api/query/{response.json()['id']}/retrieval", headers=other)
    assert retrieval.json()["passages"] == []


def test_the_same_file_can_exist_for_two_users(client, auth, kb):
    other = sign_up(client, "eve@example.com")
    response = upload(client, other, create_kb(client, other))
    assert response.status_code == 202
    assert wait_for(client, other, response.json()["id"])["status"] == "indexed"


def test_too_many_attempts_are_slowed_down(start):
    client = start(rate_limit_auth=3)
    body = {"email": "a@example.com", "password": "wrong password"}
    statuses = [client.post("/api/auth/login", json=body).status_code for _ in range(4)]
    assert statuses == [401, 401, 401, 429]
    response = client.post("/api/auth/login", json=body)
    assert code(response) == "rate_limited"
    assert 1 <= int(response.headers["retry-after"]) <= 60
