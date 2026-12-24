"""Providers, against a local HTTP transport that speaks the documented wire formats."""

import json

import httpx
import pytest

from rag_engine.generation import (
    ChatMessage,
    GenerationConfig,
    LLMError,
    OllamaModel,
    OpenAICompatibleModel,
)

MESSAGES = [ChatMessage("system", "Be brief."), ChatMessage("user", "Hi")]
CONFIG = GenerationConfig(temperature=0.2, max_tokens=50, context_window=4096)


def ollama(handler):
    return OllamaModel("qwen", "http://ollama:11434", transport=httpx.MockTransport(handler))


def openai(handler, key="secret"):
    return OpenAICompatibleModel(
        "m", "http://api/v1/", api_key=key, transport=httpx.MockTransport(handler)
    )


def test_ollama_sends_the_context_window_and_reads_the_stream():
    requests = []

    def handler(request):
        requests.append(request)
        lines = [
            {"message": {"content": "Hel"}, "done": False},
            {"message": {"content": "lo"}, "done": False},
            {"message": {"content": ""}, "done": True, "done_reason": "stop"},
        ]
        return httpx.Response(200, text="".join(json.dumps(line) + "\n" for line in lines))

    model = ollama(handler)
    assert list(model.stream(MESSAGES, CONFIG)) == ["Hel", "lo"]
    assert model.generate(MESSAGES, CONFIG) == "Hello"
    assert str(requests[0].url) == "http://ollama:11434/api/chat"
    body = json.loads(requests[0].content)
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    # Ollama silently cuts prompts at its own default window unless told otherwise.
    assert body["options"] == {"temperature": 0.2, "num_predict": 50, "num_ctx": 4096}


def test_openai_reads_server_sent_events_and_authenticates():
    requests = []

    def handler(request):
        requests.append(request)
        events = [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            ": keep-alive",
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[]}',
            "data: [DONE]",
        ]
        return httpx.Response(200, text="\n\n".join(events) + "\n\n")

    model = openai(handler)
    assert model.generate(MESSAGES, CONFIG) == "Hello"
    assert str(requests[0].url) == "http://api/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer secret"
    assert json.loads(requests[0].content)["max_tokens"] == 50


def test_no_key_sends_no_authorization_header():
    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(200, text="data: [DONE]\n\n")

    assert openai(handler, key=None).generate(MESSAGES, CONFIG) == ""


def refuse(request):
    raise httpx.ConnectError("refused")


def time_out(request):
    raise httpx.ReadTimeout("slow")


@pytest.mark.parametrize("make", [ollama, openai])
@pytest.mark.parametrize(
    ("handler", "code"),
    [
        (refuse, "llm_unavailable"),
        (time_out, "llm_timeout"),
        (lambda r: httpx.Response(404, json={"error": "model not found"}), "llm_model_missing"),
        (lambda r: httpx.Response(401, text="no"), "llm_unauthorized"),
        (lambda r: httpx.Response(500, text="boom"), "llm_failed"),
        (lambda r: httpx.Response(200, text="data: not json\n"), "llm_failed"),
    ],
)
def test_failures_have_stable_codes_and_never_leak_the_key(make, handler, code):
    with pytest.raises(LLMError) as caught:
        make(handler).generate(MESSAGES, CONFIG)
    assert caught.value.code == code
    assert "secret" not in str(caught.value)


def test_an_error_inside_an_ollama_stream_is_raised():
    model = ollama(lambda r: httpx.Response(200, text='{"error":"out of memory"}\n'))
    with pytest.raises(LLMError, match="out of memory"):
        model.generate(MESSAGES, CONFIG)


def test_lists_installed_models():
    def ollama_tags(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "b"}, {"name": "a"}]})

    def openai_models(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    assert ollama(ollama_tags).list_models() == ["a", "b"]
    assert openai(openai_models).list_models() == ["m"]


def test_a_changing_key_is_read_for_every_request():
    keys = iter(["first", "second", None])
    seen = []

    def server(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"data": []})

    model = OpenAICompatibleModel(
        "m", "http://llm/v1", api_key=lambda: next(keys), transport=httpx.MockTransport(server)
    )
    for _ in range(3):
        model.list_models()
    assert seen == ["Bearer first", "Bearer second", None]


@pytest.mark.parametrize("status", [402, 429])
def test_a_used_up_limit_is_explained(status):
    transport = httpx.MockTransport(lambda request: httpx.Response(status))
    model = OpenAICompatibleModel("m", "http://llm/v1", transport=transport)
    with pytest.raises(LLMError, match="limit") as error:
        model.list_models()
    assert error.value.code == "llm_unavailable"


def test_a_refusal_is_logged_with_its_reason_but_without_the_key(caplog):
    model = openai(lambda r: httpx.Response(403, text="add a payment method (key: secret)"))
    with pytest.raises(LLMError) as caught:
        model.generate(MESSAGES, CONFIG)
    assert "payment" not in str(caught.value)
    (record,) = caplog.records
    assert record.getMessage() == "model_server_refused"
    assert (record.status, record.reason) == (403, "add a payment method (key: [key])")


def test_a_reasoning_model_gets_room_to_think_besides_the_answer():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        chunks = [{"reasoning": "Hmm."}, {"content": "Hello"}]
        lines = [json.dumps({"choices": [{"delta": delta}]}) for delta in chunks]
        return httpx.Response(200, text="".join(f"data: {line}\n\n" for line in lines))

    model = OpenAICompatibleModel(
        "m", "http://api/v1", reasoning_effort="low", transport=httpx.MockTransport(handler)
    )
    assert model.generate(MESSAGES, CONFIG) == "Hello"
    assert bodies[0]["reasoning_effort"] == "low"
    assert bodies[0]["max_tokens"] == CONFIG.max_tokens + 512
    openai(handler).generate(MESSAGES, CONFIG)
    assert "reasoning_effort" not in bodies[1]
    assert bodies[1]["max_tokens"] == CONFIG.max_tokens
