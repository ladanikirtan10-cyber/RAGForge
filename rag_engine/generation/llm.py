"""Language model providers behind one small interface."""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

logger = logging.getLogger(__name__)

_REASONING_TOKENS = 512  # on top of the answer, which would otherwise be cut short
_TIMEOUT = httpx.Timeout(10, read=300)  # a local model may take minutes to load


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One message of a conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Generation settings.

    Attributes:
        temperature: Randomness. Low values keep answers close to the evidence.
        max_tokens: Longest answer.
        context_window: Tokens a local model reserves for prompt and answer together.
    """

    temperature: float = 0.1
    max_tokens: int = 512
    context_window: int = 8192

    def __post_init__(self) -> None:
        if not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")
        if not 1 <= self.max_tokens < self.context_window:
            raise ValueError("max_tokens must be positive and smaller than the context window.")


class LLMError(Exception):
    """The provider could not answer. ``code`` is stable; the message is for people."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class LanguageModel(Protocol):
    """What the pipeline needs from a language model."""

    @property
    def name(self) -> str:
        """The model's name."""

    def generate(self, messages: Sequence[ChatMessage], config: GenerationConfig) -> str:
        """Return the whole answer."""

    def stream(self, messages: Sequence[ChatMessage], config: GenerationConfig) -> Iterator[str]:
        """Yield the answer piece by piece."""


class _HTTPModel:
    """Request and error handling shared by the providers."""

    def __init__(
        self,
        name: str,
        base_url: str,
        transport: httpx.BaseTransport | None,
        authorize: Callable[[httpx.Request], httpx.Request] | None = None,
    ) -> None:
        self.name = name
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            auth=authorize,
            timeout=_TIMEOUT,
            transport=transport,
        )

    def generate(self, messages: Sequence[ChatMessage], config: GenerationConfig) -> str:
        """Return the whole answer."""
        return "".join(self.stream(messages, config))

    def stream(self, messages: Sequence[ChatMessage], config: GenerationConfig) -> Iterator[str]:
        """Yield the answer piece by piece."""
        raise NotImplementedError

    def _stream_json(
        self, path: str, body: dict[str, Any], extract: Callable[[str], str | None]
    ) -> Iterator[dict[str, Any]]:
        """POST ``body`` and yield the JSON object in each line for which ``extract`` finds one."""
        try:
            with self._client.stream("POST", path, json=body) as response:
                if response.is_error:
                    response.read()
                    raise self._status_error(response)
                for line in response.iter_lines():
                    data = extract(line)
                    if data is None:
                        continue
                    item = json.loads(data)
                    if item.get("error"):
                        raise LLMError(f"The model failed: {item['error']}", code="llm_failed")
                    yield item
        except httpx.HTTPError as error:
            raise self._transport_error(error) from error
        except (ValueError, AttributeError) as error:
            raise LLMError("The model server sent an invalid reply.", code="llm_failed") from error

    def _get(self, path: str) -> Any:  # noqa: ANN401 - decoded JSON
        try:
            response = self._client.get(path, timeout=5)
        except httpx.HTTPError as error:
            raise self._transport_error(error) from error
        if response.is_error:
            raise self._status_error(response)
        try:
            return response.json()
        except ValueError as error:
            raise LLMError("The model server sent an invalid reply.", code="llm_failed") from error

    def _transport_error(self, error: httpx.HTTPError) -> LLMError:
        if isinstance(error, httpx.TimeoutException):
            return LLMError("The model server took too long to answer.", code="llm_timeout")
        return LLMError(
            f"The model server at {self._client.base_url.host} cannot be reached.",
            code="llm_unavailable",
        )

    def _status_error(self, response: httpx.Response) -> LLMError:
        reason = response.read().decode("utf-8", "replace")
        if key := response.request.headers.get("Authorization", "").removeprefix("Bearer "):
            reason = reason.replace(key, "[key]")
        logger.warning(
            "model_server_refused",
            extra={"status": response.status_code, "reason": reason[:500]},
        )
        if response.status_code == 404:
            return LLMError(
                f"The model {self.name!r} is not available on the server.", code="llm_model_missing"
            )
        if response.status_code in (401, 403):
            return LLMError("The model server refused access.", code="llm_unauthorized")
        if response.status_code in (402, 429):
            return LLMError(
                "The model server has reached its limit. Try again later.", code="llm_unavailable"
            )
        return LLMError(
            f"The model server failed with status {response.status_code}.", code="llm_failed"
        )


class OllamaModel(_HTTPModel):
    """A model served by Ollama."""

    def __init__(
        self, name: str, base_url: str, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        super().__init__(name, base_url, transport)

    def stream(self, messages: Sequence[ChatMessage], config: GenerationConfig) -> Iterator[str]:
        """Yield the answer piece by piece."""
        body = {
            "model": self.name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "temperature": config.temperature,
                "num_predict": config.max_tokens,
                "num_ctx": config.context_window,  # otherwise long prompts are cut silently
            },
        }
        for item in self._stream_json("api/chat", body, lambda line: line or None):
            if piece := item.get("message", {}).get("content"):
                yield piece

    def list_models(self) -> list[str]:
        """Return the names of the installed models."""
        return sorted(model["name"] for model in self._get("api/tags").get("models", []))


class OpenAICompatibleModel(_HTTPModel):
    """A model behind any server that implements the OpenAI chat completions API."""

    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        api_key: str | Callable[[], str | None] | None = None,
        reasoning_effort: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create a client.

        ``api_key`` may be a function, for keys that change over time. ``reasoning_effort`` is for
        models that think before they answer; other models may refuse it.
        """
        self._reasoning_effort = reasoning_effort

        def authorize(request: httpx.Request) -> httpx.Request:
            if key := api_key() if callable(api_key) else api_key:
                request.headers["Authorization"] = f"Bearer {key}"
            return request

        super().__init__(name, base_url, transport, authorize)

    def stream(self, messages: Sequence[ChatMessage], config: GenerationConfig) -> Iterator[str]:
        """Yield the answer piece by piece."""
        body = {
            "model": self.name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
            body["max_tokens"] = config.max_tokens + _REASONING_TOKENS
        for item in self._stream_json("chat/completions", body, _event_data):
            for choice in item.get("choices", []):
                if piece := (choice.get("delta") or {}).get("content"):
                    yield piece

    def list_models(self) -> list[str]:
        """Return the model names the server offers."""
        return sorted(model["id"] for model in self._get("models").get("data", []))


def _event_data(line: str) -> str | None:
    """Return the payload of a server-sent event line, or None for anything else."""
    if not line.startswith("data:"):
        return None
    data = line.removeprefix("data:").strip()
    return None if data in ("", "[DONE]") else data
