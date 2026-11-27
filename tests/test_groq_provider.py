import asyncio
import json
from collections.abc import Awaitable, Callable

import httpx
import pytest

from app.ai.providers import groq, transport
from app.ai.providers.base import LlmProviderError
from app.ai.rag import ANSWER_SCHEMA

CONTENT = '{"answer":"Перезапустите клиент VPN.","source_ids":[1]}'


def complete(
    handle: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]],
) -> str:
    provider = groq.GroqLlmProvider("test-key", transport=httpx.MockTransport(handle))
    return asyncio.run(
        provider.generate(
            system_prompt="Use the supplied sources.",
            user_prompt='{"question":"VPN?"}',
            response_schema=ANSWER_SCHEMA,
        )
    )


def test_groq_sends_strict_json_schema() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == groq.GROQ_CHAT_URL
        assert request.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert payload["model"] == "openai/gpt-oss-20b"
        assert payload["messages"] == [
            {"role": "system", "content": "Use the supplied sources."},
            {"role": "user", "content": '{"question":"VPN?"}'},
        ]
        assert payload["max_completion_tokens"] == 1024
        assert payload["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_response",
                "strict": True,
                "schema": ANSWER_SCHEMA,
            },
        }
        assert request.extensions["timeout"]["connect"] == 5.0
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": CONTENT}, "finish_reason": "stop"}]
            },
        )

    assert complete(handle) == CONTENT


def test_groq_retries_transport_failures_and_short_rate_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[httpx.Request] = []
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handle(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("transient timeout", request=request)
        if len(attempts) == 2:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": CONTENT}, "finish_reason": "stop"}]
            },
        )

    monkeypatch.setattr(transport, "sleep", record_sleep)
    assert complete(handle) == CONTENT
    assert sleeps == [0.5, 2]
    assert len(attempts) == transport.MAX_ATTEMPTS


def test_groq_stops_at_retry_budget_on_unavailability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []
    attempts = 0

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    def handle(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    monkeypatch.setattr(transport, "sleep", record_sleep)
    with pytest.raises(LlmProviderError, match="temporarily unavailable"):
        complete(handle)
    assert attempts == transport.MAX_ATTEMPTS
    assert delays == [0.5, 1.0]


@pytest.mark.parametrize(
    ("status", "headers", "retry_after"),
    [(429, {"Retry-After": "120"}, 120), (401, {}, None), (403, {}, None)],
)
def test_groq_does_not_retry_long_limits_or_auth_failures(
    status: int, headers: dict[str, str], retry_after: int | None
) -> None:
    attempts = 0

    def handle(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, headers=headers, text="Private error details")

    with pytest.raises(LlmProviderError) as error:
        complete(handle)
    assert error.value.retry_after == retry_after
    assert "Private error details" not in str(error.value)
    assert attempts == 1


@pytest.mark.parametrize(
    "reply",
    [
        {"choices": []},
        {"choices": [{"finish_reason": "length", "message": {"content": CONTENT}}]},
        {"choices": [{"finish_reason": "stop", "message": {"content": None}}]},
    ],
)
def test_groq_rejects_incomplete_completions(reply: dict[str, object]) -> None:
    with pytest.raises(LlmProviderError, match="incomplete or invalid completion"):
        complete(lambda _: httpx.Response(200, json=reply))


def test_groq_enforces_total_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handle(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200)

    monkeypatch.setattr(transport, "TOTAL_TIMEOUT", 0.01)
    with pytest.raises(LlmProviderError, match="completion deadline"):
        complete(handle)
